# -*- coding: utf-8 -*-
"""Обучение финальной модели ДЗ 1 и запись эксперимента в MLflow.

Модель: мягкое голосование RandomForest и HistGradientBoosting.
Параметры каждой модели взяты из кросс-валидации первой работы.
Шумовые копии Severe и SMOTE стоят внутри pipeline и применяются только на fit.
Квантили выбросов считаются только по train. Тест используется один раз.
"""

import json
import os
import sys

import joblib
import mlflow
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ml_sampling import RareClassNoiseAugmenter, smote_strategy
from src.preprocess import (
    DRIFT_FEATURES,
    TARGET,
    align_columns,
    apply_winsor,
    continuous_columns,
    encode_frame,
    fit_winsor_bounds,
)

RNG = 42
DATA_PATH = "archive/sleep_debt_screen_time.csv"
HGB_PARAMS = {
    "learning_rate": 0.05,
    "max_iter": 200,
    "max_leaf_nodes": 31,
    "min_samples_leaf": 20,
}
RF_PARAMS = {
    "n_estimators": 400,
    "max_depth": None,
    "min_samples_leaf": 5,
    "class_weight": "balanced",
}


def sampler_steps(continuous_idx):
    return [
        ("augment", RareClassNoiseAugmenter(
            multipliers={"Severe": 4}, noise_scale=0.02,
            continuous_idx=continuous_idx, random_state=RNG,
        )),
        ("smote", SMOTE(sampling_strategy=smote_strategy, k_neighbors=5, random_state=RNG)),
    ]


def build_pipeline(continuous_idx):
    rf = ImbPipeline([
        *sampler_steps(continuous_idx),
        ("clf", RandomForestClassifier(n_jobs=-1, random_state=RNG, **RF_PARAMS)),
    ])
    hgb = ImbPipeline([
        *sampler_steps(continuous_idx),
        ("clf", HistGradientBoostingClassifier(random_state=RNG, **HGB_PARAMS)),
    ])
    return VotingClassifier(
        estimators=[("rf", rf), ("hgb", hgb)],
        voting="soft",
    )


def main():
    raw = pd.read_csv(DATA_PATH)
    encoded = encode_frame(raw)
    y = encoded[TARGET]
    X = encoded.drop(columns=[TARGET])

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RNG
    )
    X_tr, X_te = X_tr.copy(), X_te.copy()
    cont = continuous_columns(X_tr)
    bounds = fit_winsor_bounds(X_tr, cont)
    X_tr = apply_winsor(X_tr, bounds)
    X_te = apply_winsor(X_te, bounds)
    columns = list(X_tr.columns)
    continuous_idx = [columns.index(c) for c in cont]
    model = build_pipeline(continuous_idx)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RNG)

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("sleep_debt_hw1")
    with mlflow.start_run(run_name="voting_final"):
        mlflow.log_params({
            "model": "VotingClassifier",
            "voting": "soft",
            "estimators": "RandomForest+HistGradientBoosting",
            **{f"hgb__{k}": v for k, v in HGB_PARAMS.items()},
            **{f"rf__{k}": ("None" if v is None else v) for k, v in RF_PARAMS.items()},
            "smote_target": 200,
            "test_size": 0.2,
            "cv": 5,
            "random_state": RNG,
        })
        x_tr_np = X_tr.to_numpy()
        cv_scores = cross_val_score(
            model, x_tr_np, y_tr, cv=cv, scoring="f1_macro", n_jobs=-1
        )
        model.fit(x_tr_np, y_tr)
        pred = model.predict(X_te.to_numpy())
        metrics = {
            "cv_f1_macro_mean": float(cv_scores.mean()),
            "cv_f1_macro_std": float(cv_scores.std()),
            "test_accuracy": float(accuracy_score(y_te, pred)),
            "test_f1_macro": float(f1_score(y_te, pred, average="macro")),
            "test_f1_weighted": float(f1_score(y_te, pred, average="weighted")),
        }
        mlflow.log_metrics(metrics)
        for i, score in enumerate(cv_scores, start=1):
            mlflow.log_metric(f"cv_fold_{i}_f1_macro", float(score))

        reference = {}
        for col in DRIFT_FEATURES:
            values = raw.loc[X_tr.index, col].astype(float)
            reference[col] = {
                "mean": float(values.mean()),
                "std": float(values.std()),
                "quantiles": [float(values.quantile(q)) for q in np.linspace(0, 1, 11)],
            }

        os.makedirs("models", exist_ok=True)
        bundle = {
            "pipeline": model,
            "model_name": "Voting(RF+HistGB)",
            "columns": columns,
            "winsor_bounds": bounds,
            "reference": reference,
            "metrics": metrics,
            "target_classes": sorted(y.unique().tolist()),
        }
        joblib.dump(bundle, "models/service_bundle.joblib")
        with open("models/final_metrics.json", "w", encoding="utf-8") as fh:
            json.dump(metrics, fh, indent=2)
        mlflow.log_artifact("models/final_metrics.json")
        mlflow.log_artifact("models/service_bundle.joblib")
        print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
