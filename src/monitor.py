# -*- coding: utf-8 -*-
"""Логи предсказаний, метрики сервиса и дрейф признаков."""

import json
import os
import time
from collections import deque

import numpy as np
from sklearn.metrics import f1_score

WINDOW = 200


def prediction_log_path():
    return os.environ.get("PREDICTION_LOG", "logs/predictions.jsonl")


def feedback_log_path():
    explicit = os.environ.get("FEEDBACK_LOG")
    if explicit:
        return explicit
    folder = os.path.dirname(prediction_log_path()) or "."
    return os.path.join(folder, "feedback.jsonl")

# Условия переобучения. Решение фиксируется до запуска сервиса.
RETRAIN_RULES = {
    "error_rate_last_100": 0.05,
    "p95_latency_ms": 500,
    "psi_features_over_0_25": 2,
    "feedback_f1_macro_below": 0.90,
    "min_feedback_labels": 50,
}


def _read_jsonl(path):
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def _append_jsonl(path, payload):
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, ensure_ascii=False) + "\n")


class ServiceMonitor:
    def __init__(self):
        history = _read_jsonl(prediction_log_path())
        self.events = deque(history[-1000:], maxlen=1000)
        self.predictions = {
            event["request_id"]: event["prediction"]
            for event in history
            if event.get("request_id") and event.get("prediction") and not event.get("error")
        }
        self.feedback = _read_jsonl(feedback_log_path())

    def record(self, payload: dict):
        payload = dict(payload)
        payload["ts"] = time.time()
        self.events.append(payload)
        if payload.get("request_id") and payload.get("prediction") and not payload.get("error"):
            self.predictions[payload["request_id"]] = payload["prediction"]
        _append_jsonl(prediction_log_path(), payload)

    def add_feedback(self, request_id: str, true_label: str):
        item = {"request_id": request_id, "true_label": true_label, "ts": time.time()}
        self.feedback.append(item)
        _append_jsonl(feedback_log_path(), item)

    def feedback_pairs(self):
        latest = {}
        for item in self.feedback:
            if item.get("request_id") and item.get("true_label"):
                latest[item["request_id"]] = item["true_label"]
        true_labels = []
        predicted = []
        for request_id, true_label in latest.items():
            if request_id not in self.predictions:
                continue
            true_labels.append(true_label)
            predicted.append(self.predictions[request_id])
        return true_labels, predicted

    def summary(self, reference: dict | None = None) -> dict:
        recent = list(self.events)[-WINDOW:]
        latencies = [e["latency_ms"] for e in recent if "latency_ms" in e]
        errors = [e for e in recent if e.get("error")]
        last_100 = list(self.events)[-100:]
        err_100 = sum(1 for e in last_100 if e.get("error")) / len(last_100) if last_100 else 0.0
        psi = drift_report(recent, reference or {})
        hot = [name for name, value in psi.items() if value >= 0.25]
        true_labels, predicted = self.feedback_pairs()
        feedback_f1 = None
        if len(true_labels) >= RETRAIN_RULES["min_feedback_labels"]:
            feedback_f1 = float(f1_score(true_labels, predicted, average="macro", zero_division=0))
        reasons = []
        if err_100 > RETRAIN_RULES["error_rate_last_100"]:
            reasons.append(f"доля ошибок {err_100:.1%} > 5% за последние 100 запросов")
        if latencies and _percentile(latencies, 95) > RETRAIN_RULES["p95_latency_ms"]:
            reasons.append("p95 задержки выше 500 мс")
        if len(hot) >= RETRAIN_RULES["psi_features_over_0_25"]:
            reasons.append(f"дрейф PSI>0.25 у признаков: {', '.join(hot)}")
        if feedback_f1 is not None and feedback_f1 < RETRAIN_RULES["feedback_f1_macro_below"]:
            reasons.append(
                f"F1-macro по обратной связи {feedback_f1:.3f} < 0.90 "
                f"на {len(true_labels)} метках"
            )
        return {
            "requests_in_window": len(recent),
            "error_rate": round(len(errors) / len(recent), 4) if recent else 0.0,
            "error_rate_last_100": round(err_100, 4),
            "latency_ms_p50": round(_percentile(latencies, 50), 2) if latencies else None,
            "latency_ms_p95": round(_percentile(latencies, 95), 2) if latencies else None,
            "psi": {k: round(v, 4) for k, v in psi.items()},
            "feedback_labels": len({item["request_id"] for item in self.feedback if item.get("request_id")}),
            "feedback_f1_macro": None if feedback_f1 is None else round(feedback_f1, 4),
            "retrain": bool(reasons),
            "retrain_reasons": reasons,
            "rules": RETRAIN_RULES,
        }


def _percentile(values, q):
    return float(np.percentile(values, q))


def _psi(expected_quantiles, actual_values, eps=1e-6):
    if len(actual_values) < 30:
        return 0.0
    breaks = np.unique(np.asarray(expected_quantiles, dtype=float))
    if len(breaks) < 3:
        return 0.0
    expected_counts = np.histogram(np.linspace(breaks[0], breaks[-1], 1000), bins=breaks)[0]
    # ожидаемая доля по равномерным квантилям обучающей выборки — примерно равные корзины
    expected = np.ones(len(breaks) - 1) / (len(breaks) - 1)
    actual_counts = np.histogram(actual_values, bins=breaks)[0].astype(float)
    actual = actual_counts / max(actual_counts.sum(), 1)
    expected = np.clip(expected, eps, None)
    actual = np.clip(actual, eps, None)
    expected = expected / expected.sum()
    actual = actual / actual.sum()
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def drift_report(events, reference):
    grouped = {name: [] for name in reference}
    for event in events:
        features = event.get("features") or {}
        for name in grouped:
            if name in features and features[name] is not None:
                grouped[name].append(float(features[name]))
    return {
        name: _psi(stats["quantiles"], grouped[name])
        for name, stats in reference.items()
    }
