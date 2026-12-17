# -*- coding: utf-8 -*-
"""Подготовка признаков. Та же схема, что в ДЗ 1, но без квантилей по всему датасету."""

import numpy as np
import pandas as pd

TARGET = "sleep_debt_category"
RAW_FEATURES = [
    "age", "gender", "chronotype", "occupation", "bedtime_hour",
    "screen_time_before_bed_min", "primary_app_category", "screen_brightness_pct",
    "blue_light_filter_on", "caffeine_intake_mg", "caffeine_last_hour",
    "physical_activity_min", "room_temperature_f", "ambient_noise_db",
    "sleep_onset_latency_min", "total_sleep_hours", "rem_sleep_pct",
    "deep_sleep_pct", "awakenings_count", "sleep_efficiency_pct",
    "next_day_fatigue_score",
]
DRIFT_FEATURES = [
    "age", "screen_time_before_bed_min", "caffeine_intake_mg",
    "total_sleep_hours", "next_day_fatigue_score",
]


def encode_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Кодирует сырые строки в числовую матрицу. Целевой столбец, если он есть, сохраняется."""
    data = df.copy()
    if "user_id" in data.columns:
        data = data.drop(columns=["user_id"])
    y = data[TARGET].copy() if TARGET in data.columns else None
    if y is not None:
        data = data.drop(columns=[TARGET])

    missing = [c for c in RAW_FEATURES if c not in data.columns]
    if missing:
        raise ValueError(f"Нет признаков: {missing}")

    rad = 2 * np.pi * data["bedtime_hour"].astype(float) / 24
    data["bedtime_sin"] = np.sin(rad).round(4)
    data["bedtime_cos"] = np.cos(rad).round(4)
    data = data.drop(columns=["bedtime_hour"])

    data["age_group"] = pd.cut(
        data["age"], bins=[0, 22, 35, 50, 200],
        labels=["<=22", "23-35", "36-50", "50+"],
    ).astype(str)
    data["screen_time_group"] = pd.cut(
        data["screen_time_before_bed_min"], bins=[-1, 15, 45, 90, 10000],
        labels=["low", "medium", "high", "very_high"],
    ).astype(str)
    data["sleep_hours_group"] = pd.cut(
        data["total_sleep_hours"], bins=[-1, 6, 7, 100],
        labels=["short", "normal", "long"],
    ).astype(str)
    data["blue_light_filter_on"] = data["blue_light_filter_on"].astype(int)

    data = pd.get_dummies(
        data,
        columns=["gender", "chronotype", "occupation", "primary_app_category",
                 "age_group", "screen_time_group", "sleep_hours_group"],
        dtype=int,
    )
    data = data.astype(float)
    if y is not None:
        data[TARGET] = y.values
    return data


def continuous_columns(frame: pd.DataFrame) -> list[str]:
    cols = [c for c in frame.columns if c != TARGET]
    return [c for c in cols if frame[c].nunique() > 2]


def fit_winsor_bounds(train: pd.DataFrame, columns: list[str]) -> dict:
    return {
        c: [float(train[c].quantile(0.01)), float(train[c].quantile(0.99))]
        for c in columns
    }


def apply_winsor(frame: pd.DataFrame, bounds: dict) -> pd.DataFrame:
    out = frame.copy()
    for col, (lo, hi) in bounds.items():
        if col in out.columns:
            out[col] = out[col].clip(lo, hi)
    return out


def align_columns(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    return frame.reindex(columns=columns, fill_value=0.0)
