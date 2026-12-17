"""Сэмплеры, которые применяются только к обучающей части фолда."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator


class RareClassNoiseAugmenter(BaseEstimator):
    """Добавляет шумовые копии редких классов.

    Шум только у непрерывных столбцов (по индексам). One-hot не меняется.
    В imblearn-Pipeline метод fit_resample вызывается на fit и не трогает тест.
    """

    def __init__(self, multipliers=None, noise_scale=0.02, continuous_idx=None, random_state=42):
        self.multipliers = multipliers
        self.noise_scale = noise_scale
        self.continuous_idx = continuous_idx
        self.random_state = random_state

    def fit(self, X, y):
        return self

    def fit_resample(self, X, y):
        rng = np.random.default_rng(self.random_state)
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        cont = np.asarray(self.continuous_idx if self.continuous_idx is not None else [])
        std = X[:, cont].std(axis=0)
        std = np.where(std < 1e-9, 1e-9, std)
        parts_x = [X]
        parts_y = [y]
        for cls, mult in (self.multipliers or {}).items():
            pool = X[y == cls]
            if len(pool) == 0 or mult <= 0:
                continue
            n_new = int(len(pool) * mult)
            picked = pool[rng.choice(len(pool), size=n_new, replace=True)].copy()
            picked[:, cont] += rng.normal(0.0, self.noise_scale, size=(n_new, len(cont))) * std
            parts_x.append(picked)
            parts_y.append(np.full(n_new, cls, dtype=y.dtype))
        return np.vstack(parts_x), np.concatenate(parts_y)


def smote_strategy(y):
    """Доводит классы, в которых меньше 200 строк, ровно до 200."""
    counts = pd.Series(np.asarray(y)).value_counts()
    return {cls: 200 for cls, n in counts.items() if int(n) < 200}
