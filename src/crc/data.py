"""Generator danych i rozłączny podział: trening | pula (kalibracja + test).

Część treningowa jest stała. W każdym losowaniu pula jest permutowana:
pierwsze ``max(cal_sizes)`` obiektów to kalibracja (mniejsze zbiory są jej
prefiksami), reszta to test. Kalibracja i test pochodzą z tej samej puli i są
losowane jednostajnie, więc są wymienne.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from sklearn.datasets import make_multilabel_classification

from crc.protocol import Config, draw_rng


@dataclass(frozen=True)
class Dataset:
    X_train: NDArray[np.float64]
    Y_train: NDArray[np.bool_]
    X_pool: NDArray[np.float64]
    Y_pool: NDArray[np.bool_]


@dataclass(frozen=True)
class Split:
    """Indeksy do puli dla jednego losowania."""

    draw: int
    cal_idx: NDArray[np.int64]
    test_idx: NDArray[np.int64]

    def cal(self, n: int) -> NDArray[np.int64]:
        """Pierwsze ``n`` indeksów kalibracyjnych (zbiory zagnieżdżone)."""
        if n > len(self.cal_idx):
            raise ValueError(f"n={n} przekracza rozmiar kalibracji {len(self.cal_idx)}")
        return self.cal_idx[:n]


def make_dataset(cfg: Config) -> Dataset:
    """Syntetyczny problem 5-etykietowy; każdy obiekt ma co najmniej jedną etykietę."""
    X, Y = make_multilabel_classification(
        n_samples=cfg.n_train + cfg.n_pool,
        n_features=cfg.n_features,
        n_classes=cfg.n_classes,
        n_labels=cfg.n_labels,
        allow_unlabeled=False,
        random_state=cfg.seed,
    )
    Y = Y.astype(bool)
    if not np.all(Y.sum(axis=1) > 0):
        raise AssertionError("generator zwrócił obiekt bez etykiet")
    return Dataset(
        X_train=X[: cfg.n_train],
        Y_train=Y[: cfg.n_train],
        X_pool=X[cfg.n_train :],
        Y_pool=Y[cfg.n_train :],
    )


def draw_split(cfg: Config, draw: int) -> Split:
    """Losowy podział puli na kalibrację i test dla losowania ``draw``."""
    perm = draw_rng(cfg.seed, draw).permutation(cfg.n_pool)
    return Split(draw=draw, cal_idx=perm[: cfg.n_cal_max], test_idx=perm[cfg.n_cal_max :])
