"""Przebieg próbny (etap 1): sprawdzenie wykonalności CRC na małych danych.

Uruchomienie:
    uv run --with numpy --with scikit-learn python experiments/pilot.py
"""

import time

import numpy as np
from sklearn.datasets import make_multilabel_classification
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

SEED = 17
ALPHA = 0.1
B = 1.0
N_TRAIN = 3000
N_POOL = 5000  # kalibracja + test, losowane w każdym powtórzeniu
CAL_SIZES = (50, 200, 500)
N_REPS = 30


def fnr_loss(probs, labels, lam):
    """Odsetek pominiętych prawdziwych etykiet dla C_lambda = {k : p_k >= 1 - lambda}."""
    pred = probs >= 1.0 - lam
    hits = (pred & labels).sum(axis=1)
    return 1.0 - hits / labels.sum(axis=1)


def set_size(probs, lam):
    return (probs >= 1.0 - lam).sum(axis=1)


def crc_lambda(probs, labels, alpha=ALPHA, b=B):
    """Najmniejsze lambda z (n/(n+1)) R_n(lambda) + B/(n+1) <= alpha.

    R_n jest schodkowa, nierosnąca i prawostronnie ciągła, więc infimum
    jest osiągane w jednym z punktów skoku lambda = 1 - p_ik albo w lambda = 1.
    """
    n = len(probs)
    candidates = np.unique(np.concatenate([1.0 - probs.ravel(), [0.0, 1.0]]))
    candidates = candidates[(candidates >= 0.0) & (candidates <= 1.0)]
    for lam in candidates:
        risk = fnr_loss(probs, labels, lam).mean()
        if n / (n + 1) * risk + b / (n + 1) <= alpha:
            return lam
    return 1.0  # lambda_max: zwracamy wszystkie etykiety, strata 0


def main():
    t0 = time.perf_counter()
    X, Y = make_multilabel_classification(
        n_samples=N_TRAIN + N_POOL,
        n_features=20,
        n_classes=5,
        n_labels=2,
        allow_unlabeled=False,
        random_state=SEED,
    )
    Y = Y.astype(bool)
    X_tr, Y_tr = X[:N_TRAIN], Y[:N_TRAIN]
    X_pool, Y_pool = X[N_TRAIN:], Y[N_TRAIN:]

    model = OneVsRestClassifier(LogisticRegression(max_iter=2000))
    model.fit(X_tr, Y_tr)
    P_pool = model.predict_proba(X_pool)  # liczone raz, kalibracja jest potem tania
    t_fit = time.perf_counter() - t0

    print(f"średnia liczba prawdziwych etykiet: {Y.sum(axis=1).mean():.2f}")
    print(f"czas generowania i treningu: {t_fit:.2f} s")

    rng = np.random.default_rng(SEED)
    rows = {n: [] for n in CAL_SIZES}
    base = []
    for _ in range(N_REPS):
        perm = rng.permutation(N_POOL)
        cal_idx, test_idx = perm[: max(CAL_SIZES)], perm[max(CAL_SIZES):]
        P_te, Y_te = P_pool[test_idx], Y_pool[test_idx]
        base.append((fnr_loss(P_te, Y_te, 0.5).mean(), set_size(P_te, 0.5).mean()))
        for n in CAL_SIZES:
            idx = cal_idx[:n]
            lam = crc_lambda(P_pool[idx], Y_pool[idx])
            rows[n].append((lam, fnr_loss(P_te, Y_te, lam).mean(), set_size(P_te, lam).mean()))

    print(f"\n{'metoda':<14}{'lambda':>8}{'ryzyko':>9}{'odch.':>8}{'rozmiar':>9}{'>alpha':>8}")
    b = np.array(base)
    print(f"{'próg 0,5':<14}{0.5:>8.3f}{b[:, 0].mean():>9.4f}{b[:, 0].std(ddof=1):>8.4f}"
          f"{b[:, 1].mean():>9.2f}{(b[:, 0] > ALPHA).mean():>8.0%}")
    for n in CAL_SIZES:
        r = np.array(rows[n])
        print(f"{'CRC n=' + str(n):<14}{r[:, 0].mean():>8.3f}{r[:, 1].mean():>9.4f}{r[:, 1].std(ddof=1):>8.4f}"
              f"{r[:, 2].mean():>9.2f}{(r[:, 1] > ALPHA).mean():>8.0%}")
    print(f"\nczas całkowity: {time.perf_counter() - t0:.2f} s")


if __name__ == "__main__":
    main()
