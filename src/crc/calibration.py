"""Strata FNR i wybór lambda metodą Conformal Risk Control.

Oznaczenia jak we wzorze (4) publikacji:

    lambda_hat = inf { lambda : n/(n+1) * R_n(lambda) + B/(n+1) <= alpha },

gdzie R_n(lambda) to średnia strata na n obiektach kalibracyjnych, a zbiór
predykcji to C_lambda(x) = {k : p_k(x) >= 1 - lambda}.

Wszystkie porównania wykonywane są na wyniku niezgodności s = 1 - p, czyli
k należy do C_lambda wtedy i tylko wtedy, gdy ``1 - p_k <= lambda``. Kandydaci
na lambda liczeni są tym samym wyrażeniem ``1 - p``, więc w punkcie skoku
porównanie jest dokładne. Zapis ``p >= 1 - lambda`` z prototypu daje dla
lambda = 1 - p podwójne odejmowanie, np. 1 - (1 - 0.3) = 0.30000000000000004,
i etykieta wypada ze zbioru dokładnie w punkcie skoku.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray

#: Największa dopuszczalna lambda: próg 0, zbiór zawiera wszystkie etykiety.
LAMBDA_MAX = 1.0

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


def _validate(probs: ArrayLike, labels: ArrayLike) -> tuple[FloatArray, BoolArray]:
    """Sprawdza kształty i założenia straty FNR; zwraca tablice numpy."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=bool)
    if p.ndim != 2 or p.shape != y.shape:
        raise ValueError(f"probs i labels muszą mieć ten sam kształt (n, K); są {p.shape} i {y.shape}")
    if p.shape[0] == 0:
        raise ValueError("potrzebny jest co najmniej jeden obiekt")
    if np.any((p < 0.0) | (p > 1.0)) or np.any(np.isnan(p)):
        raise ValueError("prawdopodobieństwa muszą leżeć w [0, 1]")
    if not np.all(y.sum(axis=1) > 0):
        raise ValueError("każdy obiekt musi mieć co najmniej jedną prawdziwą etykietę (|Y| > 0)")
    return p, y


def scores(probs: ArrayLike) -> FloatArray:
    """Wynik niezgodności s = 1 - p; etykieta k jest w C_lambda, gdy s_k <= lambda."""
    return 1.0 - np.asarray(probs, dtype=np.float64)


def prediction_sets(probs: ArrayLike, lam: float) -> BoolArray:
    """Maska zbioru predykcji C_lambda = {k : 1 - p_k <= lambda}."""
    return scores(probs) <= lam


def fnr_loss(probs: ArrayLike, labels: ArrayLike, lam: float) -> FloatArray:
    """Strata L_i(lambda) = 1 - |Y_i ∩ C_lambda(X_i)| / |Y_i| dla każdego obiektu."""
    p, y = _validate(probs, labels)
    hits = (prediction_sets(p, lam) & y).sum(axis=1)
    return 1.0 - hits / y.sum(axis=1)


def set_size(probs: ArrayLike, lam: float) -> NDArray[np.int64]:
    """Liczba etykiet |C_lambda(X_i)| w zbiorze predykcji każdego obiektu."""
    return prediction_sets(probs, lam).sum(axis=1)


def crc_objective(risk: ArrayLike, n: int, b: float = 1.0) -> FloatArray:
    """Lewa strona warunku ze wzoru (4): n/(n+1) * R_n + B/(n+1)."""
    return n / (n + 1) * np.asarray(risk, dtype=np.float64) + b / (n + 1)


def empirical_risk_curve(probs: ArrayLike, labels: ArrayLike) -> tuple[FloatArray, FloatArray]:
    """Schodkowa krzywa R_n(lambda) w punktach, w których może się zmienić.

    R_n jest nierosnąca i prawostronnie ciągła, a zmienia się tylko w punktach
    s_ik = 1 - p_ik dla prawdziwych etykiet (Y_ik = 1). Każda taka etykieta
    zmniejsza R_n o 1 / (n |Y_i|). Wystarczy więc posortować te punkty i policzyć
    sumę skumulowaną wag: O(nK log nK) zamiast O((nK)^2) w wersji wprost.

    Zwraca rosnące, unikalne ``lambdas`` (zaczynając od 0) oraz ``risks[j] =
    R_n(lambdas[j])``; między kolejnymi punktami R_n jest stała.
    """
    p, y = _validate(probs, labels)
    n = p.shape[0]
    weights = (y / y.sum(axis=1, keepdims=True))[y]
    true_scores = scores(p)[y]

    order = np.argsort(true_scores, kind="stable")
    s, w = true_scores[order], weights[order]
    risk_after = 1.0 - np.cumsum(w) / n
    last_of_tie = np.append(s[1:] != s[:-1], True)
    jumps, risks = s[last_of_tie], risk_after[last_of_tie]

    if jumps[0] > 0.0:
        jumps = np.insert(jumps, 0, 0.0)
        risks = np.insert(risks, 0, 1.0)
    return jumps, np.clip(risks, 0.0, 1.0)


def _smallest_lambda(
    probs: ArrayLike, labels: ArrayLike, condition: Callable[[FloatArray, int], BoolArray]
) -> float:
    """Najmniejszy punkt krzywej R_n spełniający warunek; w razie braku LAMBDA_MAX."""
    lambdas, risks = empirical_risk_curve(probs, labels)
    ok = condition(risks, len(np.asarray(probs)))
    return float(lambdas[np.argmax(ok)]) if ok.any() else LAMBDA_MAX


def crc_lambda(probs: ArrayLike, labels: ArrayLike, alpha: float = 0.1, b: float = 1.0) -> float:
    """lambda_hat ze wzoru (4), czyli pełna procedura CRC z poprawką skończonej próby.

    Gdy warunku nie spełnia żadna lambda (dla alpha = 0,1 i B = 1 dzieje się tak
    zawsze przy n <= 8, bo B/(n+1) > alpha), zwracane jest LAMBDA_MAX: zbiór
    wszystkich etykiet o stracie 0.
    """
    return _smallest_lambda(probs, labels, lambda r, n: crc_objective(r, n, b) <= alpha)


def naive_lambda(probs: ArrayLike, labels: ArrayLike, alpha: float = 0.1) -> float:
    """Reguła bez poprawki: inf { lambda : R_n(lambda) <= alpha }.

    To nie jest procedura CRC. Służy jako punkt porównania w Etapie 3.
    """
    return _smallest_lambda(probs, labels, lambda r, n: r <= alpha)


def crc_lambda_reference(
    probs: ArrayLike, labels: ArrayLike, alpha: float = 0.1, b: float = 1.0
) -> float:
    """Wersja wprost ze wzoru (4), O((nK)^2); używana tylko w testach.

    Przegląda rosnąco wszystkich kandydatów {0, 1} ∪ {1 - p_ik} i zwraca
    pierwszego, dla którego warunek jest spełniony.
    """
    p, y = _validate(probs, labels)
    n = p.shape[0]
    candidates = np.unique(np.concatenate([scores(p).ravel(), [0.0, LAMBDA_MAX]]))
    for lam in candidates:
        risk = fnr_loss(p, y, lam).mean()
        if crc_objective(risk, n, b) <= alpha:
            return float(lam)
    return LAMBDA_MAX
