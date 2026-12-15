"""Testy straty FNR i wyboru lambda (wzór (4))."""

import numpy as np
import pytest

from crc.calibration import (
    LAMBDA_MAX,
    crc_lambda,
    crc_lambda_reference,
    crc_objective,
    empirical_risk_curve,
    fnr_loss,
    naive_lambda,
    set_size,
)

# Etykiety A, B, C, D, E -> kolumny 0..4
Y_AB = np.array([[1, 1, 0, 0, 0]], dtype=bool)


def _probs_selecting(*selected: int, k: int = 5) -> np.ndarray:
    """Prawdopodobieństwa, przy których próg 0,5 wybiera dokładnie ``selected``."""
    p = np.full((1, k), 0.1)
    p[0, list(selected)] = 0.9
    return p


def _random_problem(rng: np.random.Generator, n: int, k: int = 5) -> tuple[np.ndarray, np.ndarray]:
    y = rng.random((n, k)) < 0.4
    y[np.arange(n), rng.integers(0, k, n)] = True  # |Y_i| >= 1
    p = np.clip(0.35 * y + 0.65 * rng.random((n, k)), 0.0, 1.0)
    return p, y


@pytest.fixture
def stage1_example() -> tuple[np.ndarray, np.ndarray]:
    """Przykład ręczny z Etapu 1: n = 20, R_n(0,3..0,8) = 0,30 0,20 0,12 0,08 0,05 0,02.

    Każdy obiekt ma 5 prawdziwych etykiet (100 łącznie), więc R_n = (pominięte)/100.
    Wyniki s = 1 - p: 70 etykiet w 0,3, a dalej 10, 8, 4, 3, 3, 2 etykiet
    w punktach 0,4 ... 0,9.
    """
    s = np.repeat([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], [70, 10, 8, 4, 3, 3, 2])
    probs = (1.0 - s).reshape(20, 5)
    return probs, np.ones((20, 5), dtype=bool)


class TestFnrLoss:
    def test_topic_example_missing_label(self) -> None:
        assert fnr_loss(_probs_selecting(0), Y_AB, 0.5)[0] == pytest.approx(0.5)

    def test_topic_example_superset(self) -> None:
        assert fnr_loss(_probs_selecting(0, 1, 2), Y_AB, 0.5)[0] == 0.0

    def test_bounds_and_extremes(self) -> None:
        p, y = _random_problem(np.random.default_rng(0), 200)
        assert np.all(fnr_loss(p, y, 0.37) >= 0.0) and np.all(fnr_loss(p, y, 0.37) <= 1.0)
        assert np.all(fnr_loss(p, y, LAMBDA_MAX) == 0.0)
        assert np.all(set_size(p, LAMBDA_MAX) == p.shape[1])

    def test_monotone_in_lambda(self) -> None:
        p, y = _random_problem(np.random.default_rng(1), 300)
        grid = np.linspace(0.0, 1.0, 201)
        losses = np.array([fnr_loss(p, y, lam) for lam in grid])
        sizes = np.array([set_size(p, lam) for lam in grid])
        assert np.all(np.diff(losses, axis=0) <= 0.0)
        assert np.all(np.diff(sizes, axis=0) >= 0)

    @pytest.mark.parametrize("p", [0.3, 0.1, 0.7, 0.123456789])
    def test_label_included_exactly_at_jump(self, p: float) -> None:
        """Regresja: w prototypie ``p >= 1 - (1 - p)`` bywało fałszem (np. p = 0.3)."""
        probs = np.array([[p]])
        lam = 1.0 - p
        assert fnr_loss(probs, np.array([[True]]), lam)[0] == 0.0

    def test_rejects_object_without_labels(self) -> None:
        with pytest.raises(ValueError, match="co najmniej jedną"):
            fnr_loss(np.full((2, 3), 0.5), np.array([[1, 0, 0], [0, 0, 0]], dtype=bool), 0.5)

    def test_rejects_shape_mismatch(self) -> None:
        with pytest.raises(ValueError, match="kształt"):
            fnr_loss(np.full((2, 3), 0.5), np.ones((2, 4), dtype=bool), 0.5)


class TestCrcLambda:
    def test_stage1_hand_example(self, stage1_example) -> None:
        probs, labels = stage1_example
        assert crc_lambda(probs, labels) == pytest.approx(0.7)
        assert crc_lambda_reference(probs, labels) == pytest.approx(0.7)

    def test_stage1_naive_rule_is_less_conservative(self, stage1_example) -> None:
        assert naive_lambda(*stage1_example) == pytest.approx(0.6)

    def test_stage1_objective_values(self, stage1_example) -> None:
        lambdas, risks = empirical_risk_curve(*stage1_example)
        expected = {0.3: 0.30, 0.4: 0.20, 0.5: 0.12, 0.6: 0.08, 0.7: 0.05, 0.8: 0.02}
        for lam, risk in expected.items():
            j = np.searchsorted(lambdas, lam + 1e-12, side="right") - 1
            assert risks[j] == pytest.approx(risk)
            assert crc_objective(risk, 20) == pytest.approx((20 * risk + 1) / 21)

    @pytest.mark.parametrize("n", range(1, 9))
    def test_small_n_returns_lambda_max(self, n: int) -> None:
        """Dla n <= 8: B/(n+1) > alpha = 0,1, więc warunku nie spełnia żadna lambda."""
        probs = np.full((n, 5), 0.99)
        labels = np.ones((n, 5), dtype=bool)
        assert crc_lambda(probs, labels) == LAMBDA_MAX
        assert crc_lambda_reference(probs, labels) == LAMBDA_MAX

    def test_n9_perfect_model_is_feasible(self) -> None:
        """Dla n = 9 warunek 0 + 1/10 <= 0,1 jest spełniony już przy pierwszym skoku."""
        probs = np.full((9, 5), 0.99)
        labels = np.ones((9, 5), dtype=bool)
        assert crc_lambda(probs, labels) == pytest.approx(0.01)

    @pytest.mark.parametrize("seed", range(25))
    def test_fast_matches_reference(self, seed: int) -> None:
        rng = np.random.default_rng(seed)
        n = int(rng.choice([9, 10, 20, 50, 120]))
        p, y = _random_problem(rng, n)
        alpha = float(rng.choice([0.05, 0.1, 0.2]))
        assert crc_lambda(p, y, alpha) == crc_lambda_reference(p, y, alpha)

    def test_fast_matches_reference_with_ties(self) -> None:
        rng = np.random.default_rng(123)
        y = np.ones((60, 5), dtype=bool)
        p = rng.choice([0.2, 0.5, 0.8, 1.0], size=(60, 5))
        assert crc_lambda(p, y) == crc_lambda_reference(p, y)

    def test_risk_curve_matches_direct_loss(self) -> None:
        p, y = _random_problem(np.random.default_rng(7), 80)
        lambdas, risks = empirical_risk_curve(p, y)
        assert lambdas[0] == 0.0 and np.all(np.diff(lambdas) > 0) and np.all(np.diff(risks) <= 0)
        direct = np.array([fnr_loss(p, y, lam).mean() for lam in lambdas])
        np.testing.assert_allclose(risks, direct, atol=1e-12)

    def test_crc_is_at_least_as_conservative_as_naive(self) -> None:
        for seed in range(10):
            p, y = _random_problem(np.random.default_rng(seed), 100)
            assert crc_lambda(p, y) >= naive_lambda(p, y)

    def test_selected_lambda_satisfies_condition_and_is_minimal(self) -> None:
        p, y = _random_problem(np.random.default_rng(11), 200)
        lam = crc_lambda(p, y)
        n = len(p)
        assert crc_objective(fnr_loss(p, y, lam).mean(), n) <= 0.1
        lambdas, _ = empirical_risk_curve(p, y)
        previous = lambdas[lambdas < lam][-1]
        assert crc_objective(fnr_loss(p, y, previous).mean(), n) > 0.1
