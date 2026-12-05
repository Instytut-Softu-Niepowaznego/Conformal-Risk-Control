"""Etap 2: klasyfikator bazowy, próg 0,5 i pierwsza kalibracja CRC.

Uruchomienie (z katalogu głównego repozytorium):
    uv run python experiments/run_stage2.py

Wyniki trafiają do ``results/stage2/`` (CSV/JSON) i ``results/stage2/figures/``.
Losowania 1..N_DRAWS używają tych samych ziaren co Etap 3, więc są początkiem
pełnej serii 30 losowań, a nie osobnym eksperymentem.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from crc.calibration import crc_lambda, crc_objective, empirical_risk_curve, fnr_loss, set_size
from crc.data import Dataset, Split, draw_split, make_dataset
from crc.model import fit_classifier, per_label_report, true_label_prob_bands
from crc.plotting import PALETTE, apply_style, comma_formatter, math_pl, pl, save_figure
from crc.protocol import Config, environment_info, save_csv, save_json

N_DRAWS = 10
ANATOMY_N = 50
PROB_BANDS = (0.0, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0)
ROOT = Path(__file__).resolve().parents[1]


def evaluate(probs: np.ndarray, labels: np.ndarray, lam: float) -> tuple[float, float]:
    """Średnia strata FNR i średni rozmiar zbioru predykcji przy danym lambda."""
    return float(fnr_loss(probs, labels, lam).mean()), float(set_size(probs, lam).mean())


def calibrate_draw(cfg: Config, P: np.ndarray, Y: np.ndarray, split: Split) -> list[dict[str, Any]]:
    """Próg 0,5 i CRC dla każdego n w jednym losowaniu; zwraca wiersze wyników."""
    P_te, Y_te = P[split.test_idx], Y[split.test_idx]
    rows = []
    lam0 = cfg.baseline_lambda
    cal_full = split.cal(cfg.n_cal_max)
    cal_risk0, _ = evaluate(P[cal_full], Y[cal_full], lam0)
    test_risk0, size0 = evaluate(P_te, Y_te, lam0)
    rows.append(
        {
            "draw": split.draw,
            "method": "threshold_0.5",
            "n_cal": cfg.n_cal_max,
            "lambda": lam0,
            "cal_risk": cal_risk0,
            "cal_objective": float("nan"),
            "test_risk": test_risk0,
            "test_set_size": size0,
        }
    )
    for n in cfg.cal_sizes:
        idx = split.cal(n)
        lam = crc_lambda(P[idx], Y[idx], cfg.alpha, cfg.b)
        cal_risk, _ = evaluate(P[idx], Y[idx], lam)
        test_risk, size = evaluate(P_te, Y_te, lam)
        rows.append(
            {
                "draw": split.draw,
                "method": "crc",
                "n_cal": n,
                "lambda": lam,
                "cal_risk": cal_risk,
                "cal_objective": float(crc_objective(cal_risk, n, cfg.b)),
                "test_risk": test_risk,
                "test_set_size": size,
            }
        )
    return rows


def summarize(cfg: Config, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for method, n in [("threshold_0.5", cfg.n_cal_max)] + [("crc", n) for n in cfg.cal_sizes]:
        sel = [r for r in rows if r["method"] == method and r["n_cal"] == n]
        risk = np.array([r["test_risk"] for r in sel])
        size = np.array([r["test_set_size"] for r in sel])
        lam = np.array([r["lambda"] for r in sel])
        out.append(
            {
                "method": method,
                "n_cal": n if method == "crc" else None,
                "n_draws": len(sel),
                "lambda_mean": float(lam.mean()),
                "test_risk_mean": float(risk.mean()),
                "test_risk_std": float(risk.std(ddof=1)),
                "test_risk_min": float(risk.min()),
                "test_risk_max": float(risk.max()),
                "share_above_alpha": float((risk > cfg.alpha).mean()),
                "test_set_size_mean": float(size.mean()),
            }
        )
    return out


# --------------------------------------------------------------------------- wykresy


def plot_probabilities(P: np.ndarray, Y: np.ndarray, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    bins = np.linspace(0.0, 1.0, 41)
    ax.hist(P[~Y], bins=bins, histtype="stepfilled", color=PALETTE["muted"], alpha=0.3,
            label="etykiety fałszywe")
    ax.hist(P[Y], bins=bins, histtype="step", color=PALETTE["crc"], linewidth=2,
            label="etykiety prawdziwe")
    ax.axvline(0.5, color=PALETTE["baseline"], linestyle="--", label="próg 0,5")
    missed = (P[Y] < 0.5).mean()
    ax.text(0.48, 0.6, f"{pl(100 * missed, 1)}% prawdziwych\netykiet poniżej progu",
            transform=ax.get_xaxis_transform(), ha="right", color=PALETTE["ink"])
    ax.set_xlabel(r"oszacowane prawdopodobieństwo $\hat p_k$")
    ax.set_ylabel("liczba par (obiekt, etykieta)")
    ax.xaxis.set_major_formatter(comma_formatter(1))
    ax.set_xlim(0, 1)
    ax.legend(loc="upper left", bbox_to_anchor=(0.53, 1.0))
    save_figure(fig, out, "classifier_probabilities")


def plot_calibration_curve(cfg: Config, P_cal: np.ndarray, Y_cal: np.ndarray, out: Path) -> float:
    n = len(P_cal)
    lambdas, risks = empirical_risk_curve(P_cal, Y_cal)
    objective = crc_objective(risks, n, cfg.b)
    lam_hat = crc_lambda(P_cal, Y_cal, cfg.alpha, cfg.b)
    xs = np.append(lambdas, 1.0)

    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    ax.step(xs, np.append(risks, risks[-1]), where="post", color=PALETTE["muted"],
            label=r"$\hat R_n(\lambda)$ — średnia strata na kalibracji")
    ax.step(xs, np.append(objective, objective[-1]), where="post", color=PALETTE["crc"],
            label=r"$\frac{n}{n+1}\hat R_n(\lambda)+\frac{B}{n+1}$ — warunek CRC")
    ax.axhline(cfg.alpha, color=PALETTE["baseline"], linestyle="--", linewidth=1.5,
               label=rf"$\alpha = {math_pl(cfg.alpha, 1)}$")
    at_hat = float(crc_objective(risks[lambdas == lam_hat][0], n, cfg.b))
    ax.vlines(lam_hat, 0.0, at_hat, color=PALETTE["crc"], linestyle=":", linewidth=1.5)
    ax.plot([lam_hat], [at_hat], "o",
            color=PALETTE["crc"], markersize=8, markeredgecolor=PALETTE["background"], markeredgewidth=2)
    ax.annotate(rf"$\hat\lambda = {math_pl(lam_hat)}$", xy=(lam_hat, 0.0), xytext=(6, 8),
                textcoords="offset points", color=PALETTE["ink"])
    ax.set_xlim(0.2, 1.0)
    ax.set_ylim(0.0, 0.45)
    ax.set_xlabel(r"$\lambda$ (próg $= 1-\lambda$)")
    ax.set_ylabel("ryzyko")
    ax.xaxis.set_major_formatter(comma_formatter(1))
    ax.yaxis.set_major_formatter(comma_formatter(2))
    ax.set_title(f"Losowanie #1, n = {n}", loc="left")
    ax.legend(loc="upper right")
    save_figure(fig, out, f"crc_curve_n{n}")
    return lam_hat


def plot_draws(cfg: Config, rows: list[dict[str, Any]], out: Path) -> None:
    groups = [("threshold_0.5", cfg.n_cal_max, "próg 0,5", PALETTE["baseline"])] + [
        ("crc", n, f"CRC\nn = {n}", PALETTE["crc"]) for n in cfg.cal_sizes
    ]
    fig, (ax_r, ax_s) = plt.subplots(1, 2, figsize=(9.0, 3.8), gridspec_kw={"wspace": 0.3})
    rng = np.random.default_rng(0)  # tylko rozrzut punktów na osi x
    for i, (method, n, _label, color) in enumerate(groups):
        sel = [r for r in rows if r["method"] == method and r["n_cal"] == n]
        for ax, key in ((ax_r, "test_risk"), (ax_s, "test_set_size")):
            v = np.array([r[key] for r in sel])
            ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=36, color=color, alpha=0.75,
                       edgecolor=PALETTE["background"], linewidth=1.2, zorder=3)
            ax.hlines(v.mean(), i - 0.28, i + 0.28, color=PALETTE["ink"], linewidth=2, zorder=4)
    ax_r.axhline(cfg.alpha, color=PALETTE["baseline"], linestyle="--", linewidth=1.5)
    ax_r.text(len(groups) - 0.5, cfg.alpha, rf" $\alpha$", va="center", color=PALETTE["ink"])
    ax_r.set_ylabel("ryzyko na zbiorze testowym")
    ax_r.yaxis.set_major_formatter(comma_formatter(2))
    ax_s.set_ylabel("średnia liczba etykiet w zbiorze")
    ax_s.yaxis.set_major_formatter(comma_formatter(1))
    for ax in (ax_r, ax_s):
        ax.set_xticks(range(len(groups)), [g[2] for g in groups])
        ax.set_xlim(-0.5, len(groups) - 0.5)
        ax.grid(axis="x", visible=False)
    n_draws = len({r["draw"] for r in rows})
    fig.suptitle(f"Losowania 1–{n_draws}: punkty to pojedyncze losowania, kreska to średnia",
                 x=0.06, ha="left", fontsize=11)
    save_figure(fig, out, "draws_risk_and_size")


# --------------------------------------------------------------------------- główny przebieg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--draws", type=int, default=N_DRAWS, help="liczba losowań (od #1)")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "stage2")
    args = parser.parse_args()

    t0 = time.perf_counter()
    cfg = Config()
    apply_style()
    fig_dir = args.out / "figures"

    data: Dataset = make_dataset(cfg)
    model = fit_classifier(data.X_train, data.Y_train)
    P, Y = model.predict_proba(data.X_pool), data.Y_pool  # liczone raz dla całej puli
    t_fit = time.perf_counter() - t0

    # 1. Diagnostyka klasyfikatora na zbiorze testowym losowania #1
    split1 = draw_split(cfg, 1)
    P_te, Y_te = P[split1.test_idx], Y[split1.test_idx]
    save_csv(args.out / "classifier_per_label.csv", per_label_report(P_te, Y_te, cfg.baseline_threshold))
    bands = true_label_prob_bands(P_te, Y_te, PROB_BANDS)
    save_csv(args.out / "true_label_prob_bands.csv", bands)
    plot_probabilities(P_te, Y_te, fig_dir)

    # 2. Anatomia kalibracji i 3. pierwsze losowania
    rows = [r for d in range(1, args.draws + 1) for r in calibrate_draw(cfg, P, Y, draw_split(cfg, d))]
    save_csv(args.out / "draws.csv", rows)
    save_csv(args.out / "draw1_calibration.csv", [r for r in rows if r["draw"] == 1])
    idx = split1.cal(ANATOMY_N)
    lam_hat = plot_calibration_curve(cfg, P[idx], Y[idx], fig_dir)
    plot_draws(cfg, rows, fig_dir)

    summary = summarize(cfg, rows)
    save_csv(args.out / "summary.csv", summary)
    save_json(
        args.out / "run.json",
        {
            "config": cfg.to_dict(),
            "n_draws": args.draws,
            "anatomy_n": ANATOMY_N,
            "anatomy_lambda_hat": lam_hat,
            "mean_true_labels_per_object": float(Y.sum(axis=1).mean()),
            "baseline_true_labels_below_threshold": float((P_te[Y_te] < cfg.baseline_threshold).mean()),
            "fit_seconds": round(t_fit, 2),
            "total_seconds": round(time.perf_counter() - t0, 2),
            "environment": environment_info(),
        },
    )

    print(f"{'metoda':<16}{'lambda':>8}{'ryzyko':>9}{'odch.':>8}{'rozmiar':>9}{'>alpha':>8}")
    for s in summary:
        name = "próg 0,5" if s["method"] != "crc" else f"CRC n={s['n_cal']}"
        print(f"{name:<16}{s['lambda_mean']:>8.3f}{s['test_risk_mean']:>9.4f}{s['test_risk_std']:>8.4f}"
              f"{s['test_set_size_mean']:>9.2f}{s['share_above_alpha']:>8.0%}")
    print(f"\nwyniki zapisano w {args.out}  ({time.perf_counter() - t0:.1f} s)")


if __name__ == "__main__":
    main()
