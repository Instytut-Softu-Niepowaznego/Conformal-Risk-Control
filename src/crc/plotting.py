"""Wspólny styl wykresów, spójny z paletą slajdów.

Kremowe tło, ciemny tekst, zieleń dla CRC, pomarańcz dla punktu odniesienia
i linii alpha. Kolory są w jednym miejscu, żeby łatwo dopasować je do Figmy.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

PALETTE = {
    "background": "#FBF7F0",
    "ink": "#1F2328",
    "muted": "#6B7079",
    "grid": "#E6DFD3",
    "crc": "#2E7D4F",
    "crc_light": "#9CC9AE",
    "baseline": "#D9731A",
}

FIGURE_FORMATS = ("pdf", "svg", "png")


def apply_style() -> None:
    p = PALETTE
    mpl.rcParams.update(
        {
            "figure.facecolor": p["background"],
            "axes.facecolor": p["background"],
            "savefig.facecolor": p["background"],
            "axes.edgecolor": p["muted"],
            "axes.labelcolor": p["ink"],
            "axes.titlecolor": p["ink"],
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": p["grid"],
            "grid.linewidth": 0.8,
            "xtick.color": p["muted"],
            "ytick.color": p["muted"],
            "xtick.labelcolor": p["ink"],
            "ytick.labelcolor": p["ink"],
            "text.color": p["ink"],
            "legend.frameon": False,
            "lines.linewidth": 2.0,
            "font.size": 10,
            "svg.hashsalt": "crc-stage2",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )


def comma_formatter(decimals: int) -> FuncFormatter:
    """Polski zapis liczb na osiach: 0,10 zamiast 0.10."""
    return FuncFormatter(lambda x, _pos: f"{x:.{decimals}f}".replace(".", ","))


def pl(x: float, decimals: int = 3) -> str:
    return f"{x:.{decimals}f}".replace(".", ",")


def math_pl(x: float, decimals: int = 3) -> str:
    """Jak :func:`pl`, ale do trybu matematycznego (przecinek bez odstępu)."""
    return pl(x, decimals).replace(",", "{,}")


def save_figure(fig: Figure, out_dir: Path, name: str) -> list[Path]:
    """Zapisuje wykres w PDF (LaTeX), SVG (Figma) i PNG; metadane bez dat dla powtarzalności."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in FIGURE_FORMATS:
        path = out_dir / f"{name}.{ext}"
        metadata = {"CreationDate": None} if ext == "pdf" else {"Date": None} if ext == "svg" else {}
        fig.savefig(path, dpi=200, bbox_inches="tight", metadata=metadata)
        paths.append(path)
    plt.close(fig)
    return paths
