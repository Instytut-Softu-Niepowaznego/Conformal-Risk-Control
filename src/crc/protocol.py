"""Utrwalony protokół eksperymentu: parametry, ziarna i zapis wyników.

Parametry są zamrożone przed Etapem 3. Losowanie numer ``r`` (od 1) zawsze
używa generatora ``default_rng([seed, r])``, więc wyniki pierwszych losowań
z Etapu 2 są dokładnie początkiem serii 30 (lub 1000) losowań z Etapu 3,
niezależnie od tego, ile losowań wykonuje się łącznie.
"""

from __future__ import annotations

import csv
import json
import platform
import subprocess
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Config:
    """Parametry eksperymentu (zgodne z deklaracją i przebiegiem próbnym)."""

    seed: int = 17
    alpha: float = 0.1
    b: float = 1.0
    n_features: int = 20
    n_classes: int = 5
    n_labels: int = 2
    n_train: int = 3000
    n_pool: int = 5000
    cal_sizes: tuple[int, ...] = (50, 200, 500)
    baseline_threshold: float = 0.5

    def __post_init__(self) -> None:
        if not 0.0 < self.alpha < self.b:
            raise ValueError("wymagane 0 < alpha < B")
        if max(self.cal_sizes) >= self.n_pool:
            raise ValueError("zbiór kalibracyjny musi być mniejszy od puli")
        if list(self.cal_sizes) != sorted(set(self.cal_sizes)):
            raise ValueError("cal_sizes muszą być rosnące i unikalne")

    @property
    def n_cal_max(self) -> int:
        return max(self.cal_sizes)

    @property
    def n_test(self) -> int:
        return self.n_pool - self.n_cal_max

    @property
    def baseline_lambda(self) -> float:
        """Próg 0,5 zapisany jako lambda = 1 - próg."""
        return 1.0 - self.baseline_threshold

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["cal_sizes"] = list(self.cal_sizes)
        d["n_test"] = self.n_test
        return d


def draw_rng(seed: int, draw: int) -> np.random.Generator:
    """Generator dla losowania numer ``draw`` (numeracja od 1)."""
    if draw < 1:
        raise ValueError("losowania numerujemy od 1")
    return np.random.default_rng([seed, draw])


def environment_info(packages: Iterable[str] = ("numpy", "scikit-learn", "matplotlib")) -> dict[str, Any]:
    """Wersje interpretera i pakietów oraz commit, z którego uruchomiono kod."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {name: metadata.version(name) for name in packages},
        "git_commit": commit,
    }


def _to_builtin(obj: Any) -> Any:
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"nieobsługiwany typ: {type(obj)!r}")


def save_json(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, indent=2, ensure_ascii=False, default=_to_builtin)
    path.write_text(text + "\n", encoding="utf-8")


def save_csv(path: Path, rows: list[Mapping[str, Any]], float_fmt: str = "{:.6f}") -> None:
    """Zapisuje listę słowników jako CSV; liczby zmiennoprzecinkowe w stałym formacie."""
    if not rows:
        raise ValueError("brak wierszy do zapisania")
    path.parent.mkdir(parents=True, exist_ok=True)

    def fmt(v: Any) -> Any:
        return float_fmt.format(v) if isinstance(v, float | np.floating) else v

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({k: fmt(v) for k, v in row.items()} for row in rows)
