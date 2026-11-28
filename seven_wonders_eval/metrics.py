"""Aggregation of game records with bootstrap confidence intervals."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .harness import SCORE_CATEGORIES, GameRecord


@dataclass(frozen=True)
class MetricSummary:
    name: str
    mean: float
    ci_low: float
    ci_high: float

    def format(self, digits: int = 3) -> str:
        return f"{self.mean:.{digits}f} [{self.ci_low:.{digits}f}, {self.ci_high:.{digits}f}]"


def _bootstrap_ci(
    values: np.ndarray,
    rng: np.random.Generator,
    resamples: int,
    confidence: float,
) -> tuple[float, float]:
    if len(values) == 0:
        return float("nan"), float("nan")
    indices = rng.integers(0, len(values), size=(resamples, len(values)))
    means = values[indices].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    return float(np.quantile(means, alpha)), float(np.quantile(means, 1.0 - alpha))


def aggregate(
    records: list[GameRecord],
    *,
    resamples: int = 10_000,
    confidence: float = 0.95,
    seed: int = 0,
) -> list[MetricSummary]:
    """Mean + percentile-bootstrap CI for every headline metric."""
    rng = np.random.default_rng(seed)
    columns: dict[str, np.ndarray] = {
        "win_rate": np.array([float(r.won) for r in records]),
        "mean_rank": np.array([float(r.rank) for r in records]),
        "mean_score": np.array([float(r.agent_total) for r in records]),
        "mean_margin": np.array([float(r.margin) for r in records]),
    }
    for category in SCORE_CATEGORIES:
        columns[f"score_{category}"] = np.array(
            [float(r.breakdown[category]) for r in records]
        )

    summaries = []
    for name, values in columns.items():
        low, high = _bootstrap_ci(values, rng, resamples, confidence)
        summaries.append(MetricSummary(name, float(values.mean()), low, high))
    return summaries
