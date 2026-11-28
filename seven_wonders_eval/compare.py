"""Multi-seed aggregation and paired policy comparison (thesis Section 5.1).

Two distinct statistical questions are answered separately, because conflating
them is the classic way to overstate an RL result:

* **Within a training run** - "how good is *this* policy?" Bootstrap CI over
  the evaluation games of one seed.
* **Across seeds** - "how good is *this method*?" Each seed is one independent
  sample of the training process; the seed-level mean and spread is what a
  claim about the method rests on.

Comparisons between two policies are **paired** on the game seed: both play
the identical deal, so the difference removes deal luck, which is the dominant
variance source in Seven Wonders.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class RunGames:
    """Per-game outcomes of one evaluated policy, keyed by game seed."""

    label: str
    seeds: np.ndarray      # (n,) game seeds
    won: np.ndarray        # (n,) 0/1
    margin: np.ndarray     # (n,) agent total - best opponent total
    rank: np.ndarray       # (n,) 1 = first place
    score: np.ndarray      # (n,) agent total

    @property
    def n(self) -> int:
        return len(self.seeds)


def load_games(path: str | Path, label: str | None = None) -> RunGames:
    """Load a ``games.csv`` written by the harness (or a run's final_eval_games.csv)."""
    path = Path(path)
    seeds, won, margin, rank, score = [], [], [], [], []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            seeds.append(int(row["game_seed"]))
            won.append(float(row["won"]))
            margin.append(float(row["margin"]))
            rank.append(float(row["rank"]))
            score.append(float(row["agent_total"]))
    return RunGames(
        label=label or path.parent.name,
        seeds=np.array(seeds),
        won=np.array(won),
        margin=np.array(margin),
        rank=np.array(rank),
        score=np.array(score),
    )


def bootstrap_ci(
    values: np.ndarray,
    *,
    resamples: int = 10_000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    if len(values) == 0:
        return float("nan"), float("nan")
    idx = rng.integers(0, len(values), size=(resamples, len(values)))
    means = values[idx].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    return float(np.quantile(means, alpha)), float(np.quantile(means, 1.0 - alpha))


@dataclass(frozen=True)
class SeedAggregate:
    """Across-seed summary: each seed contributes one number."""

    metric: str
    per_seed: list[float]
    mean: float
    std: float
    ci_low: float
    ci_high: float

    def format(self, digits: int = 3) -> str:
        spread = ", ".join(f"{v:.{digits}f}" for v in self.per_seed)
        return (
            f"{self.mean:.{digits}f} ± {self.std:.{digits}f} "
            f"[{self.ci_low:.{digits}f}, {self.ci_high:.{digits}f}]  (seeds: {spread})"
        )


def aggregate_seeds(runs: list[RunGames], metric: str = "won", seed: int = 0) -> SeedAggregate:
    """Mean ± population std over seed-level means, with a bootstrap CI.

    With only 3 seeds the CI is wide and resampling is coarse - that is honest:
    it reflects how little a 3-seed experiment actually pins down about the
    method, which is why the per-seed values are reported alongside.
    """
    per_seed = [float(getattr(run, metric).mean()) for run in runs]
    values = np.array(per_seed)
    low, high = bootstrap_ci(values, resamples=10_000, seed=seed)
    return SeedAggregate(
        metric=metric,
        per_seed=per_seed,
        mean=float(values.mean()),
        std=float(values.std()),
        ci_low=low,
        ci_high=high,
    )


def pool(runs: list[RunGames], label: str) -> RunGames:
    """Concatenate every game of every seed into one sample."""
    return RunGames(
        label=label,
        seeds=np.concatenate([r.seeds for r in runs]),
        won=np.concatenate([r.won for r in runs]),
        margin=np.concatenate([r.margin for r in runs]),
        rank=np.concatenate([r.rank for r in runs]),
        score=np.concatenate([r.score for r in runs]),
    )


def wilcoxon_signed_rank(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sided Wilcoxon signed-rank p-value, with no SciPy dependency.

    SciPy is present in the environment but its compiled extensions are blocked
    by an Application Control policy on the training machine, which silently
    turned every reported p-value into "n/a". The test is short enough to own:
    rank the non-zero absolute differences (average ranks for ties), sum the
    ranks of the positive differences, and use the normal approximation with a
    tie correction and continuity correction. With n in the hundreds, as here,
    the approximation is what SciPy itself uses.
    """
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    d = d[d != 0]
    n = len(d)
    if n == 0:
        return 1.0

    order = np.argsort(np.abs(d), kind="stable")
    magnitudes = np.abs(d)[order]
    ranks = np.empty(n, dtype=float)
    i = 0
    tie_correction = 0.0
    while i < n:
        j = i
        while j + 1 < n and magnitudes[j + 1] == magnitudes[i]:
            j += 1
        average = 0.5 * (i + j) + 1.0          # ranks are 1-based
        ranks[i:j + 1] = average
        size = j - i + 1
        if size > 1:
            tie_correction += size ** 3 - size
        i = j + 1

    positive = np.zeros(n, dtype=bool)
    positive[order] = d[order] > 0
    w_plus = float(ranks[positive[order]].sum())

    mean = n * (n + 1) / 4.0
    variance = (n * (n + 1) * (2 * n + 1) - tie_correction / 2.0) / 24.0
    if variance <= 0:
        return 1.0
    # Continuity correction toward the mean.
    z = (w_plus - mean - math.copysign(0.5, w_plus - mean)) / math.sqrt(variance)
    return float(math.erfc(abs(z) / math.sqrt(2.0)))


@dataclass(frozen=True)
class PairedComparison:
    """Difference between two policies measured on the same game seeds."""

    label_a: str
    label_b: str
    metric: str
    n_pairs: int
    mean_a: float
    mean_b: float
    diff: float
    ci_low: float
    ci_high: float
    p_value: float | None

    @property
    def significant(self) -> bool:
        return self.ci_low > 0.0 or self.ci_high < 0.0

    def format(self, digits: int = 3) -> str:
        verdict = "significant" if self.significant else "not significant"
        p = f", p={self.p_value:.2e}" if self.p_value is not None else ""
        return (
            f"{self.label_a} {self.mean_a:.{digits}f} vs {self.label_b} "
            f"{self.mean_b:.{digits}f} | diff {self.diff:+.{digits}f} "
            f"[{self.ci_low:+.{digits}f}, {self.ci_high:+.{digits}f}] "
            f"over {self.n_pairs} paired games ({verdict}{p})"
        )


def _mean_by_seed(run: RunGames, metric: str) -> tuple[np.ndarray, np.ndarray]:
    """Per-game-seed mean of ``metric``, sorted by seed.

    A pooled multi-seed run plays each deal once per training seed; averaging
    those repeats first keeps one row per deal, which is what pairing against a
    single-run baseline requires.
    """
    values = getattr(run, metric)
    order = np.argsort(run.seeds, kind="stable")
    seeds_sorted, values_sorted = run.seeds[order], values[order]
    unique, starts = np.unique(seeds_sorted, return_index=True)
    means = np.array([chunk.mean() for chunk in np.split(values_sorted, starts[1:])])
    return unique, means


def paired_compare(
    a: RunGames,
    b: RunGames,
    *,
    metric: str = "won",
    resamples: int = 10_000,
    seed: int = 0,
) -> PairedComparison:
    """Compare two policies on the deals they both played.

    Pairing on the game seed cancels deal difficulty, so the CI reflects policy
    difference rather than the (much larger) variance of Seven Wonders itself.
    """
    seeds_a, values_a = _mean_by_seed(a, metric)
    seeds_b, values_b = _mean_by_seed(b, metric)
    common = np.intersect1d(seeds_a, seeds_b)
    if len(common) == 0:
        raise ValueError(
            f"{a.label} and {b.label} share no game seeds - they were evaluated on "
            "different deals, so no paired comparison is possible."
        )
    va = values_a[np.isin(seeds_a, common)]
    vb = values_b[np.isin(seeds_b, common)]
    diffs = va - vb
    low, high = bootstrap_ci(diffs, resamples=resamples, seed=seed)

    p_value = wilcoxon_signed_rank(va, vb) if np.any(diffs != 0) else 1.0

    return PairedComparison(
        label_a=a.label,
        label_b=b.label,
        metric=metric,
        n_pairs=len(common),
        mean_a=float(va.mean()),
        mean_b=float(vb.mean()),
        diff=float(diffs.mean()),
        ci_low=low,
        ci_high=high,
        p_value=p_value,
    )
