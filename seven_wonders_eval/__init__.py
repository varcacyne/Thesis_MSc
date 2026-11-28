"""Evaluation & analysis harness for Seven Wonders agents.

This package is intentionally separate from the thesis packages
(`seven_wonders_engine`, `seven_wonders_rl`): it contains no game or agent
logic, only measurement. It is the single instrument used to produce every
results table in the thesis:

* :mod:`policies` - uniform interface for random / rule-bot / SB3 / HRL agents.
* :mod:`harness`  - play N seeded games, collect one record per game.
* :mod:`metrics`  - aggregate records with bootstrap confidence intervals.
* :mod:`report`   - CSV and markdown rendering.
* :mod:`thesis_figures` - the Chapter 6 figures, drawn from ``studies/data``.

CLI: ``python -m seven_wonders_eval --policy random --games 500 --seed 7``
"""

from .compare import (
    PairedComparison,
    RunGames,
    SeedAggregate,
    aggregate_seeds,
    load_games,
    paired_compare,
    pool,
)
from .harness import GameRecord, evaluate_policy, play_game
from .metrics import MetricSummary, aggregate
from .policies import GreedyRuleBotPolicy, Policy, RandomLegalPolicy, resolve_policy
from .report import records_to_csv, summary_to_markdown

__all__ = [
    "GameRecord",
    "GreedyRuleBotPolicy",
    "MetricSummary",
    "PairedComparison",
    "Policy",
    "RandomLegalPolicy",
    "RunGames",
    "SeedAggregate",
    "aggregate",
    "aggregate_seeds",
    "evaluate_policy",
    "load_games",
    "paired_compare",
    "play_game",
    "pool",
    "records_to_csv",
    "resolve_policy",
    "summary_to_markdown",
]
