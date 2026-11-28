"""CSV and markdown rendering for evaluation results."""

from __future__ import annotations

import csv
from pathlib import Path

from .harness import SCORE_CATEGORIES, GameRecord
from .metrics import MetricSummary


def records_to_csv(records: list[GameRecord], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "game_seed",
        "player_count",
        "agent_seat",
        "won",
        "rank",
        "agent_total",
        "best_opponent_total",
        "margin",
        *[f"score_{c}" for c in SCORE_CATEGORIES],
        "totals",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        for r in records:
            writer.writerow(
                [
                    r.game_seed,
                    r.player_count,
                    r.agent_seat,
                    int(r.won),
                    r.rank,
                    r.agent_total,
                    r.best_opponent_total,
                    r.margin,
                    *[r.breakdown[c] for c in SCORE_CATEGORIES],
                    " ".join(str(t) for t in r.totals),
                ]
            )


def summary_to_csv(summaries: list[MetricSummary], path: str | Path, label: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["policy", "metric", "mean", "ci_low", "ci_high"])
        for s in summaries:
            writer.writerow([label, s.name, s.mean, s.ci_low, s.ci_high])


def summary_to_markdown(summaries: list[MetricSummary], label: str, games: int) -> str:
    lines = [
        f"### Policy `{label}` - {games} games",
        "",
        "| Metric | Mean [95% CI] |",
        "| --- | --- |",
    ]
    for s in summaries:
        digits = 3 if s.name == "win_rate" else 2
        lines.append(f"| {s.name} | {s.format(digits)} |")
    return "\n".join(lines)
