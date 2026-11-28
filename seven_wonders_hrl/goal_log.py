"""Goal usage records and their statistics (thesis Sections 4.4 and 6.7).

The records show whether the manager actually uses its goal space: the entropy
of the chosen goals overall and per age, and how often it switches. The same
number is the collapse detector of Section 4.4: **goal entropy below 0.5 nats
means the manager has collapsed onto one goal**, at which point the hierarchy is
flat PPO plus overhead.
"""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import numpy as np

from .goals import GOALS

# Below this goal entropy the manager is treated as collapsed.
COLLAPSE_ENTROPY_NATS = 0.5


def entropy_nats(names: list[str]) -> float:
    """Shannon entropy of a goal sequence, in nats (0 = always the same goal)."""
    if not names:
        return 0.0
    counts = np.array(list(Counter(names).values()), dtype=float)
    p = counts / counts.sum()
    # max(0, .) because floating point can return -0.0 for a certain outcome.
    return max(0.0, float(-(p * np.log(p)).sum()))


def switch_rate(log: list[str]) -> float:
    """Fraction of consecutive segment boundaries where the goal changed."""
    if len(log) < 2:
        return 0.0
    changes = sum(1 for a, b in zip(log, log[1:]) if a != b)
    return changes / (len(log) - 1)


def usage_stats(logs: list[list[str]]) -> dict:
    """Aggregate per-game goal logs into the goal-usage statistics."""
    flat = [goal for log in logs for goal in log]
    segments = max((len(log) for log in logs), default=0)

    per_segment = {}
    for index in range(segments):
        column = [log[index] for log in logs if len(log) > index]
        per_segment[f"segment_{index}"] = {
            "entropy_nats": entropy_nats(column),
            "distribution": {g.name: column.count(g.name) / max(len(column), 1)
                             for g in GOALS},
        }

    overall = entropy_nats(flat)
    return {
        "games": len(logs),
        "segments_per_game": segments,
        "entropy_nats": overall,
        "max_entropy_nats": float(np.log(len(GOALS))),
        "collapsed": overall < COLLAPSE_ENTROPY_NATS,
        "mean_switch_rate": float(np.mean([switch_rate(log) for log in logs])) if logs else 0.0,
        "distribution": {g.name: flat.count(g.name) / max(len(flat), 1) for g in GOALS},
        "per_segment": per_segment,
    }


def write_goal_log(logs: list[list[str]], path: str | Path) -> Path:
    """Write ``goal_log.csv``, one row per manager decision."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["game_index", "segment", "age", "goal"])
        for game_index, log in enumerate(logs):
            for segment, goal in enumerate(log):
                # At K=6 a segment is exactly an age; at other K the age is the
                # age that segment started in.
                writer.writerow([game_index, segment, min(segment + 1, 3), goal])
    return path


def format_report(stats: dict, label: str = "manager") -> str:
    lines = [
        f"### Goal usage - `{label}`",
        "",
        f"- Entropy: **{stats['entropy_nats']:.3f} nats** "
        f"(max {stats['max_entropy_nats']:.3f} for {len(GOALS)} goals)",
        f"- Collapsed (< {COLLAPSE_ENTROPY_NATS} nats): "
        f"**{'YES - hierarchy is flat PPO plus overhead' if stats['collapsed'] else 'no'}**",
        f"- Mean switch rate: {stats['mean_switch_rate']:.3f}",
        "",
        "| Goal | Share |",
        "| --- | --: |",
    ]
    for name, share in stats["distribution"].items():
        lines.append(f"| {name} | {share:.3f} |")
    if stats["per_segment"]:
        lines += ["", "| Segment | Entropy (nats) | Most used |", "| --- | --: | --- |"]
        for name, row in stats["per_segment"].items():
            top = max(row["distribution"].items(), key=lambda kv: kv[1])
            lines.append(f"| {name} | {row['entropy_nats']:.3f} | {top[0]} ({top[1]:.2f}) |")
    return "\n".join(lines)
