"""Gate G-A, the phase-A falsification test (thesis Section 4.6).

Two criteria, both measured against the trained worker under *scripted fixed*
goals. If they fail, the hierarchy premise is falsified for the price of phase A
alone, before any manager exists:

1. **Behavioural separation.** Let ``p_g`` be the distribution over realised
   action classes (built-card colour / wonder stage / discard) under goal ``g``.
   The mean pairwise Jensen-Shannon divergence between goals must exceed **3x**
   the same statistic measured between two independently seeded *flat*
   baselines. That null is the point: two networks trained on the same objective
   still differ a little, and a hierarchy has to beat that noise floor, not zero.

2. **Intrinsic controllability.** For every goal, directing the worker at ``g``
   must raise ``Phi_g`` faster than not directing it there:
   ``E[dPhi_g | goal = g] > E[dPhi_g | goal != g]`` - the diagonal of the
   controllability matrix must dominate its own column.

A failure is a reportable result: a worker that ignores its goals falsifies the
hierarchy before any manager is trained.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from seven_wonders_engine.engine import SevenWondersGame
from seven_wonders_engine.models import ActionType, CardColor
from seven_wonders_rl import ActionSpace, StateSpace
from seven_wonders_rl.pipeline import step as pipeline_step

from .goals import GOALS, goal_potentials

_ACTIONS = ActionSpace()
_STATES = StateSpace()

# Nine mutually exclusive classes: what the agent visibly did with its card.
ACTION_CLASSES: tuple[str, ...] = tuple(c.value for c in CardColor) + ("wonder", "discard")
CLASS_INDEX = {name: i for i, name in enumerate(ACTION_CLASSES)}


def action_class(move) -> str:
    """The visible class of one played move."""
    if move.action_type is ActionType.DISCARD:
        return "discard"
    if move.action_type is ActionType.BUILD_WONDER:
        return "wonder"
    return move.card.color.value


def _jsd(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence in bits between two discrete distributions."""
    m = 0.5 * (p + q)

    def kl(a: np.ndarray, b: np.ndarray) -> float:
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / np.where(b[mask] > 0, b[mask], 1e-12))))

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def mean_pairwise_jsd(profiles: dict[str, np.ndarray]) -> float:
    keys = list(profiles)
    values = [
        _jsd(profiles[a], profiles[b])
        for i, a in enumerate(keys) for b in keys[i + 1:]
    ]
    return float(np.mean(values)) if values else 0.0


@dataclass
class GoalRun:
    """What one goal's evaluation produced."""

    profile: np.ndarray                 # (9,) normalised action-class shares
    delta_phi: dict[str, float]         # mean per-step dPhi for every goal
    win_rate: float


def _progress(iterable, label: str, total: int):
    """tqdm when available; the gate plays thousands of games and is otherwise silent."""
    try:
        from tqdm import tqdm

        return tqdm(iterable, desc=label, total=total, leave=False, unit="game")
    except ImportError:  # pragma: no cover - tqdm is in environment.yml
        return iterable


def _play(policy_fn, games: int, base_seed: int, players: int, wonders: str,
          seat: int = 0, label: str = "playing") -> tuple[np.ndarray, dict[str, list[float]], float]:
    """Play games with ``policy_fn(game, seat) -> action`` and record behaviour."""
    counts = np.zeros(len(ACTION_CLASSES))
    deltas: dict[str, list[float]] = {g.name: [] for g in GOALS}
    wins = 0

    for offset in _progress(range(games), label, games):
        seed = base_seed + offset
        game = SevenWondersGame(
            [(f"Seat {i}", i != seat) for i in range(players)],
            wonder_mode=wonders, seed=seed,
        )
        while not game.game_over:
            before = goal_potentials(game, seat)
            action = policy_fn(game, seat)
            move = _ACTIONS.decode(game, seat, int(action))
            counts[CLASS_INDEX[action_class(move)]] += 1
            pipeline_step(game, seat, int(action), state_space=_STATES,
                          action_space=_ACTIONS)
            after = goal_potentials(game, seat)
            for g in GOALS:
                deltas[g.name].append(after[g] - before[g])
        if game.ranking()[0][0] is game.players[seat]:
            wins += 1

    profile = counts / max(counts.sum(), 1.0)
    return profile, deltas, wins / games


def run_gate(
    worker,
    *,
    games: int = 200,
    base_seed: int = 2_000_000,
    players: int = 3,
    wonders: str = "random",
    flat_models: list = (),
) -> dict:
    """Evaluate every fixed goal, plus the flat null, and apply both criteria."""
    per_goal: dict[str, GoalRun] = {}
    for goal in GOALS:
        profile, deltas, win = _play(
            lambda game, seat, g=goal: worker(game, seat, g),
            games, base_seed, players, wonders, label=f"gate {goal.name}",
        )
        per_goal[goal.name] = GoalRun(
            profile=profile,
            delta_phi={k: float(np.mean(v)) for k, v in deltas.items()},
            win_rate=win,
        )

    separation = mean_pairwise_jsd({k: v.profile for k, v in per_goal.items()})

    # The null: two independently seeded flat baselines, measured identically.
    null = None
    if len(flat_models) >= 2:
        flat_profiles = {}
        for index, model in enumerate(flat_models[:2]):
            profile, _, _ = _play(model, games, base_seed, players, wonders,
                                  label=f"gate null flat{index}")
            flat_profiles[f"flat{index}"] = profile
        null = mean_pairwise_jsd(flat_profiles)

    # Controllability: does directing at g raise Phi_g faster than not?
    controllability = {}
    diagonal_dominant = {}
    for goal in GOALS:
        on = per_goal[goal.name].delta_phi[goal.name]
        off = float(np.mean([per_goal[other.name].delta_phi[goal.name]
                             for other in GOALS if other is not goal]))
        controllability[goal.name] = {"on_goal": on, "off_goal": off}
        diagonal_dominant[goal.name] = on > off

    verdict = {
        "separation_jsd": separation,
        "flat_null_jsd": null,
        # A null of exactly zero (two identical flat policies) is still a null:
        # any separation then exceeds it, and the ratio is unbounded.
        "separation_ratio": (separation / null if null > 0 else float("inf"))
                            if null is not None else None,
        "separation_pass": (separation > 3.0 * null) if null is not None else None,
        "controllability": controllability,
        "diagonal_dominant": diagonal_dominant,
        "controllability_pass": all(diagonal_dominant.values()),
        "per_goal_win_rate": {k: v.win_rate for k, v in per_goal.items()},
        "action_profiles": {k: v.profile.tolist() for k, v in per_goal.items()},
        "action_classes": list(ACTION_CLASSES),
        "games_per_goal": games,
    }
    verdict["gate_pass"] = bool(verdict["controllability_pass"]) and bool(
        verdict["separation_pass"]
    )
    return verdict


def format_report(verdict: dict) -> str:
    lines = ["# Gate G-A - phase A falsification test", ""]
    sep, null = verdict["separation_jsd"], verdict["flat_null_jsd"]
    lines.append(f"**Behavioural separation.** Mean pairwise JSD between goals: "
                 f"**{sep:.4f} bits**.")
    if null is not None:
        verdict_word = "PASS" if verdict["separation_pass"] else "FAIL"
        lines.append(f"Flat-baseline null: {null:.4f} bits "
                     f"(ratio {verdict['separation_ratio']:.2f}x, need > 3x) - **{verdict_word}**.")
    else:
        lines.append("_No flat null supplied; separation is uncalibrated._")
    lines += ["", "**Intrinsic controllability** (mean per-step dPhi_g, VP):", "",
              "| Goal | directed at g | directed elsewhere | dominant |",
              "| --- | --: | --: | :-: |"]
    for name, row in verdict["controllability"].items():
        mark = "yes" if verdict["diagonal_dominant"][name] else "**no**"
        lines.append(f"| {name} | {row['on_goal']:+.3f} | {row['off_goal']:+.3f} | {mark} |")
    lines += ["", "**Per-goal win rate** (scripted fixed goal, "
              f"{verdict['games_per_goal']} games each):", "",
              "| Goal | Win rate |", "| --- | --: |"]
    for name, win in verdict["per_goal_win_rate"].items():
        lines.append(f"| {name} | {win:.3f} |")
    lines += ["", f"## Verdict: {'PASS' if verdict['gate_pass'] else 'FAIL'}", ""]
    if not verdict["gate_pass"]:
        lines.append("Fallback: raise alpha, re-check, "
                     "and if it still fails report the negative result.")
    return "\n".join(lines)


def save(verdict: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "gate_ga.json").write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    (out_dir / "gate_ga.md").write_text(format_report(verdict) + "\n", encoding="utf-8")
