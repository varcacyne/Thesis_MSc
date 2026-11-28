"""Uniform policy interface over the fixed 21-way masked action space.

Every agent evaluated in the thesis (random, greedy rule bot, flat PPO, later
the hierarchical agent) is wrapped as a :class:`Policy` so the harness treats
them identically: given a decision point, return one legal action index.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np

from seven_wonders_engine.cli import choose_bot_move
from seven_wonders_engine.engine import SevenWondersGame
from seven_wonders_rl import ActionSpace, StateSpace

_ACTIONS = ActionSpace()
_STATES = StateSpace()


def resolve_model_path(path: str | Path) -> Path:
    """Locate a saved model, or fail with something a human can act on.

    SB3 appends its own ``.zip`` when a path does not resolve, so a wrong path
    surfaces deep in its loader as ``final_model.zip.zip`` - this checks first
    and lists what is actually on disk instead.
    """
    candidate = Path(path)
    if candidate.is_file():
        return candidate
    with_suffix = candidate.with_suffix(".zip")
    if with_suffix.is_file():
        return with_suffix

    runs = Path("runs")
    available = sorted(runs.glob("*/*.zip")) if runs.is_dir() else []
    lines = [f"No trained model at {candidate}."]
    if available:
        lines.append("")
        lines.append("Models on disk:")
        lines += [f"    sb3:{p.as_posix()}" for p in available]
    else:
        lines.append("")
        lines.append("No models found under runs/. Train one first, e.g.:")
        lines.append("    python train_ppo.py --timesteps 20000 --n-envs 4 --run-dir runs/my_agent")
    raise SystemExit("\n".join(lines))


class Policy(Protocol):
    name: str

    def select_action(self, game: SevenWondersGame, seat: int) -> int:
        """Return a legal action index in ``[0, 21)`` for the current state."""
        ...


class RandomLegalPolicy:
    """Uniform random choice among the currently legal action indices."""

    def __init__(self, seed: int | None = None) -> None:
        self.name = "random"
        self._rng = np.random.default_rng(seed)

    def select_action(self, game: SevenWondersGame, seat: int) -> int:
        legal = np.flatnonzero(_ACTIONS.legal_mask(game, seat))
        return int(self._rng.choice(legal))


class GreedyRuleBotPolicy:
    """The engine's heuristic bot, mapped onto the 21-way action space."""

    def __init__(self) -> None:
        self.name = "greedy"

    def select_action(self, game: SevenWondersGame, seat: int) -> int:
        move = choose_bot_move(game, seat, game.legal_moves(seat), "eval")
        if move is None:
            raise RuntimeError("rule bot returned no move")
        return _ACTIONS.to_index(move.card_index, move.action_type)


class SB3ModelPolicy:
    """A trained sb3-contrib MaskablePPO model (or API-compatible object)."""

    def __init__(self, model, name: str = "sb3", deterministic: bool = True) -> None:
        self.name = name
        self.model = model
        self.deterministic = deterministic

    @classmethod
    def from_zip(cls, path: str, deterministic: bool = True) -> "SB3ModelPolicy":
        from sb3_contrib import MaskablePPO  # lazy: only needed for model eval

        resolved = resolve_model_path(path)
        return cls(MaskablePPO.load(resolved), name=f"sb3:{path}", deterministic=deterministic)

    def select_action(self, game: SevenWondersGame, seat: int) -> int:
        observation = _STATES.encode(game, seat).as_dict()
        mask = _ACTIONS.legal_mask(game, seat).astype(bool)
        action, _ = self.model.predict(
            observation, deterministic=self.deterministic, action_masks=mask
        )
        return int(action)


def resolve_policy(spec: str, seed: int | None = None) -> Policy:
    """Build a policy from a CLI spec: ``random``, ``greedy``, or ``sb3:<path>``."""
    if spec == "random":
        return RandomLegalPolicy(seed)
    if spec == "greedy":
        return GreedyRuleBotPolicy()
    if spec.startswith("sb3:"):
        return SB3ModelPolicy.from_zip(spec[len("sb3:"):])
    raise ValueError(f"unknown policy spec {spec!r} (use random | greedy | sb3:<path>)")
