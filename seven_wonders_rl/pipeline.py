"""Pipeline that converts Seven Wonders engine output into RL tensors.

The pipeline is the glue between the pure game engine and the two RL interfaces:

* :func:`encode_state`       - engine -> :class:`State`        (observation only)
* :func:`encode_action_mask` - engine -> ``(21,)`` legal mask  (actions only)
* :func:`observe`            - both of the above, returned *separately*
* :func:`decode_action`      - action index -> concrete engine move
* :func:`step`               - one single-agent environment transition

State and actions are produced by independent calls so a downstream model (a
flat PPO/DQN net, or a hierarchical manager/worker) can route them to different
heads. Nothing here imports a deep-learning framework; outputs are plain NumPy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from seven_wonders_engine.cli import choose_bot_move, choose_bot_discard_build
from seven_wonders_engine.engine import SevenWondersGame
from seven_wonders_engine.models import MoveCandidate

from .action_space import ActionSpace
from .state_space import State, StateSpace

DTYPE = np.float32

# A policy that picks one engine move for a seat: (game, seat, moves, reason) -> move
MovePolicy = Callable[[SevenWondersGame, int, list[MoveCandidate], str], Optional[MoveCandidate]]
# A reward function, called after EVERY resolved round: (game, agent_seat) -> float.
# Sparse rewards return 0.0 until game.game_over; dense (shaped) rewards may emit
# a signal each turn. Stateful rewards can expose reset(game, agent_seat).
RewardFn = Callable[[SevenWondersGame, int], float]


@dataclass
class Observation:
    """State and action mask kept as two separate fields, by design."""

    state: State
    action_mask: np.ndarray  # (21,)


@dataclass
class StepResult:
    """Outcome of one single-agent environment transition."""

    state: State
    action_mask: np.ndarray
    reward: float
    done: bool
    move: MoveCandidate          # the concrete engine move the agent played
    info: dict


# --------------------------------------------------------------------------- #
# Core converters (the two halves, produced separately)                        #
# --------------------------------------------------------------------------- #

def encode_state(
    game: SevenWondersGame,
    player_index: int,
    state_space: StateSpace | None = None,
) -> State:
    return (state_space or _DEFAULT_STATE_SPACE).encode(game, player_index)


def encode_action_mask(
    game: SevenWondersGame,
    player_index: int,
    action_space: ActionSpace | None = None,
) -> np.ndarray:
    return (action_space or _DEFAULT_ACTION_SPACE).legal_mask(game, player_index)


def observe(
    game: SevenWondersGame,
    player_index: int,
    state_space: StateSpace | None = None,
    action_space: ActionSpace | None = None,
) -> Observation:
    """Convert one decision point into a (state, action_mask) pair."""
    return Observation(
        state=encode_state(game, player_index, state_space),
        action_mask=encode_action_mask(game, player_index, action_space),
    )


def decode_action(
    game: SevenWondersGame,
    player_index: int,
    action_index: int,
    action_space: ActionSpace | None = None,
) -> MoveCandidate:
    return (action_space or _DEFAULT_ACTION_SPACE).decode(game, player_index, action_index)


# --------------------------------------------------------------------------- #
# Reward functions                                                             #
# --------------------------------------------------------------------------- #

def margin_potential(game: SevenWondersGame, agent_index: int) -> float:
    """Current score margin: agent total minus best opponent total.

    Valid mid-game (score categories are all computable at any point) and equal
    to the final margin once the game is over. It is the potential of the
    shaped reward.
    """
    totals = [game.score_breakdown(i).total for i in range(game.player_count)]
    agent_total = totals[agent_index]
    best_opponent = max(t for i, t in enumerate(totals) if i != agent_index)
    return float(agent_total - best_opponent)


class ShapedMarginReward:
    """Potential-based shaping on the score margin (Ng, Harada & Russell 1999).

    Emits ``r_t = gamma * phi(s_{t+1}) - phi(s_t)`` after every round, where
    ``phi`` is the current score margin. With ``gamma == 1`` the per-episode
    return telescopes exactly to the terminal margin (the starting margin is 0),
    so the optimal policy is unchanged while credit is spread over the turns
    that actually moved the margin. Use ``gamma`` equal to the training
    discount for exact policy invariance.
    """

    def __init__(self, gamma: float = 1.0) -> None:
        self.gamma = gamma
        self._last_potential: float | None = None

    def reset(self, game: SevenWondersGame, agent_index: int) -> None:
        self._last_potential = margin_potential(game, agent_index)

    def __call__(self, game: SevenWondersGame, agent_index: int) -> float:
        current = margin_potential(game, agent_index)
        if self._last_potential is None:  # reset() not called: assume level start
            self._last_potential = 0.0
        reward = self.gamma * current - self._last_potential
        self._last_potential = None if game.game_over else current
        return reward


# --------------------------------------------------------------------------- #
# Single-agent transition                                                      #
# --------------------------------------------------------------------------- #

def step(
    game: SevenWondersGame,
    agent_index: int,
    action_index: int,
    *,
    state_space: StateSpace | None = None,
    action_space: ActionSpace | None = None,
    opponent_policy: MovePolicy = choose_bot_move,
    discard_policy=choose_bot_discard_build,
    reward_fn: RewardFn | None = None,
) -> StepResult:
    """Apply ``action_index`` for ``agent_index`` and resolve one full round.

    Opponent seats act with ``opponent_policy`` (a fixed bot by default, matching
    the single-agent / stationary-opponent setting of the thesis). The agent's
    own build-from-discard and seventh-card sub-decisions are resolved by
    ``discard_policy`` / ``opponent_policy``; exposing those as their own masked
    decisions is a documented extension point.
    """
    state_space = state_space or _DEFAULT_STATE_SPACE
    action_space = action_space or _DEFAULT_ACTION_SPACE

    if game.game_over:
        raise RuntimeError("Cannot step a finished game.")

    agent_move = action_space.decode(game, agent_index, action_index)

    actions: list[MoveCandidate] = []
    for seat in range(game.player_count):
        if seat == agent_index:
            actions.append(agent_move)
        else:
            moves = game.legal_moves(seat)
            chosen = opponent_policy(game, seat, moves, "opponent turn")
            if chosen is None:
                raise RuntimeError(f"Opponent policy returned no move for seat {seat}.")
            actions.append(chosen)

    game.resolve_round(actions, move_selector=opponent_policy, discard_selector=discard_policy)

    done = game.game_over
    # Callers that only play the game (the evaluation harness) pass no reward.
    reward = float(reward_fn(game, agent_index)) if reward_fn is not None else 0.0
    return StepResult(
        state=state_space.encode(game, agent_index),
        action_mask=action_space.legal_mask(game, agent_index),
        reward=reward,
        done=done,
        move=agent_move,
        info={"age": game.age, "turn_in_age": game.turn_in_age},
    )


# Shared default encoders so repeated calls don't re-allocate specs.
_DEFAULT_STATE_SPACE = StateSpace()
_DEFAULT_ACTION_SPACE = ActionSpace()
