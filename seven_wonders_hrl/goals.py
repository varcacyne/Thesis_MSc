"""Semantic goals and their potentials (thesis Section 4.2.1, Table 4.1).

Each goal names a strategic archetype and is tied to one additive component of
the official score, so the game's own value decomposition supplies the intrinsic
reward, as in the task decomposition of MAXQ. A goal induces a fixed-duration
option ``omega_g = (S, pi_W(.|., g), beta_K)`` in the sense of Sutton, Precup &
Singh: available everywhere, executing the goal-conditioned worker, terminating
after K environment decisions.

The worker's per-step reward under active goal ``g`` is the convex mix

    r^W_t = alpha * (Phi_g(s_{t+1}) - Phi_g(s_t)) + (1 - alpha) * r^ext_t

with ``r^ext`` the potential-based shaped margin already used by the flat
baseline. Note the intrinsic term is *not* policy-invariant, and is not meant to
be: under goal ``g`` the worker's task genuinely is "raise Phi_g". The extrinsic
term keeps the worker rewarded for winning. The normalisation below makes the two
terms equal on average only: per victory point, the goal sub-score weighs
EXTRINSIC_SCALE / GOAL_SCALES[g] times a point of margin, from 2.9x (MIL) to
8.8x (SCI) (thesis Section 4.3).
"""

from __future__ import annotations

from enum import Enum

from seven_wonders_engine.engine import SevenWondersGame

# Densifiers for the two potentials whose printed score only moves at age ends.
# A shield is worth roughly half the next conflict-token swing if it flips a
# comparison; 0.5 VP is deliberately conservative. A built stage is credited a
# full VP so that the ability stages carrying 0 printed points (Olympia A-2 and
# friends) still register as progress.
LAMBDA_SHIELD = 0.5
LAMBDA_STAGE = 1.0



# Measured mean |per-step delta| over 30 games of trained-worker play, used to
# put the two reward terms on comparable scales (thesis Section 4.3). Without
# this, alpha is not a mixing weight: the extrinsic term is 2.617 VP/step against
# 0.594 for the mean goal, so at alpha = 0.5 the goal contributes only ~18% of
# the reward and Gate G-A fails on behavioural separation.
GOAL_SCALES: dict[str, float] = {
    "MIL": 0.905, "SCI": 0.296, "CIV": 0.685,
    "ECO": 0.630, "WON": 0.630, "GLD": 0.419,
}
EXTRINSIC_SCALE = 2.617

class Goal(Enum):
    """The six strategic archetypes. Order is fixed: it indexes the one-hot."""

    MIL = "military"
    SCI = "science"
    CIV = "civilian"
    ECO = "economy"
    WON = "wonder_rush"
    GLD = "guilds"


GOALS: tuple[Goal, ...] = tuple(Goal)
NUM_GOALS = len(GOALS)
GOAL_INDEX: dict[Goal, int] = {g: i for i, g in enumerate(GOALS)}



def goal_potential(game: SevenWondersGame, seat: int, goal: Goal) -> float:
    """``Phi_g(s)`` in victory points, from the agent's own quantities.

    Every potential is a function of the Markov state and is computable
    mid-game, exactly like the extrinsic margin potential. GLD is the one that
    is partially exogenous, because it depends on the neighbours' tableaus.
    """
    score = game.score_breakdown(seat)
    player = game.players[seat]

    if goal is Goal.MIL:
        return float(score.military) + LAMBDA_SHIELD * player.shields()
    if goal is Goal.SCI:
        return float(score.science)
    if goal is Goal.CIV:
        return float(score.civilian)
    if goal is Goal.ECO:
        return float(score.treasury + score.commercial)
    if goal is Goal.WON:
        return float(score.wonders) + LAMBDA_STAGE * player.built_stages
    if goal is Goal.GLD:
        return float(score.guilds)
    raise ValueError(f"unknown goal {goal!r}")


def goal_potentials(game: SevenWondersGame, seat: int,
                    goals: tuple[Goal, ...] = GOALS) -> dict[Goal, float]:
    """All potentials at once, from a single score computation.

    ``goal_potential`` recomputes ``score_breakdown`` per call, and that call is
    expensive (it re-runs the science-choice search). Gate G-A needs every
    potential before and after every decision, so calling it per goal costs 12
    breakdowns per step; this costs one.
    """
    score = game.score_breakdown(seat)
    player = game.players[seat]
    values = {
        Goal.MIL: float(score.military) + LAMBDA_SHIELD * player.shields(),
        Goal.SCI: float(score.science),
        Goal.CIV: float(score.civilian),
        Goal.ECO: float(score.treasury + score.commercial),
        Goal.WON: float(score.wonders) + LAMBDA_STAGE * player.built_stages,
        Goal.GLD: float(score.guilds),
    }
    return {g: values[g] for g in goals}


def goal_one_hot(goal: Goal, goals: tuple[Goal, ...] = GOALS) -> list[float]:
    """One-hot encoding appended to the worker's observation."""
    return [1.0 if g is goal else 0.0 for g in goals]


class IntrinsicReward:
    """Per-step ``Phi_g(s_{t+1}) - Phi_g(s_t)`` for the active goal.

    Stateful in the same way as ``ShapedMarginReward``: ``reset`` records the
    potential at the episode start, each call returns the delta since the last
    call. The goal is passed per call because it changes at segment boundaries.
    """

    def __init__(self) -> None:
        self._last: float | None = None
        self._last_goal: Goal | None = None

    def reset(self, game: SevenWondersGame, seat: int, goal: Goal) -> None:
        self._last = goal_potential(game, seat, goal)
        self._last_goal = goal

    def __call__(self, game: SevenWondersGame, seat: int, goal: Goal) -> float:
        current = goal_potential(game, seat, goal)
        if self._last is None or self._last_goal is not goal:
            # First call, or the manager just switched goals: re-anchor on the
            # new potential so the switch itself never scores as a jump.
            self._last, self._last_goal = current, goal
            return 0.0
        delta = current - self._last
        self._last = None if game.game_over else current
        return float(delta)


class WorkerReward:
    """The worker's mixed objective ``alpha * intrinsic + (1 - alpha) * extrinsic``.

    ``alpha = 0`` reduces to the flat baseline's reward with the goal present only
    as an input feature (the "conditioning without incentive" ablation);
    ``alpha = 1`` is pure order-following. The convex mix keeps the reward scale
    roughly constant across the ablation grid so PPO hyperparameters transfer.
    """

    def __init__(self, alpha: float = 0.5, gamma: float = 1.0,
                 normalize: bool = True) -> None:
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must lie in [0, 1]")
        from seven_wonders_rl import ShapedMarginReward

        self.alpha = alpha
        self.normalize = normalize
        self.intrinsic = IntrinsicReward()
        # The extrinsic half is the flat baseline's reward, the shaped margin.
        self.extrinsic = ShapedMarginReward(gamma=gamma)

    def reset(self, game: SevenWondersGame, seat: int, goal: Goal) -> None:
        self.intrinsic.reset(game, seat, goal)
        self.extrinsic.reset(game, seat)

    def __call__(self, game: SevenWondersGame, seat: int, goal: Goal) -> float:
        r_int = self.intrinsic(game, seat, goal)
        r_ext = self.extrinsic(game, seat)
        if self.normalize:
            # Each term divided by its own measured magnitude, so alpha is a
            # genuine mixing weight rather than a weight applied to two signals
            # that differ by 4x. normalize=False uses the raw terms, with which
            # Gate G-A fails.
            r_int = r_int / GOAL_SCALES[goal.name]
            r_ext = r_ext / EXTRINSIC_SCALE
        return self.alpha * r_int + (1.0 - self.alpha) * r_ext
