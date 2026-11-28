"""Goal schedules - who decides the active goal at each segment boundary.

A schedule answers one question: given the decision index ``t`` in ``[0, 18)``,
which goal is in force? Every schedule holds a goal fixed for ``K`` decisions,
so each is a policy over the fixed-duration options of thesis Section 4.2.2.

Phase A trains the worker under *scripted* schedules; phase B replaces them with
the learned manager. Keeping both behind one interface means the worker
environment, the evaluation adapter and the goal logs never need to know which
is driving.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from .goals import GOALS, Goal

DEFAULT_K = 6  # one manager decision per age (18 decisions / 3 ages)


class GoalSchedule(Protocol):
    """Assigns a goal to every decision index of an episode."""

    name: str

    def reset(self, rng: np.random.Generator) -> None:
        """Draw whatever this schedule randomises once per episode."""
        ...

    def goal_at(self, t: int) -> Goal:
        """Active goal at decision index ``t`` (0-based, 0..17)."""
        ...


class Fixed:
    """One archetype held for the whole game - the Scripted-Fixed(g) arms."""

    def __init__(self, goal: Goal) -> None:
        self.goal = goal
        self.name = f"fixed:{goal.name}"

    def reset(self, rng: np.random.Generator) -> None:
        return None

    def goal_at(self, t: int) -> Goal:
        return self.goal


class EpisodeUniform:
    """One goal drawn uniformly per episode, then held - coherent archetype play."""

    name = "episode-uniform"

    def __init__(self, goals: tuple[Goal, ...] = GOALS) -> None:
        self.goals = goals
        self._goal = goals[0]

    def reset(self, rng: np.random.Generator) -> None:
        self._goal = self.goals[int(rng.integers(len(self.goals)))]

    def goal_at(self, t: int) -> Goal:
        return self._goal


class SegmentUniform:
    """A fresh uniform goal at every K-boundary - covers mid-episode switching.

    Phase A needs this because the learned manager will switch goals between
    segments, and a worker trained only on episode-fixed goals would never have
    seen a switch.
    """

    name = "segment-uniform"

    def __init__(self, k: int = DEFAULT_K, goals: tuple[Goal, ...] = GOALS) -> None:
        self.k = k
        self.goals = goals
        self._per_segment: list[Goal] = []

    def reset(self, rng: np.random.Generator) -> None:
        segments = -(-18 // self.k)
        self._per_segment = [self.goals[int(rng.integers(len(self.goals)))]
                             for _ in range(segments)]

    def goal_at(self, t: int) -> Goal:
        return self._per_segment[t // self.k]


class Mixed:
    """Phase A's generator: 50% segment-uniform, 50% episode-fixed (Section 4.5)."""

    name = "phase-A-mixed"

    def __init__(self, k: int = DEFAULT_K, goals: tuple[Goal, ...] = GOALS,
                 p_segment: float = 0.5) -> None:
        self.p_segment = p_segment
        self._segment = SegmentUniform(k, goals)
        self._episode = EpisodeUniform(goals)
        self._active: GoalSchedule = self._episode

    def reset(self, rng: np.random.Generator) -> None:
        self._active = self._segment if rng.random() < self.p_segment else self._episode
        self._active.reset(rng)

    def goal_at(self, t: int) -> Goal:
        return self._active.goal_at(t)


class AgeSchedule:
    """The hand-written per-age schedule, a comparator for the learned manager.

    Age I builds the economy that later ages spend, age II is when science and
    civilian cards are cheap enough to compound, age III is where guild and
    civilian points land. It is deliberately simple: the learned manager has to
    beat *this*, not just a constant goal, to claim state-dependence.
    """

    name = "age-schedule"

    def __init__(self, k: int = DEFAULT_K) -> None:
        self.k = k
        self._per_age = (Goal.ECO, Goal.SCI, Goal.CIV)

    def reset(self, rng: np.random.Generator) -> None:
        return None

    def goal_at(self, t: int) -> Goal:
        # 18 decisions split evenly across three ages of 6.
        return self._per_age[min(t // 6, 2)]


class CallbackSchedule:
    """Wraps an external decision-maker (the learned manager) as a schedule.

    ``decide(t)`` is called once per K-boundary and its answer held for the
    segment, so a stochastic manager cannot re-roll mid-segment.
    """

    name = "callback"

    def __init__(self, decide, k: int = DEFAULT_K) -> None:
        self.k = k
        self._decide = decide
        self._cache: dict[int, Goal] = {}

    def reset(self, rng: np.random.Generator) -> None:
        self._cache.clear()

    def goal_at(self, t: int) -> Goal:
        segment = t // self.k
        if segment not in self._cache:
            self._cache[segment] = self._decide(segment)
        return self._cache[segment]


class ManagerSchedule:
    """The learned manager driving a worker environment (phase C worker blocks).

    Replaces the scripted generator so the worker trains on the goal
    distribution it will actually be evaluated under. The manager is queried
    once per segment and its answer cached, and it sees its own previous goal -
    the same observation it was trained on in :class:`ManagerEnv`, so phase C
    does not silently change the manager's input distribution.
    """

    name = "learned-manager"

    def __init__(self, manager_model, k: int = DEFAULT_K,
                 goals: tuple[Goal, ...] = GOALS, deterministic: bool = False) -> None:
        self.manager = manager_model
        self.k = k
        self.goals = goals
        self.deterministic = deterministic
        self._env = None
        self._cache: dict[int, Goal] = {}
        self._previous: Goal | None = None
        self.log: list[str] = []

    def attach(self, env) -> None:
        """Called by the environment so the manager can read the live game."""
        self._env = env

    def reset(self, rng: np.random.Generator) -> None:
        self._cache.clear()
        self._previous = None
        self.log = []

    def goal_at(self, t: int) -> Goal:
        if self._env is None:
            raise RuntimeError("ManagerSchedule.attach(env) was never called")
        segment = t // self.k
        if segment not in self._cache:
            from .manager_env import manager_observation

            obs = manager_observation(self._env.game, self._env.agent_seat,
                                      self._previous, goals=self.goals)
            action, _ = self.manager.predict(obs, deterministic=self.deterministic)
            goal = self.goals[int(action)]
            self._cache[segment] = goal
            self._previous = goal
            self.log.append(goal.name)
        return self._cache[segment]


def scripted_arms(k: int = DEFAULT_K) -> dict[str, GoalSchedule]:
    """Every scripted manager evaluated in phase B, by name."""
    arms: dict[str, GoalSchedule] = {f"fixed:{g.name}": Fixed(g) for g in GOALS}
    arms["age-schedule"] = AgeSchedule(k)
    arms["segment-uniform"] = SegmentUniform(k)
    return arms
