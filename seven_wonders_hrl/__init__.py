"""Hierarchical agent for Seven Wonders (thesis Chapter 4).

Its own package so the engine, the flat RL interface and the evaluation harness
stay untouched and the frozen flat baseline remains exactly reproducible.

* :mod:`goals`       - the six semantic goals, their potentials, worker reward.
* :mod:`schedules`   - who picks the goal: scripted arms or the learned manager.
* :mod:`worker_env`  - goal-conditioned environment for phase A.
* :mod:`manager_env` - the SMDP the manager acts in, over a frozen worker.
* :mod:`policies`    - adapters so seven_wonders_eval measures HRL arms
  identically to the flat baseline.
"""

from .goals import (
    GOAL_INDEX,
    GOALS,
    NUM_GOALS,
    Goal,
    IntrinsicReward,
    WorkerReward,
    goal_one_hot,
    goal_potential,
)
from .schedules import (
    DEFAULT_K,
    AgeSchedule,
    CallbackSchedule,
    EpisodeUniform,
    Fixed,
    Mixed,
    SegmentUniform,
    scripted_arms,
)

__all__ = [
    "DEFAULT_K", "GOALS", "GOAL_INDEX", "NUM_GOALS",
    "AgeSchedule", "CallbackSchedule", "EpisodeUniform", "Fixed", "Goal",
    "IntrinsicReward", "Mixed", "SegmentUniform", "WorkerReward",
    "goal_one_hot", "goal_potential", "scripted_arms",
]
