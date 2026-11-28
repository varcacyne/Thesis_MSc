"""Policy adapters for evaluating hierarchical agents.

The evaluation harness only knows the ``Policy`` protocol: given a decision
point, return one legal action index. Wrapping the hierarchy here means every
HRL arm is measured by exactly the same instrument, on exactly the same deals,
as the flat baseline - no separate evaluation path, no chance of the two being
scored differently.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from seven_wonders_engine.engine import SevenWondersGame
from seven_wonders_rl import ActionSpace, StateSpace

from .goals import GOALS, Goal, goal_one_hot
from .manager_env import manager_observation
from .schedules import DEFAULT_K, GoalSchedule

_ACTIONS = ActionSpace()
_STATES = StateSpace()


class WorkerPolicy:
    """A trained goal-conditioned MaskablePPO worker.

    Callable as ``(game, seat, goal) -> action index``, which is the driver
    interface :class:`~seven_wonders_hrl.manager_env.ManagerEnv` expects.
    """

    def __init__(self, model, goals: tuple[Goal, ...] = GOALS,
                 deterministic: bool = True) -> None:
        self.model = model
        self.goals = goals
        self.deterministic = deterministic

    @classmethod
    def load(cls, path: str | Path, goals: tuple[Goal, ...] = GOALS,
             deterministic: bool = True, device: str = "cpu") -> "WorkerPolicy":
        from sb3_contrib import MaskablePPO

        from seven_wonders_eval.policies import resolve_model_path

        resolved = resolve_model_path(path)
        return cls(MaskablePPO.load(resolved, device=device), goals, deterministic)

    def observation(self, game: SevenWondersGame, seat: int, goal: Goal) -> dict:
        obs = _STATES.encode(game, seat).as_dict()
        obs["goal"] = np.asarray(goal_one_hot(goal, self.goals), dtype=np.float32)
        return obs

    def __call__(self, game: SevenWondersGame, seat: int, goal: Goal) -> int:
        mask = _ACTIONS.legal_mask(game, seat).astype(bool)
        action, _ = self.model.predict(
            self.observation(game, seat, goal),
            deterministic=self.deterministic,
            action_masks=mask,
        )
        return int(action)

    def distribution(self, game: SevenWondersGame, seat: int, goal: Goal):
        """Masked action probabilities and the critic's value, for diagnostics."""
        import torch as th

        mask = _ACTIONS.legal_mask(game, seat).astype(bool)
        tensor, _ = self.model.policy.obs_to_tensor(self.observation(game, seat, goal))
        with th.no_grad():
            dist = self.model.policy.get_distribution(tensor, action_masks=mask)
            probs = dist.distribution.probs[0].cpu().numpy()
            value = float(self.model.policy.predict_values(tensor)[0, 0].item())
        return probs, value, mask


class ScriptedManagerPolicy:
    """Scripted schedule + trained worker - the Scripted-Fixed / Age arms.

    Needs no manager training: the goal at each decision is a function of the
    turn index alone, which is why these arms cost only phase A plus evaluation.
    """

    def __init__(self, worker: WorkerPolicy, schedule: GoalSchedule,
                 k: int = DEFAULT_K, name: str | None = None) -> None:
        self.worker = worker
        self.schedule = schedule
        self.k = k
        self.name = name or f"hrl:{getattr(schedule, 'name', 'scripted')}"
        self._rng = np.random.default_rng(0)
        self._seen: dict[int, None] = {}
        self.schedule.reset(self._rng)
        self.goal_log: list[str] = []
        # One finished log per game, so the harness's plain play loop still
        # yields the goal-usage record without needing a per-game hook.
        self.completed_logs: list[list[str]] = []

    @staticmethod
    def decision_index(game: SevenWondersGame) -> int:
        """0..17 from (age, turn), so the adapter is stateless across games."""
        return (game.age - 1) * 6 + (game.turn_in_age - 1)

    def select_action(self, game: SevenWondersGame, seat: int) -> int:
        t = self.decision_index(game)
        if t == 0 and self._seen:
            # A new game started: bank the finished log, then re-draw anything
            # the schedule randomises.
            if self.goal_log:
                self.completed_logs.append(self.goal_log)
            self.schedule.reset(self._rng)
            self.goal_log = []
            self._seen = {}
        self._seen[t] = None
        goal = self.schedule.goal_at(t)
        if t % self.k == 0:
            self.goal_log.append(goal.name)
        return self.worker(game, seat, goal)


class HierarchicalPolicy:
    """Learned manager + trained worker, as one flat-looking policy.

    The manager is queried only at segment boundaries and its choice held for
    ``K`` decisions, so evaluation reproduces the option semantics of training
    rather than letting the manager re-decide every turn.
    """

    def __init__(self, manager_model, worker: WorkerPolicy, *, k: int = DEFAULT_K,
                 goals: tuple[Goal, ...] = GOALS, deterministic: bool = True,
                 name: str = "hrl:learned") -> None:
        self.manager = manager_model
        self.worker = worker
        self.k = k
        self.goals = goals
        self.deterministic = deterministic
        self.name = name
        self._current: Goal | None = None
        self.goal_log: list[str] = []
        self.completed_logs: list[list[str]] = []

    @classmethod
    def load(cls, manager_path: str | Path, worker: WorkerPolicy, **kwargs) -> "HierarchicalPolicy":
        # Plain PPO, not MaskablePPO: every goal is always legal, so the manager
        # has no action mask (thesis Section 4.4) and phase B trains it with PPO.
        from stable_baselines3 import PPO

        from seven_wonders_eval.policies import resolve_model_path

        return cls(PPO.load(resolve_model_path(manager_path), device="cpu"),
                   worker, **kwargs)

    def select_action(self, game: SevenWondersGame, seat: int) -> int:
        t = ScriptedManagerPolicy.decision_index(game)
        if t == 0:
            if self.goal_log:
                self.completed_logs.append(self.goal_log)
            self._current, self.goal_log = None, []
        if t % self.k == 0 or self._current is None:
            # `self._current` still holds the goal that was in force for the
            # segment just finished, which is exactly what ManagerEnv feeds as
            # "previous" during training. Reading a separate `_previous` here
            # lagged by a whole segment and silently changed the manager's
            # observation distribution between training and evaluation.
            obs = manager_observation(game, seat, self._current,
                                      state_space=_STATES, goals=self.goals)
            action, _ = self.manager.predict(obs, deterministic=self.deterministic)
            self._current = self.goals[int(action)]
            self.goal_log.append(self._current.name)
        return self.worker(game, seat, self._current)


def finished_logs(policy) -> list[list[str]]:
    """Every per-game goal log, including the one still in progress."""
    logs = list(getattr(policy, "completed_logs", []))
    current = getattr(policy, "goal_log", None)
    if current:
        logs.append(list(current))
    return logs
