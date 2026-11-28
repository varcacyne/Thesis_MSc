"""Goal-conditioned worker environment (thesis Section 4.3).

A parallel of :class:`seven_wonders_rl.env.SevenWondersEnv` rather than a
subclass of it: the flat environment is what produced the frozen baseline and is
left byte-for-byte untouched, so that comparison stays exactly reproducible.

Two things differ from the flat environment:

* the observation carries a ``goal`` one-hot, making the worker a UVFA over
  states x goals rather than one network per goal;
* the reward is the mixed objective ``alpha * intrinsic + (1 - alpha) * shaped
  margin``, with the goal supplied by a :mod:`schedules` object.

Because the goal is part of the observation, GAE bootstrapping across a segment
boundary automatically uses the *new* goal and needs no special handling.
"""

from __future__ import annotations

from typing import Any

import numpy as np

try:
    import gymnasium as gym
except ImportError as exc:  # pragma: no cover - exercised only without gymnasium
    raise ImportError(
        "GoalConditionedEnv requires gymnasium. Install it with `pip install gymnasium`."
    ) from exc

from seven_wonders_engine.cli import choose_bot_discard_build, choose_bot_move
from seven_wonders_engine.engine import SevenWondersGame
from seven_wonders_rl import ActionSpace, StateSpace
from seven_wonders_rl.pipeline import step as pipeline_step

from .goals import GOALS, NUM_GOALS, Goal, WorkerReward, goal_one_hot
from .schedules import DEFAULT_K, GoalSchedule, Mixed

EPISODE_DECISIONS = 18  # 3 ages x 6 turns, fixed by the rules
DTYPE = np.float32


class GoalConditionedEnv(gym.Env):
    """Single-agent Seven Wonders with a goal directive in the observation."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        *,
        schedule: GoalSchedule | None = None,
        alpha: float = 0.5,
        normalize_reward: bool = True,
        k: int = DEFAULT_K,
        goals: tuple[Goal, ...] = GOALS,
        player_count: int = 3,
        agent_seat: int = 0,
        wonder_mode: str = "random",
        seed: int | None = None,
    ) -> None:
        super().__init__()
        if not 3 <= player_count <= 7:
            raise ValueError("player_count must be in [3, 7].")
        if not 0 <= agent_seat < player_count:
            raise ValueError("agent_seat must be a valid seat index.")

        self.schedule = schedule if schedule is not None else Mixed(k, goals)
        # A schedule that needs to read the live game (the learned manager)
        # gets a reference to this env rather than to a mutable holder.
        if hasattr(self.schedule, "attach"):
            self.schedule.attach(self)
        self.alpha = alpha
        self.k = k
        self.goals = goals
        self.player_count = player_count
        self.agent_seat = agent_seat
        self.wonder_mode = wonder_mode
        self._pending_seed = seed

        self.state_space = StateSpace()
        self.action_space_helper = ActionSpace()
        self.reward_fn = WorkerReward(alpha=alpha, normalize=normalize_reward)

        spaces = dict(self.state_space.gym_space().spaces)
        spaces["goal"] = gym.spaces.Box(0.0, 1.0, shape=(len(goals),), dtype=DTYPE)
        self.observation_space = gym.spaces.Dict(spaces)
        self.action_space = self.action_space_helper.gym_space()

        self.game: SevenWondersGame | None = None
        self._t = 0

    # -- helpers ------------------------------------------------------------ #

    @property
    def current_goal(self) -> Goal:
        return self.schedule.goal_at(min(self._t, EPISODE_DECISIONS - 1))

    def _observation(self) -> dict[str, np.ndarray]:
        assert self.game is not None
        obs = self.state_space.encode(self.game, self.agent_seat).as_dict()
        obs["goal"] = np.asarray(goal_one_hot(self.current_goal, self.goals), dtype=DTYPE)
        return obs

    # -- gym API ------------------------------------------------------------ #

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is None:
            seed = self._pending_seed
        self._pending_seed = None
        super().reset(seed=seed)

        if options and "game_seed" in options:
            game_seed = int(options["game_seed"])  # pin a deal for paired evaluation
        else:
            game_seed = int(self.np_random.integers(0, 2**31 - 1))

        players = [(f"Seat {i}", i != self.agent_seat) for i in range(self.player_count)]
        self.game = SevenWondersGame(players, wonder_mode=self.wonder_mode, seed=game_seed)
        self._t = 0
        # The schedule draws from the env's own stream, so a seeded run replays
        # the same goal sequence as well as the same deals.
        self.schedule.reset(self.np_random)
        self.reward_fn.reset(self.game, self.agent_seat, self.current_goal)

        info = {
            "action_mask": self.action_space_helper.legal_mask(self.game, self.agent_seat),
            "goal": self.current_goal.name,
        }
        return self._observation(), info

    def step(self, action: int):
        if self.game is None:
            raise RuntimeError("Call reset() before step().")

        active_goal = self.current_goal  # the goal this decision was made under
        result = pipeline_step(
            self.game,
            self.agent_seat,
            int(action),
            state_space=self.state_space,
            action_space=self.action_space_helper,
            opponent_policy=choose_bot_move,
            discard_policy=choose_bot_discard_build,
            # Reward is applied below: it needs the goal, which pipeline.step
            # deliberately knows nothing about.
            reward_fn=lambda game, seat: 0.0,
        )
        reward = self.reward_fn(self.game, self.agent_seat, active_goal)
        self._t += 1

        obs = self._observation()
        info: dict[str, Any] = {
            "action_mask": result.action_mask,
            "goal": active_goal.name,
            "next_goal": self.current_goal.name,
            "decision": self._t,
            **result.info,
        }
        return obs, float(reward), result.done, False, info

    def action_masks(self) -> np.ndarray:
        """Convenience for sb3-contrib MaskablePPO."""
        if self.game is None:
            raise RuntimeError("Call reset() before action_masks().")
        return self.action_space_helper.legal_mask(self.game, self.agent_seat)


def flat_observation_dim(goals: tuple[Goal, ...] = GOALS) -> int:
    """5667 state features plus the goal one-hot (5673 for the full goal set)."""
    return StateSpace().spec.flat_dim + len(goals)


assert flat_observation_dim() == 5667 + NUM_GOALS
