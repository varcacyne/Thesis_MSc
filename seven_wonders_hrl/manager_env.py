"""Manager SMDP environment (thesis Sections 4.2.3 and 4.4).

The manager acts once every ``K`` environment decisions, choosing a goal that a
*frozen* worker then executes. With the worker fixed this is a well-defined
decision process on segment boundaries, and its segment reward telescopes:

    R(z_tau, g_tau) = sum of r^ext over the segment
                    = Phi(s_{(tau+1)K}) - Phi(s_{tau K})

so with gamma_M = 1 the manager's return from tau = 0 is exactly ``Phi(s_T)`` -
the final victory margin (thesis Theorem 4.1). Each of its three
decisions is therefore credited with "how much the margin moved while my chosen
strategy was in force".

**Stated assumption.** ``phi_H`` drops the hands tensor, so the abstracted
process is not strictly Markov: hand composition genuinely influences the next
segment. The manager therefore faces a *partially observed* SMDP, and PPO with a
memoryless policy optimises within that observable policy class. The telescoping
result above is unaffected - it is a statement about rewards, not states.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

try:
    import gymnasium as gym
except ImportError as exc:  # pragma: no cover - exercised only without gymnasium
    raise ImportError(
        "ManagerEnv requires gymnasium. Install it with `pip install gymnasium`."
    ) from exc

from seven_wonders_engine.cli import choose_bot_discard_build, choose_bot_move
from seven_wonders_engine.engine import SevenWondersGame
from seven_wonders_rl import ActionSpace, StateSpace
from seven_wonders_rl.pipeline import margin_potential
from seven_wonders_rl.pipeline import step as pipeline_step

from .goals import GOALS, Goal
from .schedules import DEFAULT_K

DTYPE = np.float32

# The slow blocks of the observation (thesis Section 4.2.3): what is
# strategically informative without exposing the noisy per-turn hand. Sizes sum
# to 1243.
SLOW_BLOCKS = ("global", "players", "modifiers", "wonders", "built_cards", "discard")

# A worker driver: (game, seat, goal) -> action index in [0, 21).
WorkerFn = Callable[[SevenWondersGame, int, Goal], int]


def manager_observation_dim(goals: tuple[Goal, ...] = GOALS) -> int:
    """1243 slow features + previous goal one-hot with a 'none' slot."""
    spec = StateSpace().spec
    shapes = spec.shapes
    slow = sum(int(np.prod(shapes[name])) for name in SLOW_BLOCKS)
    return slow + len(goals) + 1


def manager_observation(
    game: SevenWondersGame,
    seat: int,
    previous: Goal | None,
    *,
    state_space: StateSpace | None = None,
    goals: tuple[Goal, ...] = GOALS,
) -> np.ndarray:
    """``z_tau = phi_H(s) + onehot(previous goal)``.

    The previous goal is included so the manager can be consistent across
    segments (and so a switch is representable at all); index 0 of that block
    means "no previous goal", i.e. the first decision of the game.
    """
    encoded = (state_space or StateSpace()).encode(game, seat).as_dict()
    slow = np.concatenate([np.ravel(encoded[name]) for name in SLOW_BLOCKS])
    previous_one_hot = np.zeros((len(goals) + 1,), dtype=DTYPE)
    previous_one_hot[0 if previous is None else 1 + goals.index(previous)] = 1.0
    return np.concatenate([slow, previous_one_hot]).astype(DTYPE)


class ManagerEnv(gym.Env):
    """One step = one goal held for ``K`` engine rounds under a frozen worker."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        worker: WorkerFn,
        *,
        k: int = DEFAULT_K,
        goals: tuple[Goal, ...] = GOALS,
        player_count: int = 3,
        agent_seat: int = 0,
        wonder_mode: str = "random",
        seed: int | None = None,
    ) -> None:
        super().__init__()
        self.worker = worker
        self.k = k
        self.goals = goals
        self.player_count = player_count
        self.agent_seat = agent_seat
        self.wonder_mode = wonder_mode
        self._pending_seed = seed

        self.state_space = StateSpace()
        self.action_space_helper = ActionSpace()
        self.observation_space = gym.spaces.Box(
            -np.inf, np.inf, shape=(manager_observation_dim(goals),), dtype=DTYPE
        )
        self.action_space = gym.spaces.Discrete(len(goals))

        self.game: SevenWondersGame | None = None
        self._previous: Goal | None = None
        self._goal_log: list[str] = []

    @property
    def goal_log(self) -> list[str]:
        """Goals chosen this episode, in order (the goal-usage record)."""
        return list(self._goal_log)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is None:
            seed = self._pending_seed
        self._pending_seed = None
        super().reset(seed=seed)

        if options and "game_seed" in options:
            game_seed = int(options["game_seed"])
        else:
            game_seed = int(self.np_random.integers(0, 2**31 - 1))

        players = [(f"Seat {i}", i != self.agent_seat) for i in range(self.player_count)]
        self.game = SevenWondersGame(players, wonder_mode=self.wonder_mode, seed=game_seed)
        self._previous = None
        self._goal_log = []

        obs = manager_observation(self.game, self.agent_seat, None,
                                  state_space=self.state_space, goals=self.goals)
        return obs, {"segment": 0}

    def step(self, action: int):
        if self.game is None:
            raise RuntimeError("Call reset() before step().")

        goal = self.goals[int(action)]
        self._goal_log.append(goal.name)
        before = margin_potential(self.game, self.agent_seat)

        decisions = 0
        while decisions < self.k and not self.game.game_over:
            worker_action = self.worker(self.game, self.agent_seat, goal)
            pipeline_step(
                self.game,
                self.agent_seat,
                int(worker_action),
                state_space=self.state_space,
                action_space=self.action_space_helper,
                opponent_policy=choose_bot_move,
                discard_policy=choose_bot_discard_build,
                reward_fn=lambda game, seat: 0.0,
            )
            decisions += 1

        # Telescoping segment reward: interior potentials cancel across the
        # episode, so the undiscounted return equals the final margin.
        after = margin_potential(self.game, self.agent_seat)
        reward = float(after - before)

        self._previous = goal
        done = self.game.game_over
        obs = manager_observation(self.game, self.agent_seat, self._previous,
                                  state_space=self.state_space, goals=self.goals)
        info: dict[str, Any] = {
            "goal": goal.name,
            "decisions": decisions,
            "goal_log": self.goal_log,
        }
        if done:
            info["margin"] = after
            info["won"] = bool(
                self.game.ranking()[0][0] is self.game.players[self.agent_seat]
            )
        return obs, reward, done, False, info

