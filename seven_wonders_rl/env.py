"""Optional Gymnasium wrapper for single-agent Seven Wonders.

Requires ``gymnasium`` (``pip install gymnasium``). It is intentionally thin:
all the real work lives in :mod:`seven_wonders_rl.state_space`,
:mod:`seven_wonders_rl.action_space`, and :mod:`seven_wonders_rl.pipeline`.

Invalid-action masking is the standard approach for this kind of game. The
legal mask is returned in ``info["action_mask"]`` every step; a masked policy
(e.g. maskable PPO) should set logits of illegal actions to ``-inf`` before the
softmax. The agent always occupies a fixed seat against fixed bot opponents,
matching the single-agent / stationary-opponent setting of the thesis.
"""

from __future__ import annotations

from typing import Any

import numpy as np

try:
    import gymnasium as gym
except ImportError as exc:  # pragma: no cover - exercised only without gymnasium
    raise ImportError(
        "SevenWondersEnv requires gymnasium. Install it with `pip install gymnasium`."
    ) from exc

from seven_wonders_engine.engine import SevenWondersGame

from .action_space import ActionSpace
from .pipeline import RewardFn, ShapedMarginReward, step
from .state_space import StateSpace


class SevenWondersEnv(gym.Env):
    """Single-agent Seven Wonders environment with invalid-action masking."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        *,
        player_count: int = 3,
        agent_seat: int = 0,
        wonder_mode: str = "random",
        reward_fn: RewardFn | None = None,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        if not 3 <= player_count <= 7:
            raise ValueError("player_count must be in [3, 7].")
        if not 0 <= agent_seat < player_count:
            raise ValueError("agent_seat must be a valid seat index.")

        self.player_count = player_count
        self.agent_seat = agent_seat
        self.wonder_mode = wonder_mode
        # One stateful shaped reward per environment, never a shared default.
        self.reward_fn = reward_fn if reward_fn is not None else ShapedMarginReward()
        # Seeds the episode RNG stream on the first reset only; afterwards each
        # reset draws a fresh game seed from that stream, so a seeded run is a
        # reproducible sequence of *distinct* games rather than one repeated deal.
        self._pending_seed = seed

        self.state_space = StateSpace()
        self.action_space_helper = ActionSpace()

        self.observation_space = self.state_space.gym_space()
        self.action_space = self.action_space_helper.gym_space()

        self.game: SevenWondersGame | None = None

    # -- gym API ------------------------------------------------------------ #

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is None:
            seed = self._pending_seed
        self._pending_seed = None
        super().reset(seed=seed)
        if options and "game_seed" in options:
            game_seed = int(options["game_seed"])  # pin an exact deal (paired evaluation)
        else:
            game_seed = int(self.np_random.integers(0, 2**31 - 1))
        players = [(f"Seat {i}", i != self.agent_seat) for i in range(self.player_count)]
        self.game = SevenWondersGame(players, wonder_mode=self.wonder_mode, seed=game_seed)
        if hasattr(self.reward_fn, "reset"):  # stateful shaped rewards
            self.reward_fn.reset(self.game, self.agent_seat)
        obs = self.state_space.encode(self.game, self.agent_seat).as_dict()
        info = {"action_mask": self.action_space_helper.legal_mask(self.game, self.agent_seat)}
        return obs, info

    def step(self, action: int):
        if self.game is None:
            raise RuntimeError("Call reset() before step().")

        result = step(
            self.game,
            self.agent_seat,
            int(action),
            state_space=self.state_space,
            action_space=self.action_space_helper,
            reward_fn=self.reward_fn,
        )
        obs = result.state.as_dict()
        info: dict[str, Any] = {"action_mask": result.action_mask, **result.info}
        return obs, result.reward, result.done, False, info

    def action_masks(self) -> np.ndarray:
        """Convenience for sb3-contrib MaskablePPO."""
        if self.game is None:
            raise RuntimeError("Call reset() before action_masks().")
        return self.action_space_helper.legal_mask(self.game, self.agent_seat)
