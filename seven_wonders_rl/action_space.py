"""Action space for the Seven Wonders reinforcement-learning interface.

The engine exposes a *variable-length* list of :class:`MoveCandidate` objects
whose size explodes (100+ entries mid-game) because every distinct way of
*paying* for a card is a separate candidate. That is unusable as a stable
policy head: the meaning of "action k" would change every step.

This module collapses the decision to a **fixed, semantically stable discrete
action space** and exposes a **legal-action mask**:

    action_index = hand_slot * NUM_ACTION_TYPES + action_type_offset

with ``hand_slot in [0, 7)`` and ``action_type in {build_card, build_wonder,
discard}``. That is ``7 * 3 = 21`` actions whose meaning never changes. The
exact card sitting in a hand slot is read from the *state* (the hands tensor),
not from the action index.

Payment is treated as an environment-resolved detail: when an action index is
decoded back to a concrete engine move, the **cheapest legal payment plan** is
chosen automatically (thesis Section 3.4).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from seven_wonders_engine.engine import SevenWondersGame
from seven_wonders_engine.models import ActionType, MoveCandidate

from .state_space import MAX_HAND_SIZE

# Fixed action-type ordering. The offset of each type inside a hand slot is its
# position in this tuple; do not reorder without bumping any trained models.
ACTION_TYPE_ORDER: tuple[ActionType, ...] = (
    ActionType.BUILD_CARD,
    ActionType.BUILD_WONDER,
    ActionType.DISCARD,
)
NUM_ACTION_TYPES = len(ACTION_TYPE_ORDER)          # 3
ACTION_DIM = MAX_HAND_SIZE * NUM_ACTION_TYPES      # 21
_TYPE_TO_OFFSET = {t: i for i, t in enumerate(ACTION_TYPE_ORDER)}

DTYPE = np.float32


@dataclass(frozen=True)
class ActionSpec:
    """Fixed description of the discrete action space."""

    max_hand_size: int = MAX_HAND_SIZE
    num_action_types: int = NUM_ACTION_TYPES

    @property
    def n(self) -> int:
        return self.max_hand_size * self.num_action_types

    def gym_space(self):  # pragma: no cover - optional dependency
        import gymnasium as gym

        return gym.spaces.Discrete(self.n)


class ActionSpace:
    """Fixed ``Discrete(21)`` action space with invalid-action masking."""

    def __init__(self, spec: ActionSpec | None = None) -> None:
        self.spec = spec or ActionSpec()

    @property
    def n(self) -> int:
        return self.spec.n

    # -- index <-> (slot, type) bijection ----------------------------------- #

    def to_index(self, hand_slot: int, action_type: ActionType) -> int:
        if not 0 <= hand_slot < self.spec.max_hand_size:
            raise IndexError(f"hand_slot {hand_slot} out of range.")
        return hand_slot * self.spec.num_action_types + _TYPE_TO_OFFSET[action_type]

    def from_index(self, index: int) -> tuple[int, ActionType]:
        if not 0 <= index < self.n:
            raise IndexError(f"action index {index} out of range [0, {self.n}).")
        hand_slot, offset = divmod(index, self.spec.num_action_types)
        return hand_slot, ACTION_TYPE_ORDER[offset]

    # -- masking ------------------------------------------------------------ #

    def legal_mask(self, game: SevenWondersGame, player_index: int) -> np.ndarray:
        """Return a ``(21,)`` float mask: 1.0 where the (slot, type) is legal."""
        mask = np.zeros((self.n,), dtype=DTYPE)
        for move in game.legal_moves(player_index):
            mask[self.to_index(move.card_index, move.action_type)] = 1.0
        return mask

    # -- decoding ----------------------------------------------------------- #

    def decode(self, game: SevenWondersGame, player_index: int, index: int) -> MoveCandidate:
        """Map an action index to a concrete legal :class:`MoveCandidate`.

        Among the (possibly many) legal moves that share the chosen
        (hand_slot, action_type), the cheapest one is returned: minimum total
        coin cost, then fewest neighbour purchases. Raises ``ValueError`` if the
        index is illegal in the current state (the caller must respect the mask).
        """
        hand_slot, action_type = self.from_index(index)
        candidates = [
            move
            for move in game.legal_moves(player_index)
            if move.card_index == hand_slot and move.action_type == action_type
        ]
        if not candidates:
            raise ValueError(
                f"Action index {index} (slot={hand_slot}, type={action_type.value}) "
                "is not legal in the current state."
            )
        return min(
            candidates,
            key=lambda m: (m.payment.total_cost, len(m.payment.purchases), m.payment.left_cost),
        )

    def gym_space(self):  # pragma: no cover - optional dependency
        return self.spec.gym_space()


def describe_index(action_space: ActionSpace, index: int) -> str:
    """Human-readable label for an action index, independent of game state."""
    hand_slot, action_type = action_space.from_index(index)
    return f"hand_slot={hand_slot}, {action_type.value}"
