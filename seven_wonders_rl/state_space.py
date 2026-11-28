"""State space for the Seven Wonders reinforcement-learning interface.

This module is the single source of truth for *what the agent observes*. It
defines:

* :class:`StateSpec` - the fixed shapes and bounds of every state tensor.
* :class:`State`     - a concrete, encoded observation (NumPy arrays).
* :class:`StateSpace` - the encoder that turns a :class:`SevenWondersGame`
  decision point into a :class:`State`.

The encoding is a factorized, fixed-shape, full-information observation. Exact
card identities live in their own location tensors (hands / built / buried /
discard) so the per-player numeric vector stays small while the whole tuple
keeps the Markov property of the engine (thesis Section 3.3, Table 3.1).

The state space deliberately contains *no* action information. Legal actions
and their mask are produced separately by :mod:`seven_wonders_rl.action_space`,
which keeps the two RL interfaces cleanly decoupled.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

from seven_wonders_engine.data import CARD_TEMPLATES, WONDER_BOARDS
from seven_wonders_engine.engine import ScoreBreakdown, SevenWondersGame
from seven_wonders_engine.models import (
    CardColor,
    CardTemplate,
    PlayerState,
    ProductionSource,
    Resource,
    ScienceSymbol,
    SpecialAbility,
    TradeSide,
)

# --------------------------------------------------------------------------- #
# Fixed structural constants (taken from the base-game rules and engine enums) #
# --------------------------------------------------------------------------- #

MAX_PLAYERS = 7
MAX_HAND_SIZE = 7

RESOURCES: tuple[Resource, ...] = tuple(Resource)
CARD_COLORS: tuple[CardColor, ...] = tuple(CardColor)
SCIENCE_SYMBOLS: tuple[ScienceSymbol, ...] = tuple(ScienceSymbol)
SPECIAL_ABILITIES: tuple[SpecialAbility, ...] = tuple(SpecialAbility)
TRADE_SIDES: tuple[TradeSide, TradeSide] = (TradeSide.LEFT, TradeSide.RIGHT)
PLAYER_COUNT_VALUES: tuple[int, ...] = (3, 4, 5, 6, 7)

# Feature-block sizes (thesis Table 3.1).
GLOBAL_FEATURE_SIZE = 17
PLAYER_FEATURE_SIZE = 52
MODIFIER_FEATURE_SIZE = len(TRADE_SIDES) * len(RESOURCES) + len(SPECIAL_ABILITIES)  # 20
WONDER_FEATURE_SIZE = len(WONDER_BOARDS)  # 14
CARD_ID_SIZE = len(CARD_TEMPLATES)  # 78

# Linear scaling constants. Values are divided (not clipped) so two large
# magnitudes never collapse onto the same encoded number.
COIN_SCALE = 50.0
SHIELD_SCALE = 12.0
POINT_SCALE = 80.0
RESOURCE_SCALE = 6.0
CARD_COUNT_SCALE = 20.0
MILITARY_TOKEN_SCALE = 6.0

DTYPE = np.float32


def _card_key(card: CardTemplate) -> tuple[str, int]:
    return card.name, card.age


def _wonder_key(wonder) -> tuple[str, str]:
    return wonder.name, wonder.side.value


CARD_INDEX: dict[tuple[str, int], int] = {_card_key(c): i for i, c in enumerate(CARD_TEMPLATES)}
WONDER_INDEX: dict[tuple[str, str], int] = {_wonder_key(w): i for i, w in enumerate(WONDER_BOARDS)}


# --------------------------------------------------------------------------- #
# Spec and State containers                                                    #
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class StateSpec:
    """Fixed shapes of every state tensor. Independent of any game instance."""

    max_players: int = MAX_PLAYERS
    max_hand_size: int = MAX_HAND_SIZE
    global_size: int = GLOBAL_FEATURE_SIZE
    player_size: int = PLAYER_FEATURE_SIZE
    modifier_size: int = MODIFIER_FEATURE_SIZE
    wonder_size: int = WONDER_FEATURE_SIZE
    card_id_size: int = CARD_ID_SIZE

    @property
    def shapes(self) -> dict[str, tuple[int, ...]]:
        p, h, c = self.max_players, self.max_hand_size, self.card_id_size
        return {
            "global": (self.global_size,),
            "players": (p, self.player_size),
            "player_mask": (p,),
            "modifiers": (p, self.modifier_size),
            "wonders": (p, self.wonder_size),
            "hands": (p, h, c),
            "hand_mask": (p, h),
            "built_cards": (p, c),
            "buried_cards": (p, c),
            "discard": (c,),
        }

    @property
    def flat_dim(self) -> int:
        return sum(int(np.prod(shape)) for shape in self.shapes.values())

    def gym_space(self):  # pragma: no cover - optional dependency
        """Return a ``gymnasium.spaces.Dict`` mirroring :pyattr:`shapes`.

        Imported lazily so the package works without gymnasium installed.
        """
        import gymnasium as gym

        boxes: dict[str, object] = {}
        for name, shape in self.shapes.items():
            if name.endswith("mask"):
                boxes[name] = gym.spaces.Box(0.0, 1.0, shape=shape, dtype=DTYPE)
            else:
                boxes[name] = gym.spaces.Box(-np.inf, np.inf, shape=shape, dtype=DTYPE)
        return gym.spaces.Dict(boxes)


@dataclass
class State:
    """A single encoded observation as NumPy arrays.

    All player-indexed tensors share one relative row order (row 0 =
    observing agent, then left/right neighbours
    outward). Padding rows are zero and flagged by ``player_mask``.
    """

    global_features: np.ndarray   # (17,)
    players: np.ndarray           # (7, 52)
    player_mask: np.ndarray       # (7,)
    modifiers: np.ndarray         # (7, 20)
    wonders: np.ndarray           # (7, 14)
    hands: np.ndarray             # (7, 7, 78)
    hand_mask: np.ndarray         # (7, 7)
    built_cards: np.ndarray       # (7, 78)
    buried_cards: np.ndarray      # (7, 78)
    discard: np.ndarray           # (78,)
    player_index: int             # absolute seat index this state was encoded for

    def as_dict(self) -> dict[str, np.ndarray]:
        return {
            "global": self.global_features,
            "players": self.players,
            "player_mask": self.player_mask,
            "modifiers": self.modifiers,
            "wonders": self.wonders,
            "hands": self.hands,
            "hand_mask": self.hand_mask,
            "built_cards": self.built_cards,
            "buried_cards": self.buried_cards,
            "discard": self.discard,
        }

    def flat(self) -> np.ndarray:
        """Concatenate every tensor into one 1-D vector (length = spec.flat_dim)."""
        return np.concatenate([np.ravel(v) for v in self.as_dict().values()]).astype(DTYPE)

    def torch(self, device=None):  # pragma: no cover - thin convenience wrapper
        """Return the dict of arrays as batched (1, ...) torch tensors."""
        import torch

        return {
            k: torch.as_tensor(v, dtype=torch.float32, device=device).unsqueeze(0)
            for k, v in self.as_dict().items()
        }


# --------------------------------------------------------------------------- #
# Encoder                                                                      #
# --------------------------------------------------------------------------- #

class StateSpace:
    """Encodes a :class:`SevenWondersGame` decision point into a :class:`State`."""

    def __init__(self, spec: StateSpec | None = None) -> None:
        self.spec = spec or StateSpec()

    # -- public API --------------------------------------------------------- #

    def encode(self, game: SevenWondersGame, player_index: int) -> State:
        if not 0 <= player_index < game.player_count:
            raise IndexError(f"player_index {player_index} invalid for {game.player_count} players.")

        rel_order = _relative_player_indexes(game, player_index)

        players = np.zeros((MAX_PLAYERS, PLAYER_FEATURE_SIZE), dtype=DTYPE)
        player_mask = np.zeros((MAX_PLAYERS,), dtype=DTYPE)
        modifiers = np.zeros((MAX_PLAYERS, MODIFIER_FEATURE_SIZE), dtype=DTYPE)
        wonders = np.zeros((MAX_PLAYERS, WONDER_FEATURE_SIZE), dtype=DTYPE)
        hands = np.zeros((MAX_PLAYERS, MAX_HAND_SIZE, CARD_ID_SIZE), dtype=DTYPE)
        hand_mask = np.zeros((MAX_PLAYERS, MAX_HAND_SIZE), dtype=DTYPE)
        built = np.zeros((MAX_PLAYERS, CARD_ID_SIZE), dtype=DTYPE)
        buried = np.zeros((MAX_PLAYERS, CARD_ID_SIZE), dtype=DTYPE)

        for slot, absolute_index in enumerate(rel_order):
            if absolute_index is None:
                continue
            player = game.players[absolute_index]
            players[slot] = _encode_player(game, absolute_index, slot)
            player_mask[slot] = 1.0
            modifiers[slot] = _encode_modifiers(player)
            wonders[slot, WONDER_INDEX[_wonder_key(player.wonder)]] = 1.0
            for hslot, card in enumerate(player.hand[:MAX_HAND_SIZE]):
                hands[slot, hslot, CARD_INDEX[_card_key(card)]] = 1.0
                hand_mask[slot, hslot] = 1.0
            built[slot] = _card_counts(player.built_cards)
            buried[slot] = _card_counts(player.buried_cards)

        return State(
            global_features=_encode_global(game),
            players=players,
            player_mask=player_mask,
            modifiers=modifiers,
            wonders=wonders,
            hands=hands,
            hand_mask=hand_mask,
            built_cards=built,
            buried_cards=buried,
            discard=_card_counts(game.discard_pile),
            player_index=player_index,
        )

    def gym_space(self):  # pragma: no cover - optional dependency
        return self.spec.gym_space()


# --------------------------------------------------------------------------- #
# Encoding helpers                                                             #
# --------------------------------------------------------------------------- #

def _relative_player_indexes(game: SevenWondersGame, player_index: int) -> list[int | None]:
    """Self, then alternating left/right neighbours outward, padded to 7."""
    order: list[int] = [player_index]
    for distance in range(1, MAX_PLAYERS):
        for candidate in (
            (player_index - distance) % game.player_count,
            (player_index + distance) % game.player_count,
        ):
            if candidate not in order:
                order.append(candidate)
            if len(order) == game.player_count:
                break
        if len(order) == game.player_count:
            break
    return order + [None] * (MAX_PLAYERS - len(order))


def _encode_global(game: SevenWondersGame) -> np.ndarray:
    age_index = min(max(game.age, 1), 3) - 1
    turn_index = min(max(game.turn_in_age, 1), 6) - 1
    feats: list[float] = []
    feats += _one_hot(age_index, 3)
    feats += _one_hot(turn_index, 6)
    feats += _one_hot(PLAYER_COUNT_VALUES.index(game.player_count), len(PLAYER_COUNT_VALUES))
    feats.append(1.0 if game.game_over else 0.0)
    feats += [1.0, 0.0] if game.age in {1, 3} else [0.0, 1.0]  # hand-rotation direction
    _assert_size(feats, GLOBAL_FEATURE_SIZE, "global")
    return np.asarray(feats, dtype=DTYPE)


def _encode_player(game: SevenWondersGame, absolute_index: int, relative_slot: int) -> np.ndarray:
    player = game.players[absolute_index]
    score = game.score_breakdown(absolute_index)
    colors = player.color_counts()
    science_counts = Counter(player.science_symbols())
    military_counts = Counter(player.military_tokens)
    total_prod, trade_prod = _production_vectors(player.production_sources(owner="self"))
    next_stage = player.next_wonder_stage()
    next_cost = next_stage.cost if next_stage else None

    feats: list[float] = [
        _scaled(relative_slot, MAX_PLAYERS - 1),
        _scaled(absolute_index, MAX_PLAYERS - 1),
        _scaled(player.coins, COIN_SCALE),
        _scaled(len(player.hand), MAX_HAND_SIZE),
        _scaled(player.shields(), SHIELD_SCALE),
        _scaled(player.built_stages, 4.0),
        _scaled(len(player.wonder.stages), 4.0),
        _scaled(max(0, len(player.wonder.stages) - player.built_stages), 4.0),
        _scaled(military_counts[-1], MILITARY_TOKEN_SCALE),
        _scaled(military_counts[1], MILITARY_TOKEN_SCALE),
        _scaled(military_counts[3], MILITARY_TOKEN_SCALE),
        _scaled(military_counts[5], MILITARY_TOKEN_SCALE),
        _scaled(sum(player.military_tokens), POINT_SCALE),
    ]
    feats += [_scaled(colors[c], CARD_COUNT_SCALE) for c in CARD_COLORS]
    feats += [_scaled(science_counts[s], CARD_COUNT_SCALE) for s in SCIENCE_SYMBOLS]
    feats.append(_scaled(player.science_choice_count(), 3.0))
    feats += total_prod
    feats += trade_prod
    feats += _score_features(score)
    feats.append(_scaled(len(player.built_cards), CARD_COUNT_SCALE))
    feats.append(1.0 if next_stage else 0.0)
    feats.append(_scaled(next_cost.coins if next_cost else 0, COIN_SCALE))
    feats.append(_scaled(sum(next_cost.as_counter().values()) if next_cost else 0, RESOURCE_SCALE))
    feats.append(
        1.0
        if SpecialAbility.FREE_ONE_CARD_PER_AGE in player.abilities()
        and game.age not in player.free_build_ages_used
        else 0.0
    )
    feats.append(1.0 if next_stage is None else 0.0)
    _assert_size(feats, PLAYER_FEATURE_SIZE, "player")
    return np.asarray(feats, dtype=DTYPE)


def _encode_modifiers(player: PlayerState) -> np.ndarray:
    feats: list[float] = []
    for side in TRADE_SIDES:
        for resource in RESOURCES:
            feats.append(_scaled(player.trade_cost(side, resource), 2.0))
    abilities = player.abilities()
    feats += [1.0 if ability in abilities else 0.0 for ability in SPECIAL_ABILITIES]
    _assert_size(feats, MODIFIER_FEATURE_SIZE, "modifiers")
    return np.asarray(feats, dtype=DTYPE)


def _production_vectors(sources: Iterable[ProductionSource]) -> tuple[list[float], list[float]]:
    total = {r: 0.0 for r in RESOURCES}
    tradeable = {r: 0.0 for r in RESOURCES}
    for source in sources:
        if not source.choices:
            continue
        contribution = 1.0 / len(source.choices)
        for resource in source.choices:
            total[resource] += contribution
            if source.tradeable:
                tradeable[resource] += contribution
    return (
        [_scaled(total[r], RESOURCE_SCALE) for r in RESOURCES],
        [_scaled(tradeable[r], RESOURCE_SCALE) for r in RESOURCES],
    )


def _score_features(score: ScoreBreakdown) -> list[float]:
    return [
        _scaled(score.military, POINT_SCALE),
        _scaled(score.treasury, POINT_SCALE),
        _scaled(score.wonders, POINT_SCALE),
        _scaled(score.civilian, POINT_SCALE),
        _scaled(score.commercial, POINT_SCALE),
        _scaled(score.guilds, POINT_SCALE),
        _scaled(score.science, POINT_SCALE),
        _scaled(score.total, POINT_SCALE),
    ]


def _card_counts(cards: Iterable[CardTemplate]) -> np.ndarray:
    counts = np.zeros((CARD_ID_SIZE,), dtype=DTYPE)
    for card in cards:
        counts[CARD_INDEX[_card_key(card)]] += 1.0
    return counts


def _one_hot(index: int, size: int) -> list[float]:
    values = [0.0] * size
    if 0 <= index < size:
        values[index] = 1.0
    return values


def _scaled(value: float, scale: float) -> float:
    if scale <= 0:
        return 0.0
    return float(value) / scale


def _assert_size(values: Sequence[float], expected: int, label: str) -> None:
    if len(values) != expected:
        raise AssertionError(f"{label} feature size {len(values)} != expected {expected}.")
