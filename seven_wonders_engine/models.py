from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Sequence

if TYPE_CHECKING:  # annotation only; engine imports models
    from .engine import SevenWondersGame


class Resource(str, Enum):
    WOOD = "wood"
    STONE = "stone"
    CLAY = "clay"
    ORE = "ore"
    GLASS = "glass"
    PAPYRUS = "papyrus"
    CLOTH = "cloth"


class CardColor(str, Enum):
    BROWN = "brown"
    GRAY = "gray"
    BLUE = "blue"
    YELLOW = "yellow"
    RED = "red"
    GREEN = "green"
    PURPLE = "purple"


class ScienceSymbol(str, Enum):
    TABLET = "tablet"
    COMPASS = "compass"
    GEAR = "gear"


class Scope(str, Enum):
    SELF = "self"
    NEIGHBORS = "neighbors"
    SELF_AND_NEIGHBORS = "self_and_neighbors"


class TradeSide(str, Enum):
    LEFT = "left"
    RIGHT = "right"
    BOTH = "both"


class WonderSide(str, Enum):
    DAY = "day"
    NIGHT = "night"


class SpecialAbility(str, Enum):
    # The observation has one flag per member, in this order (state_space.py),
    # so the trained models depend on every member, including the two that no
    # base-game wonder board grants. Do not remove or reorder them.
    BUILD_FROM_DISCARD = "build_from_discard"
    PLAY_LAST_CARD = "play_last_card"
    FREE_FIRST_CARD_BY_COLOR = "free_first_card_by_color"
    FREE_ONE_CARD_PER_AGE = "free_one_card_per_age"
    FREE_LAST_CARD_EACH_AGE = "free_last_card_each_age"
    COPY_GUILD = "copy_guild"


class ActionType(str, Enum):
    BUILD_CARD = "build_card"
    BUILD_WONDER = "build_wonder"
    DISCARD = "discard"


def counter_to_tuple(items: Counter[Resource] | dict[Resource, int] | None) -> tuple[tuple[Resource, int], ...]:
    if not items:
        return ()
    return tuple(sorted(((resource, count) for resource, count in items.items() if count), key=lambda item: item[0].value))


@dataclass(frozen=True)
class Cost:
    coins: int = 0
    resources: tuple[tuple[Resource, int], ...] = ()
    chain_from: str | None = None

    def as_counter(self) -> Counter[Resource]:
        return Counter(dict(self.resources))


@dataclass(frozen=True)
class ProductionSource:
    label: str
    choices: tuple[Resource, ...]
    owner: str
    tradeable: bool = True


@dataclass(frozen=True)
class PurchasedResource:
    side: TradeSide
    resource: Resource
    source_label: str
    cost: int


@dataclass(frozen=True)
class PaymentPlan:
    bank_cost: int = 0
    left_cost: int = 0
    right_cost: int = 0
    purchases: tuple[PurchasedResource, ...] = ()
    free_reason: str | None = None

    @property
    def total_cost(self) -> int:
        return self.bank_cost + self.left_cost + self.right_cost

    def describe(self) -> str:
        if self.free_reason:
            return f"free ({self.free_reason})"
        parts: list[str] = []
        if self.bank_cost:
            parts.append(f"bank {self.bank_cost}")
        if self.left_cost:
            parts.append(f"left {self.left_cost}")
        if self.right_cost:
            parts.append(f"right {self.right_cost}")
        if not parts:
            return "free"
        return ", ".join(parts)


class Effect:
    def production_sources(self, label: str, owner: str) -> list[ProductionSource]:
        return []

    def immediate_coins(self, player_index: int, game: "SevenWondersGame") -> int:
        return 0

    def endgame_points(self, player_index: int, game: "SevenWondersGame") -> int:
        return 0

    def science_symbols(self) -> list[ScienceSymbol]:
        return []

    def science_choices(self) -> int:
        return 0

    def shields(self) -> int:
        return 0

    def discounts(self) -> list["TradeDiscountEffect"]:
        return []

    def abilities(self) -> list[SpecialAbility]:
        return []


@dataclass(frozen=True)
class ResourceEffect(Effect):
    groups: tuple[tuple[Resource, ...], ...]
    tradeable: bool = True

    def production_sources(self, label: str, owner: str) -> list[ProductionSource]:
        return [
            ProductionSource(label=f"{label} #{index + 1}", choices=group, owner=owner, tradeable=self.tradeable)
            for index, group in enumerate(self.groups)
        ]


@dataclass(frozen=True)
class CoinsEffect(Effect):
    amount: int

    def immediate_coins(self, player_index: int, game: "SevenWondersGame") -> int:
        return self.amount


@dataclass(frozen=True)
class VictoryPointsEffect(Effect):
    points: int

    def endgame_points(self, player_index: int, game: "SevenWondersGame") -> int:
        return self.points


@dataclass(frozen=True)
class MilitaryEffect(Effect):
    amount: int

    def shields(self) -> int:
        return self.amount


@dataclass(frozen=True)
class ScienceEffect(Effect):
    symbol: ScienceSymbol

    def science_symbols(self) -> list[ScienceSymbol]:
        return [self.symbol]


@dataclass(frozen=True)
class ScienceChoiceEffect(Effect):
    count: int = 1

    def science_choices(self) -> int:
        return self.count


@dataclass(frozen=True)
class TradeDiscountEffect(Effect):
    side: TradeSide
    resources: frozenset[Resource]
    discounted_cost: int = 1

    def discounts(self) -> list["TradeDiscountEffect"]:
        return [self]


@dataclass(frozen=True)
class CoinsPerCardsEffect(Effect):
    colors: tuple[CardColor, ...]
    scope: Scope
    amount_per_card: int

    def immediate_coins(self, player_index: int, game: "SevenWondersGame") -> int:
        return game.count_cards_for_scope(player_index, self.scope, self.colors) * self.amount_per_card


@dataclass(frozen=True)
class CoinsPerStagesEffect(Effect):
    scope: Scope
    amount_per_stage: int

    def immediate_coins(self, player_index: int, game: "SevenWondersGame") -> int:
        return game.count_stages_for_scope(player_index, self.scope) * self.amount_per_stage


@dataclass(frozen=True)
class PointsPerCardsEffect(Effect):
    colors: tuple[CardColor, ...]
    scope: Scope
    amount_per_card: int

    def endgame_points(self, player_index: int, game: "SevenWondersGame") -> int:
        return game.count_cards_for_scope(player_index, self.scope, self.colors) * self.amount_per_card


@dataclass(frozen=True)
class PointsPerStagesEffect(Effect):
    scope: Scope
    amount_per_stage: int

    def endgame_points(self, player_index: int, game: "SevenWondersGame") -> int:
        return game.count_stages_for_scope(player_index, self.scope) * self.amount_per_stage


@dataclass(frozen=True)
class PointsPerDefeatTokenEffect(Effect):
    scope: Scope
    amount_per_token: int

    def endgame_points(self, player_index: int, game: "SevenWondersGame") -> int:
        return game.count_defeat_tokens_for_scope(player_index, self.scope) * self.amount_per_token


@dataclass(frozen=True)
class AbilityEffect(Effect):
    ability: SpecialAbility

    def abilities(self) -> list[SpecialAbility]:
        return [self.ability]


@dataclass(frozen=True)
class CardTemplate:
    name: str
    age: int
    color: CardColor
    cost: Cost
    effects: tuple[Effect, ...]
    min_players: tuple[int, ...]
    chain_from: str | tuple[str, ...] | None = None

    def chain_sources(self) -> tuple[str, ...]:
        """Structures whose possession makes this card free (any one suffices)."""
        source = self.chain_from or self.cost.chain_from
        if source is None:
            return ()
        if isinstance(source, str):
            return (source,)
        return source


@dataclass(frozen=True)
class WonderStageTemplate:
    name: str
    cost: Cost
    effects: tuple[Effect, ...]


@dataclass(frozen=True)
class WonderBoardTemplate:
    name: str
    side: WonderSide
    starting_resource: Resource
    stages: tuple[WonderStageTemplate, ...]


@dataclass
class MoveCandidate:
    card_index: int
    card: CardTemplate
    action_type: ActionType
    payment: PaymentPlan
    stage_number: int | None = None

    def describe(self) -> str:
        if self.action_type == ActionType.DISCARD:
            return f"Discard {self.card.name} for 3 coins"
        if self.action_type == ActionType.BUILD_WONDER:
            return f"Build wonder stage {self.stage_number} with {self.card.name} ({self.payment.describe()})"
        return f"Build {self.card.name} ({self.payment.describe()})"


@dataclass
class PlayerState:
    name: str
    wonder: WonderBoardTemplate
    hand: list[CardTemplate] = field(default_factory=list)
    built_cards: list[CardTemplate] = field(default_factory=list)
    buried_cards: list[CardTemplate] = field(default_factory=list)
    built_stages: int = 0
    coins: int = 3
    military_tokens: list[int] = field(default_factory=list)
    is_bot: bool = False
    free_build_ages_used: set[int] = field(default_factory=set)

    def next_wonder_stage(self) -> WonderStageTemplate | None:
        if self.built_stages >= len(self.wonder.stages):
            return None
        return self.wonder.stages[self.built_stages]

    def built_stage_templates(self) -> Sequence[WonderStageTemplate]:
        return self.wonder.stages[: self.built_stages]

    def all_effects(self) -> list[Effect]:
        effects: list[Effect] = []
        for card in self.built_cards:
            effects.extend(card.effects)
        for stage in self.built_stage_templates():
            effects.extend(stage.effects)
        return effects

    def has_card(self, name: str) -> bool:
        return any(card.name == name for card in self.built_cards)

    def abilities(self) -> set[SpecialAbility]:
        result: set[SpecialAbility] = set()
        for effect in self.all_effects():
            result.update(effect.abilities())
        return result

    def shields(self) -> int:
        return sum(effect.shields() for effect in self.all_effects())

    def science_symbols(self) -> list[ScienceSymbol]:
        symbols: list[ScienceSymbol] = []
        for effect in self.all_effects():
            symbols.extend(effect.science_symbols())
        return symbols

    def science_choice_count(self) -> int:
        return sum(effect.science_choices() for effect in self.all_effects())

    def trade_discounts(self) -> list[TradeDiscountEffect]:
        result: list[TradeDiscountEffect] = []
        for effect in self.all_effects():
            result.extend(effect.discounts())
        return result

    def trade_cost(self, side: TradeSide, resource: Resource) -> int:
        best = 2
        for discount in self.trade_discounts():
            if resource not in discount.resources:
                continue
            if discount.side not in {TradeSide.BOTH, side}:
                continue
            best = min(best, discount.discounted_cost)
        return best

    def production_sources(self, owner: str = "self") -> list[ProductionSource]:
        sources: list[ProductionSource] = [
            ProductionSource(label=f"{self.wonder.name} start", choices=(self.wonder.starting_resource,), owner=owner, tradeable=True)
        ]
        for card in self.built_cards:
            for effect in card.effects:
                sources.extend(effect.production_sources(card.name, owner))
        for stage in self.built_stage_templates():
            for effect in stage.effects:
                sources.extend(effect.production_sources(stage.name, owner))
        return sources

    def color_counts(self) -> Counter[CardColor]:
        counter: Counter[CardColor] = Counter()
        for card in self.built_cards:
            counter[card.color] += 1
        return counter


