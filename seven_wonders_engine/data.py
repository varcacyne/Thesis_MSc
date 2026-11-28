from __future__ import annotations

from collections import Counter

from .models import (
    AbilityEffect,
    CardColor,
    CardTemplate,
    CoinsEffect,
    CoinsPerCardsEffect,
    CoinsPerStagesEffect,
    Cost,
    MilitaryEffect,
    PointsPerCardsEffect,
    PointsPerDefeatTokenEffect,
    PointsPerStagesEffect,
    Resource,
    ResourceEffect,
    Scope,
    ScienceChoiceEffect,
    ScienceEffect,
    ScienceSymbol,
    SpecialAbility,
    TradeDiscountEffect,
    TradeSide,
    VictoryPointsEffect,
    WonderBoardTemplate,
    WonderSide,
    WonderStageTemplate,
    counter_to_tuple,
)


RESOURCE_BY_NAME = {resource.value: resource for resource in Resource}


def parse_resources(spec: str) -> Counter[Resource]:
    counter: Counter[Resource] = Counter()
    if not spec.strip():
        return counter
    for token in spec.split():
        counter[RESOURCE_BY_NAME[token.lower()]] += 1
    return counter


def make_cost(resource_spec: str = "", coins: int = 0, chain_from: str | None = None) -> Cost:
    return Cost(coins=coins, resources=counter_to_tuple(parse_resources(resource_spec)), chain_from=chain_from)


def fixed_resources(resource_spec: str, tradeable: bool = True) -> ResourceEffect:
    groups = tuple((RESOURCE_BY_NAME[token.lower()],) for token in resource_spec.split())
    return ResourceEffect(groups=groups, tradeable=tradeable)


def choice_resources(*choices: Resource, tradeable: bool = True) -> ResourceEffect:
    return ResourceEffect(groups=(tuple(choices),), tradeable=tradeable)


def card(
    name: str,
    age: int,
    color: CardColor,
    min_players: tuple[int, ...],
    *,
    cost: Cost | None = None,
    effects: tuple = (),
    chain_from: str | None = None,
) -> CardTemplate:
    return CardTemplate(
        name=name,
        age=age,
        color=color,
        cost=cost or make_cost(),
        effects=effects,
        min_players=min_players,
        chain_from=chain_from,
    )


def stage(name: str, resource_spec: str, *effects) -> WonderStageTemplate:
    return WonderStageTemplate(name=name, cost=make_cost(resource_spec), effects=effects)


RAW_RESOURCES = frozenset({Resource.WOOD, Resource.STONE, Resource.CLAY, Resource.ORE})
MANUFACTURED_RESOURCES = frozenset({Resource.GLASS, Resource.CLOTH, Resource.PAPYRUS})


CARD_TEMPLATES: tuple[CardTemplate, ...] = (
    card("Lumber Yard", 1, CardColor.BROWN, (3, 4), effects=(fixed_resources("wood"),)),
    card("Stone Pit", 1, CardColor.BROWN, (3, 5), effects=(fixed_resources("stone"),)),
    card("Clay Pool", 1, CardColor.BROWN, (3, 5), effects=(fixed_resources("clay"),)),
    card("Ore Vein", 1, CardColor.BROWN, (3, 4), effects=(fixed_resources("ore"),)),
    card("Timber Yard", 1, CardColor.BROWN, (3,), cost=make_cost(coins=1), effects=(choice_resources(Resource.STONE, Resource.WOOD),)),
    card("Clay Pit", 1, CardColor.BROWN, (3,), cost=make_cost(coins=1), effects=(choice_resources(Resource.CLAY, Resource.ORE),)),
    card("Excavation", 1, CardColor.BROWN, (4,), cost=make_cost(coins=1), effects=(choice_resources(Resource.STONE, Resource.CLAY),)),
    card("Forest Cave", 1, CardColor.BROWN, (5,), cost=make_cost(coins=1), effects=(choice_resources(Resource.WOOD, Resource.ORE),)),
    card("Tree Farm", 1, CardColor.BROWN, (6,), cost=make_cost(coins=1), effects=(choice_resources(Resource.WOOD, Resource.CLAY),)),
    card("Mine", 1, CardColor.BROWN, (6,), cost=make_cost(coins=1), effects=(choice_resources(Resource.STONE, Resource.ORE),)),
    card("Sawmill", 2, CardColor.BROWN, (3, 4), cost=make_cost(coins=1), effects=(fixed_resources("wood wood"),)),
    card("Brickyard", 2, CardColor.BROWN, (3, 4), cost=make_cost(coins=1), effects=(fixed_resources("clay clay"),)),
    card("Quarry", 2, CardColor.BROWN, (3, 4), cost=make_cost(coins=1), effects=(fixed_resources("stone stone"),)),
    card("Foundry", 2, CardColor.BROWN, (3, 4), cost=make_cost(coins=1), effects=(fixed_resources("ore ore"),)),
    card("Glassworks", 1, CardColor.GRAY, (3, 6), effects=(fixed_resources("glass"),)),
    card("Press", 1, CardColor.GRAY, (3, 6), effects=(fixed_resources("papyrus"),)),
    card("Loom", 1, CardColor.GRAY, (3, 6), effects=(fixed_resources("cloth"),)),
    card("Glassworks", 2, CardColor.GRAY, (3, 5), effects=(fixed_resources("glass"),)),
    card("Press", 2, CardColor.GRAY, (3, 5), effects=(fixed_resources("papyrus"),)),
    card("Loom", 2, CardColor.GRAY, (3, 5), effects=(fixed_resources("cloth"),)),
    card("Altar", 1, CardColor.BLUE, (3, 5), effects=(VictoryPointsEffect(2),)),
    card("Theater", 1, CardColor.BLUE, (3, 6), effects=(VictoryPointsEffect(2),)),
    card("Pawnshop", 1, CardColor.BLUE, (4, 7), effects=(VictoryPointsEffect(3),)),
    card("Baths", 1, CardColor.BLUE, (3, 7), cost=make_cost("stone"), effects=(VictoryPointsEffect(3),)),
    card("Temple", 2, CardColor.BLUE, (3, 6), cost=make_cost("wood clay glass", chain_from="Altar"), effects=(VictoryPointsEffect(3),), chain_from="Altar"),
    card("Statue", 2, CardColor.BLUE, (3, 7), cost=make_cost("wood ore ore", chain_from="Theater"), effects=(VictoryPointsEffect(4),), chain_from="Theater"),
    card("Courthouse", 2, CardColor.BLUE, (3, 5), cost=make_cost("clay clay cloth", chain_from="Scriptorium"), effects=(VictoryPointsEffect(4),), chain_from="Scriptorium"),
    card("Aqueduct", 2, CardColor.BLUE, (3, 7), cost=make_cost("stone stone stone", chain_from="Baths"), effects=(VictoryPointsEffect(5),), chain_from="Baths"),
    card("Gardens", 3, CardColor.BLUE, (3, 4), cost=make_cost("clay clay wood", chain_from="Statue"), effects=(VictoryPointsEffect(5),), chain_from="Statue"),
    card("Town Hall", 3, CardColor.BLUE, (3, 5, 6), cost=make_cost("stone stone ore glass"), effects=(VictoryPointsEffect(6),)),
    card("Palace", 3, CardColor.BLUE, (3, 7), cost=make_cost("wood stone clay ore glass papyrus cloth"), effects=(VictoryPointsEffect(8),)),
    card("Pantheon", 3, CardColor.BLUE, (3, 6), cost=make_cost("clay ore glass papyrus cloth", chain_from="Temple"), effects=(VictoryPointsEffect(7),), chain_from="Temple"),
    card("Senate", 3, CardColor.BLUE, (3, 5), cost=make_cost("wood wood stone ore", chain_from="Library"), effects=(VictoryPointsEffect(6),), chain_from="Library"),
    card("Tavern", 1, CardColor.YELLOW, (4, 5, 7), effects=(CoinsEffect(5),)),
    card(
        "East Trading Post",
        1,
        CardColor.YELLOW,
        (3, 7),
        effects=(TradeDiscountEffect(TradeSide.RIGHT, RAW_RESOURCES, 1),),
    ),
    card(
        "West Trading Post",
        1,
        CardColor.YELLOW,
        (3, 7),
        effects=(TradeDiscountEffect(TradeSide.LEFT, RAW_RESOURCES, 1),),
    ),
    card(
        "Marketplace",
        1,
        CardColor.YELLOW,
        (3, 6),
        effects=(TradeDiscountEffect(TradeSide.BOTH, MANUFACTURED_RESOURCES, 1),),
    ),
    card(
        "Caravansery",
        2,
        CardColor.YELLOW,
        (3, 5, 6),
        cost=make_cost("wood wood", chain_from="Marketplace"),
        effects=(choice_resources(Resource.WOOD, Resource.STONE, Resource.CLAY, Resource.ORE, tradeable=False),),
        chain_from="Marketplace",
    ),
    card(
        "Forum",
        2,
        CardColor.YELLOW,
        (3, 6, 7),
        cost=make_cost("clay clay"),
        effects=(choice_resources(Resource.GLASS, Resource.CLOTH, Resource.PAPYRUS, tradeable=False),),
        chain_from=("East Trading Post", "West Trading Post"),
    ),
    card("Vineyard", 2, CardColor.YELLOW, (3, 6), effects=(CoinsPerCardsEffect((CardColor.BROWN,), Scope.SELF_AND_NEIGHBORS, 1),)),
    card("Bazar", 2, CardColor.YELLOW, (4, 7), effects=(CoinsPerCardsEffect((CardColor.GRAY,), Scope.SELF_AND_NEIGHBORS, 2),)),
    card(
        "Haven",
        3,
        CardColor.YELLOW,
        (3, 4),
        cost=make_cost("wood ore cloth", chain_from="Forum"),
        effects=(
            CoinsPerCardsEffect((CardColor.BROWN,), Scope.SELF, 1),
            PointsPerCardsEffect((CardColor.BROWN,), Scope.SELF, 1),
        ),
        chain_from="Forum",
    ),
    card(
        "Lighthouse",
        3,
        CardColor.YELLOW,
        (3, 6),
        cost=make_cost("stone glass", chain_from="Caravansery"),
        effects=(
            CoinsPerCardsEffect((CardColor.YELLOW,), Scope.SELF, 1),
            PointsPerCardsEffect((CardColor.YELLOW,), Scope.SELF, 1),
        ),
        chain_from="Caravansery",
    ),
    card(
        "Chamber of Commerce",
        3,
        CardColor.YELLOW,
        (4, 6),
        cost=make_cost("clay papyrus"),
        effects=(
            CoinsPerCardsEffect((CardColor.GRAY,), Scope.SELF, 2),
            PointsPerCardsEffect((CardColor.GRAY,), Scope.SELF, 2),
        ),
    ),
    card(
        "Arena",
        3,
        CardColor.YELLOW,
        (3, 5, 7),
        cost=make_cost("stone stone ore", chain_from="Dispensary"),
        effects=(CoinsPerStagesEffect(Scope.SELF, 3), PointsPerStagesEffect(Scope.SELF, 1)),
        chain_from="Dispensary",
    ),
    card("Stockade", 1, CardColor.RED, (3, 7), cost=make_cost("wood"), effects=(MilitaryEffect(1),)),
    card("Barracks", 1, CardColor.RED, (3, 5), cost=make_cost("ore"), effects=(MilitaryEffect(1),)),
    card("Guard Tower", 1, CardColor.RED, (3, 4), cost=make_cost("clay"), effects=(MilitaryEffect(1),)),
    card(
        "Walls",
        2,
        CardColor.RED,
        (3, 7),
        cost=make_cost("stone stone stone"),
        effects=(MilitaryEffect(2),),
    ),
    card(
        "Training Ground",
        2,
        CardColor.RED,
        (4, 6, 7),
        cost=make_cost("wood ore ore"),
        effects=(MilitaryEffect(2),),
    ),
    card(
        "Stables",
        2,
        CardColor.RED,
        (3, 5),
        cost=make_cost("clay wood ore", chain_from="Apothecary"),
        effects=(MilitaryEffect(2),),
        chain_from="Apothecary",
    ),
    card(
        "Archery Range",
        2,
        CardColor.RED,
        (3, 6),
        cost=make_cost("wood wood ore", chain_from="Workshop"),
        effects=(MilitaryEffect(2),),
        chain_from="Workshop",
    ),
    card("Fortifications", 3, CardColor.RED, (3, 7), cost=make_cost("stone ore ore ore", chain_from="Walls"), effects=(MilitaryEffect(3),), chain_from="Walls"),
    card("Circus", 3, CardColor.RED, (4, 5, 6), cost=make_cost("stone stone stone ore", chain_from="Training Ground"), effects=(MilitaryEffect(3),), chain_from="Training Ground"),
    card("Arsenal", 3, CardColor.RED, (3, 4, 7), cost=make_cost("wood wood ore cloth"), effects=(MilitaryEffect(3),)),
    card("Siege Workshop", 3, CardColor.RED, (3, 5), cost=make_cost("clay clay clay wood", chain_from="Laboratory"), effects=(MilitaryEffect(3),), chain_from="Laboratory"),
    card("Apothecary", 1, CardColor.GREEN, (3, 5), cost=make_cost("cloth"), effects=(ScienceEffect(ScienceSymbol.COMPASS),)),
    card("Workshop", 1, CardColor.GREEN, (3, 7), cost=make_cost("glass"), effects=(ScienceEffect(ScienceSymbol.GEAR),)),
    card("Scriptorium", 1, CardColor.GREEN, (3, 4), cost=make_cost("papyrus"), effects=(ScienceEffect(ScienceSymbol.TABLET),)),
    card(
        "Dispensary",
        2,
        CardColor.GREEN,
        (3, 4),
        cost=make_cost("ore ore glass", chain_from="Apothecary"),
        effects=(ScienceEffect(ScienceSymbol.COMPASS),),
        chain_from="Apothecary",
    ),
    card(
        "Laboratory",
        2,
        CardColor.GREEN,
        (3, 5),
        cost=make_cost("clay clay papyrus", chain_from="Workshop"),
        effects=(ScienceEffect(ScienceSymbol.GEAR),),
        chain_from="Workshop",
    ),
    card(
        "Library",
        2,
        CardColor.GREEN,
        (3, 6),
        cost=make_cost("stone stone cloth", chain_from="Scriptorium"),
        effects=(ScienceEffect(ScienceSymbol.TABLET),),
        chain_from="Scriptorium",
    ),
    card("School", 2, CardColor.GREEN, (3, 7), cost=make_cost("wood papyrus"), effects=(ScienceEffect(ScienceSymbol.TABLET),)),
    card("Lodge", 3, CardColor.GREEN, (3, 6), cost=make_cost("clay clay papyrus cloth", chain_from="Dispensary"), effects=(ScienceEffect(ScienceSymbol.COMPASS),), chain_from="Dispensary"),
    card("Observatory", 3, CardColor.GREEN, (3, 7), cost=make_cost("ore ore glass cloth", chain_from="Laboratory"), effects=(ScienceEffect(ScienceSymbol.GEAR),), chain_from="Laboratory"),
    card("University", 3, CardColor.GREEN, (3, 4), cost=make_cost("wood wood papyrus glass", chain_from="Library"), effects=(ScienceEffect(ScienceSymbol.TABLET),), chain_from="Library"),
    card("Academy", 3, CardColor.GREEN, (3, 7), cost=make_cost("stone stone stone glass", chain_from="School"), effects=(ScienceEffect(ScienceSymbol.COMPASS),), chain_from="School"),
    card("Study", 3, CardColor.GREEN, (3, 5), cost=make_cost("wood papyrus cloth", chain_from="School"), effects=(ScienceEffect(ScienceSymbol.GEAR),), chain_from="School"),
    card("Workers Guild", 3, CardColor.PURPLE, (), cost=make_cost("ore ore stone clay"), effects=(PointsPerCardsEffect((CardColor.BROWN,), Scope.NEIGHBORS, 1),)),
    card("Craftsmens Guild", 3, CardColor.PURPLE, (), cost=make_cost("ore ore stone stone"), effects=(PointsPerCardsEffect((CardColor.GRAY,), Scope.NEIGHBORS, 2),)),
    card("Traders Guild", 3, CardColor.PURPLE, (), cost=make_cost("glass cloth papyrus"), effects=(PointsPerCardsEffect((CardColor.YELLOW,), Scope.NEIGHBORS, 1),)),
    card("Philosophers Guild", 3, CardColor.PURPLE, (), cost=make_cost("clay clay papyrus cloth"), effects=(PointsPerCardsEffect((CardColor.GREEN,), Scope.NEIGHBORS, 1),)),
    card("Spies Guild", 3, CardColor.PURPLE, (), cost=make_cost("clay clay glass"), effects=(PointsPerCardsEffect((CardColor.RED,), Scope.NEIGHBORS, 1),)),
    card("Strategists Guild", 3, CardColor.PURPLE, (), cost=make_cost("ore ore stone cloth"), effects=(PointsPerDefeatTokenEffect(Scope.NEIGHBORS, 1),)),
    card("Scientists Guild", 3, CardColor.PURPLE, (), cost=make_cost("wood wood ore ore cloth"), effects=(ScienceChoiceEffect(1),)),
    card(
        "Shipowners Guild",
        3,
        CardColor.PURPLE,
        (),
        cost=make_cost("wood wood wood glass papyrus"),
        effects=(PointsPerCardsEffect((CardColor.BROWN, CardColor.GRAY, CardColor.PURPLE), Scope.SELF, 1),),
    ),
    card("Magistrates Guild", 3, CardColor.PURPLE, (), cost=make_cost("wood wood wood stone cloth"), effects=(PointsPerCardsEffect((CardColor.BLUE,), Scope.NEIGHBORS, 1),)),
    card("Builders Guild", 3, CardColor.PURPLE, (), cost=make_cost("stone stone stone clay clay glass"), effects=(PointsPerStagesEffect(Scope.SELF_AND_NEIGHBORS, 1),)),
)


GUILD_NAMES = {
    "Workers Guild",
    "Craftsmens Guild",
    "Traders Guild",
    "Philosophers Guild",
    "Spies Guild",
    "Strategists Guild",
    "Scientists Guild",
    "Shipowners Guild",
    "Magistrates Guild",
    "Builders Guild",
}


WONDER_BOARDS: tuple[WonderBoardTemplate, ...] = (
    WonderBoardTemplate(
        name="Rhodes",
        side=WonderSide.DAY,
        starting_resource=Resource.ORE,
        stages=(
            stage("Rhodes A-1", "wood wood", VictoryPointsEffect(3)),
            stage("Rhodes A-2", "clay clay clay", MilitaryEffect(2)),
            stage("Rhodes A-3", "ore ore ore ore", VictoryPointsEffect(7)),
        ),
    ),
    WonderBoardTemplate(
        name="Alexandria",
        side=WonderSide.DAY,
        starting_resource=Resource.GLASS,
        stages=(
            stage("Alexandria A-1", "stone stone", VictoryPointsEffect(3)),
            stage(
                "Alexandria A-2",
                "ore ore",
                choice_resources(Resource.STONE, Resource.CLAY, Resource.WOOD, Resource.ORE, tradeable=False),
            ),
            stage("Alexandria A-3", "glass glass", VictoryPointsEffect(7)),
        ),
    ),
    WonderBoardTemplate(
        name="Ephesus",
        side=WonderSide.DAY,
        starting_resource=Resource.PAPYRUS,
        stages=(
            stage("Ephesus A-1", "stone stone", VictoryPointsEffect(3)),
            stage("Ephesus A-2", "wood wood", CoinsEffect(9)),
            stage("Ephesus A-3", "papyrus papyrus", VictoryPointsEffect(7)),
        ),
    ),
    WonderBoardTemplate(
        name="Babylon",
        side=WonderSide.DAY,
        starting_resource=Resource.WOOD,
        stages=(
            stage("Babylon A-1", "clay clay", VictoryPointsEffect(3)),
            stage("Babylon A-2", "wood wood wood", ScienceChoiceEffect(1)),
            stage("Babylon A-3", "clay clay clay clay", VictoryPointsEffect(7)),
        ),
    ),
    WonderBoardTemplate(
        name="Olympia",
        side=WonderSide.DAY,
        starting_resource=Resource.CLAY,
        stages=(
            stage("Olympia A-1", "wood wood", VictoryPointsEffect(3)),
            stage("Olympia A-2", "stone stone", AbilityEffect(SpecialAbility.FREE_ONE_CARD_PER_AGE)),
            stage("Olympia A-3", "ore ore", VictoryPointsEffect(7)),
        ),
    ),
    WonderBoardTemplate(
        name="Halikarnassos",
        side=WonderSide.DAY,
        starting_resource=Resource.CLOTH,
        stages=(
            stage("Halikarnassos A-1", "clay clay", VictoryPointsEffect(3)),
            stage("Halikarnassos A-2", "ore ore ore", AbilityEffect(SpecialAbility.BUILD_FROM_DISCARD)),
            stage("Halikarnassos A-3", "cloth cloth", VictoryPointsEffect(7)),
        ),
    ),
    WonderBoardTemplate(
        name="Giza",
        side=WonderSide.DAY,
        starting_resource=Resource.STONE,
        stages=(
            stage("Giza A-1", "stone stone", VictoryPointsEffect(3)),
            stage("Giza A-2", "wood wood wood", VictoryPointsEffect(5)),
            stage("Giza A-3", "stone stone stone stone", VictoryPointsEffect(7)),
        ),
    ),
    WonderBoardTemplate(
        name="Rhodes",
        side=WonderSide.NIGHT,
        starting_resource=Resource.ORE,
        stages=(
            stage("Rhodes B-1", "stone stone stone", CoinsEffect(3), MilitaryEffect(1), VictoryPointsEffect(3)),
            stage("Rhodes B-2", "ore ore ore ore", CoinsEffect(4), MilitaryEffect(1), VictoryPointsEffect(4)),
        ),
    ),
    WonderBoardTemplate(
        name="Alexandria",
        side=WonderSide.NIGHT,
        starting_resource=Resource.GLASS,
        stages=(
            stage("Alexandria B-1", "clay clay", choice_resources(Resource.STONE, Resource.CLAY, Resource.WOOD, Resource.ORE, tradeable=False)),
            stage("Alexandria B-2", "wood wood", choice_resources(Resource.GLASS, Resource.CLOTH, Resource.PAPYRUS, tradeable=False)),
            stage("Alexandria B-3", "stone stone stone", VictoryPointsEffect(7)),
        ),
    ),
    WonderBoardTemplate(
        name="Ephesus",
        side=WonderSide.NIGHT,
        starting_resource=Resource.PAPYRUS,
        stages=(
            stage("Ephesus B-1", "stone stone", CoinsEffect(4), VictoryPointsEffect(2)),
            stage("Ephesus B-2", "wood wood", CoinsEffect(4), VictoryPointsEffect(3)),
            stage("Ephesus B-3", "glass papyrus cloth", CoinsEffect(4), VictoryPointsEffect(5)),
        ),
    ),
    WonderBoardTemplate(
        name="Babylon",
        side=WonderSide.NIGHT,
        starting_resource=Resource.WOOD,
        stages=(
            stage("Babylon B-1", "clay cloth", VictoryPointsEffect(3)),
            stage("Babylon B-2", "wood wood glass", AbilityEffect(SpecialAbility.PLAY_LAST_CARD)),
            stage("Babylon B-3", "clay clay clay papyrus", ScienceChoiceEffect(1)),
        ),
    ),
    WonderBoardTemplate(
        name="Olympia",
        side=WonderSide.NIGHT,
        starting_resource=Resource.CLAY,
        stages=(
            stage("Olympia B-1", "wood wood", TradeDiscountEffect(TradeSide.BOTH, RAW_RESOURCES, 1)),
            stage("Olympia B-2", "stone stone", VictoryPointsEffect(5)),
            stage("Olympia B-3", "cloth cloth", AbilityEffect(SpecialAbility.COPY_GUILD)),
        ),
    ),
    WonderBoardTemplate(
        name="Halikarnassos",
        side=WonderSide.NIGHT,
        starting_resource=Resource.CLOTH,
        stages=(
            stage("Halikarnassos B-1", "ore ore", AbilityEffect(SpecialAbility.BUILD_FROM_DISCARD), VictoryPointsEffect(2)),
            stage("Halikarnassos B-2", "clay clay clay", AbilityEffect(SpecialAbility.BUILD_FROM_DISCARD), VictoryPointsEffect(1)),
            stage("Halikarnassos B-3", "glass papyrus cloth", AbilityEffect(SpecialAbility.BUILD_FROM_DISCARD)),
        ),
    ),
    WonderBoardTemplate(
        name="Giza",
        side=WonderSide.NIGHT,
        starting_resource=Resource.STONE,
        stages=(
            stage("Giza B-1", "wood wood", VictoryPointsEffect(3)),
            stage("Giza B-2", "stone stone stone", VictoryPointsEffect(5)),
            stage("Giza B-3", "clay clay clay", VictoryPointsEffect(5)),
            stage("Giza B-4", "stone stone stone stone papyrus", VictoryPointsEffect(7)),
        ),
    ),
)


def age_cards(age: int) -> list[CardTemplate]:
    return [card_template for card_template in CARD_TEMPLATES if card_template.age == age and card_template.name not in GUILD_NAMES]


def guild_cards() -> list[CardTemplate]:
    return [card_template for card_template in CARD_TEMPLATES if card_template.name in GUILD_NAMES]


def build_age_deck(age: int, player_count: int) -> list[CardTemplate]:
    cards: list[CardTemplate] = []
    for card_template in age_cards(age):
        copies = sum(1 for marker in card_template.min_players if player_count >= marker)
        cards.extend(card_template for _ in range(copies))
    return cards


def wonder_boards_for_mode(mode: str) -> list[WonderBoardTemplate]:
    if mode == "day":
        return [board for board in WONDER_BOARDS if board.side == WonderSide.DAY]
    if mode == "night":
        return [board for board in WONDER_BOARDS if board.side == WonderSide.NIGHT]
    return list(WONDER_BOARDS)
