from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from random import Random
from typing import Callable, Iterable

from .data import build_age_deck, guild_cards, wonder_boards_for_mode
from .models import (
    ActionType,
    CardColor,
    CardTemplate,
    MoveCandidate,
    PaymentPlan,
    PlayerState,
    ProductionSource,
    PurchasedResource,
    Resource,
    Scope,
    ScienceChoiceEffect,
    ScienceSymbol,
    SpecialAbility,
    TradeSide,
    WonderBoardTemplate,
)


MoveSelector = Callable[["SevenWondersGame", int, list[MoveCandidate], str], MoveCandidate | None]
DiscardSelector = Callable[["SevenWondersGame", int, list[CardTemplate], str], CardTemplate | None]


@dataclass
class ScoreBreakdown:
    military: int
    treasury: int
    wonders: int
    civilian: int
    commercial: int
    guilds: int
    science: int

    @property
    def total(self) -> int:
        return self.military + self.treasury + self.wonders + self.civilian + self.commercial + self.guilds + self.science


class SevenWondersGame:
    def __init__(
        self,
        players: list[tuple[str, bool]],
        *,
        wonder_mode: str = "random",
        seed: int | None = None,
    ) -> None:
        if not 3 <= len(players) <= 7:
            raise ValueError("Seven Wonders requires between 3 and 7 players.")
        self.rng = Random(seed)
        self.player_count = len(players)
        self.players = self._build_players(players, wonder_mode)
        self.age = 1
        self.turn_in_age = 1
        self.discard_pile: list[CardTemplate] = []
        self.game_over = False
        self._deal_age_hands()

    def _build_players(self, players: list[tuple[str, bool]], wonder_mode: str) -> list[PlayerState]:
        wonder_pool = wonder_boards_for_mode(wonder_mode)
        if wonder_mode == "random":
            selected_names = self.rng.sample(sorted({board.name for board in wonder_pool}), len(players))
            selected_boards: list[WonderBoardTemplate] = []
            for wonder_name in selected_names:
                variants = [board for board in wonder_pool if board.name == wonder_name]
                selected_boards.append(self.rng.choice(variants))
        else:
            selected_boards = self.rng.sample(wonder_pool, len(players))
        return [PlayerState(name=name, is_bot=is_bot, wonder=board) for (name, is_bot), board in zip(players, selected_boards)]

    def _deal_age_hands(self) -> None:
        deck = build_age_deck(self.age, self.player_count)
        if self.age == 3:
            guild_pool = guild_cards()
            self.rng.shuffle(guild_pool)
            deck.extend(guild_pool[: self.player_count + 2])
        target_size = self.player_count * 7
        if len(deck) != target_size:
            raise RuntimeError(
                f"Age {self.age} deck has {len(deck)} cards for {self.player_count} players; "
                f"expected exactly {target_size}. The card distribution data is inconsistent."
            )
        self.rng.shuffle(deck)
        for player_index, player in enumerate(self.players):
            start = player_index * 7
            player.hand = deck[start : start + 7]

    def left_index(self, player_index: int) -> int:
        return (player_index - 1) % self.player_count

    def right_index(self, player_index: int) -> int:
        return (player_index + 1) % self.player_count

    def count_cards_for_scope(self, player_index: int, scope: Scope, colors: Iterable[CardColor]) -> int:
        colors_set = set(colors)
        if scope == Scope.SELF:
            return sum(1 for card in self.players[player_index].built_cards if card.color in colors_set)
        if scope == Scope.NEIGHBORS:
            return sum(1 for neighbor in (self.left_index(player_index), self.right_index(player_index)) for card in self.players[neighbor].built_cards if card.color in colors_set)
        return sum(
            1
            for target_index in (player_index, self.left_index(player_index), self.right_index(player_index))
            for card in self.players[target_index].built_cards
            if card.color in colors_set
        )

    def count_stages_for_scope(self, player_index: int, scope: Scope) -> int:
        if scope == Scope.SELF:
            return self.players[player_index].built_stages
        if scope == Scope.NEIGHBORS:
            return self.players[self.left_index(player_index)].built_stages + self.players[self.right_index(player_index)].built_stages
        return (
            self.players[player_index].built_stages
            + self.players[self.left_index(player_index)].built_stages
            + self.players[self.right_index(player_index)].built_stages
        )

    def count_defeat_tokens_for_scope(self, player_index: int, scope: Scope) -> int:
        indexes: list[int]
        if scope == Scope.SELF:
            indexes = [player_index]
        elif scope == Scope.NEIGHBORS:
            indexes = [self.left_index(player_index), self.right_index(player_index)]
        else:
            indexes = [player_index, self.left_index(player_index), self.right_index(player_index)]
        return sum(sum(1 for token in self.players[index].military_tokens if token < 0) for index in indexes)

    def _source_lists(self, player_index: int) -> list[ProductionSource]:
        player = self.players[player_index]
        left = self.players[self.left_index(player_index)]
        right = self.players[self.right_index(player_index)]
        sources = list(player.production_sources(owner="self"))
        sources.extend(source for source in left.production_sources(owner="left") if source.tradeable)
        sources.extend(source for source in right.production_sources(owner="right") if source.tradeable)
        return sources

    def _enumerate_payment_plans(self, player_index: int, cost: Counter[Resource], bank_cost: int) -> list[PaymentPlan]:
        player = self.players[player_index]
        if player.coins < bank_cost:
            return []
        unmet = Counter(cost)
        sources = self._source_lists(player_index)
        results: dict[tuple, PaymentPlan] = {}

        def recurse(source_index: int, current_unmet: Counter[Resource], purchases: list[PurchasedResource]) -> None:
            if all(amount <= 0 for amount in current_unmet.values()):
                left_cost = sum(purchase.cost for purchase in purchases if purchase.side == TradeSide.LEFT)
                right_cost = sum(purchase.cost for purchase in purchases if purchase.side == TradeSide.RIGHT)
                payment = PaymentPlan(bank_cost=bank_cost, left_cost=left_cost, right_cost=right_cost, purchases=tuple(purchases))
                if payment.total_cost <= player.coins:
                    signature = (
                        payment.bank_cost,
                        payment.left_cost,
                        payment.right_cost,
                        tuple(sorted((purchase.side.value, purchase.resource.value, purchase.source_label, purchase.cost) for purchase in payment.purchases)),
                    )
                    results[signature] = payment
                return
            if source_index >= len(sources):
                return

            recurse(source_index + 1, current_unmet, purchases)
            source = sources[source_index]
            for resource in source.choices:
                if current_unmet[resource] <= 0:
                    continue
                current_unmet[resource] -= 1
                if source.owner == "self":
                    recurse(source_index + 1, current_unmet, purchases)
                else:
                    side = TradeSide.LEFT if source.owner == "left" else TradeSide.RIGHT
                    purchases.append(
                        PurchasedResource(
                            side=side,
                            resource=resource,
                            source_label=source.label,
                            cost=player.trade_cost(side, resource),
                        )
                    )
                    recurse(source_index + 1, current_unmet, purchases)
                    purchases.pop()
                current_unmet[resource] += 1

        recurse(0, unmet, [])
        return sorted(results.values(), key=lambda payment: (payment.total_cost, len(payment.purchases), payment.left_cost, payment.right_cost))

    def payment_options_for_card(self, player_index: int, card: CardTemplate) -> list[PaymentPlan]:
        player = self.players[player_index]
        if player.has_card(card.name):
            return []
        for chain_name in card.chain_sources():
            if player.has_card(chain_name):
                # A chain build is free with no opportunity cost, so it dominates
                # every other way of paying for this card.
                return [PaymentPlan(free_reason=f"chain from {chain_name}")]
        plans = self._enumerate_payment_plans(player_index, card.cost.as_counter(), card.cost.coins)
        card_is_free_anyway = bool(plans) and plans[0].total_cost == 0
        if (
            not card_is_free_anyway
            and SpecialAbility.FREE_ONE_CARD_PER_AGE in player.abilities()
            and self.age not in player.free_build_ages_used
        ):
            plans = [PaymentPlan(free_reason="Olympia A ability"), *plans]
        return plans

    def payment_options_for_stage(self, player_index: int) -> list[PaymentPlan]:
        player = self.players[player_index]
        stage = player.next_wonder_stage()
        if stage is None:
            return []
        return self._enumerate_payment_plans(player_index, stage.cost.as_counter(), stage.cost.coins)

    def legal_moves(self, player_index: int) -> list[MoveCandidate]:
        if self.game_over:
            return []
        player = self.players[player_index]
        moves: list[MoveCandidate] = []
        stage_number = player.built_stages + 1
        wonder_payment_options = self.payment_options_for_stage(player_index)
        for card_index, card in enumerate(player.hand):
            for payment in self.payment_options_for_card(player_index, card):
                moves.append(MoveCandidate(card_index=card_index, card=card, action_type=ActionType.BUILD_CARD, payment=payment))
            for payment in wonder_payment_options:
                moves.append(
                    MoveCandidate(
                        card_index=card_index,
                        card=card,
                        action_type=ActionType.BUILD_WONDER,
                        payment=payment,
                        stage_number=stage_number,
                    )
                )
            moves.append(MoveCandidate(card_index=card_index, card=card, action_type=ActionType.DISCARD, payment=PaymentPlan()))
        return moves

    def _move_signature(self, move: MoveCandidate) -> tuple:
        return (
            move.card_index,
            move.card.name,
            move.action_type.value,
            move.stage_number,
            move.payment.bank_cost,
            move.payment.left_cost,
            move.payment.right_cost,
            move.payment.free_reason,
            tuple((purchase.side.value, purchase.resource.value, purchase.source_label, purchase.cost) for purchase in move.payment.purchases),
        )

    def _validate_actions(self, actions: list[MoveCandidate]) -> None:
        if len(actions) != self.player_count:
            raise ValueError("Exactly one action per player is required.")
        for player_index, action in enumerate(actions):
            legal = {self._move_signature(move) for move in self.legal_moves(player_index)}
            if self._move_signature(action) not in legal:
                raise ValueError(f"Illegal action for player {self.players[player_index].name}: {action.describe()}")

    def _apply_payment(self, player_index: int, payment: PaymentPlan) -> None:
        player = self.players[player_index]
        player.coins -= payment.total_cost
        if payment.left_cost:
            self.players[self.left_index(player_index)].coins += payment.left_cost
        if payment.right_cost:
            self.players[self.right_index(player_index)].coins += payment.right_cost

    def _apply_immediate_effects(self, player_index: int, card_or_stage: CardTemplate | WonderBoardTemplate | object) -> None:
        effects = getattr(card_or_stage, "effects", ())
        for effect in effects:
            gained = effect.immediate_coins(player_index, self)
            if gained:
                self.players[player_index].coins += gained

    def _resolve_discard_build(self, player_index: int, selector: DiscardSelector | None) -> None:
        player = self.players[player_index]
        valid_cards = [card for card in self.discard_pile if not player.has_card(card.name)]
        if not valid_cards or selector is None:
            return
        chosen = selector(self, player_index, valid_cards, "Build one discarded card for free")
        if chosen is None or chosen not in valid_cards:
            return
        self.discard_pile.remove(chosen)
        player.built_cards.append(chosen)
        self._apply_immediate_effects(player_index, chosen)

    def _resolve_standard_round(
        self,
        actions: list[MoveCandidate],
        *,
        discard_selector: DiscardSelector | None,
    ) -> None:
        self._validate_actions(actions)
        discard_additions: list[CardTemplate] = []
        built_cards: list[tuple[int, CardTemplate]] = []
        built_stages: list[int] = []
        remaining_hands: list[list[CardTemplate]] = []
        discard_build_triggers: list[int] = []

        for player_index, action in enumerate(actions):
            player = self.players[player_index]
            card = player.hand[action.card_index]
            if card.name != action.card.name:
                raise ValueError("The referenced card no longer matches the player's hand.")
            remaining_hand = player.hand[:action.card_index] + player.hand[action.card_index + 1 :]
            remaining_hands.append(remaining_hand)

            if action.action_type == ActionType.DISCARD:
                player.coins += 3
                discard_additions.append(card)
                continue

            self._apply_payment(player_index, action.payment)
            if action.action_type == ActionType.BUILD_CARD:
                if action.payment.free_reason == "Olympia A ability":
                    player.free_build_ages_used.add(self.age)
                built_cards.append((player_index, card))
                continue

            player.buried_cards.append(card)
            built_stages.append(player_index)

        self.discard_pile.extend(discard_additions)
        for player_index, card in built_cards:
            self.players[player_index].built_cards.append(card)
        for player_index in built_stages:
            player = self.players[player_index]
            stage = player.next_wonder_stage()
            if stage is None:
                continue
            player.built_stages += 1
            if any(
                ability == SpecialAbility.BUILD_FROM_DISCARD
                for effect in stage.effects
                for ability in effect.abilities()
            ):
                discard_build_triggers.append(player_index)

        for player_index, card in built_cards:
            self._apply_immediate_effects(player_index, card)
        for player_index in built_stages:
            self._apply_immediate_effects(player_index, self.players[player_index].built_stage_templates()[-1])

        for player_index in discard_build_triggers:
            self._resolve_discard_build(player_index, discard_selector)

        if self.turn_in_age < 6:
            if self.age in {1, 3}:
                new_hands = [remaining_hands[self.right_index(index)] for index in range(self.player_count)]
            else:
                new_hands = [remaining_hands[self.left_index(index)] for index in range(self.player_count)]
            for player, hand in zip(self.players, new_hands):
                player.hand = hand
            self.turn_in_age += 1
            return

        for player, hand in zip(self.players, remaining_hands):
            player.hand = hand

    def _resolve_last_card_phase(self, selector: MoveSelector | None, discard_selector: DiscardSelector | None) -> None:
        extra_actions: list[tuple[int, MoveCandidate]] = []
        for player_index, player in enumerate(self.players):
            if not player.hand:
                continue
            if SpecialAbility.PLAY_LAST_CARD not in player.abilities():
                self.discard_pile.extend(player.hand)
                player.hand = []
                continue
            moves = self.legal_moves(player_index)
            if selector is None:
                self.discard_pile.extend(player.hand)
                player.hand = []
                continue
            chosen = selector(self, player_index, moves, "Play your seventh card")
            if chosen is None:
                self.discard_pile.extend(player.hand)
                player.hand = []
                continue
            extra_actions.append((player_index, chosen))

        for player_index, action in extra_actions:
            player = self.players[player_index]
            legal = {self._move_signature(move) for move in self.legal_moves(player_index)}
            if self._move_signature(action) not in legal:
                raise ValueError("Illegal seventh-card action.")
            card = player.hand[action.card_index]
            player.hand = []
            if action.action_type == ActionType.DISCARD:
                player.coins += 3
                self.discard_pile.append(card)
                continue
            self._apply_payment(player_index, action.payment)
            if action.action_type == ActionType.BUILD_CARD:
                player.built_cards.append(card)
                self._apply_immediate_effects(player_index, card)
                continue
            player.buried_cards.append(card)
            stage = player.next_wonder_stage()
            if stage is None:
                continue
            player.built_stages += 1
            self._apply_immediate_effects(player_index, player.built_stage_templates()[-1])
            if any(
                ability == SpecialAbility.BUILD_FROM_DISCARD
                for effect in stage.effects
                for ability in effect.abilities()
            ):
                self._resolve_discard_build(player_index, discard_selector)

    def _resolve_conflicts(self) -> None:
        victory_value = {1: 1, 2: 3, 3: 5}[self.age]
        for player_index, player in enumerate(self.players):
            own_shields = player.shields()
            for neighbor_index in (self.left_index(player_index), self.right_index(player_index)):
                neighbor_shields = self.players[neighbor_index].shields()
                if own_shields > neighbor_shields:
                    player.military_tokens.append(victory_value)
                elif own_shields < neighbor_shields:
                    player.military_tokens.append(-1)

    def resolve_round(
        self,
        actions: list[MoveCandidate],
        *,
        move_selector: MoveSelector | None = None,
        discard_selector: DiscardSelector | None = None,
    ) -> None:
        if self.game_over:
            raise RuntimeError("The game is already over.")
        self._resolve_standard_round(actions, discard_selector=discard_selector)
        if self.turn_in_age < 6 or any(player.hand for player in self.players):
            if self.turn_in_age <= 6 and any(len(player.hand) > 1 for player in self.players):
                return
        if self.turn_in_age == 6:
            self._resolve_last_card_phase(move_selector, discard_selector)
            self._resolve_conflicts()
            if self.age == 3:
                self.game_over = True
                for player in self.players:
                    player.hand = []
                return
            self.age += 1
            self.turn_in_age = 1
            self._deal_age_hands()

    def best_science_score(self, player_index: int, *, extra_choices: int = 0) -> int:
        player = self.players[player_index]
        counts = Counter(player.science_symbols())
        choice_count = player.science_choice_count() + extra_choices
        symbols = [ScienceSymbol.TABLET, ScienceSymbol.COMPASS, ScienceSymbol.GEAR]
        best = 0

        def recurse(remaining: int) -> None:
            nonlocal best
            if remaining == 0:
                set_count = min(counts[symbol] for symbol in symbols)
                score = sum(counts[symbol] ** 2 for symbol in symbols) + 7 * set_count
                best = max(best, score)
                return
            for symbol in symbols:
                counts[symbol] += 1
                recurse(remaining - 1)
                counts[symbol] -= 1

        recurse(choice_count)
        return best

    def _copied_guild_points(self, player_index: int) -> int:
        player = self.players[player_index]
        if SpecialAbility.COPY_GUILD not in player.abilities():
            return 0
        neighbor_guilds = [
            guild
            for neighbor_index in (self.left_index(player_index), self.right_index(player_index))
            for guild in self.players[neighbor_index].built_cards
            if guild.color == CardColor.PURPLE
        ]
        best = 0
        base_science = self.best_science_score(player_index)
        for guild in neighbor_guilds:
            extra_points = 0
            for effect in guild.effects:
                extra_points += effect.endgame_points(player_index, self)
                if isinstance(effect, ScienceChoiceEffect):
                    extra_points += self.best_science_score(player_index, extra_choices=effect.count) - base_science
            best = max(best, extra_points)
        return best

    def score_breakdown(self, player_index: int) -> ScoreBreakdown:
        player = self.players[player_index]
        military = sum(player.military_tokens)
        treasury = player.coins // 3
        wonders = 0
        civilian = 0
        commercial = 0
        guilds = self._copied_guild_points(player_index)

        for stage in player.built_stage_templates():
            for effect in stage.effects:
                wonders += effect.endgame_points(player_index, self)
        for card in player.built_cards:
            for effect in card.effects:
                value = effect.endgame_points(player_index, self)
                if card.color == CardColor.BLUE:
                    civilian += value
                elif card.color == CardColor.YELLOW:
                    commercial += value
                elif card.color == CardColor.PURPLE:
                    guilds += value
        science = self.best_science_score(player_index)
        return ScoreBreakdown(
            military=military,
            treasury=treasury,
            wonders=wonders,
            civilian=civilian,
            commercial=commercial,
            guilds=guilds,
            science=science,
        )

    def ranking(self) -> list[tuple[PlayerState, ScoreBreakdown]]:
        ranked = [(player, self.score_breakdown(index)) for index, player in enumerate(self.players)]
        ranked.sort(key=lambda entry: (entry[1].total, entry[0].coins), reverse=True)
        return ranked

    def player_table_line(self, player_index: int) -> str:
        player = self.players[player_index]
        colors = player.color_counts()
        return (
            f"{player.name:<12} wonder={player.wonder.name}-{player.wonder.side.value[0].upper()} "
            f"coins={player.coins:<2} shields={player.shields():<2} stages={player.built_stages}/{len(player.wonder.stages)} "
            f"cards B{colors[CardColor.BROWN]} G{colors[CardColor.GRAY]} U{colors[CardColor.BLUE]} "
            f"Y{colors[CardColor.YELLOW]} R{colors[CardColor.RED]} S{colors[CardColor.GREEN]} P{colors[CardColor.PURPLE]}"
        )

    def game_state_text(self) -> str:
        lines = [f"Age {self.age}, turn {self.turn_in_age}", ""]
        lines.extend(self.player_table_line(index) for index in range(self.player_count))
        return "\n".join(lines)
