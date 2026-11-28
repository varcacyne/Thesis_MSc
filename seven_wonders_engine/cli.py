from __future__ import annotations

import argparse
from .engine import DiscardSelector, MoveSelector, SevenWondersGame
from .models import ActionType, CardColor, MoveCandidate, SpecialAbility


def clear_screen() -> None:
    print("\033c", end="")


def card_summary(card) -> str:
    return f"{card.name} [{card.color.value}]"


def effect_value(card, game: SevenWondersGame, player_index: int) -> float:
    score = 0.0
    for effect in card.effects:
        score += effect.immediate_coins(player_index, game) * 0.35
        score += effect.endgame_points(player_index, game)
        score += len(effect.science_symbols()) * 3.0
        score += effect.science_choices() * 4.0
        score += effect.shields() * (1.6 if game.age == 1 else 2.2 if game.age == 2 else 1.4)
        for ability in effect.abilities():
            if ability == SpecialAbility.BUILD_FROM_DISCARD:
                score += 4.5
            elif ability == SpecialAbility.PLAY_LAST_CARD:
                score += 5.0
            elif ability == SpecialAbility.FREE_ONE_CARD_PER_AGE:
                score += 4.0
            elif ability == SpecialAbility.COPY_GUILD:
                score += 5.0
        if card.color == CardColor.BROWN:
            score += 2.5 if game.age == 1 else 1.5
        elif card.color == CardColor.GRAY:
            score += 2.3 if game.age <= 2 else 1.2
        elif card.color == CardColor.YELLOW:
            score += 1.2
        elif card.color == CardColor.PURPLE:
            score += 3.5
    if card.chain_from:
        score += 0.4
    return score


def move_value(game: SevenWondersGame, player_index: int, move: MoveCandidate) -> float:
    if move.action_type == ActionType.DISCARD:
        return 1.2 + (0.4 if game.players[player_index].coins < 3 else 0.0)
    if move.action_type == ActionType.BUILD_CARD:
        return effect_value(move.card, game, player_index) - move.payment.total_cost * 0.7 + (1.0 if move.payment.free_reason else 0.0)
    stage = game.players[player_index].next_wonder_stage()
    if stage is None:
        return -999.0
    stage_proxy = type("StageProxy", (), {"effects": stage.effects})()
    stage_score = 0.0
    for effect in stage_proxy.effects:
        stage_score += effect.immediate_coins(player_index, game) * 0.35
        stage_score += effect.endgame_points(player_index, game)
        stage_score += len(effect.science_symbols()) * 3.0
        stage_score += effect.science_choices() * 4.0
        stage_score += effect.shields() * (1.4 if game.age < 3 else 1.0)
        for ability in effect.abilities():
            if ability == SpecialAbility.BUILD_FROM_DISCARD:
                stage_score += 4.5
            elif ability == SpecialAbility.PLAY_LAST_CARD:
                stage_score += 5.0
            elif ability == SpecialAbility.FREE_ONE_CARD_PER_AGE:
                stage_score += 4.0
            elif ability == SpecialAbility.COPY_GUILD:
                stage_score += 5.0
    return stage_score - move.payment.total_cost * 0.5


def choose_bot_move(game: SevenWondersGame, player_index: int, moves: list[MoveCandidate], reason: str) -> MoveCandidate | None:
    if not moves:
        return None
    ranked = sorted(moves, key=lambda move: (move_value(game, player_index, move), -move.card_index), reverse=True)
    return ranked[0]


def choose_bot_discard_build(game: SevenWondersGame, player_index: int, cards: list, reason: str):
    if not cards:
        return None
    ranked = sorted(cards, key=lambda card: effect_value(card, game, player_index), reverse=True)
    return ranked[0]


def prompt_choice(prompt: str, upper_bound: int) -> int:
    while True:
        raw = input(prompt).strip()
        if raw.isdigit():
            value = int(raw)
            if 1 <= value <= upper_bound:
                return value
        print(f"Enter a number between 1 and {upper_bound}.")


def human_move_selector(game: SevenWondersGame, player_index: int, moves: list[MoveCandidate], reason: str) -> MoveCandidate | None:
    player = game.players[player_index]
    clear_screen()
    print(game.game_state_text())
    print()
    print(f"{player.name} - {reason}")
    print(f"Wonder: {player.wonder.name} ({player.wonder.side.value}) | Coins: {player.coins}")
    print()
    print("Hand:")
    for index, card in enumerate(player.hand, start=1):
        print(f"  {index}. {card_summary(card)}")
    print()
    print("Moves:")
    for index, move in enumerate(moves, start=1):
        print(f"  {index}. {move.describe()}")
    print()
    choice = prompt_choice("Choose move: ", len(moves))
    return moves[choice - 1]


def human_discard_selector(game: SevenWondersGame, player_index: int, cards: list, reason: str):
    player = game.players[player_index]
    clear_screen()
    print(game.game_state_text())
    print()
    print(f"{player.name} - {reason}")
    print()
    for index, card in enumerate(cards, start=1):
        print(f"  {index}. {card_summary(card)}")
    print(f"  {len(cards) + 1}. Skip")
    print()
    choice = prompt_choice("Choose discarded card: ", len(cards) + 1)
    if choice == len(cards) + 1:
        return None
    return cards[choice - 1]


def choose_player_move(game: SevenWondersGame, player_index: int, human_selector: MoveSelector) -> MoveCandidate:
    player = game.players[player_index]
    moves = game.legal_moves(player_index)
    selector = choose_bot_move if player.is_bot else human_selector
    chosen = selector(game, player_index, moves, "Choose a card to play")
    if chosen is None:
        raise RuntimeError(f"No move selected for {player.name}.")
    return chosen


def run_game(game: SevenWondersGame, *, autoplay: bool = False) -> None:
    move_selector: MoveSelector = choose_bot_move if autoplay else human_move_selector
    discard_selector: DiscardSelector = choose_bot_discard_build if autoplay else human_discard_selector

    while not game.game_over:
        actions = [choose_player_move(game, index, move_selector) for index in range(game.player_count)]
        clear_screen()
        print(game.game_state_text())
        print()
        for player, action in zip(game.players, actions):
            print(f"{player.name}: {action.describe()}")
        if not autoplay:
            input("\nPress Enter to resolve the round...")
        game.resolve_round(actions, move_selector=move_selector, discard_selector=discard_selector)

    clear_screen()
    print("Final ranking\n")
    for place, (player, score) in enumerate(game.ranking(), start=1):
        print(
            f"{place}. {player.name:<12} total={score.total:<2} "
            f"mil={score.military} treasury={score.treasury} wonder={score.wonders} "
            f"blue={score.civilian} yellow={score.commercial} guild={score.guilds} science={score.science}"
        )


def build_players(player_count: int, human_count: int, names: list[str] | None) -> list[tuple[str, bool]]:
    players: list[tuple[str, bool]] = []
    provided = names or []
    for index in range(player_count):
        if index < len(provided):
            name = provided[index]
        elif index < human_count:
            name = input(f"Name for player {index + 1}: ").strip() or f"Player {index + 1}"
        else:
            name = f"Bot {index - human_count + 1}"
        players.append((name, index >= human_count))
    return players


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Play Seven Wonders in the terminal.")
    parser.add_argument("--players", type=int, help="Number of seats (3-7).")
    parser.add_argument("--humans", type=int, help="Number of human players.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed.")
    parser.add_argument("--wonders", choices=("random", "day", "night"), default="random", help="Wonder side selection mode.")
    parser.add_argument("--names", type=str, default="", help="Comma-separated player names.")
    parser.add_argument("--autoplay", action="store_true", help="Let bots play every seat.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    player_count = args.players or int(input("Number of players (3-7): ").strip())
    human_count = 0 if args.autoplay else (args.humans if args.humans is not None else int(input("Number of human players: ").strip()))
    if not 3 <= player_count <= 7:
        raise SystemExit("Player count must be between 3 and 7.")
    if not 0 <= human_count <= player_count:
        raise SystemExit("Human count must be between 0 and player count.")
    names = [name.strip() for name in args.names.split(",") if name.strip()]
    players = build_players(player_count, human_count, names)
    game = SevenWondersGame(players, wonder_mode=args.wonders, seed=args.seed)
    run_game(game, autoplay=args.autoplay)


if __name__ == "__main__":
    main()
