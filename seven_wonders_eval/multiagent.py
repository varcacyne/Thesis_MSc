"""Multi-seat evaluation: several learned agents in the same game.

The single-agent harness (:mod:`seven_wonders_eval.harness`) seats exactly one
learned policy and fills the table with rule bots, which is the setting the
thesis trains in. This module answers the complementary questions:

* how does one agent scale as the table grows from 3 to 7 players, and
* what happens when two *different* learned agents meet at the same table.

The second question matters because every win rate elsewhere in this work is
measured against rule bots only. A flat agent and a hierarchical agent that
both beat the bots have still never played each other, and the whole-table
score is zero-sum in rank, so a direct meeting is the only way to order them
without going through a shared opponent.

Nothing here touches the single-agent path, so the numbers it produced are
unaffected.
"""

from __future__ import annotations

from dataclasses import dataclass

from seven_wonders_engine.cli import choose_bot_discard_build, choose_bot_move
from seven_wonders_engine.engine import SevenWondersGame
from seven_wonders_rl.action_space import ActionSpace

from .harness import SCORE_CATEGORIES

_ACTIONS = ActionSpace()


@dataclass
class SeatRecord:
    """One seat's outcome in one game."""

    game_seed: int
    player_count: int
    seat: int
    label: str
    won: bool
    rank: int
    total: int
    best_other_total: int
    margin: int
    breakdown: dict


def play_multiagent_game(
    policies: dict[int, object],
    *,
    game_seed: int,
    player_count: int,
    wonder_mode: str = "random",
) -> list[SeatRecord]:
    """Play one game with a learned policy at each seat in ``policies``.

    Seats absent from ``policies`` are driven by the rule bot. Every seat is
    scored, so a single game yields one record per learned agent and the
    records of two agents in the same game are automatically paired.
    """
    if not policies:
        raise ValueError("at least one learned seat is required")
    if max(policies) >= player_count:
        raise ValueError(f"seat {max(policies)} is outside a {player_count}-player game")

    players = [(f"Seat {i}", i not in policies) for i in range(player_count)]
    game = SevenWondersGame(players, wonder_mode=wonder_mode, seed=game_seed)

    while not game.game_over:
        actions = []
        for seat in range(player_count):
            if seat in policies:
                index = policies[seat].select_action(game, seat)
                actions.append(_ACTIONS.decode(game, seat, int(index)))
            else:
                move = choose_bot_move(game, seat, game.legal_moves(seat), "opponent turn")
                if move is None:
                    raise RuntimeError(f"rule bot returned no move for seat {seat}")
                actions.append(move)
        # The bot selectors resolve the sub-decisions (seventh card, build from
        # discard) for every seat, exactly as in the single-agent harness.
        game.resolve_round(actions, move_selector=choose_bot_move,
                           discard_selector=choose_bot_discard_build)

    totals = tuple(game.score_breakdown(i).total for i in range(player_count))
    ranking = game.ranking()

    records = []
    for seat, policy in sorted(policies.items()):
        rank = next(position for position, (player, _) in enumerate(ranking, start=1)
                    if player is game.players[seat])
        others = [t for i, t in enumerate(totals) if i != seat]
        breakdown = game.score_breakdown(seat)
        records.append(SeatRecord(
            game_seed=game_seed,
            player_count=player_count,
            seat=seat,
            label=getattr(policy, "name", f"seat{seat}"),
            won=ranking[0][0] is game.players[seat],
            rank=rank,
            total=totals[seat],
            best_other_total=max(others),
            margin=totals[seat] - max(others),
            breakdown={n: getattr(breakdown, n) for n in SCORE_CATEGORIES},
        ))
    return records


def evaluate_multiagent(
    policies: dict[int, object],
    *,
    games: int,
    base_seed: int = 0,
    player_count: int = 3,
    wonder_mode: str = "random",
) -> list[SeatRecord]:
    """Play ``games`` seeded games and return every learned seat's records."""
    out: list[SeatRecord] = []
    for offset in range(games):
        out.extend(play_multiagent_game(
            policies, game_seed=base_seed + offset,
            player_count=player_count, wonder_mode=wonder_mode))
    return out
