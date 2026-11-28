"""Play seeded evaluation games and collect one flat record per game.

The harness drives the engine through :func:`seven_wonders_rl.pipeline.step`,
so evaluated agents face exactly the environment used for training: fixed
seat, greedy rule-bot opponents, engine-resolved sub-decisions.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from seven_wonders_engine.engine import SevenWondersGame
from seven_wonders_rl import step

from .policies import Policy

SCORE_CATEGORIES = (
    "military",
    "treasury",
    "wonders",
    "civilian",
    "commercial",
    "guilds",
    "science",
)


@dataclass
class GameRecord:
    """Outcome of one evaluation game from the agent's point of view."""

    game_seed: int
    player_count: int
    agent_seat: int
    won: bool
    rank: int                    # 1 = first place (engine tie-break: coins)
    agent_total: int
    best_opponent_total: int
    margin: int                  # agent_total - best_opponent_total
    breakdown: dict[str, int] = field(default_factory=dict)
    totals: tuple[int, ...] = ()


def play_game(
    policy: Policy,
    *,
    game_seed: int,
    player_count: int = 3,
    agent_seat: int = 0,
    wonder_mode: str = "random",
) -> GameRecord:
    players = [(f"Seat {i}", i != agent_seat) for i in range(player_count)]
    game = SevenWondersGame(players, wonder_mode=wonder_mode, seed=game_seed)
    while not game.game_over:
        action = policy.select_action(game, agent_seat)
        step(game, agent_seat, action)

    totals = tuple(game.score_breakdown(i).total for i in range(player_count))
    ranking = game.ranking()
    rank = next(
        position
        for position, (player, _) in enumerate(ranking, start=1)
        if player is game.players[agent_seat]
    )
    breakdown = game.score_breakdown(agent_seat)
    opponent_totals = [t for i, t in enumerate(totals) if i != agent_seat]
    return GameRecord(
        game_seed=game_seed,
        player_count=player_count,
        agent_seat=agent_seat,
        won=ranking[0][0] is game.players[agent_seat],
        rank=rank,
        agent_total=totals[agent_seat],
        best_opponent_total=max(opponent_totals),
        margin=totals[agent_seat] - max(opponent_totals),
        breakdown={name: getattr(breakdown, name) for name in SCORE_CATEGORIES},
        totals=totals,
    )


def evaluate_policy(
    policy: Policy,
    *,
    games: int,
    base_seed: int = 0,
    player_count: int = 3,
    agent_seat: int = 0,
    wonder_mode: str = "random",
) -> list[GameRecord]:
    """Play ``games`` games with seeds ``base_seed .. base_seed + games - 1``.

    Fixed seed enumeration makes every table reproducible and lets two
    policies be compared on the exact same set of deals (paired evaluation).
    """
    return [
        play_game(
            policy,
            game_seed=base_seed + offset,
            player_count=player_count,
            agent_seat=agent_seat,
            wonder_mode=wonder_mode,
        )
        for offset in range(games)
    ]
