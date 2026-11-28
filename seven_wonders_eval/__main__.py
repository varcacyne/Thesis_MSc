"""CLI: evaluate a policy over N seeded games and write CSV + markdown tables.

Examples:
    python -m seven_wonders_eval --policy random --games 500 --seed 0
    python -m seven_wonders_eval --policy greedy --games 500 --seed 0
    python -m seven_wonders_eval --policy sb3:runs/flat_conv_seed0/best_model.zip --games 300 --seed 1000000
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from .harness import evaluate_policy
from .metrics import aggregate
from .policies import resolve_policy
from .report import records_to_csv, summary_to_csv, summary_to_markdown


def main() -> None:
    parser = argparse.ArgumentParser(description="Seven Wonders policy evaluation harness.")
    parser.add_argument("--policy", required=True, help="random | greedy | sb3:<model.zip>")
    parser.add_argument("--games", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0, help="base seed; game i uses seed+i")
    parser.add_argument("--players", type=int, default=3)
    parser.add_argument("--agent-seat", type=int, default=0)
    parser.add_argument("--wonders", choices=("random", "day", "night"), default="random")
    parser.add_argument("--out-dir", default=None, help="default: runs/eval/<policy>")
    args = parser.parse_args()

    policy = resolve_policy(args.policy, seed=args.seed)
    label = policy.name
    out_dir = Path(args.out_dir) if args.out_dir else Path("runs") / "eval" / label.replace(":", "_").replace("/", "_")

    started = time.perf_counter()
    records = evaluate_policy(
        policy,
        games=args.games,
        base_seed=args.seed,
        player_count=args.players,
        agent_seat=args.agent_seat,
        wonder_mode=args.wonders,
    )
    elapsed = time.perf_counter() - started
    summaries = aggregate(records)

    records_to_csv(records, out_dir / "games.csv")
    summary_to_csv(summaries, out_dir / "summary.csv", label)
    markdown = summary_to_markdown(summaries, label, args.games)
    (out_dir / "summary.md").write_text(markdown + "\n", encoding="utf-8")

    print(markdown)
    print(f"\n{args.games} games in {elapsed:.1f}s ({args.games / elapsed:.1f} games/s)")
    print(f"written: {out_dir / 'games.csv'}, summary.csv, summary.md")


if __name__ == "__main__":
    main()
