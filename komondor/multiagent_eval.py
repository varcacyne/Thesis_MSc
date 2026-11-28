"""Table-size scaling and head-to-head evaluation (driver for the thesis).

Two experiments, both using seven_wonders_eval.multiagent:

  scaling     one learned agent against N-1 rule bots, N = 3..7, per arm.
  head2head   a flat agent and a hierarchical agent at the same table with
              N-2 bots. Both seat orders are played and pooled, so no result
              depends on which seat an arm was given.
"""
from __future__ import annotations

import argparse, csv, statistics as st
from pathlib import Path

from seven_wonders_eval.multiagent import evaluate_multiagent
from seven_wonders_eval.policies import SB3ModelPolicy
from seven_wonders_hrl.goals import GOALS
from seven_wonders_hrl.policies import HierarchicalPolicy, WorkerPolicy


def flat_policy(seed: int):
    p = SB3ModelPolicy.from_zip(f"runs/flat_conv_seed{seed}/best_model.zip")
    p.name = "flat"
    return p


def hrl_policy(seed: int, k: int = 6):
    worker = WorkerPolicy.load(f"runs/hrl_postC_seed{seed}/worker_best.zip",
                               goals=GOALS, device="cpu")
    p = HierarchicalPolicy.load(f"runs/hrl_postC_seed{seed}/manager_best.zip",
                                worker, k=k, goals=GOALS)
    p.name = "hrl"
    return p


def summarise(records, label):
    v = [r for r in records if r.label == label]
    return (len(v),
            sum(r.won for r in v) / len(v),
            st.mean(r.rank for r in v),
            st.mean(r.margin for r in v))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("scaling", "head2head"), required=True)
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--base-seed", type=int, default=3_000_000)
    ap.add_argument("--out", default="studies/data/multiagent")
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    rows = []

    if args.mode == "scaling":
        for n in (3, 4, 5, 6, 7):
            for arm, build in (("flat", flat_policy), ("hrl", hrl_policy)):
                acc = []
                for seed in range(3):
                    acc += evaluate_multiagent({0: build(seed)}, games=args.games,
                                               base_seed=args.base_seed,
                                               player_count=n)
                cnt, win, rank, margin = summarise(acc, arm)
                rows.append(dict(experiment="scaling", players=n, arm=arm,
                                 games=cnt, win_rate=round(win, 4),
                                 mean_rank=round(rank, 3), mean_margin=round(margin, 2),
                                 chance=round(1 / n, 4)))
                print(f"  {n}p {arm:<5} win {win:.3f}  rank {rank:.2f}/{n}  "
                      f"margin {margin:+.2f}  (chance {1/n:.3f})", flush=True)
    else:
        for n in (3, 7):
            acc = []
            for seed in range(3):
                # Both seat orders, pooled: removes any positional advantage.
                acc += evaluate_multiagent({0: flat_policy(seed), 1: hrl_policy(seed)},
                                           games=args.games // 2,
                                           base_seed=args.base_seed, player_count=n)
                acc += evaluate_multiagent({1: flat_policy(seed), 0: hrl_policy(seed)},
                                           games=args.games // 2,
                                           base_seed=args.base_seed + 500_000,
                                           player_count=n)
            for arm in ("flat", "hrl"):
                cnt, win, rank, margin = summarise(acc, arm)
                rows.append(dict(experiment="head2head", players=n, arm=arm,
                                 games=cnt, win_rate=round(win, 4),
                                 mean_rank=round(rank, 3), mean_margin=round(margin, 2),
                                 chance=round(1 / n, 4)))
                print(f"  {n}p head-to-head {arm:<5} win {win:.3f}  rank {rank:.2f}/{n}  "
                      f"margin {margin:+.2f}", flush=True)
            # who finished ahead of whom, game by game
            byseed = {}
            for r in acc:
                byseed.setdefault((r.game_seed, r.player_count), {})[r.label] = r
            both = [d for d in byseed.values() if len(d) == 2]
            fw = sum(1 for d in both if d["flat"].total > d["hrl"].total)
            hw = sum(1 for d in both if d["hrl"].total > d["flat"].total)
            tie = len(both) - fw - hw
            print(f"  {n}p direct: flat ahead {fw}, HRL ahead {hw}, tied {tie} "
                  f"of {len(both)} games", flush=True)
            rows.append(dict(experiment="head2head_direct", players=n, arm="flat_ahead",
                             games=len(both), win_rate=round(fw / len(both), 4),
                             mean_rank="", mean_margin="", chance=0.5))

    path = out / f"{args.mode}.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print("written:", path)


if __name__ == "__main__":
    main()
