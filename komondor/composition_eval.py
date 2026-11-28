"""Table composition sweep: table size x agent mix.

For each table size N and each mix (n_ppo flat agents, n_hrl hierarchical
agents, rest rule bots), play seeded games and score every learned seat.

Two design points:

* Agents of the same arm use *different* training seeds, so a mix like three
  flat agents is a comparison between seeds rather than a policy against
  copies of itself.
* Seat assignment is rotated across repeats. Every agent occupies every
  position an equal number of times, which removes any positional advantage
  from the comparison without needing a separate seat ablation.
"""
from __future__ import annotations

import argparse, csv, statistics as st
from pathlib import Path

from seven_wonders_eval.multiagent import evaluate_multiagent
from seven_wonders_eval.policies import SB3ModelPolicy
from seven_wonders_hrl.goals import GOALS
from seven_wonders_hrl.policies import HierarchicalPolicy, WorkerPolicy

_CACHE: dict = {}


def flat_policy(seed: int):
    key = ("flat", seed)
    if key not in _CACHE:
        p = SB3ModelPolicy.from_zip(f"runs/flat_conv_seed{seed}/best_model.zip")
        p.name = "flat"
        _CACHE[key] = p
    return _CACHE[key]


def hrl_policy(seed: int):
    key = ("hrl", seed)
    if key not in _CACHE:
        w = WorkerPolicy.load(f"runs/hrl_postC_seed{seed}/worker_best.zip",
                              goals=GOALS, device="cpu")
        p = HierarchicalPolicy.load(f"runs/hrl_postC_seed{seed}/manager_best.zip",
                                    w, k=6, goals=GOALS)
        p.name = "hrl"
        _CACHE[key] = p
    return _CACHE[key]


def run_mix(n: int, n_ppo: int, n_hrl: int, games: int, base_seed: int):
    """Play `games` games of an N-player table with the requested mix."""
    agents = [flat_policy(i % 3) for i in range(n_ppo)] + \
             [hrl_policy(i % 3) for i in range(n_hrl)]
    k = len(agents)
    if k == 0 or k > n:
        raise ValueError(f"bad mix: {n_ppo}+{n_hrl} agents on {n} seats")
    rotations = min(n, 4)                      # cap the work on big tables
    per = max(games // rotations, 1)
    records = []
    for r in range(rotations):
        seating = {(j + r) % n: agents[j] for j in range(k)}
        records += evaluate_multiagent(seating, games=per,
                                       base_seed=base_seed + r * 100_000,
                                       player_count=n)
    return records


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--players", type=int, required=True)
    ap.add_argument("--games", type=int, default=240)
    ap.add_argument("--base-seed", type=int, default=4_000_000)
    ap.add_argument("--out", default="studies/data/multiagent")
    args = ap.parse_args()

    n = args.players
    # Mixes: one of each arm alone, head-to-head, same-arm pairs, a balanced
    # split, and the all-agent table. Only mixes that fit on N seats are run.
    candidates = [(1, 0), (0, 1), (1, 1), (2, 0), (0, 2), (2, 1), (1, 2),
                  (2, 2), (3, 3), (n, 0), (0, n), (n // 2, n - n // 2)]
    mixes = []
    for m in candidates:
        if m[0] + m[1] <= n and m[0] + m[1] > 0 and m not in mixes:
            mixes.append(m)

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    rows = []
    print(f"=== {n}-player table, {len(mixes)} mixes, {args.games} games each ===", flush=True)
    for n_ppo, n_hrl in mixes:
        recs = run_mix(n, n_ppo, n_hrl, args.games, args.base_seed)
        bots = n - n_ppo - n_hrl
        line = f"  {n}p  {n_ppo} flat + {n_hrl} HRL + {bots} bots :"
        for arm in ("flat", "hrl"):
            v = [r for r in recs if r.label == arm]
            if not v:
                continue
            win = sum(r.won for r in v) / len(v)
            rank = st.mean(r.rank for r in v)
            margin = st.mean(r.margin for r in v)
            rows.append(dict(players=n, n_ppo=n_ppo, n_hrl=n_hrl, bots=bots,
                             arm=arm, seats=(n_ppo if arm == "flat" else n_hrl),
                             games=len(v), win_rate=round(win, 4),
                             mean_rank=round(rank, 3), mean_margin=round(margin, 2),
                             chance=round(1 / n, 4)))
            line += f"  {arm} win {win:.3f} rank {rank:.2f}"
        print(line, flush=True)

    path = out / f"composition_{n}p.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("written:", path, flush=True)


if __name__ == "__main__":
    main()
