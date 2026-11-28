# Hierarchical Reinforcement Learning for 7 Wonders

Code and frozen data behind the MSc thesis *Hierarchical Reinforcement Learning
for Strategic Decision-Making in the board game 7 Wonders*. A flat masked-PPO
agent and a manager–worker hierarchy over six named strategic goals are trained
against fixed rule-based opponents in a rule-accurate *7 Wonders* engine and
compared on identical deals.

## Repository layout

| Path | Contents |
| --- | --- |
| `seven_wonders_engine/` | Base-game engine and a terminal CLI (thesis Chapter 3) |
| `seven_wonders_rl/` | Factored 5667-dimensional state, masked `Discrete(21)` actions, rewards, Gymnasium environment |
| `seven_wonders_hrl/` | Goals and potentials, worker and manager environments, scripted schedules, Gate G-A (Chapter 4) |
| `seven_wonders_eval/` | Evaluation harness, paired and seed-level statistics, convergence criterion, multi-agent harness, thesis figures |
| `train_ppo.py` | Flat baseline training (Section 4.1) |
| `train_hrl.py` | Hierarchical training: phases A, B and C, Gate G-A, nine-arm evaluation (Section 4.5) |
| `komondor/` | Drivers and Slurm scripts for the multi-agent evaluation (Section 6.9) |
| `studies/data/` | Frozen run records behind every table and figure, with provenance notes |

## Setup

Python 3.12 and the pinned RL stack:

```bash
conda env create -f environment.yml
conda activate seven-wonders
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
```

The engine alone has no dependencies:

```bash
python -m seven_wonders_engine.cli --players 3 --humans 1 --seed 7
python -m seven_wonders_engine.cli --players 3 --autoplay --seed 7
```

## Reproducing the experiments

The script defaults are the thesis protocol: shaped margin reward, constant
learning rate, the convergence criterion of Section 5.2 (window 60, minimum
slope 0.4 VP per 1M steps, patience 3, cap 10M steps) and periodic evaluation
every 20,000 steps on 50 games. The cluster runs added `--vec-env subproc` for
parallel rollouts, which changes the speed and not the algorithm.

**Flat baseline** (one run per seed 0, 1, 2):

```bash
python train_ppo.py --seed 0 --run-dir runs/flat_conv_seed0
```

The best checkpoint is scored on 300 games at base seed 1,000,000
(`final_eval_games.csv`).

**Hierarchical agent** (one run directory per seed):

```bash
python train_hrl.py --phase A --seed 0 --run-dir runs/hrl_conv_seed0
python train_hrl.py --phase gate --run-dir runs/hrl_conv_seed0
python train_hrl.py --phase B --seed 0 --run-dir runs/hrl_conv_seed0
python train_hrl.py --phase eval --run-dir runs/hrl_conv_seed0   # end of phase B
python train_hrl.py --phase C --seed 0 --run-dir runs/hrl_conv_seed0
```

Phases A and B stop by the convergence criterion. Phase C runs 2M steps in
blocks of 25,000 at a constant learning rate of 9e-5, with the stability guard
of Section 4.5. The post-phase-C agent is evaluated from a staging directory
whose `*_best` models are the phase-C weights:

```bash
mkdir -p runs/hrl_postC_seed0
cp runs/hrl_conv_seed0/worker.zip  runs/hrl_postC_seed0/worker_best.zip
cp runs/hrl_conv_seed0/manager.zip runs/hrl_postC_seed0/manager_best.zip
python train_hrl.py --phase eval --run-dir runs/hrl_postC_seed0
```

**Ablations** (Section 6.10), each in its own run directory:

```bash
python train_hrl.py --phase A --seed 0 --alpha 0 --run-dir runs/hrl_a0_seed0   # then B, C
python train_hrl.py --phase A --seed 0 --k 2 --run-dir runs/hrl_k2_seed0       # then B, C; eval with --k 2
python train_hrl.py --phase B --seed 0 --manager-ent-coef 0.20 --run-dir runs/hrl_ent20_seed0
```

Pass the same `--alpha` or `--k` to every phase, including `--phase eval`,
because phase C trains the worker again. The entropy arm starts from a copy of
the phase-A run directory.

**Robustness slice** (Section 6.8), on base seed 2,000,000:

```bash
python train_hrl.py --phase eval --run-dir <copy of hrl_postC_seed0> --eval-base-seed 2000000 --agent-seat 2
python -m seven_wonders_eval --policy sb3:runs/flat_conv_seed0/best_model.zip --games 300 --seed 2000000 --agent-seat 2
```

The other slices use `--players 4` or `--wonders night` instead of
`--agent-seat 2`.

**Multi-agent evaluation** (Section 6.9), which loads
`runs/flat_conv_seed{0,1,2}/best_model.zip` and the `runs/hrl_postC_seed{0,1,2}`
staging directories:

```bash
python komondor/multiagent_eval.py --mode scaling
python komondor/composition_eval.py --players 5
```

**Non-learning reference points** (Table 6.1):

```bash
python -m seven_wonders_eval --policy greedy --games 500 --seed 0
```

## Tables and figures from the frozen data

The Chapter 6 figures are drawn from `studies/data` into `figures/`:

```bash
python -m seven_wonders_eval.thesis_figures --out figures
```

Seed aggregates and paired comparisons:

```bash
python -m seven_wonders_eval.aggregate_runs \
    --runs runs/flat_conv_seed0 runs/flat_conv_seed1 runs/flat_conv_seed2 \
    --label "flat PPO" --baseline studies/data/paired_greedy/games.csv \
    --baseline-label greedy --out studies/data/flat_conv_aggregate
```

`studies/data/` holds the per-game records, learning curves, step ledgers,
configurations and goal logs of every reported run. Each folder has a
`PROVENANCE.md`. `thesis_checks.md` records how every number in the thesis was
checked against these files. `notes/` keeps the design-phase notes behind the
convergence calibration (Table 5.2), the reward study and the card-data audit,
and `calibration/` keeps the pilot curves of Section 5.2.

Each run directory records its own `run_config.json` (git commit, package
versions, hyperparameters, device), `eval_history.csv`, `phase_budget.json` and,
where the criterion fired, `converged.json`.

This repository is a single snapshot of the final code and data. The commit
hashes that appear in `studies/data` (in the run records, the provenance notes
and the cluster reports) refer to the development history, which is not
included.
