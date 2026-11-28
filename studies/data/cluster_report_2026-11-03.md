# Cluster report, 2026-11-03

Report of the evaluation on Komondor, recorded verbatim. It is the source of
the α/K/entropy/phase-B/nine-arm/Gate G-A numbers in the thesis. The files it refers to
are in cluster commit `aaa94850baff9088eae35d74a801d9597db821b4` (pulled into this repository on
2026-11-03). Paths below are relative to `studies/data/`
in that commit. The commit was pulled on 2026-11-03, and the numbers here were then
re-verified from the raw files (see `thesis_checks.md` §7). One correction to this
report: the phase-B margin spread is 1.12, so "THESIS (−2.89 ± 1.13) IS RIGHT"
in 2f is off by one in the last digit.

```text
CLUSTER REPORT

COMMIT: aaa94850baff9088eae35d74a801d9597db821b4  (local only; push failed, no credentials)
All evaluations: base seed 1,000,000, 300 games/seed, identical deals to the flat headline.
Spread is POPULATION s.d. (ddof=0) unless stated. Source paths are under studies/data/.

2a  ALPHA ABLATION - learned-manager, source: ablation_alpha/alpha{0,1}_seed<s>_eval/arms/,
                     alpha=0.5 from main_arm/postC_eval_seed<s>/arms/
alpha | win per seed (0,1,2)        | mean ± pstd    | margin per seed        | mean   | science VP per seed      | mean
0     | 0.8500 0.8867 0.8600        | 0.8656 ± 0.0155| 10.54 10.50 10.26      | +10.43 | 1.95 1.64 2.16           | 1.92
0.5   | 0.5067 0.3700 0.5667        | 0.4811 ± 0.0823| 0.71 -3.92 1.49        | -0.57  | 22.93 13.14 32.67        | 22.91
1     | 0.2667 0.2133 0.2500        | 0.2433 ± 0.0223| -6.83 -8.15 -6.58      | -7.19  | 16.22 19.99 29.83        | 22.01

FIXED-GOAL WIN RATES per seed (0,1,2) - same sources, arms/scripted-fixed_<G>_games.csv
goal | alpha=0                  | alpha=0.5                | alpha=1
MIL  | 0.8433 0.8367 0.8800     | 0.4767 0.3967 0.3700     | 0.1233 0.1667 0.1833
SCI  | 0.8567 0.8733 0.8600     | 0.5233 0.4200 0.4833     | 0.2100 0.1967 0.2633
CIV  | 0.8700 0.8533 0.8500     | 0.5067 0.4167 0.4100     | 0.1667 0.1967 0.2433
ECO  | 0.8600 0.8600 0.8700     | 0.0200 0.0000 0.1867     | 0.0033 0.0000 0.0100
WON  | 0.8467 0.8567 0.8767     | 0.3200 0.2933 0.4300     | 0.0833 0.0967 0.0367
GLD  | 0.8500 0.8600 0.8500     | 0.4667 0.3467 0.3933     | 0.1033 0.1233 0.1400

"GOAL EFFECT" = MEAN OF THE PER-SEED SPREADS (not max-min of the fixed-goal means).
alpha | per-seed spreads        | mean-of-spreads (thesis) | max-min of means
0     | 0.0267 0.0367 0.0300    | 0.0311  -> thesis 0.031  | 0.0100   <-- DIFFER; thesis uses mean-of-spreads
0.5   | 0.5033 0.4200 0.2967    | 0.4067  -> thesis 0.406  | 0.4067   (coincide to 4 dp)
1     | 0.2067 0.1967 0.2533    | 0.2189  -> thesis 0.219  | 0.2189   (coincide to 4 dp)

ALPHA=0 STEP TOTALS - ablation_alpha/alpha0_seed<s>/phase_budget.json
seed0 A 3,500,000 B 2,200,032 C 2,000,000 total 7,700,032
seed1 A 3,800,000 B 1,240,032 C 2,000,000 total 7,040,032
seed2 A 4,220,000 B 1,640,016 C 2,000,000 total 7,860,016
=> 7.04–7.86M. Thesis "7.0–7.9M" CONFIRMED.

ALPHA=1 PHASE-C GUARD - ablation_alpha/alpha1_seed<s>/phase_budget.json + phase_c_reverted.json
seed0 C=350,000 reverted=true | seed1 C=150,000 reverted=true | seed2 C=2,000,000 reverted=false
=> Thesis "350k, 150k" CONFIRMED (seeds 0 and 1 only; seed 2 ran the full budget).

2b  ECO VALUES - arms/scripted-fixed_ECO_games.csv
alpha=0   per seed 0.8600 0.8600 0.8700 | seed-0 = 0.8600 | 3-seed mean = 0.8633 ± 0.0047
alpha=0.5 per seed 0.0200 0.0000 0.1867 | seed-0 = 0.0200 | 3-seed mean = 0.0689 ± 0.0837
=> The thesis pair "0.860 vs 0.020" is SEED-0 vs SEED-0, consistently. This confirms that
   0.020 is seed 0 and the main-arm mean is 0.069; the alpha=0 mean is 0.863, not 0.860.
   The comparison is internally consistent but is a seed-0 comparison, not a mean comparison.

2c  ALPHA=0 vs FLAT, PAIRED - ablation_alpha/aggregate_alpha0/aggregate.md
Base seed 1,000,000, game seeds 1000000–1000299, n=300/seed: SAME 300 DEALS as flat. YES.
metric       | diff (alpha0 - flat) | 95% CI             | p (Wilcoxon), 900 pairs
win rate     | +0.0600              | [+0.0300, +0.0911] | 4.07e-05
score margin | +1.3889              | [+0.6378, +2.1311] | 6.81e-04
mean rank    | -0.0722              | [-0.1100, -0.0356] | 1.06e-03
mean score   | +1.0456              | [+0.5300, +1.5600] | 2.30e-04
NOTE: alpha=0 spent 7.04–7.86M steps vs flat's 4.24–6.74M, so this is not a matched-budget result.

2d  K ABLATION - ablation_k/k<k>_seed<s>_eval/arms/, K=6 from main_arm/postC_eval_seed<s>/arms/
Base seed 1,000,000, 300 games/seed, all K. s.d. in the thesis table is POPULATION.
K  | dec/game | win per seed            | mean ± pstd (sample sd) | margin per seed      | mean
2  | 9        | 0.4167 0.5567 0.4267    | 0.4667 ± 0.0638 (0.0781)| -1.68 1.59 -2.18     | -0.76
3  | 6        | 0.5367 0.4467 0.5300    | 0.5044 ± 0.0409 (0.0501)| 1.86 -2.30 1.02      | +0.19
6  | 3        | 0.5067 0.3700 0.5667    | 0.4811 ± 0.0823 (0.1008)| 0.71 -3.92 1.49      | -0.57
18 | 1        | 0.5067 0.5367 0.5267    | 0.5233 ± 0.0125 (0.0153)| 0.72 1.18 0.76       | +0.89

"BEST FIXED" = mean over seeds of (max over the 6 goals WITHIN that seed), not the best goal's mean.
K  | best-fixed per seed       | mean (thesis) | best goal by MEAN | that goal's mean
2  | 0.4467 0.5500 0.4800      | 0.4922 (0.492)| MIL               | 0.4856
3  | 0.5733 0.4267 0.4833      | 0.4944 (0.494)| CIV               | 0.4700
6  | 0.5233 0.4200 0.4833      | 0.4756 (0.475)| SCI               | 0.4756
18 | 0.5500 0.6333 0.5300      | 0.5711 (0.571)| SCI               | 0.5600
"learned - best fixed" = mean of per-seed differences: -0.0256, +0.0100, +0.0056, -0.0478
=> thesis -0.025, +0.010, +0.006, -0.047 CONFIRMED.

2e  ENTROPY ABLATION - ablation_entropy/{main_ce005,ent20}_seed<s>/arms/learned-manager_games.csv
Both are PHASE-B evaluations (the entropy arm was never fine-tuned).
c_e  | win per seed          | mean ± pstd   | (sample sd) | final goal entropy per seed | mean
0.05 | 0.3967 0.3700 0.4400  | 0.4022 ± 0.0288| 0.0353     | 1.333 1.363 1.191           | 1.296
0.20 | 0.3933 0.3967 0.4667  | 0.4189 ± 0.0338| 0.0414     | 1.260 1.242 1.390           | 1.297
Entropy = mean of the last 10 phase-B rows of eval_history.csv (goal_entropy_nats).
DELTA = +0.0167. THESIS (+0.017) IS RIGHT; studies/results_summary.md (+0.035) IS WRONG
  (that +0.035 came from last-10-eval training means 0.357 -> 0.392, not the frozen harness).
DISCREPANCY: the thesis entropy row prints ±0.035 and ±0.042, which are SAMPLE s.d.;
  the population values are ±0.029 and ±0.034. Every other thesis table uses population.

2f  PHASE-B ROW - main_arm/train_seed<s>/arms/learned-manager_games.csv
win per seed    0.3967 0.3700 0.4400 | mean 0.4022 ± 0.0288
margin per seed -3.4167 -3.9167 -1.3233 | mean -2.8856 ± 1.1234 pop (1.3758 sample)
THESIS (-2.89 ± 1.13) IS RIGHT. studies/results_summary.md (-3.42) IS WRONG: -3.42 is seed 0 only.
Seed 1 phase-B win = 0.3700. CONFIRMED. (Its post-C value is also 0.370 because phase C reverted.)

2g  MAIN-ARM NINE ARMS - main_arm/postC_eval_seed<s>/arms/
arm              | per seed (0,1,2)        | mean ± pstd    | thesis
learned-manager  | 0.5067 0.3700 0.5667    | 0.4811 ± 0.0823| 0.507/0.370/0.567  CONFIRMED
scripted SCI     | 0.5233 0.4200 0.4833    | 0.4756 ± 0.0425| 0.523/0.420/0.483  CONFIRMED
scripted CIV     | 0.5067 0.4167 0.4100    | 0.4444 ± 0.0441| 0.507/0.417/0.410  CONFIRMED
scripted MIL     | 0.4767 0.3967 0.3700    | 0.4144 ± 0.0453| 0.477/0.397/0.370  CONFIRMED
scripted GLD     | 0.4667 0.3467 0.3933    | 0.4022 ± 0.0494| 0.467/0.347/0.393  CONFIRMED
scripted WON     | 0.3200 0.2933 0.4300    | 0.3478 ± 0.0592| 0.320/0.293/0.430  CONFIRMED
scripted uniform | 0.3333 0.2433 0.4233    | 0.3333 ± 0.0735| 0.333/0.243/0.423  CONFIRMED
scripted age     | 0.1100 0.0500 0.3500    | 0.1700 ± 0.1296| 0.110/0.050/0.350  CONFIRMED
scripted ECO     | 0.0200 0.0000 0.1867    | 0.0689 ± 0.0837| 0.020/0.000/0.187  CONFIRMED

GATE G-A - main_arm/train_seed<s>/gate_ga.json
seed | separation_jsd | flat_null_jsd | ratio   | thesis            | verdict
0    | 0.16471928     | 0.00183978    | 89.532  | 0.1647 / 89.5     | CONFIRMED
1    | 0.19621363     | 0.00183978    | 106.651 | 0.1962 / 106.7    | CONFIRMED
2    | 0.16366707     | 0.00183978    | 88.960  | 0.1637 / 89.0     | CONFIRMED
Null 0.0018398 is IDENTICAL across seeds (one flat-pair null). Thesis "0.0018" CONFIRMED.
200 games per goal; separation_pass and controllability_pass true for all three.

2h  PERIODIC EVALUATION ACTUALLY USED
capture_hrl_config() does NOT record eval_freq/eval_episodes (both null in HRL run_config.json).
Derived from eval_history.csv modal step spacing + the submitted job scripts:
  phase A: 20,000 env steps   | phase B: 20,000 (20,016 after rollout rounding) | phase C: 25,000 (= --block)
  eval_episodes: 50, from komondor/train_hrl_{a,b,c}.sbatch "--eval-episodes 50"
  => THESIS (20,000 / 50) IS CORRECT; the code DEFAULTS (50,000 / 40) were overridden on the CLI.
  Flat records them explicitly: runs/flat_conv_seed0/run_config.json "eval":
     {"eval_freq": 20000, "eval_episodes": 50, "final_eval_games": 300}
lr / patience per phase (run_config.json, all arms):
  phase A: lr_schedule=constant, patience=3 | phase B: constant, patience=3 | phase C: constant, patience=0
  (phase C has no convergence detector, so patience=0 is expected)

2i  WALL CLOCK AND THROUGHPUT SEMANTICS
FLAT (sacct, jobs 14359158/165/166): 13:50:48, 11:43:58, 18:11:08
  => 11.7–18.2 h. THE THESIS CLAIM "5–9 h for flat runs" IS WRONG (Appendix B). Not edited, per instruction.
HRL per phase (completed jobs): A 7:22–16:15 | B 3:21–10:52 | C 0:20–10:48
Implied throughput from wall clock / converged steps:
  seed0 5,180,000 / 13.85 h = 103.9 | seed1 4,240,000 / 11.73 h = 100.4 | seed2 6,740,000 / 18.19 h = 103.0
THROUGHPUT IS TOTAL, NOT PER ENVIRONMENT. komondor/bench.py measures
  fps = args.steps / elapsed where args.steps is SB3 total_timesteps, which counts
  aggregate steps across all n_envs=8 workers. Per-environment rate = total / 8 (~11–13 steps/s).
  The implied 100–104 steps/s above agrees with the benchmarked 107 (GPU, subproc), so the
  throughput table is consistent; only the wall-clock sentence is wrong.

MULTIAGENT (now 3,4,5,6,7 players) - studies/data/multiagent/, PROVENANCE.md
  sbatch --array=0-1 komondor/multiagent.sbatch    # scaling.csv, head2head.csv (base seed 3,000,000, 200 games)
  sbatch --array=0-4 komondor/composition.sbatch   # composition_{3,4,5,6,7}p.csv (base seed 4,000,000, 240 games)
Normalised rank (rank-1)/(N-1), 0=first:
  N | flat alone | HRL alone | gap   | flat h2h | HRL h2h | gap
  3 | 0.100      | 0.359     | 0.259 | 0.250    | 0.583   | 0.333
  4 | 0.282      | 0.531     | 0.249 | 0.435    | 0.599   | 0.164
  5 | 0.272      | 0.510     | 0.239 | 0.445    | 0.658   | 0.214
  6 | 0.328      | 0.559     | 0.231 | 0.460    | 0.628   | 0.168
  7 | 0.401      | 0.515     | 0.115 | 0.467    | 0.640   | 0.172
CORRECTION: with 4 and 6 included, the ALONE gap is monotone (0.259->0.115) but the
HEAD-TO-HEAD gap is NOT (0.333, 0.164, 0.214, 0.168, 0.172). The earlier 3/5/7-only claim
that both fall monotonically is withdrawn; the section now says "decreasing overall".

SUMMARY OF THESIS VALUES THAT NEED CHANGING
1. Appendix B: flat wall clock "5–9 h" -> 11.7–18.2 h.
2. Entropy row ±0.035 / ±0.042 are sample s.d.; population values are ±0.029 / ±0.034.
3. studies/results_summary.md: entropy delta +0.035 -> +0.017; phase-B margin -3.42 -> -2.89 ± 1.12.
4. "ECO 0.860 vs 0.020" is a seed-0 vs seed-0 comparison; state it as such or use means (0.863 vs 0.069).
```
