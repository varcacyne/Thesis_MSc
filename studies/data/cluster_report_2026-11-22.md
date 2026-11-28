# Cluster report, 2026-11-22

Report of the data retrieval on Komondor, recorded verbatim. The files it
refers to are in cluster commit `6cfa55de07c6c23afbb908514280132a6c35ce22`.
That commit has not been pushed, because the cluster has no GitHub
credentials, and it has not been pulled into this repository.

Checks against this repository:

- **A2 (flat curves):** all 18 smoothed values equal the curves recovered in
  `thesis_figures/flat_learning_curves.csv` to 4 decimals. The row counts
  259, 212 and 337 equal the last step / 20,000.
- **B2 (goal logs):** the pooled counts equal `thesis_figures/goal_usage_by_age.csv`
  in all 18 cells, and the CIV share of seed 0 is 83.8%, as in the thesis.
- **Seed 2:** its counts (MIL 302, WON 293, SCI 272 of 900) contradicted
  "seeds 1 and 2 are led by MIL and SCI", and the sentence was corrected.
- **C (table composition):** no per-game records were ever written.
  `multiagent/CHECKS.md` §4 records the seat and seed scheme.
- **C3 (seat claim):** the "each agent occupies each position an equal number
  of times" claim that C3 quotes is not in the current thesis. Section 6.9 now
  describes the rotation exactly.

```text
CLUSTER REPORT

COMMIT: 6cfa55de07c6c23afbb908514280132a6c35ce22  on the thesis branch
PUSH:   FAILED - "could not read Username for 'https://github.com'". This session has no
        credentials for the HTTPS remote and cannot run an auth prompt. The commit is
        local. Run: git push from the cluster
        (aaa9485 from the previous task is also still unpushed; both will go together.)

COMMIT CONTENTS: 14 files, all additions. Nothing under runs/ was touched and no existing
file under studies/data/ was modified or deleted.

----------------------------------------------------------------------------------------
A2  FLAT PPO LEARNING CURVES
    copied to studies/data/flat_conv/flat_conv_seed<s>/{eval_history.csv, run_config.json}
    file name used: eval_history.csv (holds timesteps, mean_margin, std_margin, win_rate)
    games per periodic evaluation: 50, from run_config.json "eval".eval_episodes
    evaluation interval: 20,000 steps, from run_config.json "eval".eval_freq

seed | rows | first step | last step | games/eval
0    | 259  | 20,000     | 5,180,000 | 50
1    | 212  | 20,000     | 4,240,000 | 50
2    | 337  | 20,000     | 6,740,000 | 50

Centred rolling mean of win_rate over 9 evaluations (rows i-4..i+4, truncated at the ends,
not padded). Every requested step existed exactly in all three files; no nearest-match was
needed.

step        | seed0  | seed1  | seed2
20,000      | 0.1680 | 0.2400 | 0.1760
1,000,000   | 0.6822 | 0.6756 | 0.6911
2,000,000   | 0.7756 | 0.8378 | 0.7578
3,000,000   | 0.8044 | 0.8156 | 0.8222
4,000,000   | 0.8378 | 0.8422 | 0.8111
last step   | 0.8080 | 0.8160 | 0.8120
              (5,180,000) (4,240,000) (6,740,000)

Note: at the last step the window is truncated to rows i-4..i (5 rows), since i is the
final row.

----------------------------------------------------------------------------------------
B1  PROVENANCE OF THE GOAL LOGS
    copied to studies/data/main_arm/postC_eval_seed<s>/arms/learned-manager_goal_log.csv
    Confirmed same evaluation as learned-manager_games.csv in the same folder:
      - goal log holds game_index 0..299 (300 games); games.csv holds game_seed
        1,000,000..1,000,299 (300 rows), so game_seed = 1,000,000 + game_index exactly,
        for all three seeds;
      - the two source files have identical modification times (delta 0.0 s), i.e. they
        were written by the same --phase eval invocation.
    The goal log keys games by game_index, not game_seed; the correspondence above is the
    confirmation requested.

B2  DECISIONS PER AGE BY GOAL (900 decisions per seed = 300 games x 3 ages, K=6)

seed0            MIL    SCI    CIV    ECO    WON    GLD   total
  age 1            0      0    300      0      0      0     300
  age 2            0     23    276      0      0      1     300
  age 3            0    113    178      0      0      9     300

seed1            MIL    SCI    CIV    ECO    WON    GLD   total
  age 1           15    285      0      0      0      0     300
  age 2          289      9      0      0      0      2     300
  age 3           32     31     46      0      7    184     300

seed2            MIL    SCI    CIV    ECO    WON    GLD   total
  age 1          300      0      0      0      0      0     300
  age 2            0      3      0      0    290      7     300
  age 3            2    269      5      0      3     21     300

POOLED (3 seeds)  MIL    SCI    CIV    ECO    WON    GLD   total
  age 1           315    285    300      0      0      0     900
  age 2           289     35    276      0    290     10     900
  age 3            34    413    229      0     10    214     900
  grand total = 2700 decisions

CIV share of all decisions, per seed:
  seed0 83.8%   seed1 5.1%   seed2 0.6%

ECO is zero in every cell of every seed.

----------------------------------------------------------------------------------------
C1/C2  TABLE-COMPOSITION RAW RECORDS: DO NOT EXIST

No run directories and no per-game or per-seat files were ever written for this sweep.
Verified three ways:
  - komondor/composition_eval.py builds a list of SeatRecord objects in memory
    (run_mix -> evaluate_multiagent) and its only write is the aggregated
    composition_<n>p.csv (csv.DictWriter at the end of main);
  - seven_wonders_eval/multiagent.py contains no file I/O at all;
  - no runs/*comp*, runs/*multi* or equivalent directory exists on disk.

C2 accounting:
  rows across composition_{3,4,5,6,7}p.csv : 76
  rows recomputable from stored records    : 0
  rows that match at 4 decimals            : n/a, nothing to compare against
  rows that do not match                   : n/a

A placeholder studies/data/multiagent/raw/README.md records this, and states what a future
sweep would have to write to be auditable. Reproduction requires re-running
  sbatch --array=0-4 komondor/composition.sbatch
which is deterministic given base seed 4,000,000 and the scheme in C3. It was not re-run,
because the task was data retrieval only.

Scripts added to git (they live under the gitignored komondor/, so added with -f):
  komondor/composition_eval.py, komondor/multiagent_eval.py,
  komondor/composition.sbatch, komondor/multiagent.sbatch
  (seven_wonders_eval/multiagent.py was already tracked.)

----------------------------------------------------------------------------------------
C3  SEED AND SEAT ASSIGNMENT OVER THE 240 GAMES OF A COMPOSITION

Agent list for a mix of n_ppo flat and n_hrl hierarchical agents:
  j = 0 .. n_ppo-1          flat agent trained with seed (j mod 3)
  j = n_ppo .. n_ppo+n_hrl-1 hierarchical agent trained with seed ((j - n_ppo) mod 3)
  flat agents come first in the list, hierarchical agents after.

Rotations: rotations = min(N, 4); games per rotation = 240 // rotations; total 240 only
when rotations divides 240, which it does for N = 3, 4, 5, 6 and 7 (80, 60, 60, 60, 60 per
rotation; N=5,6,7 use 4 rotations of 60).

Seating in rotation r: agent j takes seat (j + r) mod N, and every seat not taken by an
agent is a rule bot. Each rotation uses its own deal set, base_seed = 4,000,000 + r*100,000.

Worked examples:
  N=3, 1 flat + 1 HRL (3 rotations of 80):
    r=0  seat0 flat[seed0], seat1 HRL[seed0], seat2 bot
    r=1  seat1 flat[seed0], seat2 HRL[seed0], seat0 bot
    r=2  seat2 flat[seed0], seat0 HRL[seed0], seat1 bot
  N=3, 2 flat + 1 HRL (no bots):
    r=0  seat0 flat[seed0], seat1 flat[seed1], seat2 HRL[seed0]
    r=1  seat1 flat[seed0], seat2 flat[seed1], seat0 HRL[seed0]
    r=2  seat2 flat[seed0], seat0 flat[seed1], seat1 HRL[seed0]
  N=7, 3 flat + 3 HRL (4 rotations of 60):
    r=0  seats 0,1,2 = flat[seed0,1,2]; seats 3,4,5 = HRL[seed0,1,2]; seat6 bot
    r=3  seats 3,4,5 = flat[seed0,1,2]; seats 6,0,1 = HRL[seed0,1,2]; seat2 bot

Seat-games per CSV row = 240 x (number of agents of that arm in the mix), which is why the
games column takes values 240, 480, 720, 960, 1200, 1440 and 1680.

DISCREPANCY FOUND: because rotations is capped at min(N, 4), seat coverage is complete only
for N = 3 and N = 4. For N = 5, 6 and 7 each agent visits just 4 of the N seats. For
example at N=7 with 1 flat + 1 HRL, the flat agent occupies seats 0,1,2,3 and never 4,5,6.
The thesis section on table composition states that "each agent occupies each position an
equal number of times"; that is true at N=3 and N=4 and false at N=5,6,7. The claim should
be narrowed to say that seat assignment is rotated over min(N,4) positions. The thesis text was
not changed here.

----------------------------------------------------------------------------------------
NOT FOUND / NOT MATCHED
1. Per-seat records for the table-composition sweep: never written, see C1/C2 above.
   This is the only requested item that could not be delivered.
2. The push failed for lack of credentials; two commits (aaa9485, 6cfa55d) are local.
3. The working tree still carries an earlier, separate, uncommitted change set (the
   repository cleanup and the thesis/ folder rename, 29 deletions + 1 modification + 1
   untracked). It was deliberately kept out of this commit, which contains additions only.
```
