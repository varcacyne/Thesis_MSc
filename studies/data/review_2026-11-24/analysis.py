"""Numbers for the 24 November 2026 review (termination, LR, entropy, margin
reference, alpha = 0, seed-level tests). Standard library only.

Run from the repository root:  python3 studies/data/review_2026-11-24/analysis.py
"""
from __future__ import annotations

import csv
import itertools
import json
import math
from collections import Counter
from pathlib import Path

D = Path("studies/data")


def games(path: Path) -> list[dict]:
    with path.open(newline="") as h:
        return list(csv.DictReader(h))


def win_margin(path: Path) -> tuple[float, float, int]:
    rows = games(path)
    return (sum(int(r["won"]) for r in rows) / len(rows),
            sum(float(r["margin"]) for r in rows) / len(rows), len(rows))


def mean(x):
    return sum(x) / len(x)


def var1(x):
    m = mean(x)
    return sum((v - m) ** 2 for v in x) / (len(x) - 1)


# ---- Student t CDF via the regularised incomplete beta (Numerical Recipes) --
def _betacf(a, b, x, itmax=300, eps=3e-16):
    qab, qap, qam = a + b, a + 1, a - 1
    c, d = 1.0, 1 - qab * x / qap
    d = 1 / d if abs(d) > 1e-300 else 1e300
    h = d
    for m in range(1, itmax + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1 + aa * d; d = 1 / d if abs(d) > 1e-300 else 1e300
        c = 1 + aa / c if abs(c) > 1e-300 else 1e300
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1 + aa * d; d = 1 / d if abs(d) > 1e-300 else 1e300
        c = 1 + aa / c if abs(c) > 1e-300 else 1e300
        de = d * c
        h *= de
        if abs(de - 1) < eps:
            break
    return h


def betai(a, b, x):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                  + a * math.log(x) + b * math.log(1 - x))
    if x < (a + 1) / (a + b + 2):
        return bt * _betacf(a, b, x) / a
    return 1 - bt * _betacf(b, a, 1 - x) / b


def t_two_sided_p(t, df):
    return betai(df / 2, 0.5, df / (df + t * t))


def t_quantile_975(df):
    lo, hi = 0.0, 50.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if t_two_sided_p(mid, df) > 0.05:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def welch(a, b):
    va, vb = var1(a) / len(a), var1(b) / len(b)
    t = (mean(a) - mean(b)) / math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    return t, df, t_two_sided_p(t, df)


def permutation(a, b):
    """Exact two-sided permutation test on the difference of means."""
    pooled, n = a + b, len(a)
    obs = abs(mean(a) - mean(b))
    splits = list(itertools.combinations(range(len(pooled)), n))
    hits = 0
    for idx in splits:
        x = [pooled[i] for i in idx]
        y = [pooled[i] for i in range(len(pooled)) if i not in idx]
        if abs(mean(x) - mean(y)) >= obs - 1e-12:
            hits += 1
    return hits / len(splits), len(splits)


def ols(xs, ys):
    n = len(xs)
    mx, my = mean(xs), mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    resid = [y - (my + slope * (x - mx)) for x, y in zip(xs, ys)]
    se = math.sqrt(sum(r * r for r in resid) / (n - 2) / sxx)
    q = t_quantile_975(n - 2)
    return slope, slope - q * se, slope + q * se


def entropy(names):
    c = Counter(names)
    tot = sum(c.values())
    return -sum(v / tot * math.log(v / tot) for v in c.values())


out: list[str] = []
P = out.append

# ---------------------------------------------------------------- 1 seeds ---
flat = [win_margin(D / f"flat_conv/flat_conv_seed{s}/final_eval_games.csv")
        if (D / f"flat_conv/flat_conv_seed{s}/final_eval_games.csv").exists() else None
        for s in range(3)]
pooled = games(D / "_pooled_flat_games.csv")
flat_w = [sum(int(r["won"]) for r in pooled[300 * s:300 * (s + 1)]) / 300 for s in range(3)]
flat_m = [sum(float(r["margin"]) for r in pooled[300 * s:300 * (s + 1)]) / 300 for s in range(3)]
hrl = [win_margin(D / f"main_arm/postC_eval_seed{s}/arms/learned-manager_games.csv") for s in range(3)]
hrl_w, hrl_m = [h[0] for h in hrl], [h[1] for h in hrl]
a0 = [win_margin(D / f"ablation_alpha/alpha0_seed{s}_eval/arms/learned-manager_games.csv") for s in range(3)]
a0_w, a0_m = [h[0] for h in a0], [h[1] for h in a0]

P("## 1. Seed-level tests (one value per seed, 300 games each)\n")
P(f"flat win rate per seed   : {[round(x, 4) for x in flat_w]}  margin {[round(x, 2) for x in flat_m]}")
P(f"HRL  win rate per seed   : {[round(x, 4) for x in hrl_w]}  margin {[round(x, 2) for x in hrl_m]}")
P(f"a=0  win rate per seed   : {[round(x, 4) for x in a0_w]}  margin {[round(x, 2) for x in a0_m]}")
for name, a, b in (("HRL - flat, win", hrl_w, flat_w), ("HRL - flat, margin", hrl_m, flat_m),
                   ("a0 - flat, win", a0_w, flat_w), ("a0 - flat, margin", a0_m, flat_m)):
    p_perm, n = permutation(a, b)
    t, df, p_w = welch(a, b)
    P(f"{name:<20}: diff of seed means {mean(a) - mean(b):+.4f}; exact permutation p = "
      f"{p_perm:.3f} (two-sided, {n} splits, minimum attainable {2 / n:.3f}); "
      f"Welch t = {t:.2f}, df = {df:.2f}, p = {p_w:.4f}")
P(f"every HRL seed below every flat seed: {max(hrl_w) < min(flat_w)}")
P(f"every a0 seed above every flat seed : {min(a0_w) > max(flat_w)}\n")

# ------------------------------------------------------------- 2 entropy ---
P("## 2. Goal entropy by checkpoint (nats, max ln 6 = 1.792)\n")
P("Periodic phase-B evaluations (deterministic manager, training-time checkpoints):")
for s in range(3):
    rows = [r for r in games(D / f"ablation_entropy/main_ce005_seed{s}/eval_history.csv") if r["phase"] == "B"]
    last = rows[-10:]
    P(f"  seed {s}: {len(rows)} phase-B evals; mean of last ten: entropy "
      f"{mean([float(r['goal_entropy_nats']) for r in last]):.3f}, switch "
      f"{mean([float(r['goal_switch_rate']) for r in last]):.3f}, win "
      f"{mean([float(r['win_rate']) for r in last]):.3f}; min entropy over phase B "
      f"{min(float(r['goal_entropy_nats']) for r in rows):.3f}")
P("Final agents (post-phase-C nine-arm evaluation, 300 games x 3 decisions):")
for s in range(3):
    rows = games(D / f"main_arm/postC_eval_seed{s}/arms/learned-manager_goal_log.csv")
    logs = {}
    for r in rows:
        logs.setdefault(int(r["game_index"]), []).append((int(r["segment"]), r["goal"]))
    seqs = [[g for _, g in sorted(v)] for v in logs.values()]
    allg = [g for q in seqs for g in q]
    sw = mean([sum(a != b for a, b in zip(q, q[1:])) / (len(q) - 1) for q in seqs])
    per_age = [entropy([q[i] for q in seqs]) for i in range(3)]
    c = Counter(allg)
    P(f"  seed {s}: entropy {entropy(allg):.3f}, switch rate {sw:.3f}, per-age entropy "
      f"{[round(x, 3) for x in per_age]}, top goal {c.most_common(1)[0][0]} "
      f"{c.most_common(1)[0][1] / len(allg):.3f}; counts {dict(c)}")
P("")

# ------------------------------------------------------------ 3 phase C ---
P("## 3. Phase C trajectories (60-game stability checks, 25k steps apart)\n")
for label, folder in (("main", "ablation_entropy/main_ce005_seed{s}"),
                      ("alpha0", "ablation_alpha/alpha0_seed{s}"),
                      ("alpha1", "ablation_alpha/alpha1_seed{s}")):
    for s in range(3):
        h = json.load(open(D / folder.format(s=s) / "phase_c_history.json"))
        hist = h["history"]
        checks = hist[1:]
        xs = [(i + 1) * 0.025 for i in range(len(checks))]
        line = (f"  {label} seed {s}: reference {h['baseline_win']:.3f} ({round(h['baseline_win'] * 60)}/60), "
                f"{len(checks)} checks, reverted {h.get('reverted')}")
        if len(checks) >= 40:
            sl, lo, hi = ols(xs[-40:], checks[-40:])
            line += (f"; first ten mean {mean(checks[:10]):.3f}, last ten mean {mean(checks[-10:]):.3f}; "
                     f"OLS slope over last 1M steps {sl * 100:+.2f} pp/1M [95% CI {lo * 100:+.2f}, {hi * 100:+.2f}]")
        P(line)
P("")

# --------------------------------------------- 4 phase B vs post-C (300) ---
P("## 4. Phase-B agent vs final agent, same 300 deals per seed\n")
for s in range(3):
    b = win_margin(D / f"ablation_entropy/main_ce005_seed{s}/arms/learned-manager_games.csv")
    c = hrl[s]
    P(f"  seed {s}: phase B win {b[0]:.3f} margin {b[1]:+.2f}  ->  final win {c[0]:.3f} margin {c[1]:+.2f}")
P("")

# ----------------------------------------------------- 5 margin reference ---
P("## 5. Margin reference\n")
for name, path in (("greedy self-mirror", D / "baseline_greedy"), ("random", D / "baseline_random")):
    files = sorted(path.rglob("*games*.csv"))
    if files:
        w, m, n = win_margin(files[0])
        P(f"  {name}: {files[0].relative_to(D)}: win {w:.3f}, margin {m:+.2f}, n {n}")
P("")

# ------------------------------------------------------------- 6 alpha 0 ---
P("## 6. alpha = 0 ledgers and periodic evaluations\n")
for s in range(3):
    led = json.load(open(D / f"ablation_alpha/alpha0_seed{s}/phase_budget.json"))
    rows = games(D / f"ablation_alpha/alpha0_seed{s}/eval_history.csv")
    def last10(ph):
        r = [x for x in rows if x["phase"] == ph][-10:]
        return mean([float(x["win_rate"]) for x in r]), mean([float(x["mean_margin"]) for x in r])
    a_w, a_m = last10("A"); b_w, b_m = last10("B")
    P(f"  seed {s}: ledger {led}; last ten periodic evals: A win {a_w:.3f} margin {a_m:+.2f}, "
      f"B win {b_w:.3f} margin {b_m:+.2f}; final (300 games) win {a0_w[s]:.3f}")
for s in range(3):
    rows = games(D / f"flat_conv/flat_conv_seed{s}/eval_history.csv")[-10:]
    P(f"  flat seed {s}: last ten periodic evals: win {mean([float(x['win_rate']) for x in rows]):.3f}, "
      f"margin {mean([float(x['mean_margin']) for x in rows]):+.2f}")

text = "\n".join(out)
print(text)
(Path(__file__).parent / "RESULTS.md").write_text(
    "# Review numbers, 24 November 2026\n\nGenerated by `analysis.py` in this folder.\n\n"
    + text + "\n", encoding="utf-8")


# ------------------------------------------------- 7 deal share of variance ---
def deal_share() -> list[str]:
    """How much of the per-game margin variance the deal explains (same deals)."""
    lines = ["## 7. Deal share of per-game variance (headline deals)\n"]
    flat_rows = games(D / "_pooled_flat_games.csv")
    for name, folder in (("HRL", "main_arm/postC_eval_seed{s}"),
                         ("alpha0", "ablation_alpha/alpha{a}_seed{s}_eval")):
        xs, ys = [], []
        for s in range(3):
            f = {r["game_seed"]: float(r["margin"]) for r in flat_rows[300 * s:300 * (s + 1)]}
            path = D / folder.format(s=s, a=0) / "arms/learned-manager_games.csv"
            for r in games(path):
                if r["game_seed"] in f:
                    xs.append(f[r["game_seed"]]); ys.append(float(r["margin"]))
        mx, my = mean(xs), mean(ys)
        cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (len(xs) - 1)
        vx, vy = var1(xs), var1(ys)
        corr = cov / math.sqrt(vx * vy)
        vd = var1([x - y for x, y in zip(xs, ys)])
        lines.append(f"  flat vs {name}: n {len(xs)}, margin correlation {corr:.3f}, "
                     f"var(flat) {vx:.1f}, var({name}) {vy:.1f}, var(diff) {vd:.1f}, "
                     f"variance removed by pairing {1 - vd / (vx + vy):.3f}")
    return lines


extra = "\n".join(deal_share())
print(extra)
with (Path(__file__).parent / "RESULTS.md").open("a", encoding="utf-8") as h:
    h.write("\n" + extra + "\n")
