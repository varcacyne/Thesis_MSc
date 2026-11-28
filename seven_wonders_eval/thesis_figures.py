"""The six Chapter 6 figures of the thesis, drawn from the frozen data.

Every value comes from the frozen run artefacts in ``studies/data``.

    python -m seven_wonders_eval.thesis_figures --out figures

Spread over seeds is the population standard deviation (ddof = 0), as in the
thesis tables. Win rates are plotted in percent (the stored fractions x 100),
and differences of win rates in percentage points. Figure widths equal the width
each figure is set at in LaTeX (text width 150 mm), so the font sizes below are
the printed sizes.
"""

from __future__ import annotations

import argparse
import csv
import itertools
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------- #
# Design tokens and style                                                      #
# --------------------------------------------------------------------------- #
# Categorical slots 1-3 of the reference palette, in fixed order, validated for
# a white print surface.
SERIES = ("#2a78d6", "#eb6834", "#1baf7a")
INK_PRIMARY = "#0b0b0b"
# All text on the figures is black, for readability in print.
TEXT = "#000000"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRIDLINE = "#e1e0d9"
AXIS = "#c3c2b7"
SURFACE = "#ffffff"


def _style() -> None:
    import matplotlib as mpl

    mpl.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "text.color": TEXT,
        "axes.titlecolor": TEXT,
        "axes.labelsize": 9,
        "axes.labelcolor": TEXT,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRIDLINE,
        "grid.linewidth": 0.6,
        "xtick.color": INK_MUTED,
        "ytick.color": INK_MUTED,
        "xtick.labelcolor": TEXT,
        "ytick.labelcolor": TEXT,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "legend.frameon": False,
        "lines.linewidth": 1.6,
    })


def _despine(ax, keep=("left", "bottom")) -> None:
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(side in keep)


DATA = Path("studies/data")
TEXT_WIDTH_IN = 150 / 25.4
FLAT, HRL = SERIES[0], SERIES[1]
SCRIPTED = "#a6a59f"
BASELINE = "#d3d2cc"
REFERENCE = "#6b6a66"
# Categorical slots 1-6 of the reference palette, in stack order. Validated
# for adjacent pairs on white (worst CVD dE 9.1, normal-vision dE 19.6); three
# slots sit below 3:1 contrast, so every segment that has room carries a label.
GOAL_COLOURS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300")
GOALS = ("MIL", "SCI", "CIV", "ECO", "WON", "GLD")
GOAL_NAMES = {"MIL": "military", "SCI": "science", "CIV": "civilian",
              "ECO": "economy", "WON": "wonders", "GLD": "guilds"}
FIXED = ("SCI", "CIV", "MIL", "GLD", "WON", "ECO")
POSTC = "main_arm/postC_eval_seed{s}"
WIN_RATE_LABEL = "Win rate [%]"
LABEL_BOX = dict(facecolor=SURFACE, edgecolor="none", pad=0.8)
SEEDS = range(3)


# --------------------------------------------------------------------------- #
# Loading                                                                      #
# --------------------------------------------------------------------------- #

def _rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _win_rate(path: Path) -> float:
    return float(np.mean([float(r["won"]) for r in _rows(path)]))


def flat_seed_win_rates() -> list[float]:
    """The pooled flat file holds seeds 0, 1, 2 as consecutive blocks of 300."""
    rows = _rows(DATA / "_pooled_flat_games.csv")
    return [float(np.mean([float(r["won"]) for r in rows[300 * k:300 * (k + 1)]])) for k in SEEDS]


def arm_seed_win_rates(run: str, arm: str) -> list[float]:
    return [_win_rate(DATA / run.format(s=s) / "arms" / f"{arm}_games.csv") for s in SEEDS]


def centred_mean(values: np.ndarray, window: int = 9) -> np.ndarray:
    """Centred rolling mean over ``window`` evaluations, truncated at both ends."""
    half = window // 2
    return np.array([values[max(0, i - half):i + half + 1].mean() for i in range(len(values))])


def hrl_curves() -> list[tuple[np.ndarray, np.ndarray]]:
    curves = []
    for s in SEEDS:
        rows = _rows(DATA / f"ablation_entropy/main_ce005_seed{s}/eval_history.csv")
        steps = np.array([float(r["env_steps"]) for r in rows])
        rate = np.array([float(r["win_rate"]) for r in rows])
        curves.append((steps, centred_mean(rate)))
    return curves


def flat_curves() -> list[tuple[np.ndarray, np.ndarray]]:
    curves = []
    for s in SEEDS:
        rows = _rows(DATA / f"flat_conv/flat_conv_seed{s}/eval_history.csv")
        steps = np.array([float(r["timesteps"]) for r in rows])
        rate = np.array([float(r["win_rate"]) for r in rows])
        curves.append((steps, centred_mean(rate)))
    return curves


# A point of the aggregated learning curve needs at least this many seeds.
MIN_SEEDS = 2


def reach(curves: list[tuple[np.ndarray, np.ndarray]]) -> float:
    """The last step that at least ``MIN_SEEDS`` of the seeds' curves reach."""
    ends = sorted((steps[-1] for steps, _ in curves), reverse=True)
    return ends[MIN_SEEDS - 1]


def seed_grid(curves: list[tuple[np.ndarray, np.ndarray]], end: float):
    """The seeds' curves on a 20k-step grid up to ``end``; NaN where a seed has stopped."""
    grid = np.arange(20_000, end + 1, 20_000)
    values = np.full((len(curves), len(grid)), np.nan)
    for row, (steps, rate) in zip(values, curves):
        covered = grid <= steps[-1]
        row[covered] = np.interp(grid[covered], steps, rate)
    return grid, values


def bootstrap_band(curves, end: float, confidence: float = 0.95):
    """Mean over the available seeds with a pointwise percentile bootstrap interval.

    This is the interval estimate of Agarwal et al. (2021, the rliable library):
    an aggregate over runs with a percentile bootstrap confidence interval that
    resamples the runs. With one task the stratified bootstrap resamples the
    seeds with replacement. At each step the seeds that have reached it are used;
    with two or three seeds all equally likely resamples are enumerated, so the
    interval is the exact limit of rliable's Monte Carlo estimate. The
    interquartile mean of three values equals their mean.

    Returns the grid, the mean, the interval and the number of seeds per point.
    """
    grid, values = seed_grid(curves, end)
    present = ~np.isnan(values)
    mean = np.full(len(grid), np.nan)
    low, high = mean.copy(), mean.copy()
    tail = (1.0 - confidence) / 2.0
    for pattern in {tuple(col) for col in present.T}:
        seeds = [i for i, here in enumerate(pattern) if here]
        columns = np.all(present == np.array(pattern)[:, None], axis=0)
        sub = values[np.ix_(seeds, columns)]
        resamples = np.array(list(itertools.product(range(len(seeds)), repeat=len(seeds))))
        means = sub[resamples].mean(axis=1)
        mean[columns] = sub.mean(axis=0)
        low[columns] = np.quantile(means, tail, axis=0, method="inverted_cdf")
        high[columns] = np.quantile(means, 1.0 - tail, axis=0, method="inverted_cdf")
    return grid, mean, low, high, present.sum(axis=0)


# --------------------------------------------------------------------------- #
# Shared helpers                                                               #
# --------------------------------------------------------------------------- #

def _title(ax, text: str, legend_rows: int = 0) -> None:
    ax.set_title(text, loc="left", pad=8 + 14 * legend_rows, fontsize=10, fontweight="bold",
                 color=TEXT)


def _top_legend(ax, handles, labels, ncol, anchor_y=1.0, **kwargs) -> None:
    options = dict(frameon=False, handlelength=2.2, columnspacing=1.6, borderaxespad=0.2)
    options.update(kwargs)
    ax.legend(handles, labels, ncol=ncol, loc="lower left", bbox_to_anchor=(0.0, anchor_y),
              **options)


def _save(fig, out_dirs: list[Path], name: str) -> None:
    for out_dir in out_dirs:
        out_dir.mkdir(parents=True, exist_ok=True)
        # No creation date, so redrawing unchanged data gives byte-identical files.
        fig.savefig(out_dir / f"{name}.pdf", bbox_inches="tight", pad_inches=0.03,
                    metadata={"CreationDate": None})
    print(f"  wrote {name}.pdf")


# --------------------------------------------------------------------------- #
# Figures                                                                      #
# --------------------------------------------------------------------------- #

def figure_learning_curves(out: list[Path]) -> None:
    """Figure 6.1: mean over seeds with a 95% bootstrap band (rliable style), in percent."""
    import matplotlib.pyplot as plt
    from matplotlib.legend_handler import HandlerTuple
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    arms = ((flat_curves(), FLAT), (hrl_curves(), HRL))
    # Both curves run as far as at least two seeds of each arm reach, and end at
    # the same step count, which is the same number of 18-step episodes.
    end = min(reach(curves) for curves, _ in arms)
    fig, ax = plt.subplots(figsize=(0.92 * TEXT_WIDTH_IN, 3.25))
    for curves, colour in arms:
        grid, mean, low, high, _ = bootstrap_band(curves, end)
        x = grid / 1e6
        ax.fill_between(x, 100 * low, 100 * high, color=colour, alpha=0.2, linewidth=0,
                        zorder=2)
        ax.plot(x, 100 * mean, color=colour, linewidth=2.0, solid_capstyle="round",
                solid_joinstyle="round", zorder=3)

    x_end = 5.5
    greedy = 100 * _win_rate(DATA / "baseline_greedy/games.csv")
    ax.axhline(greedy, color=REFERENCE, linestyle=(0, (4, 2)), linewidth=1.0, zorder=1)
    # Above the line on the left: the flat curve is already above 50% there and
    # the hierarchy's band stays below the line.
    ax.text(0.45, greedy + 1.5, f"greedy rule bot ({greedy:.1f}%)", ha="left", va="bottom",
            fontsize=8, color=TEXT)

    ax.set_xlim(0, x_end)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Environment steps [millions]")
    ax.set_ylabel(WIN_RATE_LABEL)
    ax.grid(axis="y", visible=True)
    ax.grid(axis="x", visible=False)
    _despine(ax)
    handles = [(Patch(facecolor=colour, alpha=0.2, linewidth=0),
                Line2D([], [], color=colour, linewidth=2.0)) for colour in (FLAT, HRL)]
    handles += [Patch(facecolor=REFERENCE, alpha=0.25, linewidth=0)]
    labels = ["flat PPO", r"HRL (A$\rightarrow$B$\rightarrow$C)", "95% bootstrap CI"]
    _top_legend(ax, handles, labels, ncol=3, handler_map={tuple: HandlerTuple(ndivide=1)})
    _title(ax, "Learning curves of both arms", legend_rows=1)
    fig.tight_layout()
    _save(fig, out, "fig_learning_curves")
    plt.close(fig)


def figure_final_winrate(out: list[Path]) -> None:
    """Figure 6.2: mean over seeds with a +-1 s.d. bar, value at the tip."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    arms = [("flat PPO", flat_seed_win_rates(), FLAT),
            ("HRL, learned manager", arm_seed_win_rates(POSTC, "learned-manager"), HRL)]
    arms += [(f"fixed goal: {g}", arm_seed_win_rates(POSTC, f"scripted-fixed_{g}"), SCRIPTED)
             for g in FIXED]
    arms += [("scripted: uniform", arm_seed_win_rates(POSTC, "scripted-uniform"), SCRIPTED),
             ("scripted: age schedule", arm_seed_win_rates(POSTC, "scripted-age"), SCRIPTED)]
    baselines = [("greedy rule bot", _win_rate(DATA / "baseline_greedy/games.csv")),
                 ("random", _win_rate(DATA / "baseline_random/games.csv"))]

    # Rows top to bottom, with a blank row between the three groups.
    y, pos = [], 0.0
    for i in range(len(arms) + len(baselines)):
        if i in (2, len(arms)):
            pos += 0.6
        y.append(pos)
        pos += 1.0
    y = np.array(y)

    fig, ax = plt.subplots(figsize=(0.92 * TEXT_WIDTH_IN, 3.9))
    for (name, seeds, colour), yy in zip(arms, y):
        mean, sd = 100 * float(np.mean(seeds)), 100 * float(np.std(seeds))
        ax.barh(yy, mean, height=0.62, color=colour, zorder=3)
        ax.errorbar(mean, yy, xerr=sd, fmt="none", ecolor=INK_SECONDARY, elinewidth=0.9,
                    capsize=2.5, capthick=0.9, zorder=4)
        ax.text(mean + sd + 1.2, yy, f"{mean:.1f}%", va="center", fontsize=7.5,
                color=TEXT, bbox=LABEL_BOX, zorder=5)
    for (name, rate), yy in zip(baselines, y[len(arms):]):
        rate = 100 * rate
        ax.barh(yy, rate, height=0.62, color=BASELINE, zorder=3)
        ax.text(rate + 1.2, yy, f"{rate:.1f}%", va="center", fontsize=7.5, color=TEXT,
                bbox=LABEL_BOX, zorder=5)

    ax.axvline(100 / 3, color=REFERENCE, linestyle=(0, (1, 2)), linewidth=1.0, zorder=2)
    ax.set_yticks(y)
    ax.set_yticklabels([a[0] for a in arms] + [b[0] for b in baselines])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel(WIN_RATE_LABEL)
    ax.grid(axis="x", visible=True)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    _despine(ax, keep=("bottom",))
    handles = [Line2D([], [], color=REFERENCE, linestyle=(0, (1, 2)), linewidth=1.0),
               Line2D([], [], color=INK_SECONDARY, marker="|", linestyle="none", markersize=7)]
    labels = ["chance (33.3%)", "$\\pm$1 s.d. over three seeds"]
    _top_legend(ax, handles, labels, ncol=2, handlelength=1.6)
    _title(ax, "Final win rate of every arm", legend_rows=1)
    fig.tight_layout()
    _save(fig, out, "fig_final_winrate")
    plt.close(fig)


def figure_goal_usage(out: list[Path]) -> None:
    """Figure 6.3: share of the manager decisions per age, by goal, pooled over seeds."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    rows = [r for s in SEEDS
            for r in _rows(DATA / POSTC.format(s=s) / "arms" / "learned-manager_goal_log.csv")]
    ages = (1, 2, 3)
    per_age = {a: [r["goal"] for r in rows if int(r["age"]) == a] for a in ages}
    share = {(a, g): 100 * per_age[a].count(g) / len(per_age[a]) for a in ages for g in GOALS}

    fig, ax = plt.subplots(figsize=(0.80 * TEXT_WIDTH_IN, 3.3))
    bottom = np.zeros(len(ages))
    for goal, colour in zip(GOALS, GOAL_COLOURS):
        heights = np.array([share[(a, goal)] for a in ages])
        ax.bar(ages, heights, bottom=bottom, width=0.56, color=colour, edgecolor=SURFACE,
               linewidth=1.0, zorder=3)
        for a, h, b in zip(ages, heights, bottom):
            if h >= 6.0:
                ink = TEXT
                ax.text(a, b + h / 2, f"{h:.0f}%", ha="center", va="center", fontsize=8,
                        color=ink, fontweight="bold", zorder=4)
        bottom += heights

    ax.set_xticks(ages)
    ax.set_xticklabels([f"age {a}" for a in ages])
    ax.set_xlim(0.45, 3.55)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Game age")
    ax.set_ylabel("Share of goal choices [%]")
    ax.grid(axis="y", visible=True)
    ax.grid(axis="x", visible=False)
    ax.tick_params(axis="x", length=0)
    _despine(ax)
    handles = [Patch(color=c) for c in reversed(GOAL_COLOURS)]
    labels = [f"{g} ({GOAL_NAMES[g]})" for g in reversed(GOALS)]
    ax.legend(handles, labels, loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False,
              handlelength=1.2, labelspacing=0.7)
    _title(ax, "Manager goal selection by age")
    fig.tight_layout()
    _save(fig, out, "fig_goal_usage")
    plt.close(fig)


def figure_score_composition(out: list[Path]) -> None:
    """Figure 6.4: mean victory points per game, by scoring category."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    cats = ["military", "treasury", "wonders", "civilian", "commercial", "guilds", "science"]
    hrl_rows = [r for s in SEEDS
                for r in _rows(DATA / POSTC.format(s=s) / "arms" / "learned-manager_games.csv")]
    sources = [("flat PPO", _rows(DATA / "_pooled_flat_games.csv"), FLAT),
               ("HRL", hrl_rows, HRL),
               ("greedy rule bot", _rows(DATA / "baseline_greedy/games.csv"), SCRIPTED)]

    fig, ax = plt.subplots(figsize=(0.92 * TEXT_WIDTH_IN, 3.2))
    x = np.arange(len(cats))
    width = 0.27
    for k, (name, rows, colour) in enumerate(sources):
        means = [np.mean([float(r[f"score_{c}"]) for r in rows]) for c in cats]
        ax.bar(x + (k - 1) * width, means, width=width, color=colour, edgecolor=SURFACE,
               linewidth=0.8, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels([c.capitalize() for c in cats])
    ax.set_xlabel("Scoring category")
    ax.set_ylabel("Victory points per game [VP]")
    ax.set_ylim(0, 25)
    ax.grid(axis="y", visible=True)
    ax.grid(axis="x", visible=False)
    ax.tick_params(axis="x", length=0)
    _despine(ax)
    _top_legend(ax, [Patch(color=s[2]) for s in sources], [s[0] for s in sources], ncol=3,
                handlelength=1.4)
    _title(ax, "Victory points by scoring category", legend_rows=1)
    fig.tight_layout()
    _save(fig, out, "fig_score_composition")
    plt.close(fig)


def figure_robustness(out: list[Path]) -> None:
    """Figure 6.5: both arms under each held-out condition, mean +- 1 s.d."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    conditions = [("baseline", "3 players\nseat 0\nrandom sides\n(as in training)", 100 / 3),
                  ("seat2", "3 players\nseat 2\nrandom sides", 100 / 3),
                  ("players4", "4 players\nseat 0\nrandom sides", 100 / 4),
                  ("night", "3 players\nseat 0\nnight sides", 100 / 3)]
    fig, ax = plt.subplots(figsize=(0.92 * TEXT_WIDTH_IN, 3.4))
    width = 0.34
    for i, (key, _, chance) in enumerate(conditions):
        flat = [_win_rate(DATA / f"robustness/{key}/flat_seed{s}/games.csv") for s in SEEDS]
        hrl = [_win_rate(DATA / f"robustness/{key}/hrl_seed{s}/arms/learned-manager_games.csv")
               for s in SEEDS]
        for offset, seeds, colour in ((-width / 2, flat, FLAT), (width / 2, hrl, HRL)):
            mean, sd = 100 * float(np.mean(seeds)), 100 * float(np.std(seeds))
            ax.bar(i + offset, mean, width=width, color=colour, edgecolor=SURFACE,
                   linewidth=0.8, zorder=3)
            ax.errorbar(i + offset, mean, yerr=sd, fmt="none", ecolor=INK_SECONDARY,
                        elinewidth=0.9, capsize=2.5, capthick=0.9, zorder=4)
            ax.text(i + offset, mean + sd + 2.0, f"{mean:.1f}%", ha="center", va="bottom",
                    fontsize=7.5, color=TEXT)
        ax.plot([i - 0.42, i + 0.42], [chance, chance], color=INK_PRIMARY, linewidth=1.0,
                solid_capstyle="butt", zorder=5)

    ax.set_xticks(range(len(conditions)))
    ax.set_xticklabels([c[1] for c in conditions], fontsize=8, linespacing=1.15)
    ax.set_xlim(-0.6, len(conditions) - 0.4)
    ax.set_ylim(0, 100)
    ax.set_ylabel(WIN_RATE_LABEL)
    ax.grid(axis="y", visible=True)
    ax.grid(axis="x", visible=False)
    ax.tick_params(axis="x", length=0)
    _despine(ax)
    handles = [Patch(color=FLAT), Patch(color=HRL),
               Line2D([], [], color=INK_PRIMARY, linewidth=1.0),
               Line2D([], [], color=INK_SECONDARY, marker="|", linestyle="none", markersize=7)]
    labels = ["flat PPO", "chance level (33.3%, or 25% with 4 players)", "HRL",
              "$\\pm$1 s.d. over three seeds"]
    handles = [handles[0], handles[2], handles[1], handles[3]]
    _top_legend(ax, handles, labels, ncol=2, handlelength=1.6)
    _title(ax, "Held-out playing conditions", legend_rows=2)
    fig.tight_layout()
    _save(fig, out, "fig_robustness")
    plt.close(fig)


def figure_ablations(out: list[Path]) -> None:
    """Figure 6.6: (a) intrinsic weight alpha, (b) manager decisions per game."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    flat_win = 100 * float(np.mean(flat_seed_win_rates()))
    alpha_runs = {0.0: "ablation_alpha/alpha0_seed{s}_eval", 0.5: POSTC,
                  1.0: "ablation_alpha/alpha1_seed{s}_eval"}
    k_runs = {1: (18, "ablation_k/k18_seed{s}_eval"), 3: (6, POSTC),
              6: (3, "ablation_k/k3_seed{s}_eval"), 9: (2, "ablation_k/k2_seed{s}_eval")}

    def goal_effect(run: str) -> float:
        spreads = []
        for s in SEEDS:
            rates = [_win_rate(DATA / run.format(s=s) / "arms" / f"scripted-fixed_{g}_games.csv")
                     for g in FIXED]
            spreads.append(max(rates) - min(rates))
        return 100 * float(np.mean(spreads))

    def best_fixed(run: str) -> float:
        return 100 * float(np.mean([max(_win_rate(DATA / run.format(s=s) / "arms" /
                                            f"scripted-fixed_{g}_games.csv") for g in FIXED)
                              for s in SEEDS]))

    marker = dict(markersize=6.5, markeredgecolor=SURFACE, markeredgewidth=1.2)
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(0.98 * TEXT_WIDTH_IN, 3.3), sharey=True)

    alphas = sorted(alpha_runs)
    seeds = [100 * np.array(arm_seed_win_rates(alpha_runs[a], "learned-manager")) for a in alphas]
    ax_a.errorbar(alphas, [np.mean(s) for s in seeds], yerr=[np.std(s) for s in seeds],
                  color=HRL, linewidth=2.0, marker="o", ecolor=HRL, elinewidth=1.0, capsize=3,
                  capthick=1.0, zorder=4, **marker)
    ax_a.set_xticks(alphas)
    ax_a.set_xticklabels([f"{a:g}\ngoal effect\n{goal_effect(alpha_runs[a]):.1f} pp" for a in alphas],
                         fontsize=8, linespacing=1.15)
    ax_a.set_xlim(-0.15, 1.15)
    ax_a.set_xlabel("Intrinsic reward weight $\\alpha$ [–]")
    ax_a.set_ylabel(WIN_RATE_LABEL)
    ax_a.axhline(100 / 3, color=REFERENCE, linestyle=(0, (1, 2)), linewidth=1.0, zorder=1)
    _title(ax_a, "(a) Intrinsic reward weight")

    decisions = sorted(k_runs)
    dodge = 0.2
    seeds = [100 * np.array(arm_seed_win_rates(k_runs[d][1], "learned-manager")) for d in decisions]
    ax_b.plot([d + dodge for d in decisions], [best_fixed(k_runs[d][1]) for d in decisions],
              color=REFERENCE, linewidth=1.2, linestyle=(0, (3, 1.5)), marker="s",
              markerfacecolor=SURFACE, markeredgecolor=REFERENCE, markeredgewidth=1.3,
              markersize=6, zorder=3)
    ax_b.errorbar([d - dodge for d in decisions], [np.mean(s) for s in seeds],
                  yerr=[np.std(s) for s in seeds], color=HRL, linewidth=2.0, marker="o",
                  ecolor=HRL, elinewidth=1.0, capsize=3, capthick=1.0, zorder=4, **marker)
    ax_b.set_xticks(decisions)
    ax_b.set_xticklabels([f"{d}\n(K = {k_runs[d][0]})" for d in decisions], fontsize=8,
                         linespacing=1.15)
    ax_b.set_xlim(0, 10)
    ax_b.set_xlabel("Manager decision frequency\n[decisions per game]")
    _title(ax_b, "(b) Manager decision frequency")

    for ax in (ax_a, ax_b):
        ax.axhline(flat_win, color=FLAT, linestyle=(0, (4, 2)), linewidth=1.2, zorder=2)
        ax.set_ylim(0, 100)
        ax.grid(axis="y", visible=True)
        ax.grid(axis="x", visible=False)
        _despine(ax)

    handles = [Line2D([], [], color=HRL, linewidth=2.0, marker="o", **marker),
               Line2D([], [], color=REFERENCE, linewidth=1.2, linestyle=(0, (3, 1.5)), marker="s",
                      markerfacecolor=SURFACE, markeredgecolor=REFERENCE, markeredgewidth=1.3,
                      markersize=6),
               Line2D([], [], color=FLAT, linestyle=(0, (4, 2)), linewidth=1.2),
               Line2D([], [], color=REFERENCE, linestyle=(0, (1, 2)), linewidth=1.0)]
    labels = ["learned manager (mean $\\pm$ 1 s.d.)", "best fixed goal",
              f"flat PPO ({flat_win:.1f}%)", "chance (33.3%)"]
    fig.legend(handles, labels, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.0),
               frameon=False, handlelength=2.2, columnspacing=1.4)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    _save(fig, out, "fig_ablations")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw the Chapter 6 thesis figures.")
    parser.add_argument("--out", nargs="+", default=["figures"],
                        help="one or more image directories to write the PDFs into")
    args = parser.parse_args()

    import matplotlib as mpl

    _style()
    mpl.rcParams.update({"pdf.fonttype": 42, "axes.titlelocation": "left",
                         "grid.color": GRIDLINE, "xtick.labelcolor": TEXT})
    out = [Path(p) for p in args.out]
    for draw in (figure_learning_curves, figure_final_winrate, figure_goal_usage,
                 figure_score_composition, figure_robustness, figure_ablations):
        draw(out)


if __name__ == "__main__":
    main()
