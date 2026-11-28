"""CLI: aggregate seeds of a training method and compare it to a baseline.

Example (the flat-baseline table of thesis Section 6.2):

    python -m seven_wonders_eval.aggregate_runs \
        --runs runs/flat_conv_seed0 runs/flat_conv_seed1 runs/flat_conv_seed2 \
        --label "flat PPO (shaped)" \
        --baseline studies/data/paired_greedy/games.csv --baseline-label greedy \
        --out studies/data/flat_conv_aggregate
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .compare import aggregate_seeds, load_games, paired_compare, pool

METRICS = (("won", "win rate", 3), ("margin", "score margin", 2),
           ("rank", "mean rank", 3), ("score", "mean score", 2))


def _resolve(path: Path) -> Path:
    """Accept either a run directory or a games CSV."""
    if path.is_dir():
        for name in ("final_eval_games.csv", "games.csv"):
            if (path / name).exists():
                return path / name
        raise SystemExit(f"{path} contains no final_eval_games.csv or games.csv")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate seeds and compare to a baseline.")
    parser.add_argument("--runs", nargs="+", required=True,
                        help="run dirs (or games CSVs), one per seed")
    parser.add_argument("--label", default="method")
    parser.add_argument("--baseline", default=None, help="baseline run dir or games CSV")
    parser.add_argument("--baseline-label", default="baseline")
    parser.add_argument("--out", default=None, help="write markdown + csv here")
    args = parser.parse_args()

    runs = [
        load_games(_resolve(Path(p)), label=Path(p).name.rstrip("/\\"))
        for p in args.runs
    ]
    pooled = pool(runs, args.label)

    lines: list[str] = [
        f"### {args.label} - {len(runs)} seeds × {runs[0].n} games", "",
        "**Per seed**", "",
        "| Seed run | Win rate | Mean margin | Mean rank |",
        "| --- | --: | --: | --: |",
    ]
    for run in runs:
        lines.append(
            f"| `{run.label}` | {run.won.mean():.3f} | {run.margin.mean():+.2f} | {run.rank.mean():.2f} |"
        )

    lines += ["", "**Across seeds** (each seed = one sample; ± is population std)", "",
              "| Metric | Mean ± std [95% CI] | Per-seed values |", "| --- | --- | --- |"]
    for key, name, digits in METRICS:
        agg = aggregate_seeds(runs, metric=key)
        per = ", ".join(f"{v:.{digits}f}" for v in agg.per_seed)
        lines.append(
            f"| {name} | {agg.mean:.{digits}f} ± {agg.std:.{digits}f} "
            f"[{agg.ci_low:.{digits}f}, {agg.ci_high:.{digits}f}] | {per} |"
        )

    if args.baseline:
        base = load_games(_resolve(Path(args.baseline)), label=args.baseline_label)
        lines += ["", f"**Paired comparison vs `{base.label}`** (same deals, "
                      "difference cancels deal luck)", "",
                  "| Metric | Difference [95% CI] | p (Wilcoxon) |", "| --- | --- | --- |"]
        for key, name, digits in METRICS:
            cmp = paired_compare(pooled, base, metric=key)
            p = f"{cmp.p_value:.2e}" if cmp.p_value is not None else "n/a (scipy absent)"
            flag = "" if cmp.significant else " *(n.s.)*"
            lines.append(
                f"| {name} | {cmp.diff:+.{digits}f} "
                f"[{cmp.ci_low:+.{digits}f}, {cmp.ci_high:+.{digits}f}]{flag} | {p} |"
            )

    markdown = "\n".join(lines)
    print(markdown)

    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "aggregate.md").write_text(markdown + "\n", encoding="utf-8")
        print(f"\nwritten: {out / 'aggregate.md'}")


if __name__ == "__main__":
    main()
