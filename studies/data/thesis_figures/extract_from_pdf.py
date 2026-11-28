"""Recover the two thesis series whose raw logs were never frozen in the repo.

The flat-PPO learning curves (Figure 6.1) and the learned manager's goal
choices by age (Figure 6.3) existed only as the vector PDFs of an earlier
version of the thesis figures (development commit 1c05395, not included here).
The raw inputs (the flat runs' eval_history.csv and the headline
learned-manager_goal_log.csv) stayed on the Komondor cluster. This script reads
the drawn geometry back out of those PDFs and writes it as CSV, so the redrawn
figures show exactly the values the original ones showed.

Given those two PDFs as lc.pdf and gu.pdf:

    python -I studies/data/thesis_figures/extract_from_pdf.py lc.pdf gu.pdf studies/data/thesis_figures

Only the PDF operators that matplotlib's backend emits are handled. Axis
positions are calibrated from the drawn gridlines, whose data values are the
tick values printed on the original figures.
"""

from __future__ import annotations

import csv
import re
import sys
import zlib
from pathlib import Path

import numpy as np

NUM = re.compile(rb"^-?\d*\.?\d+(?:[eE]-?\d+)?$")
GOALS = ("MIL", "SCI", "CIV", "ECO", "WON", "GLD")
# Stack order and fill colours of the original goal-usage figure (matplotlib tab10).
GOAL_FILL = {
    (0.122, 0.467, 0.706): "MIL", (1.0, 0.498, 0.055): "SCI", (0.173, 0.627, 0.173): "CIV",
    (0.839, 0.153, 0.157): "ECO", (0.58, 0.404, 0.741): "WON", (0.549, 0.337, 0.294): "GLD",
}
FLAT_STROKE = (0.106, 0.424, 0.659)


def page_content(path: Path) -> bytes:
    data = path.read_bytes()
    best = b""
    for m in re.finditer(rb"<<(.*?)>>\s*stream\r?\n", data, re.S):
        start = m.end()
        raw = data[start:data.index(b"endstream", start)].rstrip(b"\r\n")
        if b"FlateDecode" in m.group(1):
            try:
                raw = zlib.decompress(raw)
            except zlib.error:
                continue
        if raw.count(b" l\n") + raw.count(b" re\n") > best.count(b" l\n") + best.count(b" re\n"):
            best = raw
    return best


def drawn_items(content: bytes) -> list[dict]:
    """Every stroked or filled path, with its colour, width and absolute points."""
    content = re.sub(rb"BT.*?ET", b" ", content, flags=re.S)
    stack, items, path, cur = [], [], [], []
    gs = {"ctm": (1, 0, 0, 1, 0, 0), "stroke": None, "fill": None, "lw": 1.0}
    saved = []

    def at(x, y):
        a, b, c, d, e, f = gs["ctm"]
        return (a * x + c * y + e, b * x + d * y + f)

    for tok in re.findall(rb"\[[^\]]*\]|/[^\s/\[\]()<>]+|[^\s\[\]/]+", content):
        if NUM.match(tok):
            stack.append(float(tok))
            continue
        op = tok.decode()
        if op == "q":
            saved.append(dict(gs))
        elif op == "Q" and saved:
            gs = saved.pop()
        elif op == "cm":
            a2, b2, c2, d2, e2, f2 = stack[-6:]
            a, b, c, d, e, f = gs["ctm"]
            gs["ctm"] = (a2 * a + b2 * c, a2 * b + b2 * d, c2 * a + d2 * c,
                         c2 * b + d2 * d, e2 * a + f2 * c + e, e2 * b + f2 * d + f)
        elif op == "RG":
            gs["stroke"] = tuple(round(v, 3) for v in stack[-3:])
        elif op == "rg":
            gs["fill"] = tuple(round(v, 3) for v in stack[-3:])
        elif op == "G":
            gs["stroke"] = (round(stack[-1], 3),) * 3
        elif op == "g":
            gs["fill"] = (round(stack[-1], 3),) * 3
        elif op == "w":
            gs["lw"] = stack[-1]
        elif op == "m":
            if cur:
                path.append(cur)
            cur = [at(*stack[-2:])]
        elif op in ("l", "c"):
            cur.append(at(*stack[-2:]))
        elif op == "re":
            x, y, w, h = stack[-4:]
            if cur:
                path.append(cur)
            cur = []
            path.append([at(x, y), at(x + w, y), at(x + w, y + h), at(x, y + h)])
        elif op in ("S", "f", "B", "n"):
            if cur:
                path.append(cur)
            if op != "n":
                items.append({"op": op, "stroke": gs["stroke"], "fill": gs["fill"],
                              "lw": gs["lw"], "paths": path})
            path, cur = [], []
        if not tok.startswith((b"[", b"/")):
            stack = [] if op not in ("q", "Q") else stack
        else:
            stack.append(tok.decode())
    return items


def gridlines(items: list[dict]) -> tuple[list[float], list[float]]:
    vertical, horizontal = [], []
    for it in items:
        if it["op"] == "S" and it["lw"] == 0.5 and it["stroke"][0] > 0.6:
            (x0, y0), (x1, y1) = it["paths"][0][:2]
            if abs(x0 - x1) < 1e-6:
                vertical.append(x0)
            else:
                horizontal.append(y0)
    return sorted(vertical), sorted(horizontal)


def linear(positions: list[float], values: list[float]):
    slope, offset = np.polyfit(positions, values, 1)
    span = max(values) - min(values)
    assert np.abs(np.polyval([slope, offset], positions) - values).max() < 1e-5 * span
    return lambda p: slope * np.asarray(p) + offset


def flat_curves(pdf: Path, out: Path) -> None:
    items = drawn_items(page_content(pdf))
    vertical, horizontal = gridlines(items)
    to_steps = linear(vertical, [k * 1e6 for k in range(len(vertical))])   # ticks 0..7 M
    to_rate = linear(horizontal, np.linspace(0.0, 1.0, len(horizontal)))   # ticks 0..1
    lines = [it for it in items if it["op"] == "S" and it["lw"] == 1.2
             and it["stroke"] == FLAT_STROKE and len(it["paths"][0]) > 10]
    assert len(lines) == 3, len(lines)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["seed", "env_steps", "win_rate_smoothed"])
        for seed, line in enumerate(lines):
            pts = np.array(line["paths"][0])
            steps = to_steps(pts[:, 0])
            # Evaluations fall every 20,000 steps; the PDF stores positions to
            # about 25 steps, so snapping to the grid recovers them exactly.
            snapped = np.round(steps / 20_000) * 20_000
            assert np.abs(steps - snapped).max() < 100, np.abs(steps - snapped).max()
            for s, r in zip(snapped, to_rate(pts[:, 1])):
                writer.writerow([seed, int(s), f"{r:.5f}"])
    print(f"wrote {out}")


def goal_usage(pdf: Path, out: Path) -> None:
    items = drawn_items(page_content(pdf))
    _, horizontal = gridlines(items)
    to_pct = linear(horizontal, [20.0 * k for k in range(len(horizontal))])  # ticks 0..100 %
    columns: dict[float, dict[str, float]] = {}
    for it in items:
        if it["op"] != "f" or it["fill"] not in GOAL_FILL:
            continue
        pts = np.array(it["paths"][0])
        if pts[:, 1].min() < horizontal[0] - 0.5:      # legend swatches sit above the axes
            continue
        if pts[:, 1].min() > horizontal[-1]:
            continue
        x = round(float(pts[:, 0].min()), 1)
        height = float(to_pct(pts[:, 1].max()) - to_pct(pts[:, 1].min()))
        columns.setdefault(x, {})[GOAL_FILL[it["fill"]]] = height
    columns = {x: c for x, c in columns.items() if len(c) == len(GOALS)}
    assert len(columns) == 3, columns
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["age", "goal", "decisions", "of_decisions", "share_pct"])
        for age, x in enumerate(sorted(columns), start=1):
            # 3 seeds x 300 games, one decision per age: 900 decisions per column.
            counts = {g: columns[x][g] * 9 for g in GOALS}
            for g in GOALS:
                assert abs(counts[g] - round(counts[g])) < 1e-3, (age, g, counts[g])
            assert sum(round(v) for v in counts.values()) == 900
            for g in GOALS:
                n = round(counts[g])
                writer.writerow([age, g, n, 900, f"{100 * n / 900:.2f}"])
    print(f"wrote {out}")


if __name__ == "__main__":
    curves_pdf, usage_pdf, out_dir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    flat_curves(curves_pdf, out_dir / "flat_learning_curves.csv")
    goal_usage(usage_pdf, out_dir / "goal_usage_by_age.csv")
