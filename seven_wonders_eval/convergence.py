"""Convergence detection for run-to-convergence training.

The revised protocol trains both arms to convergence rather than to a fixed
budget, so "converged" needs an operational definition that can be applied
online, identically to the flat and hierarchical arms. Two design points matter.

**The statistic is a trailing regression slope, not a running best.** Periodic
evaluation uses 40-50 games, so one margin carries a standard error far larger
than the improvements being measured late in training. Stopping on "no new best
evaluation" therefore hands the decision to sampling noise: on the 3.2M
baseline, seed 0's best single evaluation landed at 1.80M even though its final
15% is significantly better than the 15% before it (pooled +0.95 VP,
p < 0.001). Simulated at that noise level, a running-best rule stops 199/200
runs that are genuinely still improving at 1 VP per 1M steps; smoothing the
metric first only brings that to 153/200. Fitting a slope over a trailing window
and asking whether improvement can be ruled out brings it to 2/200 while still
detecting a flat curve in 100% of trials, a median 1.2M steps after it flattens.

**The learning rate must be constant.** Under a schedule annealing to 3e-5 every
curve flattens at its budget because the step size vanished, so any convergence
test would be measuring the schedule. Pair ``--patience`` with ``--lr constant``.

Calibration (``window=60``, ``min_slope=0.4`` VP per 1M steps, ``patience=3``,
one-sided 95%): stops none of the three 3.2M baseline seeds, whose final-window
slopes are +1.9 to +2.5 VP per 1M steps and so are plainly still learning.
"""

from __future__ import annotations

import math
from collections import deque

DEFAULT_WINDOW = 60        # evaluations in the trailing regression
DEFAULT_MIN_SLOPE = 0.4    # VP of mean margin per 1M environment steps
DEFAULT_PATIENCE = 3       # consecutive windows that must rule out improvement
Z_95 = 1.645               # one-sided normal quantile


def trailing_slope(steps, margins) -> tuple[float, float]:
    """OLS slope of margin on environment steps, and its upper 95% bound.

    Returned in victory points per 1M environment steps. The upper bound is what
    the stopping rule uses: it answers "can I rule out that this run is still
    improving faster than ``min_slope``?", which is the question convergence
    actually asks. A plain point estimate would stop on any downward noise
    excursion.
    """
    n = len(steps)
    if n < 3:
        return 0.0, float("inf")
    x = [s / 1e6 for s in steps]
    y = list(margins)
    xm = sum(x) / n
    ym = sum(y) / n
    sxx = sum((xi - xm) ** 2 for xi in x)
    if sxx == 0.0:
        return 0.0, float("inf")
    slope = sum((xi - xm) * (yi - ym) for xi, yi in zip(x, y)) / sxx
    resid = sum((yi - (ym + slope * (xi - xm))) ** 2 for xi, yi in zip(x, y))
    stderr = math.sqrt((resid / (n - 2)) / sxx)
    return slope, slope + Z_95 * stderr


class ConvergenceDetector:
    """Fires once improvement over a trailing window can be ruled out.

    ``update(env_steps, margin)`` returns True when the run should stop.
    Disabled (never fires) when ``patience`` is 0, which is the default, so
    existing commands behave exactly as before.
    """

    def __init__(self, patience: int = 0, window: int = DEFAULT_WINDOW,
                 min_slope: float = DEFAULT_MIN_SLOPE) -> None:
        self.patience = int(patience)
        self.window = max(int(window), 3)
        self.min_slope = float(min_slope)
        self.confirmations = 0
        self.slope = float("nan")
        self.slope_ub = float("nan")
        self._steps: deque[float] = deque(maxlen=self.window)
        self._margins: deque[float] = deque(maxlen=self.window)

    @property
    def enabled(self) -> bool:
        return self.patience > 0

    def update(self, env_steps: float, margin: float) -> bool:
        self._steps.append(float(env_steps))
        self._margins.append(float(margin))
        if len(self._steps) < self.window:
            return False           # not enough history to judge yet
        self.slope, self.slope_ub = trailing_slope(self._steps, self._margins)
        if self.slope_ub < self.min_slope:
            self.confirmations += 1
        else:
            self.confirmations = 0
        return self.enabled and self.confirmations >= self.patience

    def seed(self, rows) -> None:
        """Replay a resumed run's curve so patience is not silently reset.

        Without this, an interrupted run would restart its convergence test and
        a policy that had already plateaued would train on indefinitely.
        """
        for env_steps, margin in rows:
            self.update(env_steps, margin)

    def reason(self) -> str:
        return (f"trailing slope over {self.window} evaluations is "
                f"{self.slope:+.2f} VP/1M steps (upper 95% bound "
                f"{self.slope_ub:+.2f} < {self.min_slope}) for "
                f"{self.confirmations} consecutive windows")
