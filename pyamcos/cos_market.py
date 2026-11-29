"""Market inputs and exercise-date grids for the COS engine.

Conventions
-----------
* Times are year fractions from the valuation date (t = 0).
* Dividends are discrete proportional: at ex-date t_d the spot drops
  S(t_d+) = (1 - delta) * S(t_d-). Exercise is allowed at t_d- (cum-dividend).
* Flat r, q, sigma for now. q is a continuous borrow cost / yield (default 0).
"""
from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Dividend:
    t: float        # ex-date, year fraction
    delta: float    # proportional drop, e.g. 0.01 for 1 %


@dataclass(frozen=True)
class Market:
    spot: float
    rate: float
    sigma: float
    q: float = 0.0
    dividends: tuple[Dividend, ...] = field(default_factory=tuple)

    def divs_in(self, t0: float, t1: float) -> list[Dividend]:
        """Dividends with t0 <= t_d < t1. A drop at t0 is still ahead (at t = 0: tonight's ex-date, exercise
        allowed before it); an ex-date at expiry has no effect."""
        return [d for d in self.dividends if t0 <= d.t < t1]

    def with_sigma(self, sigma: float) -> Market:
        return Market(self.spot, self.rate, sigma, self.q, self.dividends)

    def div_factor(self, T: float) -> float:
        """prod (1 - delta) over ex-dates in [0, T)."""
        f = 1.0
        for d in self.divs_in(0.0, T):
            f *= 1.0 - d.delta
        return f


def make_dividends(pairs: Sequence[tuple[float, float]]) -> tuple[Dividend, ...]:
    return tuple(sorted((Dividend(t, dl) for t, dl in pairs), key=lambda d: d.t))


@dataclass(frozen=True)
class Step:
    t0: float
    t1: float
    log_shift: float   # ln(1 - delta) applied in this step (drop at t0+), else 0

    @property
    def dt(self) -> float:
        return self.t1 - self.t0


def exercise_grid(mkt: Market, T: float, n_base: int, level: int = 0,
                  ex_dates_only: bool = False) -> list[Step]:
    """Exercise dates = ex-dates (cum-dividend) + uniform refinement + expiry.

    Each segment between consecutive ex-dates (and 0, T) gets
    n_i = max(1, ceil(n_base * len_i / T)) * 2**level steps, so that doubling
    `level` halves every step: what Richardson extrapolation needs.
    With ex_dates_only, the nodes are just the ex-dates and T (exact
    exercise set for an American call when q <= 0 and r >= 0).
    The dividend drop at ex-date t_d is carried by the step that *starts* at t_d,
    because the node value at t_d is the cum-dividend (pre-drop) value.
    """
    divs = mkt.divs_in(0.0, T)
    knots = [0.0] + [d.t for d in divs if d.t > 0.0] + [T]   # a drop at t = 0 rides on the first step
    shift_at = {d.t: math.log1p(-d.delta) for d in divs}
    steps: list[Step] = []
    for a, b in itertools.pairwise(knots):
        n = 1 if ex_dates_only else max(1, math.ceil(n_base * (b - a) / T)) * 2 ** level
        h = (b - a) / n
        for j in range(n):
            t0 = a + j * h
            t1 = b if j == n - 1 else a + (j + 1) * h
            steps.append(Step(t0, t1, shift_at.get(a, 0.0) if j == 0 else 0.0))
    return steps
