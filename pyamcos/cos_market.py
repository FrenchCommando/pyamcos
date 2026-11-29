"""Market inputs and the exercise grid for the COS engine.

Conventions
-----------
* Times are fractions of the option's life on the caller's clock: t = 0 now, t = 1 expiry.
* Dividends are discrete proportional: at ex-date t_d the spot drops
  S(t_d+) = (1 - delta) * S(t_d-). Exercise is once a day, at the closes the caller
  passes; the last close before a drop sees the cum-dividend stock.
* Flat r, q, sigma for now. q is a continuous borrow cost / yield (default 0).
"""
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


def make_dividends(pairs: Sequence[tuple[float, float]]) -> tuple[Dividend, ...]:
    return tuple(sorted((Dividend(t, dl) for t, dl in pairs), key=lambda d: d.t))


@dataclass(frozen=True)
class Step:
    t0: float
    t1: float
    log_shift: float   # sum of ln(1 - delta) over the drops inside this step, else 0

    @property
    def dt(self) -> float:
        return self.t1 - self.t0


def exercise_grid(mkt: Market, T: float, exercise: Sequence[float]) -> list[Step]:
    """Steps between t = 0 and the exercise times `exercise` (strictly increasing in (0, T], the last at T,
    e.g. the daily closes), one step between each, exercise allowed at every node after t = 0.

    The market is shut between a close and the next open, where an ex-date drops the stock, so nobody can
    exercise in between; a proportional drop then commutes with the diffusion over that interval. Each drop
    therefore rides on the step that starts at the last exercise time at or before it (t = 0 if none): the
    node value there is cum-dividend, so the holder can exercise just before the drop. Exact, no extra node.
    """
    knots = [0.0, *exercise]
    if any(b <= a for a, b in itertools.pairwise(knots)) or abs(knots[-1] - T) > 1e-12 * T:
        msg = f"exercise times must increase strictly in (0, {T}] and end at {T}, got {list(exercise)}"
        raise ValueError(msg)
    shift_at: dict[float, float] = {}
    for d in mkt.divs_in(0.0, T):
        anchor = max(knot for knot in knots if knot <= d.t)
        shift_at[anchor] = shift_at.get(anchor, 0.0) + math.log1p(-d.delta)
    return [Step(a, b, shift_at.get(a, 0.0)) for a, b in itertools.pairwise(knots)]
