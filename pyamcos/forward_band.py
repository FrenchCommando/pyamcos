"""American forward: the band where the near-money call and put vol intervals agree, for any model.

The model enters only through `implied_vols(rows, strikes, forward, flag)`: total vols, one row per
price row (bid, ask), NaN where a quote has no vol. `cos_pricer.forward_band_cos` wraps the COS
inverter with the dividends inside its closure; pybaw ships the same search for BAW.

At a trial F each usable strike (usable_forward_strikes, the n_strikes nearest the spot) votes:
  too low   call bid vol > put ask vol: a higher F lowers the call vols and raises the put vols
  too high  put bid vol > call ask vol
  none      the intervals [bid vol, ask vol] of the call and the put overlap
so each strike accepts a range of F, the forwards where it does not vote.

balance(F) = #too high - #too low over the active strikes never decreases in F; the band
[inf{F: balance >= 0}, sup{F: balance <= 0}] minimises the total distance to the strikes' ranges.
Alone that lets one dissenting strike pick where inside the agreeing strikes' common range the
answer lands (it slides to that range's edge), so a consensus step follows: the strikes still voting
at the band's mid are dropped and the band recomputed, until no active strike votes there. The
result is then the intersection of the agreeing strikes' ranges, centred on their consensus. Each
trial F prices the strikes at that F, so the model's exercise decisions are those at that F.
"""

from collections.abc import Callable

import numpy as np

INTRINSIC_TOL = 1e-9   # a quote within this of intrinsic counts as at intrinsic (quotes are in cents)

ImpliedVols = Callable[[np.ndarray, np.ndarray, float, str], np.ndarray]


def usable_forward_strikes(call_bid, call_ask, put_bid, put_ask, strikes, S: float) -> np.ndarray:
    """Strikes whose four quotes can vote on the forward: every quote finite, ask >= bid, and every
    quote strictly above intrinsic. A quote below intrinsic is a bad quote; a quote at intrinsic is
    exercise (no vol to compare). Intrinsic uses the spot alone, so this set does not depend on the
    forward being searched for."""
    quotes = np.vstack([call_bid, call_ask, put_bid, put_ask]).astype(float)
    strikes = np.asarray(strikes, float)
    call_intrinsic = np.maximum(S - strikes, 0.0)
    put_intrinsic = np.maximum(strikes - S, 0.0)
    finite = np.all(np.isfinite(quotes), axis=0)
    ordered = (quotes[1] >= quotes[0]) & (quotes[3] >= quotes[2])
    above = (quotes[0] > call_intrinsic + INTRINSIC_TOL) & (quotes[2] > put_intrinsic + INTRINSIC_TOL)
    return finite & ordered & above


def select_forward_strikes(call_bid, call_ask, put_bid, put_ask, strikes, S: float, n_strikes: int):
    """(strikes, call_bid, call_ask, put_bid, put_ask) of the n_strikes usable strikes nearest the spot."""
    call_bid, call_ask, put_bid, put_ask, strikes = (
        np.asarray(values, float) for values in (call_bid, call_ask, put_bid, put_ask, strikes))
    usable = np.flatnonzero(usable_forward_strikes(call_bid, call_ask, put_bid, put_ask, strikes, S))
    if usable.size == 0:
        msg = "no strike with all four quotes above intrinsic: cannot fit the American forward"
        raise ValueError(msg)
    chosen = np.sort(usable[np.argsort(np.abs(strikes[usable] - S))[:n_strikes]])
    return tuple(values[chosen] for values in (strikes, call_bid, call_ask, put_bid, put_ask))


def parity_start(strike, call_bid, call_ask, put_bid, put_ask, D: float) -> float:
    """Mean parity forward of the selected strikes' mids: the search starts here."""
    return float(np.mean(strike + (0.5 * (call_bid + call_ask) - 0.5 * (put_bid + put_ask)) / D))


def forward_band(strike, call_bid, call_ask, put_bid, put_ask, implied_vols: ImpliedVols, start: float,
                 rel_tol: float = 1e-5, width: float = 1e-3, max_widen: int = 8,
                 max_rounds: int = 4) -> tuple[float, float]:
    """(F_bid, F_ask) over the selected strikes (select_forward_strikes), from `start` (rules in the
    module doc). Both edges are found by bisection to rel_tol * F: 1e-5 is under a tenth of a cent at F ~ 100,
    below the quotes' 1-cent tick, and each halving costs a model inversion per flag."""
    cache: dict[float, np.ndarray] = {}

    def votes(forward: float) -> np.ndarray:
        """Per strike at this F: -1 too low, +1 too high, 0 no vote. Cached, so the consensus rounds
        reuse every F already priced."""
        if forward not in cache:
            calls = implied_vols(np.vstack([call_bid, call_ask]), strike, forward, "c")
            puts = implied_vols(np.vstack([put_bid, put_ask]), strike, forward, "p")
            # NaN compares False: a strike with no vol at this F does not vote.
            cache[forward] = (puts[0] > calls[1]).astype(int) - (calls[0] > puts[1]).astype(int)
        return cache[forward]

    def band(active: np.ndarray) -> tuple[float, float]:
        def balance(forward: float) -> int:
            return int(votes(forward)[active].sum())

        low, high = start * (1.0 - width), start * (1.0 + width)
        for _ in range(max_widen):
            if balance(low) < 0:
                break
            low = start - 2.0 * (start - low)
        for _ in range(max_widen):
            if balance(high) > 0:
                break
            high = start + 2.0 * (high - start)

        def edge(out_side: float, in_side: float, inside) -> float:
            """Bisect for the boundary of {F: inside(balance(F))} between a point outside and one
            inside. If the outer point is inside too, the band reaches the end of the searched range."""
            if inside(balance(out_side)):
                return out_side
            while abs(in_side - out_side) > rel_tol * start:
                middle = 0.5 * (out_side + in_side)
                if inside(balance(middle)):
                    in_side = middle
                else:
                    out_side = middle
            return 0.5 * (out_side + in_side)

        return (edge(out_side=low, in_side=high, inside=lambda value: value >= 0),
                edge(out_side=high, in_side=low, inside=lambda value: value <= 0))

    active = np.ones(np.size(strike), dtype=bool)
    forward_bid, forward_ask = band(active)
    for _ in range(max_rounds):
        dissent = active & (votes(0.5 * (forward_bid + forward_ask)) != 0)
        if not dissent.any() or dissent.sum() == active.sum():
            break
        active &= ~dissent
        forward_bid, forward_ask = band(active)
    return forward_bid, forward_ask
