"""COS American pricer with discrete proportional dividends.

The same (S, K, D, F, sigma, flag) arguments as pybaw (baw_price, baw_implied_vol,
forward_band_baw) plus `divs`, the projected proportional dividends for this expiry:

    divs = [(frac_i, delta_i), ...]   frac_i in [0, 1): ex-date position in the
                                     option's life (e.g. business days to the
                                     ex-date / business days to expiry)

exercise is the exercise times after now, as fractions of the life, strictly increasing, the last 1.0:
the daily closes on the caller's clock (the first is today's close). The option is also exercisable now.

Conventions, matching the BAW code:
    D     discount factor to expiry
    F     forward at expiry (after all dividends in divs)
    sigma total standard deviation, sigma_annual * sqrt(T)

Time is normalised to T = 1, with r = -ln D and the carry q chosen so that
S * prod(1 - delta_i) * exp(r - q) = F. With the dividends fixed, the only
thing F still carries is the borrow cost, so the forward finder implies q,
never the dividends. With divs = () and F = S / D, the call is European, as
in BAW.

Implied vols return two sentinels, and callers must keep them apart:
    0.0  exercise: the option is in the money and the quote is at intrinsic
         (within INTRINSIC_TOL), so the holder exercises and it carries no vol
    nan  no solution: a quote below intrinsic (a bad quote, not exercise), an
         out-of-the-money quote of 0 (no bid), or anything else out of reach.
"""
import math
import os
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq
from scipy.special import ndtr

from . import cos_py as cos
from .cos_market import Market, make_dividends
from .forward_band import INTRINSIC_TOL, forward_band, parity_start, select_forward_strikes

def _market(S: float, D: float, F: float, sigma: float, divs: Sequence[tuple[float, float]]) -> Market:
    dv = make_dividends([(t, d) for t, d in divs if 0.0 <= t < 1.0])   # t < 0: already in the spot
    prod = 1.0
    for d in dv:
        prod *= 1.0 - d.delta
    r = -math.log(D)
    q = r - math.log(F / (S * prod))
    return Market(S, r, sigma, q, dv)


def _intrinsic(S, K, flag):
    K = np.asarray(K, float)
    return np.maximum(S - K, 0.0) if flag == "c" else np.maximum(K - S, 0.0)


def cos_price(S: float, K, D: float, F: float, sigma: float, flag: str,
              divs: Sequence[tuple[float, float]] = (), *, exercise: Sequence[float], N: int = 512):
    """American price, exercisable now and at the `exercise` times. K may be an array: one recursion prices
    the whole chain. N cosine terms (raised automatically when the one-step density is too narrow)."""
    if sigma <= 0:
        return _intrinsic(S, K, flag) if np.ndim(K) else float(_intrinsic(S, K, flag))
    mkt = _market(S, D, F, sigma, divs)
    return cos.american(mkt, K, 1.0, flag == "c", exercise, N).price


def cos_implied_vol(price: float, S: float, K: float, D: float, F: float, flag: str,
                    divs: Sequence[tuple[float, float]] = (), *, exercise: Sequence[float], N: int = 512) -> float:
    """Single-quote American IV (total std dev). 0.0 = exercise (in the money, quote at
    intrinsic); nan if no solution (below intrinsic, or an out-of-the-money quote of 0)."""
    intrinsic = float(_intrinsic(S, K, flag))
    if price <= intrinsic + INTRINSIC_TOL:
        return 0.0 if intrinsic > 0.0 and price >= intrinsic - INTRINSIC_TOL else math.nan

    def f(s):
        return cos_price(S, K, D, F, s, flag, divs, exercise=exercise, N=N) - price

    hi = 1.0
    while f(hi) < 0 and hi < 10.0:
        hi *= 2.0
    if hi >= 10.0:
        return math.nan
    try:
        lo = 0.005
        if f(lo) > 0:
            return math.nan
        return brentq(f, lo, hi, xtol=1e-7)
    except ValueError:
        return math.nan


def _invert_on_grid(prices, intr, grid, P):
    out = np.full(prices.size, np.nan)
    for k in range(prices.size):
        p = prices[k]
        if not np.isfinite(p):
            continue
        if p <= intr[k] + INTRINSIC_TOL:
            # exercise only in the money AT intrinsic; below it is a bad quote, no vol
            out[k] = 0.0 if intr[k] > 0.0 and p >= intr[k] - INTRINSIC_TOL else np.nan
            continue
        col = np.maximum.accumulate(P[:, k])          # enforce monotone in sigma
        if p < col[0] or p > col[-1]:
            continue
        # A flat run (an in-the-money option exercised now at every sigma up to some level) keeps its LAST
        # point: a quote above the flat price has a vol above the whole run. Keeping the first point read a
        # quote just above intrinsic as a vol near the grid floor, and that stretched the fine grid.
        keep = np.r_[np.diff(col) > 1e-12, True]
        if keep.sum() < 2:
            continue
        out[k] = float(PchipInterpolator(col[keep], grid[keep])(p))
    return out


SIGMA_FLOOR, SIGMA_CAP = 0.002, 1.5   # the vol grid when no quote seeds it


def seeded_vol_range(prices, K_arr, D: float, F: float, flag: str) -> tuple[float, float]:
    """(sigma_lo, sigma_hi) for cos_implied_vol_chain: 0.25x to 4x the Black vols of the chain's
    out-of-the-money quotes, whose vols are well defined and close to the American ones. A fixed floor in
    total vol is wrong at one end or the other (0.002 is a low vol over a day, absurd over two years, where
    it forced N to its cap), and in-the-money quotes near intrinsic carry no usable vol. Falls back to
    (SIGMA_FLOOR, SIGMA_CAP) when no out-of-the-money quote has a Black vol."""
    rows = np.atleast_2d(np.asarray(prices, float))
    K_arr = np.asarray(K_arr, float)
    otm = K_arr >= F if flag == "c" else K_arr <= F
    seeds = [_black_iv(price, F, strike, D, flag)
             for row in rows for price, strike in zip(row[otm], K_arr[otm], strict=True)
             if np.isfinite(price) and price > 0.0]
    seeds = np.array([seed for seed in seeds if np.isfinite(seed)])
    if seeds.size == 0:
        return SIGMA_FLOOR, SIGMA_CAP
    return 0.25 * float(seeds.min()), 4.0 * float(seeds.max())


def cos_implied_vol_chain(prices, S: float, K_arr, D: float, F: float, flag: str,
                          divs: Sequence[tuple[float, float]] = (), *, exercise: Sequence[float], N: int = 512,
                          sigma_lo: float | None = None, sigma_hi: float | None = None, n_coarse: int = 12,
                          ratio_fine: float = 1.03, max_fine: int = 40) -> np.ndarray:
    """IVs (total std dev) for a whole chain of one flag, using chain recursions
    instead of a root search per strike. `prices` is (n_K,) or (n_sets, n_K), e.g.
    bid and ask together: they share every recursion.
      0. the vol range [sigma_lo, sigma_hi]: seeded_vol_range unless given;
      1. price all strikes on a coarse log-spaced sigma grid, invert by PCHIP;
      2. re-price on a fine geometric grid (step ratio_fine) covering the coarse
         IVs with margin, invert again;
      3. strikes still outside the fine grid get one more fine grid around them.
    0.0 at or below intrinsic, nan if no solution (including a vol outside the range)."""
    P_in = np.atleast_2d(np.asarray(prices, float))
    K_arr = np.asarray(K_arr, float)
    intr = _intrinsic(S, K_arr, flag)
    if sigma_lo is None or sigma_hi is None:
        seeded_lo, seeded_hi = seeded_vol_range(P_in, K_arr, D, F, flag)
        sigma_lo = seeded_lo if sigma_lo is None else sigma_lo
        sigma_hi = seeded_hi if sigma_hi is None else sigma_hi

    def price_at(sigma):
        return cos_price(S, K_arr, D, F, sigma, flag, divs, exercise=exercise, N=N)

    def price_grid(g):
        # One backward pass per sigma, all strikes in it. The sigmas are independent and the
        # compiled pass runs without the GIL on its own buffers, so they go on a thread pool:
        # bit-identical to the serial loop, 2.5x on 4 cores, 14x on 32 (scratch benchmark).
        with ThreadPoolExecutor(max_workers=os.cpu_count()) as pool:
            return np.vstack(list(pool.map(price_at, g)))

    def fine_grid(vals):
        lo = max(sigma_lo, 0.85 * vals.min())
        hi = min(sigma_hi, 1.2 * vals.max())
        n = int(min(max_fine, max(4, math.ceil(math.log(hi / lo) / math.log(ratio_fine)) + 1)))
        return np.geomspace(lo, hi, n)

    g1 = np.geomspace(sigma_lo, sigma_hi, n_coarse)
    P1 = price_grid(g1)
    iv1 = np.vstack([_invert_on_grid(p, intr, g1, P1) for p in P_in])
    pos = iv1[np.isfinite(iv1) & (iv1 > 0)]
    if pos.size == 0:
        return iv1.reshape(np.shape(prices))
    g2 = fine_grid(pos)
    P2 = price_grid(g2)
    iv2 = np.vstack([_invert_on_grid(p, intr, g2, P2) for p in P_in])
    miss = ~np.isfinite(iv2) & np.isfinite(iv1) & (iv1 > 0)
    if miss.any():
        g3 = fine_grid(iv1[miss])
        P3 = price_grid(g3)
        iv3 = np.vstack([_invert_on_grid(p, intr, g3, P3) for p in P_in])
        iv2 = np.where(miss, iv3, iv2)
    out = np.where(np.isfinite(iv2), iv2, np.where(iv1 == 0.0, 0.0, np.nan))
    return out.reshape(np.shape(prices))


def _black(F, K, D, sig, flag):
    d1 = np.log(F / K) / sig + 0.5 * sig
    d2 = d1 - sig
    c = D * (F * ndtr(d1) - K * ndtr(d2))
    return c if flag == "c" else c - D * (F - K)


def _black_iv(price, F, K, D, flag):
    try:
        return brentq(lambda s: _black(F, K, D, s, flag) - price, 1e-4, 5.0, xtol=1e-10)
    except ValueError:
        return math.nan


def forward_band_cos(call_bid, call_ask, put_bid, put_ask, strikes, S: float, D: float,
                     divs: Sequence[tuple[float, float]] = (), *, exercise: Sequence[float], N: int = 512,
                     n_strikes: int = 12, **search) -> tuple[float, float]:
    """(F_bid, F_ask) by forward_band.forward_band with COS vols, the dividends held fixed: the
    forward then only moves the borrow. `search` passes rel_tol / width / max_widen / max_rounds."""
    strike, c_bid, c_ask, p_bid, p_ask = select_forward_strikes(
        call_bid, call_ask, put_bid, put_ask, strikes, S, n_strikes)
    start = parity_start(strike, c_bid, c_ask, p_bid, p_ask, D)
    # The vol grid only has to cover these near-money strikes: seed it from Black vols at `start`.
    otm_call = strike >= start
    otm_mid = np.where(otm_call, 0.5 * (c_bid + c_ask), 0.5 * (p_bid + p_ask))
    seeds = np.array([_black_iv(otm_mid[j], start, strike[j], D, "c" if otm_call[j] else "p")
                      for j in range(strike.size)])
    seeds = seeds[np.isfinite(seeds)]
    grid = {"sigma_lo": 0.25 * seeds.min(), "sigma_hi": 4.0 * seeds.max()} if seeds.size else {}

    def implied_vols(rows: np.ndarray, at_strikes: np.ndarray, forward: float, flag: str) -> np.ndarray:
        return cos_implied_vol_chain(rows, S, at_strikes, D, forward, flag, divs, exercise=exercise, N=N, **grid)

    return forward_band(strike, c_bid, c_ask, p_bid, p_ask, implied_vols, start, **search)
