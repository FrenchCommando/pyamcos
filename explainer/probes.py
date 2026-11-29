"""The computations behind the explainer: each probe runs one piece of pyamcos and returns what it saw.

Probes call the library's own building blocks (cos_py._Cos, exercise_grid, richardson, ...) rather than
re-deriving them, so what the page shows is what the pricer does. Where a probe has to open up a loop
(the backward recursion snapshots), it checks its result against the compiled pass and reports both.
"""
from __future__ import annotations

import math
import os
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

import pyamcos.cos_pricer as cos_pricer
from pyamcos import ACCURATE, FAST, cos_implied_vol, cos_implied_vol_chain, cos_price, cos_py, forward_band_cos
from pyamcos.cos_market import Market, Step, exercise_grid
from pyamcos.cos_pricer import _black, _intrinsic, _invert_on_grid, _market
from pyamcos.forward_band import parity_start, select_forward_strikes, usable_forward_strikes

RANGE_L = 10.0          # the truncation-range multiplier every public entry point uses
PASS_N = 512            # cosine terms for the opened-up passes (FAST uses 512 too)


@dataclass(frozen=True)
class Case:
    """One option, in the page's inputs: rates instead of (D, F), so a reader can move them one at a time."""

    spot: float
    strike: float
    rate: float
    borrow: float
    sigma: float                                   # total vol, sigma_annual * sqrt(T)
    flag: str                                      # "c" or "p"
    divs: tuple[tuple[float, float], ...]

    @property
    def discount(self) -> float:
        return math.exp(-self.rate)

    @property
    def div_factor(self) -> float:
        return math.prod(1.0 - delta for frac, delta in self.divs if 0.0 <= frac < 1.0)

    @property
    def forward(self) -> float:
        return self.spot * self.div_factor * math.exp(self.rate - self.borrow)

    @property
    def is_call(self) -> bool:
        return self.flag == "c"

    def market(self, sigma: float | None = None) -> Market:
        return _market(S=self.spot, D=self.discount, F=self.forward,
                       sigma=self.sigma if sigma is None else sigma, divs=self.divs)

    def price(self, strike, sigma: float | None = None, flag: str | None = None, settings: dict = FAST):
        """pyamcos.cos_price on this case's (S, D, F, divs)."""
        return cos_price(S=self.spot, K=strike, D=self.discount, F=self.forward,
                         sigma=self.sigma if sigma is None else sigma, flag=flag or self.flag,
                         divs=self.divs, settings=settings)


def _timed(func: Callable[[], object]) -> tuple[object, float]:
    started = time.perf_counter()
    result = func()
    return result, 1e3 * (time.perf_counter() - started)


def _log_shift(market: Market) -> float:
    return sum(math.log1p(-dividend.delta) for dividend in market.divs_in(0.0, 1.0))


def _american(market: Market, strike, is_call: bool, settings: dict = FAST) -> cos_py.CosResult:
    return cos_py.american(mkt=market, K=strike, T=1.0, is_call=is_call, **settings)


def _european(market: Market, strike, is_call: bool) -> cos_py.CosResult:
    return cos_py.european(mkt=market, K=strike, T=1.0, is_call=is_call, N=1024)


def _bermudan(market: Market, strike, is_call: bool, steps: list[Step], terms: int = 1024) -> cos_py.CosResult:
    return cos_py.bermudan(mkt=market, K=strike, T=1.0, is_call=is_call, steps=steps, N=terms, L=RANGE_L)


def _engine(market: Market, strike, is_call: bool, steps: list[Step]) -> cos_py._Cos:
    """The engine the public entry points build: N raised for short steps, as in cos_py._engine."""
    return cos_py._engine(mkt=market, K=strike, T=1.0, is_call=is_call, steps=steps, N=PASS_N, L=RANGE_L)


def _black_price(case: Case) -> float:
    return float(_black(F=case.forward, K=case.strike, D=case.discount, sig=case.sigma, flag=case.flag))


# ---- 1. pipeline overview --------------------------------------------------------------------------

def overview(case: Case) -> dict:
    market = case.market()
    fast, fast_ms = _timed(lambda: _american(market=market, strike=case.strike, is_call=case.is_call))
    accurate, accurate_ms = _timed(lambda: _american(market=market, strike=case.strike, is_call=case.is_call,
                                                     settings=ACCURATE))
    european = _european(market=market, strike=case.strike, is_call=case.is_call)
    levels = []
    for settings_name, settings in (("FAST", FAST), ("ACCURATE", ACCURATE)):
        for level in range(settings["n_levels"]):
            steps = exercise_grid(market, 1.0, settings["m0"], level)
            engine = cos_py._engine(mkt=market, K=case.strike, T=1.0, is_call=case.is_call, steps=steps,
                                    N=settings["N"], L=RANGE_L)
            levels.append({"settings": settings_name, "level": level, "n_steps": len(steps),
                           "dt_min": min(step.dt for step in steps), "N_asked": settings["N"],
                           "N_used": engine.N, "range": engine.b - engine.a})
    return {
        "discount": case.discount,
        "forward": case.forward,
        "div_factor": case.div_factor,
        "rate": market.rate,
        "q_implied": market.q,
        "log_moneyness": math.log(case.spot / case.strike),
        "shortcut": case.is_call and cos_py.call_exercises_only_on_ex_dates(market),
        "levels": levels,
        "ex_date_nodes": len(exercise_grid(market, 1.0, 1, ex_dates_only=True)),
        "fast": {"price": fast.price, "delta": fast.delta, "gamma": fast.gamma, "ms": fast_ms},
        "accurate": {"price": accurate.price, "delta": accurate.delta, "gamma": accurate.gamma,
                     "ms": accurate_ms},
        "european": european.price,
        "black": _black_price(case=case),
        "intrinsic": float(_intrinsic(case.spot, case.strike, case.flag)),
    }


# ---- 2. the cosine expansion of the transition density ---------------------------------------------

def cos_density(case: Case, n_terms: int) -> dict:
    """Density of y = ln(S_T / K) recovered from n_terms cosine terms, against the exact normal, and the
    European price error as the number of terms grows (raw engine: no automatic raise of N)."""
    market = case.market()
    shift = _log_shift(market=market)
    ex_date_steps = exercise_grid(market, 1.0, 1, ex_dates_only=True)

    def engine_for(terms: int) -> cos_py._Cos:
        return cos_py._Cos(mkt=market, K=case.strike, T=1.0, is_call=case.is_call, N=terms, L=RANGE_L)

    engine = engine_for(terms=n_terms)
    lower, upper = engine.a, engine.b
    start = float(engine.x0[0])
    mean = start + engine.mu + shift
    std = case.sigma
    grid = np.linspace(max(lower, mean - 6 * std), min(upper, mean + 6 * std), 600)
    exact = np.exp(-0.5 * ((grid - mean) / std) ** 2) / (std * math.sqrt(2 * math.pi))
    black = _black_price(case=case)

    def series(terms: int) -> tuple[np.ndarray, np.ndarray]:
        trial = engine_for(terms=terms)
        # A_k = 2/(b-a) Re[phi(u_k) e^{i u_k (x0 - a)}]; phi carries drift, the dividend drops, variance
        phi = trial.phi(Step(t0=0.0, t1=1.0, log_shift=shift))
        coeff = 2.0 / (upper - lower) * np.real(phi * np.exp(1j * trial.u * (start - lower)))
        density = (trial.w * coeff) @ np.cos(np.outer(trial.u, grid - lower))
        return coeff, density

    density = series(terms=n_terms)[1]
    coeff = series(terms=160)[0]
    envelope = 2.0 / (upper - lower) * np.exp(-0.5 * case.sigma ** 2 * (np.arange(160) * math.pi / (upper - lower)) ** 2)
    convergence = []
    for terms in (4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 256):
        density_err = float(np.max(np.abs(series(terms=terms)[1] - exact)))
        price = float(engine_for(terms=terms).run(ex_date_steps, exercise=False).price)
        convergence.append({"terms": terms, "density_err": density_err, "price_err": abs(price - black)})
    return {
        "a": lower, "b": upper, "L": RANGE_L, "mean": mean, "std": std, "shift": shift, "mu": engine.mu,
        "x0": start, "grid": grid, "exact": exact, "series": density,
        "coeff_abs": np.abs(coeff), "envelope": envelope, "convergence": convergence,
    }


# ---- 3. the backward recursion, opened up ----------------------------------------------------------

def _exercises(engine: cos_py._Cos, xstar: float) -> bool:
    """False when boundary() returned an end of [a, b]: no exercise region at this date."""
    return engine.a + 1e-9 < xstar < engine.b - 1e-9


def recursion(case: Case, n_dates: int, n_snapshots: int = 4) -> dict:
    """Runs _Cos.run's loop step by step (same calls, same order) and records, at a few exercise dates,
    the continuation value against the payoff, plus the boundary x*_m at every date."""
    market = case.market()
    steps = exercise_grid(market, 1.0, n_dates)
    engine = _engine(market=market, strike=case.strike, is_call=case.is_call, steps=steps)
    lower, upper = engine.a, engine.b
    node_count = len(steps) - 1
    picks = {int(round(pos)) for pos in np.linspace(0, node_count - 1, n_snapshots)}
    moneyness = np.linspace(0.1, 1.8, 500)
    window = np.log(moneyness)
    window_basis = np.exp(1j * np.outer(window - lower, engine.u))

    coeffs = engine.G(0.0, upper) if case.is_call else engine.G(lower, 0.0)
    expiry_coeffs = np.abs(coeffs)
    guess = None
    boundary = []
    snapshots = []
    for index in range(len(steps) - 1, 0, -1):
        step = steps[index]
        phi_v = engine.phi(step) * coeffs * engine.w
        disc = engine.disc(step)
        xstar = engine.boundary(phi_v, disc, guess)
        guess = xstar
        s_star = case.strike * math.exp(xstar) if _exercises(engine=engine, xstar=xstar) else None
        boundary.append({"t": step.t0, "s_star": s_star})
        if index - 1 in picks:
            snapshots.append({
                "t": step.t0, "moneyness": moneyness, "s_star": s_star,
                "continuation": case.strike * engine.cont_at(window_basis, phi_v, disc),
                "payoff": case.strike * engine.payoff(window),
            })
        coeffs = (engine.C(lower, xstar, phi_v, disc) + engine.G(xstar, upper) if case.is_call
                  else engine.G(lower, xstar) + engine.C(xstar, upper, phi_v, disc))
    first = steps[0]
    phi_v = engine.phi(first) * coeffs * engine.w
    basis = np.exp(1j * (engine.x0[0] - lower) * engine.u)
    opened = case.strike * engine.disc(first) * float(np.real(basis @ phi_v))
    compiled = _bermudan(market=market, strike=case.strike, is_call=case.is_call, steps=steps, terms=engine.N)
    return {
        "a": lower, "b": upper, "N": engine.N, "n_steps": len(steps),
        "dt_min": min(step.dt for step in steps),
        "boundary": boundary[::-1], "snapshots": snapshots[::-1],
        "ex_dates": [dividend.t for dividend in market.divs_in(0.0, 1.0)],
        "expiry_coeffs": expiry_coeffs, "start_coeffs": np.abs(coeffs),
        "price_opened": opened, "price_compiled": float(compiled.price),
        "price_american": float(_american(market=market, strike=case.strike, is_call=case.is_call).price),
    }


# ---- 4. discrete dividends --------------------------------------------------------------------------

def dividends(case: Case) -> dict:
    """The exercise grid around the ex-dates, and the same forward reached through a continuous yield."""
    market = case.market()
    continuous = Market(spot=market.spot, rate=market.rate, sigma=market.sigma,
                        q=market.q - math.log(case.div_factor), dividends=())
    grid = exercise_grid(market, 1.0, FAST["m0"], 0)

    def prices(mkt_case: Market) -> dict:
        return {flag: {
            "american": float(_american(market=mkt_case, strike=case.strike, is_call=flag == "c").price),
            "european": float(_european(market=mkt_case, strike=case.strike, is_call=flag == "c").price),
        } for flag in "cp"}

    def boundary(mkt_case: Market) -> list:
        steps = exercise_grid(mkt_case, 1.0, 128)
        engine = _engine(market=mkt_case, strike=case.strike, is_call=case.is_call, steps=steps)
        result = engine.run(steps, exercise=True, want_boundary=True)
        return [{"t": when, "s_star": case.strike * ratio
                 if _exercises(engine=engine, xstar=math.log(ratio)) else None}
                for when, ratio in result.boundary]

    return {
        "grid_times": [step.t0 for step in grid] + [1.0],
        "grid_shifts": [step.log_shift for step in grid],
        "divs": [{"t": dividend.t, "delta": dividend.delta, "log_shift": math.log1p(-dividend.delta)}
                 for dividend in market.divs_in(0.0, 1.0)],
        "q_discrete": market.q, "q_continuous": continuous.q,
        "discrete": prices(mkt_case=market), "continuous": prices(mkt_case=continuous),
        "boundary_discrete": boundary(mkt_case=market), "boundary_continuous": boundary(mkt_case=continuous),
        "call_shortcut": cos_py.call_exercises_only_on_ex_dates(market),
    }


# ---- 5. Richardson: Bermudan -> American ------------------------------------------------------------

def richardson(case: Case) -> dict:
    """Bermudans on nested grids. Levels must come from exercise_grid(m0, level), not from a larger m0:
    the per-segment ceil(m0 * len) only halves every step exactly when the level doubles it."""
    market = case.market()

    def bermudan_level(m0: int, level: int) -> dict:
        steps = exercise_grid(market, 1.0, m0, level)
        result, millis = _timed(lambda: _bermudan(market=market, strike=case.strike, is_call=case.is_call,
                                                  steps=steps))
        return {"m0": m0, "level": level, "n_steps": len(steps), "h": 1.0 / len(steps),
                "price": float(result.price), "ms": millis}

    points = [bermudan_level(m0=16, level=level) for level in range(8)]       # 16 .. 2048 per unit time

    def extrapolate(m0: int, levels: range, exponents: tuple[float, ...]) -> tuple[float, list[dict]]:
        used = [bermudan_level(m0=m0, level=level) for level in levels]
        value = cos_py.richardson(values=[point["price"] for point in used], h=[point["h"] for point in used],
                                  exponents=exponents)
        return value, used

    accurate_value, accurate_used = extrapolate(m0=ACCURATE["m0"], levels=range(3), exponents=(1.0, 1.5))
    widths = np.array([point["h"] for point in accurate_used])
    design = np.column_stack([np.ones(3), widths, widths ** 1.5])
    intercept, slope_1, slope_15 = np.linalg.solve(design, [point["price"] for point in accurate_used])
    curve_h = np.linspace(0.0, 1.0 / 16, 200)
    shortcut = case.is_call and cos_py.call_exercises_only_on_ex_dates(market)
    exact_call = None
    if shortcut:
        exact_steps = exercise_grid(market, 1.0, 1, ex_dates_only=True)
        exact_call = float(_bermudan(market=market, strike=case.strike, is_call=True, steps=exact_steps).price)
    return {
        "points": points,
        "accurate_used": accurate_used,
        "fit": {"A": intercept, "c1": slope_1, "c15": slope_15,
                "h": curve_h, "price": intercept + slope_1 * curve_h + slope_15 * curve_h ** 1.5},
        "extrapolations": [
            {"label": "m0 = 64, levels 0-2, exponents (1, 1.5)  [FAST's dates, N = 1024]",
             "price": extrapolate(m0=FAST["m0"], levels=range(3), exponents=(1.0, 1.5))[0]},
            {"label": "m0 = 128, levels 0-2, exponents (1, 1.5)  [ACCURATE]",
             "price": accurate_value},
            {"label": "m0 = 128, levels 0-2, integer exponents (1, 2)",
             "price": extrapolate(m0=ACCURATE["m0"], levels=range(3), exponents=(1.0, 2.0))[0]},
            {"label": "m0 = 128, levels 0-1, exponent (1) only",
             "price": extrapolate(m0=ACCURATE["m0"], levels=range(2), exponents=(1.0,))[0]},
            {"label": "m0 = 128, levels 2-4, exponents (1, 1.5)  [finer reference]",
             "price": extrapolate(m0=ACCURATE["m0"], levels=range(2, 5), exponents=(1.0, 1.5))[0]},
        ],
        "library_fast": float(case.price(strike=case.strike)),
        "library_accurate": float(case.price(strike=case.strike, settings=ACCURATE)),
        "shortcut": shortcut, "exact_call": exact_call,
    }


# ---- 6. one recursion, a whole chain: prices, early-exercise premium, Greeks ------------------------

def chain(case: Case, lower: float, upper: float, count: int) -> dict:
    market = case.market()
    strikes = np.linspace(lower * case.spot, upper * case.spot, count)
    american, american_ms = _timed(lambda: _american(market=market, strike=strikes, is_call=case.is_call))
    european = _european(market=market, strike=strikes, is_call=case.is_call)
    sample = strikes[:3]
    sample_ms = _timed(lambda: [_american(market=market, strike=float(strike), is_call=case.is_call)
                                for strike in sample])[1]

    def priced(spot: float) -> float:
        bumped = Market(spot=spot, rate=market.rate, sigma=market.sigma, q=market.q, dividends=market.dividends)
        return float(_american(market=bumped, strike=case.strike, is_call=case.is_call, settings=ACCURATE).price)

    bump = 5e-3 * case.spot
    price_up, price_mid, price_down = priced(case.spot + bump), priced(case.spot), priced(case.spot - bump)
    here = _american(market=market, strike=case.strike, is_call=case.is_call, settings=ACCURATE)
    return {
        "strikes": strikes, "american": american.price, "european": european.price,
        "intrinsic": _intrinsic(case.spot, strikes, case.flag),
        "delta": american.delta, "gamma": american.gamma,
        "chain_ms": american_ms, "one_by_one_ms": sample_ms * count / sample.size,
        "greeks_check": {"bump": bump, "delta": here.delta, "delta_fd": (price_up - price_down) / (2 * bump),
                         "gamma": here.gamma,
                         "gamma_fd": (price_up - 2 * price_mid + price_down) / bump ** 2},
    }


# ---- 7. implied vols: a chain inverted on vol grids --------------------------------------------------

def implied_vols(case: Case, skew: float, curvature: float) -> dict:
    """Prices a smile (ACCURATE, one strike at a time, so every strike has its own vol), then re-runs the
    first two stages of cos_implied_vol_chain with its defaults, keeping the grids, and checks the
    result against the library call."""
    strikes = case.spot * np.linspace(0.8, 1.2, 17)
    log_k = np.log(strikes / case.forward)
    true_vol = np.maximum(case.sigma - skew * log_k + curvature * log_k ** 2, 0.01)
    with ThreadPoolExecutor(max_workers=os.cpu_count()) as pool:
        prices = np.array(list(pool.map(lambda pair: float(case.price(strike=pair[0], sigma=pair[1],
                                                                      settings=ACCURATE)),
                                        zip(strikes, true_vol, strict=True))))
    intrinsic = _intrinsic(case.spot, strikes, case.flag)

    def price_grid(sigmas: np.ndarray) -> np.ndarray:
        # one chain recursion per sigma, on a thread pool as in the library (the pass releases the GIL)
        with ThreadPoolExecutor(max_workers=os.cpu_count()) as pool:
            return np.vstack(list(pool.map(lambda sigma: case.price(strike=strikes, sigma=sigma), sigmas)))

    def fine_grid(vals: np.ndarray) -> np.ndarray:        # cos_implied_vol_chain's fine_grid, its defaults
        grid_lo = max(0.002, 0.85 * vals.min())
        grid_hi = min(1.5, 1.2 * vals.max())
        count = int(min(40, max(4, math.ceil(math.log(grid_hi / grid_lo) / math.log(1.03)) + 1)))
        return np.geomspace(grid_lo, grid_hi, count)

    coarse = np.geomspace(0.002, 1.5, 12)
    coarse_prices = price_grid(sigmas=coarse)
    iv_coarse = _invert_on_grid(prices, intrinsic, coarse, coarse_prices)
    positive = iv_coarse[np.isfinite(iv_coarse) & (iv_coarse > 0)]
    fine = fine_grid(vals=positive) if positive.size else coarse
    fine_prices = price_grid(sigmas=fine)
    iv_fine = _invert_on_grid(prices, intrinsic, fine, fine_prices)
    library, library_ms = _timed(lambda: cos_implied_vol_chain(
        prices=prices, S=case.spot, K_arr=strikes, D=case.discount, F=case.forward, flag=case.flag,
        divs=case.divs))
    middle = len(strikes) // 2
    single, single_ms = _timed(lambda: cos_implied_vol(
        price=prices[middle], S=case.spot, K=strikes[middle], D=case.discount, F=case.forward,
        flag=case.flag, divs=case.divs))

    def sentinel(quote: float, strike: float) -> float:
        return cos_implied_vol(price=quote, S=100.0, K=strike, D=0.999, F=100.08, flag="c")

    sentinels = [
        {"quote": "ITM call K=80, quote 20.00 = intrinsic", "iv": sentinel(quote=20.0, strike=80.0)},
        {"quote": "ITM call K=80, quote 19.50 < intrinsic", "iv": sentinel(quote=19.5, strike=80.0)},
        {"quote": "OTM call K=120, quote 0 (no bid)", "iv": sentinel(quote=0.0, strike=120.0)},
        {"quote": "OTM call K=120, quote 0.50", "iv": sentinel(quote=0.5, strike=120.0)},
    ]
    return {
        "strikes": strikes, "true_vol": true_vol, "prices": prices, "intrinsic": intrinsic,
        "coarse": coarse, "coarse_prices": coarse_prices, "iv_coarse": iv_coarse,
        "fine": fine, "fine_prices": fine_prices, "iv_fine": iv_fine,
        "library": library, "library_ms": library_ms,
        "single_strike": strikes[middle], "single_iv": single, "single_ms": single_ms,
        "sentinels": sentinels,
    }


# ---- 8. the forward band ----------------------------------------------------------------------------

_TRACE_LOCK = threading.Lock()


def forward(case: Case, spread: float, n_strikes: int, bad_quote: float, skew: float) -> dict:
    """Synthetic quotes around the true forward, then forward_band_cos itself, with cos_pricer's
    cos_implied_vol_chain wrapped so every trial forward the search prices is recorded."""
    strikes = case.spot * np.arange(0.80, 1.2001, 0.025)
    log_k = np.log(strikes / case.forward)
    true_vol = np.maximum(case.sigma - skew * log_k, 0.01)
    mids = {flag: np.array([case.price(strike=strike, sigma=vol, flag=flag)
                            for strike, vol in zip(strikes, true_vol, strict=True)]) for flag in "cp"}
    half = {flag: np.maximum(spread * mids[flag], 0.005) for flag in "cp"}
    quotes = {f"{flag}_{side}": np.maximum(mids[flag] + sign * half[flag], 0.0)
              for flag in "cp" for side, sign in (("bid", -1.0), ("ask", 1.0))}
    bad_strike = None
    if bad_quote:
        # one strike's calls marked up: at the true F it says "the forward is higher"
        bad_index = int(np.argmin(np.abs(strikes - case.spot))) + 2
        bad_strike = float(strikes[bad_index])
        quotes["c_bid"][bad_index] += bad_quote
        quotes["c_ask"][bad_index] += bad_quote

    trace: dict[float, dict[str, np.ndarray]] = {}
    library_chain = cos_pricer.cos_implied_vol_chain

    def recording_chain(prices, S, K_arr, D, F, flag, *args, **kwargs):     # noqa: N803 (library names)
        result = library_chain(prices, S, K_arr, D, F, flag, *args, **kwargs)
        trace.setdefault(F, {})[flag] = result
        return result

    with _TRACE_LOCK:
        cos_pricer.cos_implied_vol_chain = recording_chain
        try:
            band, band_ms = _timed(lambda: forward_band_cos(
                call_bid=quotes["c_bid"], call_ask=quotes["c_ask"], put_bid=quotes["p_bid"],
                put_ask=quotes["p_ask"], strikes=strikes, S=case.spot, D=case.discount, divs=case.divs,
                n_strikes=n_strikes))
        finally:
            cos_pricer.cos_implied_vol_chain = library_chain

    chosen, c_bid, c_ask, p_bid, p_ask = select_forward_strikes(
        call_bid=quotes["c_bid"], call_ask=quotes["c_ask"], put_bid=quotes["p_bid"], put_ask=quotes["p_ask"],
        strikes=strikes, S=case.spot, n_strikes=n_strikes)
    start = parity_start(strike=chosen, call_bid=c_bid, call_ask=c_ask, put_bid=p_bid, put_ask=p_ask,
                         D=case.discount)
    usable = usable_forward_strikes(call_bid=quotes["c_bid"], call_ask=quotes["c_ask"],
                                    put_bid=quotes["p_bid"], put_ask=quotes["p_ask"],
                                    strikes=strikes, S=case.spot)
    rows = []
    for trial in sorted(trace):
        calls, puts = trace[trial].get("c"), trace[trial].get("p")
        if calls is None or puts is None:
            continue
        votes = (puts[0] > calls[1]).astype(int) - (calls[0] > puts[1]).astype(int)
        rows.append({"forward": trial, "votes": votes, "balance": int(votes.sum()),
                     "call_bid": calls[0], "call_ask": calls[1], "put_bid": puts[0], "put_ask": puts[1]})
    return {
        "strikes": strikes, "usable": usable, "chosen": chosen, "true_vol": true_vol, **quotes,
        "true_forward": case.forward, "start": start, "band": list(band), "band_ms": band_ms,
        "bad_strike": bad_strike, "trace": rows,
    }


# ---- 9. validation and speed ------------------------------------------------------------------------

def validation() -> dict:
    """The test suite's independent Crank-Nicolson references, priced live, plus Python vs compiled."""
    divs = ((0.2, 0.01), (0.45, 0.012), (0.7, 0.01), (0.95, 0.012))
    cases = [
        ("Put S=100 K=110 r=10% vol=20%, no dividends",
         Case(spot=100.0, strike=110.0, rate=0.10, borrow=0.0, sigma=0.20, flag="p", divs=()),
         10.719195493516231),
        ("Put S=100 K=100 r=4% vol=25%, 4 dividends",
         Case(spot=100.0, strike=100.0, rate=0.04, borrow=0.0, sigma=0.25, flag="p", divs=divs),
         9.849848992696286),
        ("Call S=100 K=100 r=4% vol=25%, 4 dividends",
         Case(spot=100.0, strike=100.0, rate=0.04, borrow=0.0, sigma=0.25, flag="c", divs=divs),
         9.846769064234877),
    ]
    rows = []
    for label, case, reference in cases:
        fast, fast_ms = _timed(lambda case=case: float(case.price(strike=case.strike)))
        accurate, accurate_ms = _timed(lambda case=case: float(case.price(strike=case.strike, settings=ACCURATE)))
        rows.append({"case": label, "reference": reference, "fast": fast, "fast_err": fast - reference,
                     "fast_ms": fast_ms, "accurate": accurate, "accurate_err": accurate - reference,
                     "accurate_ms": accurate_ms})
    market = cases[1][1].market()
    steps = exercise_grid(market, 1.0, 128)
    engine = _engine(market=market, strike=100.0, is_call=False, steps=steps)
    python_result, python_ms = _timed(lambda: engine.run(steps, exercise=True))
    compiled_result, compiled_ms = _timed(lambda: cos_py._run(engine, steps, True, False))
    return {
        "rows": rows,
        "speed": {"n_steps": len(steps), "N": engine.N,
                  "python_ms": python_ms, "python_price": python_result.price,
                  "compiled_ms": compiled_ms, "compiled_price": compiled_result.price},
    }
