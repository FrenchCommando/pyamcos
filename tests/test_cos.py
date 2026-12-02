"""Offline checks for pyamcos.

The option is exercisable now and once a day, at the closes the caller passes (`exercise`, fractions of
the life, the last 1.0): one exact Bermudan. The independent reference is a two-date Bermudan put by
direct quadrature, where the continuation at the first close is a closed-form Black put.

Run: pytest, or python -m tests.test_cos
"""

import math

import numpy as np

from pyamcos import (
    cos_implied_vol,
    cos_implied_vol_chain,
    cos_price,
    cos_py,
    forward_band_cos,
    usable_forward_strikes,
)
from pyamcos.cos_pricer import _black, _invert_on_grid, _market

# T = 1 normalised: D = exp(-r), F = S * prod(1 - delta) * exp(r - q), sigma = total vol.
DAILY = list(np.arange(1, 21) / 20)          # 20 closes, the last at expiry


def _bermudan_put_reference(spot, strike, rate, sigma, first_close, drop=0.0):
    """Put exercisable at t = first_close and t = 1 (not before), a proportional drop just after the first
    close. Continuation at the close is a Black put on the ex-dividend forward; the outer expectation over
    S at the close is a fine trapezoid in the standard normal z (the kink costs O(h^2), about 1e-9 here)."""
    tail = 1.0 - first_close
    z = np.linspace(-12.0, 12.0, 240001)
    at_close = spot * np.exp((rate - 0.5 * sigma ** 2) * first_close + sigma * math.sqrt(first_close) * z)
    forward_after = at_close * (1.0 - drop) * math.exp(rate * tail)
    continuation = _black(forward_after, strike, math.exp(-rate * tail), sigma * math.sqrt(tail), "p")
    value = np.maximum(strike - at_close, continuation)
    density = np.exp(-0.5 * z ** 2) / math.sqrt(2.0 * math.pi)
    return math.exp(-rate * first_close) * float(np.trapezoid(value * density, z))


def test_european_limit_matches_black() -> None:
    """A call with no dividends and q = 0 is never exercised early: COS American == Black."""
    d, f = math.exp(-0.04), 100.0 * math.exp(0.04)
    for strike in (80.0, 100.0, 120.0):
        got = float(cos_price(100.0, strike, d, f, 0.25, "c", exercise=DAILY))
        assert abs(got - _black(f, strike, d, 0.25, "c")) < 1e-6, (strike, got)


def test_expiry_only_is_european() -> None:
    """exercise = [1.0]: the only choice left is now or at expiry, so an OTM put is the European."""
    d, f = math.exp(-0.05), 100.0 * math.exp(0.05)
    got = float(cos_price(100.0, 95.0, d, f, 0.2, "p", exercise=[1.0]))
    assert abs(got - _black(f, 95.0, d, 0.2, "p")) < 1e-8, got


def test_two_date_bermudan_matches_quadrature() -> None:
    """The independent check: COS against direct quadrature, with and without a drop after the first close."""
    for strike, rate, first_close, drop in ((110.0, 0.10, 0.5, 0.0), (100.0, 0.06, 0.3, 0.03)):
        divs = [(first_close + 0.05, drop)] if drop else []
        forward = 100.0 * (1.0 - drop) * math.exp(rate)
        got = float(cos_price(100.0, strike, math.exp(-rate), forward, 0.25, "p", divs,
                              exercise=[first_close, 1.0], N=1024))
        ref = _bermudan_put_reference(100.0, strike, rate, 0.25, first_close, drop)
        assert abs(got - ref) < 1e-6, (strike, got, ref)


def test_dividend_rides_on_the_step_before_it() -> None:
    """Between two closes the market is shut and nobody exercises, so where the drop falls inside that
    interval cannot matter: the price is identical. Moving it past a close does matter."""
    spot, rate = 100.0, 0.05
    forward = spot * 0.98 * math.exp(rate)

    def put(ex_date):
        return float(cos_price(spot, 100.0, math.exp(-rate), forward, 0.25, "p", [(ex_date, 0.02)],
                               exercise=[0.25, 0.5, 0.75, 1.0]))

    assert put(0.30) == put(0.45) == put(0.25), (put(0.30), put(0.45))
    assert abs(put(0.30) - put(0.55)) > 1e-4, (put(0.30), put(0.55))


def test_more_closes_never_lower_a_put() -> None:
    """Nested exercise sets: every extra close is an extra right, so the price cannot fall."""
    d, f = math.exp(-0.08), 100.0 * math.exp(0.08)
    previous = 0.0
    for count in (1, 2, 4, 8, 16, 32):
        closes = list(np.arange(1, count + 1) / count)
        got = float(cos_price(100.0, 105.0, d, f, 0.25, "p", exercise=closes))
        assert got >= previous - 1e-10, (count, got, previous)
        previous = got


def test_exercise_times_are_validated() -> None:
    for bad in ([0.5], [0.5, 0.5, 1.0], [0.0, 1.0], [0.6, 0.4, 1.0]):
        try:
            cos_price(100.0, 100.0, 0.99, 101.0, 0.2, "p", exercise=bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad}")


def test_dividend_tonight_is_still_ahead() -> None:
    """frac = 0 (ex-date at the next open): the drop is ahead of the snapshot, exercise allowed now, before it.
    With r = 0 a put is never exercised early, so it is Black on the ex-dividend forward. A deep call exercises
    now, cum-dividend, rather than hold through a 5% drop. A past dividend (frac < 0) is in the spot: ignored."""
    spot, drop = 100.0, 0.05
    tonight = [(0.0, drop)]
    put = float(cos_price(spot, 100.0, 1.0, spot * (1 - drop), 0.05, "p", tonight, exercise=DAILY))
    assert abs(put - _black(spot * (1 - drop), 100.0, 1.0, 0.05, "p")) < 1e-6, put
    call = float(cos_price(spot, 50.0, 0.999, spot * (1 - drop) / 0.999, 0.05, "c", tonight, exercise=DAILY))
    assert call == spot - 50.0, call
    past = float(cos_price(spot, 100.0, 1.0, spot, 0.05, "p", [(-0.1, drop)], exercise=DAILY))
    assert past == float(cos_price(spot, 100.0, 1.0, spot, 0.05, "p", exercise=DAILY)), past


def test_first_step_does_not_raise_n() -> None:
    """A snapshot just before the close makes the first step tiny; it is only evaluated at the spot, so it
    must not push N to the cap (it would cost 16x for nothing)."""
    closes = [1e-4, *list(np.arange(1, 6) / 5)]
    mkt = _market(100.0, 0.999, 100.1, 0.05, ())
    steps = cos_py.exercise_grid(mkt, 1.0, closes)
    assert cos_py._engine(mkt, 100.0, 1.0, False, steps, 512, 10.0).N == 512


def test_chain_implied_vol_round_trip_short_expiry() -> None:
    """5 business days, total vol ~0.02-0.04: the regime where a coarse grid flattens the wing."""
    spot, discount = 687.44, 0.999265
    forward = spot / discount
    closes = list(np.arange(1, 6) / 5)
    strikes = np.arange(650.0, 731.0, 5.0)
    true_vol = (0.16 - 0.5 * np.log(strikes / forward)) * math.sqrt(5 / 252)
    for flag in "cp":
        prices = np.array([cos_price(spot, k, discount, forward, v, flag, exercise=closes, N=1024)
                           for k, v in zip(strikes, true_vol, strict=True)])
        both = cos_implied_vol_chain(np.vstack([prices, prices]), spot, strikes, discount, forward, flag,
                                     exercise=closes)
        otm = strikes >= forward if flag == "c" else strikes <= forward
        err = np.max(np.abs(both[:, otm] - true_vol[otm]))
        assert err < 2e-5, (flag, err)


def test_chain_implied_vol_round_trip_long_expiry() -> None:
    """252 closes with deep in-the-money puts near intrinsic: those once read as vols near the 0.002 floor,
    stretched the fine grid to its 40-point cap and cost 1% of vol on the strikes with time value."""
    spot, rate, borrow = 100.0, 0.045, 0.002
    discount = math.exp(-rate)
    forward = spot * 0.99 * math.exp(rate - borrow)
    closes = list(np.arange(1, 253) / 252)
    divs = [(0.5, 0.01)]
    moneyness = np.linspace(-2.0, 2.0, 20)
    strikes = spot * np.exp(0.25 * moneyness)
    true_vol = 0.25 * (1.0 + 0.15 * (moneyness / 2.0) ** 2)
    prices = np.array([cos_price(spot, k, discount, forward, v, "p", divs, exercise=closes)
                       for k, v in zip(strikes, true_vol, strict=True)])
    with_time_value = prices - np.maximum(strikes - spot, 0.0) > 0.05
    both = cos_implied_vol_chain(np.vstack([prices, prices]), spot, strikes, discount, forward, "p", divs,
                                 exercise=closes)
    err = np.max(np.abs(both[:, with_time_value] - true_vol[with_time_value]) / true_vol[with_time_value])
    assert err < 1e-3, err


def test_flat_run_keeps_its_last_point() -> None:
    """Price = intrinsic (5.0) from the grid floor up to sigma 0.2, then rises: a quote of 5.05, just above
    intrinsic, sits between 0.2 and 0.4. Keeping the run's first point instead read it as 0.025."""
    grid = np.array([0.002, 0.01, 0.05, 0.2, 0.4, 0.8])
    column = np.array([[5.0], [5.0], [5.0], [5.0], [6.0], [8.0]])
    vol = _invert_on_grid(np.array([5.05]), np.array([5.0]), grid, column)[0]
    assert 0.2 < vol < 0.4, vol


def test_sentinels_exercise_vs_below_intrinsic() -> None:
    """In the money AT intrinsic -> 0.0 (exercise); UNDER intrinsic -> NaN (a bad quote, not exercise);
    out of the money with a 0 quote -> NaN."""
    spot, discount, forward = 100.0, 0.999, 100.08
    assert cos_implied_vol(20.0, spot, 80.0, discount, forward, "c", exercise=DAILY) == 0.0
    assert math.isnan(cos_implied_vol(19.5, spot, 80.0, discount, forward, "c", exercise=DAILY))
    assert math.isnan(cos_implied_vol(0.0, spot, 120.0, discount, forward, "c", exercise=DAILY))
    chain = cos_implied_vol_chain(np.array([20.0, 14.5, 0.0]), spot, np.array([80.0, 85.0, 120.0]),
                                  discount, forward, "c", exercise=DAILY)
    assert chain[0] == 0.0 and np.isnan(chain[1]) and np.isnan(chain[2]), chain


def test_call_shortcut_taken_for_derived_zero_or_negative_borrow(monkeypatch) -> None:
    """q is backed out of the forward, so a zero borrow arrives as ~1e-17: the shortcut (exercise only at the
    close before the drop, and expiry) must still be taken, for q <= 0 only, and must price the same as the
    full daily Bermudan."""
    spot, discount, divs = 762.4, 0.9997, [(2 / 3, 0.0025)]
    no_borrow = spot * (1 - 0.0025) / discount
    for forward, expected in ((no_borrow, True), (no_borrow * 1.0005, True), (no_borrow * 0.9995, False)):
        assert cos_py.call_exercises_only_on_ex_dates(_market(spot, discount, forward, 0.01, divs)) is expected
    strikes = np.arange(740.0, 790.0, 5.0)
    closes = list(np.arange(1, 31) / 30)
    shortcut = cos_price(spot, strikes, discount, no_borrow * 1.0005, 0.012, "c", divs, exercise=closes)
    monkeypatch.setattr(cos_py, "call_exercises_only_on_ex_dates", lambda mkt: False)
    general = cos_price(spot, strikes, discount, no_borrow * 1.0005, 0.012, "c", divs, exercise=closes)
    assert np.max(np.abs(shortcut - general)) < 1e-8, np.max(np.abs(shortcut - general))


def _synthetic_chain(half_spread: float = 0.02):
    """A 6-month chain priced by COS at a known forward (borrow 0.2%, two dividends), quoted +- half_spread."""
    spot, rate, borrow, years = 100.0, 0.045, 0.002, 0.5
    divs = [(0.3, 0.004), (0.8, 0.004)]
    closes = list(np.arange(1, 127) / 126)
    discount = math.exp(-rate * years)
    forward = spot * 0.996 ** 2 * math.exp((rate - borrow) * years)
    strikes = np.arange(90.0, 111.0, 1.0)
    sigma = (0.2 - 0.2 * np.log(strikes / forward)) * math.sqrt(years)
    pairs = list(zip(strikes, sigma, strict=True))
    calls = np.array([cos_price(spot, k, discount, forward, v, "c", divs, exercise=closes) for k, v in pairs])
    puts = np.array([cos_price(spot, k, discount, forward, v, "p", divs, exercise=closes) for k, v in pairs])
    quotes = {"call_bid": calls - half_spread, "call_ask": calls + half_spread,
              "put_bid": puts - half_spread, "put_ask": puts + half_spread}
    return {"quotes": quotes, "strikes": strikes, "S": spot, "D": discount, "divs": divs,
            "exercise": closes}, forward


def test_forward_band_contains_true_forward() -> None:
    chain, forward = _synthetic_chain()
    bid, ask = forward_band_cos(**chain["quotes"], strikes=chain["strikes"], S=chain["S"], D=chain["D"],
                                divs=chain["divs"], exercise=chain["exercise"])
    assert bid <= forward <= ask, (bid, forward, ask)
    assert abs(0.5 * (bid + ask) - forward) < 1e-3, (bid, ask, forward)


def test_forward_band_ignores_bad_strikes() -> None:
    """A strike quoted off-model and a quote below intrinsic must not move the band. Without the
    consensus step the one dissenter slid the mid to the edge of the agreeing range (+0.045)."""
    chain, forward = _synthetic_chain()
    quotes = chain["quotes"]
    common = {"strikes": chain["strikes"], "S": chain["S"], "D": chain["D"], "divs": chain["divs"],
              "exercise": chain["exercise"]}
    clean_bid, clean_ask = forward_band_cos(**{key: value.copy() for key, value in quotes.items()}, **common)
    quotes["call_bid"][11] += 0.3            # K=101: call too rich, so it votes "forward too low"
    quotes["call_ask"][11] += 0.3
    quotes["put_bid"][12] = 2.0 - 0.05       # K=102: put bid below its intrinsic of 2.0
    bid, ask = forward_band_cos(**quotes, **common)
    assert abs(0.5 * (bid + ask) - forward) < 1e-3, (bid, ask, forward)
    assert abs(bid - clean_bid) < 1e-3 and abs(ask - clean_ask) < 1e-3, (bid, ask, clean_bid, clean_ask)


def test_usable_forward_strikes() -> None:
    """Every quote strictly above intrinsic: a quote below it is bad, a quote at it is exercise."""
    strikes = np.array([90.0, 95.0, 100.0, 105.0])
    call_bid = np.array([10.5, 4.99, 2.0, 0.5])   # K=95 call bid below intrinsic 5
    call_ask = np.array([10.7, 5.2, 2.1, 0.6])
    put_bid = np.array([0.3, 1.0, 2.0, 5.0])      # K=105 put bid at intrinsic 5
    put_ask = np.array([0.4, 1.1, 2.1, 5.3])
    got = usable_forward_strikes(call_bid, call_ask, put_bid, put_ask, strikes, S=100.0)
    assert got.tolist() == [True, False, True, False], got
