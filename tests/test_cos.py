"""Offline checks for pyamcos.

The American reference prices come from an independent Crank-Nicolson PDE engine (nx 1201/2401,
nt 1000/2000, Richardson-combined), not included here; hardcoding them checks COS against a
different method. A plain binomial tree agrees with all three to about 1e-4.

Run: pytest, or python -m tests.test_cos
"""

import math

import numpy as np

from pyamcos import (
    ACCURATE,
    FAST,
    cos_implied_vol,
    cos_implied_vol_chain,
    cos_price,
    cos_py,
    forward_band_cos,
    usable_forward_strikes,
)
from pyamcos.cos_pricer import _black, _market

# T = 1 normalised: D = exp(-r), F = S * prod(1 - delta) * exp(r - q), sigma = total vol.
DIVS = [(0.2, 0.01), (0.45, 0.012), (0.7, 0.01), (0.95, 0.012)]
DIV_FACTOR = math.prod(1.0 - d for _, d in DIVS)
PDE_PUT_NO_DIV = 10.719195493516231      # S=100, K=110, r=0.10, sigma=0.20
PDE_PUT_DIV = 9.849848992696286          # S=100, K=100, r=0.04, sigma=0.25, DIVS
PDE_CALL_DIV = 9.846769064234877


def test_european_limit_matches_black() -> None:
    """A call with no dividends and q = 0 is never exercised early: COS American == Black."""
    d, f = math.exp(-0.04), 100.0 * math.exp(0.04)
    for strike in (80.0, 100.0, 120.0):
        got = float(cos_price(100.0, strike, d, f, 0.25, "c"))
        assert abs(got - _black(f, strike, d, 0.25, "c")) < 1e-6, (strike, got)


def test_american_put_matches_pde() -> None:
    got = float(cos_price(100.0, 110.0, math.exp(-0.10), 100.0 * math.exp(0.10), 0.20, "p", (), ACCURATE))
    assert abs(got - PDE_PUT_NO_DIV) < 2e-5, got


def test_american_with_dividends_matches_pde() -> None:
    d, f = math.exp(-0.04), 100.0 * DIV_FACTOR * math.exp(0.04)
    for flag, ref in (("p", PDE_PUT_DIV), ("c", PDE_CALL_DIV)):
        got = float(cos_price(100.0, 100.0, d, f, 0.25, flag, DIVS, ACCURATE))
        assert abs(got - ref) < 3e-5, (flag, got, ref)


def test_dividend_tonight_is_still_ahead() -> None:
    """frac = 0 (ex-date on the next business day): the drop is ahead of the snapshot, exercise allowed before it.
    With r = 0 a put is never exercised early, so it is Black on the ex-dividend forward. A deep call exercises
    now, cum-dividend, rather than hold through a 5% drop. A past dividend (frac < 0) is in the spot: ignored."""
    spot, drop = 100.0, 0.05
    tonight = [(0.0, drop)]
    put = float(cos_price(spot, 100.0, 1.0, spot * (1 - drop), 0.05, "p", tonight, ACCURATE))
    assert abs(put - _black(spot * (1 - drop), 100.0, 1.0, 0.05, "p")) < 1e-6, put
    call = float(cos_price(spot, 50.0, 0.999, spot * (1 - drop) / 0.999, 0.05, "c", tonight, ACCURATE))
    assert call == spot - 50.0, call
    past = float(cos_price(spot, 100.0, 1.0, spot, 0.05, "p", [(-0.1, drop)]))
    assert past == float(cos_price(spot, 100.0, 1.0, spot, 0.05, "p")), past


def test_chain_implied_vol_round_trip_short_expiry() -> None:
    """5 business days, total vol ~0.02-0.04: the regime where a coarse grid flattens the wing."""
    spot, discount = 687.44, 0.999265
    forward = spot / discount
    strikes = np.arange(650.0, 731.0, 5.0)
    true_vol = (0.16 - 0.5 * np.log(strikes / forward)) * math.sqrt(5 / 252)
    for flag in "cp":
        prices = np.array([cos_price(spot, k, discount, forward, v, flag, (), ACCURATE)
                           for k, v in zip(strikes, true_vol, strict=True)])
        both = cos_implied_vol_chain(np.vstack([prices, prices]), spot, strikes, discount, forward, flag)
        otm = strikes >= forward if flag == "c" else strikes <= forward
        err = np.max(np.abs(both[:, otm] - true_vol[otm]))
        assert err < 2e-5, (flag, err)


def test_sentinels_exercise_vs_below_intrinsic() -> None:
    """In the money AT intrinsic -> 0.0 (exercise); UNDER intrinsic -> NaN (a bad quote, not exercise);
    out of the money with a 0 quote -> NaN."""
    spot, discount, forward = 100.0, 0.999, 100.08
    assert cos_implied_vol(20.0, spot, 80.0, discount, forward, "c") == 0.0
    assert math.isnan(cos_implied_vol(19.5, spot, 80.0, discount, forward, "c"))
    assert math.isnan(cos_implied_vol(0.0, spot, 120.0, discount, forward, "c"))
    chain = cos_implied_vol_chain(np.array([20.0, 14.5, 0.0]), spot, np.array([80.0, 85.0, 120.0]),
                                  discount, forward, "c")
    assert chain[0] == 0.0 and np.isnan(chain[1]) and np.isnan(chain[2]), chain


def test_call_shortcut_taken_for_derived_zero_or_negative_borrow(monkeypatch) -> None:
    """q is backed out of the forward, so a zero borrow arrives as ~1e-17: the ex-dates-only call path
    must still be taken, for q <= 0 only, and must price the same as the general Richardson path."""
    spot, discount, divs = 762.4, 0.9997, [(2 / 3, 0.0025)]
    no_borrow = spot * (1 - 0.0025) / discount
    for forward, expected in ((no_borrow, True), (no_borrow * 1.0005, True), (no_borrow * 0.9995, False)):
        assert cos_py.call_exercises_only_on_ex_dates(_market(spot, discount, forward, 0.01, divs)) is expected
    strikes = np.arange(740.0, 790.0, 5.0)
    shortcut = cos_price(spot, strikes, discount, no_borrow * 1.0005, 0.012, "c", divs, FAST)
    monkeypatch.setattr(cos_py, "call_exercises_only_on_ex_dates", lambda mkt: False)
    general = cos_price(spot, strikes, discount, no_borrow * 1.0005, 0.012, "c", divs, FAST)
    assert np.max(np.abs(shortcut - general)) < 1e-6, np.max(np.abs(shortcut - general))


def _synthetic_chain(half_spread: float = 0.02):
    """A 6-month chain priced by COS at a known forward (borrow 0.2%, two dividends), quoted +- half_spread."""
    spot, rate, borrow, years = 100.0, 0.045, 0.002, 0.5
    divs = [(0.3, 0.004), (0.8, 0.004)]
    discount = math.exp(-rate * years)
    forward = spot * 0.996 ** 2 * math.exp((rate - borrow) * years)
    strikes = np.arange(90.0, 111.0, 1.0)
    sigma = (0.2 - 0.2 * np.log(strikes / forward)) * math.sqrt(years)
    pairs = list(zip(strikes, sigma, strict=True))
    calls = np.array([cos_price(spot, k, discount, forward, v, "c", divs, ACCURATE) for k, v in pairs])
    puts = np.array([cos_price(spot, k, discount, forward, v, "p", divs, ACCURATE) for k, v in pairs])
    quotes = {"call_bid": calls - half_spread, "call_ask": calls + half_spread,
              "put_bid": puts - half_spread, "put_ask": puts + half_spread}
    return {"quotes": quotes, "strikes": strikes, "S": spot, "D": discount, "divs": divs}, forward


def test_forward_band_contains_true_forward() -> None:
    chain, forward = _synthetic_chain()
    bid, ask = forward_band_cos(**chain["quotes"], strikes=chain["strikes"], S=chain["S"], D=chain["D"],
                                divs=chain["divs"])
    assert bid <= forward <= ask, (bid, forward, ask)
    assert abs(0.5 * (bid + ask) - forward) < 1e-3, (bid, ask, forward)


def test_forward_band_ignores_bad_strikes() -> None:
    """A strike quoted off-model and a quote below intrinsic must not move the band. Without the
    consensus step the one dissenter slid the mid to the edge of the agreeing range (+0.045)."""
    chain, forward = _synthetic_chain()
    quotes = chain["quotes"]
    clean_bid, clean_ask = forward_band_cos(**{key: value.copy() for key, value in quotes.items()},
                                            strikes=chain["strikes"], S=chain["S"], D=chain["D"],
                                            divs=chain["divs"])
    quotes["call_bid"][11] += 0.3            # K=101: call too rich, so it votes "forward too low"
    quotes["call_ask"][11] += 0.3
    quotes["put_bid"][12] = 2.0 - 0.05       # K=102: put bid below its intrinsic of 2.0
    bid, ask = forward_band_cos(**quotes, strikes=chain["strikes"], S=chain["S"], D=chain["D"], divs=chain["divs"])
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
