# pyamcos

American option pricing and implied volatility by the COS (Fourier-cosine) method of
Fang & Oosterlee (2009), with discrete proportional dividends. The option is exercisable now and
once a day, at each close: the caller passes the closes, and the price is one exact Bermudan. The backward recursion is a
Cython extension with its own radix-2 FFT, running without the GIL; one recursion prices a
whole strike chain.

## Conventions

Same as [pybaw](https://pypi.org/project/pybaw/):

- `sigma` is the Black **total** vol (total standard deviation, `sigma_annual * sqrt(T)`).
- Arguments are `(S, K, D, F, sigma, flag)`; time is normalised to `T = 1`, `r = -ln(D)`.
- Prices are **raw premiums**; intrinsic is the American `max(S-K, 0)` / `max(K-S, 0)`.
- Dividends are `divs = [(frac, delta), ...]`: `frac` in [0, 1) is the ex-date's position in the
  option's life, `delta` the proportional drop. `frac = 0` is an ex-date tonight: the drop is still
  ahead and the option can be exercised before it. `frac < 0` is past (already in the spot) and ignored.
  `F` is the forward after them, so with the dividends fixed `F` only carries the borrow.
- Exercise times are `exercise = [t_1, ..., 1.0]`: the closes after now, as fractions of the life on
  the caller's clock, strictly increasing, the last at expiry. The first is usually today's close.
  pyamcos has no calendar: the caller decides how to weigh nights, weekends and trading hours.
- Implied-vol sentinels: `0.0` = exercise (in the money, quote at intrinsic); `NaN` = no vol
  (a quote below intrinsic, an out-of-the-money zero bid, or out of reach).

## Method

- The price is one Bermudan on `[now, *exercise]`, plus exercise now (the intrinsic floor). No
  extrapolation: once-a-day exercise at the close is the contract as traded.
- A dividend drop happens at an open, when the market is shut, so it commutes with the diffusion
  between two closes: it rides on the step that starts at the last close before it. Exact, no extra
  node; exercising just before the drop means exercising at that close.
- A call with borrow `q <= 0` and `r >= 0` is only ever exercised at the close before a drop or at
  expiry, so it is priced on those times alone: the same price in fewer steps.
- `N` (cosine terms, default 512) is raised automatically when a step is too short for it; the first
  step (now to today's close) is left out of that rule, since it is only evaluated at the spot.
- `cos_implied_vol_chain` inverts a whole chain at once: it prices every strike on a vol grid
  (one recursion per vol, on a thread pool) and inverts by monotone interpolation.

## Install

```
pip install pyamcos
```

Prebuilt wheels cover CPython 3.11+ on Linux (x86_64, aarch64), Windows (x86_64) and macOS
(arm64, x86_64). Elsewhere pip builds the sdist, which needs a C compiler: the compiled
extension is required, there is no pure-Python fallback.

## API

| Function | Purpose |
|---|---|
| `cos_price(S, K, D, F, sigma, flag, divs=(), *, exercise, N=512)` | American price; `K` may be an array |
| `cos_implied_vol(price, S, K, D, F, flag, divs=(), *, exercise, N=512)` | invert one raw premium to total vol |
| `cos_implied_vol_chain(prices, S, K[], D, F, flag, divs=(), *, exercise, N=512)` | invert a chain; `prices` `(n_K,)` or `(n_sets, n_K)` |
| `forward_band_cos(call_bid, call_ask, put_bid, put_ask, strikes, S, D, divs=(), *, exercise, N=512)` | `(F_bid, F_ask)` where the near-money call and put vol intervals agree |
| `forward_band(...)`, `usable_forward_strikes(...)` | the model-agnostic forward search behind it |

The forward search: only strikes whose four quotes are above intrinsic vote. At a trial
forward, a strike votes "too low" when its call bid vol is above its put ask vol and "too high"
when its put bid vol is above its call ask vol; the band is where the votes balance, after
dropping strikes that still dissent there, so one bad strike cannot move it.

## Tests

```
pip install -e .[test]
pytest
```

## License

MIT, see [LICENSE](LICENSE).
