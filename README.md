# pyamcos

American option pricing and implied volatility by the COS (Fourier-cosine) method of
Fang & Oosterlee (2009), with discrete proportional dividends. The backward recursion is a
Cython extension with its own radix-2 FFT, running without the GIL; one recursion prices a
whole strike chain.

## Conventions

Same as [pybaw](https://pypi.org/project/pybaw/):

- `sigma` is the Black **total** vol (total standard deviation, `sigma_annual * sqrt(T)`).
- Arguments are `(S, K, D, F, sigma, flag)`; time is normalised to `T = 1`, `r = -ln(D)`.
- Prices are **raw premiums**; intrinsic is the American `max(S-K, 0)` / `max(K-S, 0)`.
- Dividends are `divs = [(frac, delta), ...]`: `frac` in [0, 1) is the ex-date's position in the
  option's life, `delta` the proportional drop. `frac = 0` is an ex-date tonight: the drop is still
  ahead and the option can be exercised before it. `frac < 0` is past (already in the spot) and ignored. `F` is the forward after them, so with the
  dividends fixed `F` only carries the borrow.
- Implied-vol sentinels: `0.0` = exercise (in the money, quote at intrinsic); `NaN` = no vol
  (a quote below intrinsic, an out-of-the-money zero bid, or out of reach).

## Method

- An American price is a Richardson extrapolation on Bermudans with 128, 256 and 512 exercise
  dates, error exponents (1, 1.5).
- A call with borrow `q <= 0` and `r >= 0` is only ever exercised just before an ex-date, so it is
  priced exactly, in one pass over the ex-dates and expiry (about 70x faster).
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
| `cos_price(S, K, D, F, sigma, flag, divs=(), settings=FAST)` | American price; `K` may be an array |
| `cos_implied_vol(price, S, K, D, F, flag, divs=())` | invert one raw premium to total vol |
| `cos_implied_vol_chain(prices, S, K[], D, F, flag, divs=())` | invert a chain; `prices` `(n_K,)` or `(n_sets, n_K)` |
| `forward_band_cos(call_bid, call_ask, put_bid, put_ask, strikes, S, D, divs=())` | `(F_bid, F_ask)` where the near-money call and put vol intervals agree |
| `forward_band(...)`, `usable_forward_strikes(...)` | the model-agnostic forward search behind it |

`FAST` (about 2e-5 absolute on single strikes) and `ACCURATE` (about 3e-6) are the settings presets.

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
