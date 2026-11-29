"""COS (Fourier-cosine) pricer for European, Bermudan and American options.

Method: Fang & Oosterlee (2009), "Pricing early-exercise and discrete barrier
options by Fourier-cosine series expansions", Numer. Math. 114.

* Log-moneyness x = ln(S/K); everything is computed for K = 1 and scaled.
* Backward recursion on cosine coefficients V_k(t_m). At each exercise date the
  coefficients split at the early-exercise point x*_m into a closed-form payoff
  part G_k and a continuation part C_k = disc * Re(I(x1, x2) @ (phi * V)).
  I is a Hankel plus a Toeplitz matrix, so C_k costs O(N log N) by FFT.
* Proportional dividends: the step carrying a drop (the one starting at the last
  exercise time before it) has its characteristic function multiplied by
  exp(i u ln(1 - delta)).
* American = exercisable now and once a day, at each close (float times from the
  caller): one exact Bermudan. Special case: a call with q <= 0 and r >= 0 is
  exercised only at the close before a drop or at expiry, priced on those alone.
"""
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import scipy.fft as sfft
from scipy.optimize import brentq

# Compiled backward pass (cos_core.pyx), required. _Cos.run below is the same maths in Python and is
# still used where the compiled pass does not apply: the exercise boundary and a non-power-of-two N.
from .cos_core import bermudan_pass as _bermudan_pass_c
from .cos_market import Market, Step, exercise_grid


@dataclass
class CosResult:
    price: float
    delta: float
    gamma: float
    boundary: list[tuple[float, float]] | None = None   # (t_m, S*_m)


def _root(f, lo: float, hi: float) -> float:
    try:
        return brentq(f, lo, hi, xtol=1e-12)
    except ValueError:          # no sign change on the clipped bracket
        return lo if abs(f(lo)) < abs(f(hi)) else hi


class _Cos:
    def __init__(self, mkt: Market, K, T: float, is_call: bool,
                 N: int, L: float):
        """K may be a scalar or an array of strikes. Under GBM with proportional
        dividends the problem is scale invariant in S/K, so one backward
        recursion (done for K = 1) prices every strike of the expiry."""
        self.mkt, self.T, self.is_call = mkt, T, is_call
        self.K = np.atleast_1d(np.asarray(K, float))
        self.x0 = np.log(mkt.spot / self.K)
        s2 = mkt.sigma ** 2
        mu = mkt.rate - mkt.q - 0.5 * s2
        shift = sum(math.log1p(-d.delta) for d in mkt.divs_in(0.0, T))
        width = L * math.sqrt(s2 * T)
        lo, hi = float(self.x0.min()), float(self.x0.max())
        # keep every spot/strike and the terminal mean inside the range with a margin
        self.a = min(lo + mu * T + shift, lo, 0.0) - width
        self.b = max(hi + mu * T + shift, hi, 0.0) + width
        self.N = N
        self.u = np.arange(N) * math.pi / (self.b - self.a)
        self.w = np.ones(N)
        self.w[0] = 0.5
        self.mu = mu
        self._xs = np.linspace(self.a, self.b, 801)
        self._Exs = None
        n = np.arange(1, 2 * N - 1)
        self._wn = n * (math.pi / (self.b - self.a))
        self._inv_iw = 1.0 / (1j * self._wn)
        self._ez_cache = {}
        # circular convolution of length 2N is enough: wrap-around only lands on
        # indices < N-2, and we read indices N-1 .. 2N-2
        self._Lfft = 2 * N
        k = np.arange(N)
        self._kh, self._kt = k + N - 1, 2 * N - 2 - k

    # ---- building blocks -------------------------------------------------
    def phi(self, step: Step) -> np.ndarray:
        s2 = self.mkt.sigma ** 2
        u = self.u
        return np.exp(1j * u * (self.mu * step.dt + step.log_shift) - 0.5 * s2 * u * u * step.dt)

    def disc(self, step: Step) -> float:
        return math.exp(-self.mkt.rate * step.dt)

    def payoff(self, x):
        ex = np.exp(x)
        return np.maximum(ex - 1.0, 0.0) if self.is_call else np.maximum(1.0 - ex, 0.0)

    def _chi_psi(self, x1: float, x2: float):
        a, u = self.a, self.u
        z1, z2 = x1 - a, x2 - a
        chi = (np.cos(u * z2) * math.exp(x2) - np.cos(u * z1) * math.exp(x1)
               + u * np.sin(u * z2) * math.exp(x2) - u * np.sin(u * z1) * math.exp(x1)) / (1.0 + u * u)
        psi = np.empty_like(u)
        psi[0] = x2 - x1
        psi[1:] = (np.sin(u[1:] * z2) - np.sin(u[1:] * z1)) / u[1:]
        return chi, psi

    def G(self, x1: float, x2: float) -> np.ndarray:
        """Cosine coefficients of the payoff restricted to [x1, x2]."""
        if x2 <= x1:
            return np.zeros(self.N)
        chi, psi = self._chi_psi(x1, x2)
        f = 2.0 / (self.b - self.a)
        return f * (chi - psi) if self.is_call else f * (psi - chi)

    def _ez(self, z: float) -> np.ndarray:
        """exp(i w_n z) for n = 1 .. 2N-2, cached for the fixed ends z = 0, b - a."""
        key = round(z, 15)
        c = self._ez_cache.get(key)
        if c is None:
            c = np.exp(1j * self._wn * z)
            if len(self._ez_cache) < 4:
                self._ez_cache[key] = c
        return c

    def C(self, x1: float, x2: float, phiV: np.ndarray, disc: float) -> np.ndarray:
        """Continuation coefficients on [x1, x2]:
        C_k = disc * Re sum_j I[k, j] phiV_j, I = (Hankel(k+j) + Toeplitz(j-k)) / (b-a),
        with entries int_{z1}^{z2} exp(i w_n z) dz, w_n = n pi / (b-a).
        Both products by FFT convolution, O(N log N), sharing one FFT of phiV."""
        if x2 <= x1:
            return np.zeros(self.N)
        N, Lf = self.N, self._Lfft
        z1, z2 = x1 - self.a, x2 - self.a
        e = (self._ez(z2) - self._ez(z1)) * self._inv_iw                 # n = 1 .. 2N-2
        h = np.empty(2 * N - 1, dtype=complex)
        h[0] = z2 - z1
        h[1:] = e
        t = np.empty(2 * N - 1, dtype=complex)
        t[: N - 1] = np.conj(e[: N - 1])[::-1]
        t[N - 1] = z2 - z1
        t[N:] = e[: N - 1]
        FV = sfft.fft(phiV[::-1], Lf)
        ch = sfft.ifft(sfft.fft(h, Lf) * FV)
        ct = sfft.ifft(sfft.fft(t, Lf) * FV)
        y = ch[self._kh] + ct[self._kt]
        return disc * np.real(y) / (self.b - self.a)

    def cont_at(self, E: np.ndarray, phiV: np.ndarray, disc: float) -> np.ndarray:
        return disc * np.real(E @ phiV)

    # ---- exercise boundary -------------------------------------------------
    def boundary(self, phiV: np.ndarray, disc: float, guess: float | None = None) -> float:
        """Early-exercise point x*: continuation = payoff. Put exercises on
        [a, x*], call on [x*, b]. Tries a local bracket around the previous
        date's x* first, then falls back to a scan of the whole range."""
        def f(x):
            e = np.exp(1j * (x - self.a) * self.u)
            return disc * float(np.real(e @ phiV)) - float(self.payoff(np.array(x)))

        if guess is not None and self.a < guess < self.b:
            # safeguarded Newton from the previous date's boundary
            iu = 1j * self.u
            x = guess
            for _ in range(8):
                e = np.exp(iu * (x - self.a)) * phiV
                c, c1 = disc * float(np.real(e.sum())), disc * float(np.real((iu * e).sum()))
                ex = math.exp(x)
                g, g1 = (ex - 1.0, ex) if self.is_call else (1.0 - ex, -ex)
                fx, dfx = c - g, c1 - g1
                if dfx == 0.0:
                    break
                step = fx / dfx
                x -= step
                if not (self.a < x < self.b) or (x > 0 if not self.is_call else x < 0):
                    break
                if abs(step) < 1e-11:
                    return x
        if self._Exs is None:
            self._Exs = np.exp(1j * np.outer(self._xs - self.a, self.u))
        xs = self._xs
        h = self.cont_at(self._Exs, phiV, disc) - self.payoff(xs)
        if self.is_call:
            ex = np.where((h < 0) & (xs > 0))[0]
            if ex.size == 0:
                return self.b
            i = ex.min()
            if i == 0:
                return self.a
            return _root(f, max(xs[i - 1], 0.0), xs[i])
        ex = np.where((h < 0) & (xs < 0))[0]
        if ex.size == 0:
            return self.a
        i = ex.max()
        if i == xs.size - 1:
            return self.b
        return _root(f, xs[i], min(xs[i + 1], 0.0))

    # ---- recursion ----------------------------------------------------------
    def run(self, steps: list[Step], exercise: bool, want_boundary: bool = False) -> CosResult:
        a, b = self.a, self.b
        V = self.G(0.0, b) if self.is_call else self.G(a, 0.0)
        bnd = []
        xs = None
        for step in reversed(steps[1:]):
            # node at step.t0 is an exercise date; step carries t0 -> t1
            phiV = self.phi(step) * V * self.w
            disc = self.disc(step)
            if not exercise:
                V = self.C(a, b, phiV, disc)
                continue
            xs = self.boundary(phiV, disc, xs)
            if want_boundary:
                bnd.append((step.t0, math.exp(xs)))   # S*/K
            V = (self.C(a, xs, phiV, disc) + self.G(xs, b) if self.is_call
                 else self.G(a, xs) + self.C(xs, b, phiV, disc))
        s0 = steps[0]
        phiV = self.phi(s0) * V * self.w
        disc = self.disc(s0)
        e = np.exp(1j * np.outer(self.x0 - a, self.u))
        v = disc * np.real(e @ phiV)
        v1 = disc * np.real(e @ (1j * self.u * phiV))
        v2 = disc * np.real(e @ (-(self.u ** 2) * phiV))
        S, K = self.mkt.spot, self.K
        price, delta, gamma = K * v, K * v1 / S, K * (v2 - v1) / S ** 2
        bnd = list(reversed(bnd)) if want_boundary else None
        if price.size == 1:
            return CosResult(float(price[0]), float(delta[0]), float(gamma[0]), bnd)
        return CosResult(price, delta, gamma, bnd)


N_MAX = 8192


def _engine(mkt: Market, K, T: float, is_call: bool, steps: list[Step], N: int, L: float) -> _Cos:
    """Build the engine, raising N when the one-step density is too narrow for
    the range: need u_max * sigma * sqrt(dt_min) >= 5, u_max = pi N / (b - a).
    The first step (now to the first exercise time, tiny for a snapshot just before the close) is left out:
    it is only evaluated at the spot, never projected, and including it pushed N to the cap for ~3e-6."""
    eng = _Cos(mkt, K, T, is_call, N, L)
    dt_min = min(st.dt for st in steps[1:] or steps)
    need = 5.0 * (eng.b - eng.a) / (math.pi * mkt.sigma * math.sqrt(dt_min))
    if need > N:                                  # the compiled FFT needs a power of two
        eng = _Cos(mkt, K, T, is_call, min(N_MAX, 1 << math.ceil(math.log2(need))), L)
    return eng


def _run(eng: _Cos, steps: list[Step], exercise: bool, want_boundary: bool) -> CosResult:
    N = eng.N
    if want_boundary or N & (N - 1):
        return eng.run(steps, exercise=exercise, want_boundary=want_boundary)
    dts = np.array([s.dt for s in steps])
    sh = np.array([s.log_shift for s in steps])
    v, v1, v2 = _bermudan_pass_c(dts, sh, eng.a, eng.b, N, eng.mkt.sigma, eng.mu, eng.mkt.rate,
                                 int(eng.is_call), int(exercise), np.ascontiguousarray(eng.x0))
    S, K = eng.mkt.spot, eng.K
    price, delta, gamma = K * v, K * v1 / S, K * (v2 - v1) / S ** 2
    if price.size == 1:
        return CosResult(float(price[0]), float(delta[0]), float(gamma[0]))
    return CosResult(price, delta, gamma)


def bermudan(mkt: Market, K: float, T: float, is_call: bool, steps: list[Step],
             N: int = 256, L: float = 10.0, want_boundary: bool = False) -> CosResult:
    return _run(_engine(mkt, K, T, is_call, steps, N, L), steps, True, want_boundary)


Q_TOL = 1e-12   # q is backed out of the forward with logs, so a zero borrow arrives as ~1e-17, not 0.0


def call_exercises_only_on_ex_dates(mkt: Market) -> bool:
    """With r >= 0 and q <= 0 a call is never worth exercising between dividends, so one Bermudan on the
    closes before the drops and expiry is exact. Tested as q <= Q_TOL, not q == 0.0, which a derived q never meets."""
    return mkt.q <= Q_TOL and mkt.rate >= 0.0


def american(mkt: Market, K: float, T: float, is_call: bool, exercise: Sequence[float],
             N: int = 512, L: float = 10.0) -> CosResult:
    """American price as traded: exercisable now (t = 0) and at the exercise times `exercise` (the daily
    closes, the last at T), priced exactly as one Bermudan (exercise_grid). A call with q <= 0 and r >= 0 is
    only ever exercised at the close before a drop or at expiry, so it is priced on those times alone: the
    same optimum in fewer steps."""
    S = mkt.spot
    steps = exercise_grid(mkt, T, exercise)
    if is_call and call_exercises_only_on_ex_dates(mkt):
        anchors = sorted({step.t0 for step in steps if step.log_shift and step.t0 > 0.0} | {T})
        steps = exercise_grid(mkt, T, anchors)
    r = bermudan(mkt, K, T, is_call, steps, N, L)
    # immediate exercise at t = 0
    Ka = np.asarray(K, float)
    intrinsic = np.maximum(S - Ka, 0.0) if is_call else np.maximum(Ka - S, 0.0)
    if np.ndim(r.price) == 0:
        if r.price < intrinsic:
            return CosResult(float(intrinsic), 1.0 if is_call else -1.0, 0.0)
        return r
    ex = r.price < intrinsic
    return CosResult(np.where(ex, intrinsic, r.price), np.where(ex, 1.0 if is_call else -1.0, r.delta),
                     np.where(ex, 0.0, r.gamma))
