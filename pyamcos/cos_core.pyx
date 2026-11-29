# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True, initializedcheck=False
"""Compiled COS Bermudan backward pass (same maths as cos_py.py, no approximation).


One call runs the whole backward recursion for one exercise grid and returns
value, d/dx and d2/dx2 at every x0 = ln(S/K) (K = 1 scaling), so one call
prices a whole strike chain. Uses its own radix-2 FFT so the loop runs
without the GIL. N must be a power of two.
"""
import numpy as np
cimport numpy as cnp
from libc.math cimport exp, cos, sin, fabs
from libc.stdlib cimport malloc, free

# Portable complex helpers: MSVC has no C99 complex.h, so no cexp/creal from C.
ctypedef double complex cplx
cdef double M_PI = 3.14159265358979323846


cdef inline cplx cexp(cplx z) noexcept nogil:
    cdef double m = exp(z.real)
    return m * cos(z.imag) + 1j * (m * sin(z.imag))


cdef inline double creal(cplx z) noexcept nogil:
    return z.real


cdef inline double cimag(cplx z) noexcept nogil:
    return z.imag


cdef inline cplx conj(cplx z) noexcept nogil:
    return z.real - 1j * z.imag


cdef void _fft(cplx* x, int n, cplx* tw, int* rev) noexcept nogil:
    """In-place iterative radix-2 FFT with a precomputed bit-reversal table.
    tw[k] = exp(-2 pi i k / n) for the forward transform, its conjugate for the
    inverse (unnormalised: the caller folds in 1/n)."""
    cdef int i, j, length, half, step, k, start
    cdef cplx t, u, w
    for i in range(n):
        j = rev[i]
        if i < j:
            t = x[i]; x[i] = x[j]; x[j] = t
    # first stage (length 2) has twiddle 1
    start = 0
    while start < n:
        u = x[start]; t = x[start + 1]
        x[start] = u + t; x[start + 1] = u - t
        start += 2
    length = 4
    while length <= n:
        half = length >> 1
        step = n // length
        start = 0
        while start < n:
            for k in range(half):
                w = tw[k * step]
                u = x[start + k]
                t = w * x[start + k + half]
                x[start + k] = u + t
                x[start + k + half] = u - t
            start += length
        length <<= 1


cdef inline double _payoff(double x, int is_call) noexcept nogil:
    cdef double ex = exp(x)
    if is_call:
        return ex - 1.0 if ex > 1.0 else 0.0
    return 1.0 - ex if ex < 1.0 else 0.0


cdef void _G(double x1, double x2, double a, double b, int N, double* u, int is_call, double* out) noexcept nogil:
    """Cosine coefficients of the payoff on [x1, x2] (added into out)."""
    cdef int k
    cdef double z1 = x1 - a, z2 = x2 - a, f = 2.0 / (b - a), chi, psi, e1 = exp(x1), e2 = exp(x2)
    if x2 <= x1:
        return
    for k in range(N):
        chi = (cos(u[k] * z2) * e2 - cos(u[k] * z1) * e1 + u[k] * sin(u[k] * z2) * e2
               - u[k] * sin(u[k] * z1) * e1) / (1.0 + u[k] * u[k])
        if k == 0:
            psi = x2 - x1
        else:
            psi = (sin(u[k] * z2) - sin(u[k] * z1)) / u[k]
        out[k] += f * (chi - psi) if is_call else f * (psi - chi)


cdef double _cont(double x, double a, int N, double* u, cplx* phiV, double disc, double* deriv) noexcept nogil:
    """Continuation value and its x-derivative at x."""
    cdef int k
    cdef double s = 0.0, d = 0.0, c, sn
    cdef cplx q = cexp(1j * u[1] * (x - a)) if N > 1 else 1.0, p = 1.0
    for k in range(N):
        if k and (k & 255) == 0:
            p = cexp(1j * u[k] * (x - a))
        c = creal(p); sn = cimag(p)
        p = p * q
        # Re(phiV e^{i ang}) and Re(i u phiV e^{i ang})
        s += creal(phiV[k]) * c - cimag(phiV[k]) * sn
        d += -u[k] * (creal(phiV[k]) * sn + cimag(phiV[k]) * c)
    deriv[0] = disc * d
    return disc * s


cdef double _boundary(double a, double b, int N, double* u, cplx* phiV, double disc, int is_call,
                      double guess, int have_guess) noexcept nogil:
    """x*: continuation = payoff. Put exercises on [a, x*], call on [x*, b]."""
    cdef double x, fx, dfx, g, g1, st, d, lo, hi, flo, fhi, mid, fm, ex
    cdef int it, i, n_scan = 400
    if have_guess and a < guess < b:
        x = guess
        for it in range(12):
            fx = _cont(x, a, N, u, phiV, disc, &d)
            ex = exp(x)
            if is_call:
                g = ex - 1.0; g1 = ex
            else:
                g = 1.0 - ex; g1 = -ex
            fx -= g
            dfx = d - g1
            if dfx == 0.0:
                break
            st = fx / dfx
            x -= st
            if not (a < x < b) or (x < 0.0 if is_call else x > 0.0):
                break
            if fabs(st) < 1e-11:
                return x
    # scan + bisection fallback
    cdef double xs_prev = a, h_prev = 0.0, xs, h
    cdef int found = 0
    if is_call:
        lo = 0.0; hi = b
    else:
        lo = a; hi = 0.0
    xs_prev = lo
    h_prev = _cont(lo, a, N, u, phiV, disc, &d) - _payoff(lo, is_call)
    for i in range(1, n_scan + 1):
        xs = lo + (hi - lo) * i / n_scan
        h = _cont(xs, a, N, u, phiV, disc, &d) - _payoff(xs, is_call)
        if (h_prev >= 0.0) != (h >= 0.0):
            lo = xs_prev; hi = xs; flo = h_prev; found = 1
            break
        xs_prev = xs; h_prev = h
    if not found:
        # no crossing: exercise everywhere or nowhere on the ITM side
        if is_call:
            return b if h_prev >= 0.0 else 0.0
        return a if h_prev >= 0.0 else 0.0
    for it in range(60):
        mid = 0.5 * (lo + hi)
        fm = _cont(mid, a, N, u, phiV, disc, &d) - _payoff(mid, is_call)
        if (fm >= 0.0) == (flo >= 0.0):
            lo = mid; flo = fm
        else:
            hi = mid
        if hi - lo < 1e-12:
            break
    return 0.5 * (lo + hi)


cdef void _C(double x1, double x2, double a, double b, int N, int Lf, cplx* phiV, double disc,
             cplx* tw, cplx* twi, int* rev, cplx* FV, cplx* bufh, cplx* buft, double* out) noexcept nogil:
    """Continuation coefficients on [x1, x2] added into out (Hankel + Toeplitz by FFT)."""
    cdef int n, k
    cdef double z1 = x1 - a, z2 = x2 - a, w, ba = b - a
    cdef cplx e, iw, r1, r2, p1, p2
    if x2 <= x1:
        return
    for n in range(Lf):
        bufh[n] = 0.0
        buft[n] = 0.0
    bufh[0] = z2 - z1
    buft[N - 1] = z2 - z1
    r1 = cexp(1j * M_PI * z1 / ba)
    r2 = cexp(1j * M_PI * z2 / ba)
    p1 = 1.0
    p2 = 1.0
    for n in range(1, 2 * N - 1):
        if (n & 255) == 0:           # re-anchor the recurrence to keep it exact
            p1 = cexp(1j * M_PI * n * z1 / ba)
            p2 = cexp(1j * M_PI * n * z2 / ba)
        else:
            p1 = p1 * r1
            p2 = p2 * r2
        w = n * M_PI / ba
        iw = 1j * w
        e = (p2 - p1) / iw
        bufh[n] = e
        if n <= N - 1:
            buft[N - 1 + n] = e
            buft[N - 1 - n] = conj(e)
    _fft(bufh, Lf, tw, rev)
    _fft(buft, Lf, tw, rev)
    for n in range(Lf):
        bufh[n] = bufh[n] * FV[n]
        buft[n] = buft[n] * FV[n]
    _fft(bufh, Lf, twi, rev)
    _fft(buft, Lf, twi, rev)
    for k in range(N):
        out[k] += disc * creal(bufh[k + N - 1] + buft[2 * N - 2 - k]) / (ba * Lf)


def bermudan_pass(double[::1] dts, double[::1] shifts, double a, double b, int N, double sigma, double mu,
                  double r, int is_call, int exercise, double[::1] x0):
    """Backward pass over steps (dts[i], shifts[i]); step 0 starts at t = 0.
    Exercise at every node except t = 0 when `exercise`. Returns (v, v1, v2) at x0."""
    if N & (N - 1):
        raise ValueError("N must be a power of two")
    # circular convolution of length 2N suffices: wrap-around only reaches
    # indices < N-2 and the result is read at N-1 .. 2N-2
    cdef int n_steps = dts.shape[0], m, k, i, Lf = 2 * N
    cdef double* u = <double*> malloc(N * sizeof(double))
    cdef double* V = <double*> malloc(N * sizeof(double))
    cdef double* Vn = <double*> malloc(N * sizeof(double))
    cdef cplx* phiV = <cplx*> malloc(N * sizeof(cplx))
    cdef cplx* tw = <cplx*> malloc((Lf // 2) * sizeof(cplx))
    cdef cplx* twi = <cplx*> malloc((Lf // 2) * sizeof(cplx))
    cdef int* rev = <int*> malloc(Lf * sizeof(int))
    cdef int lg = 0, bitsv, jj
    cdef cplx* FV = <cplx*> malloc(Lf * sizeof(cplx))
    cdef cplx* bufh = <cplx*> malloc(Lf * sizeof(cplx))
    cdef cplx* buft = <cplx*> malloc(Lf * sizeof(cplx))
    cdef double s2 = sigma * sigma, dt, disc, xs = 0.0, ang, c, sn, acc0, acc1, acc2
    cdef int have = 0, nx = x0.shape[0]
    cdef cplx ph
    out_v = np.empty(nx); out_1 = np.empty(nx); out_2 = np.empty(nx)
    cdef double[::1] ov = out_v, o1 = out_1, o2 = out_2
    try:
        with nogil:
            for k in range(N):
                u[k] = k * M_PI / (b - a)
                V[k] = 0.0
            for k in range(Lf // 2):
                tw[k] = cexp(-2j * M_PI * k / Lf)
                twi[k] = conj(tw[k])
            while (1 << lg) < Lf:
                lg += 1
            for k in range(Lf):
                bitsv = k; jj = 0
                for i in range(lg):
                    jj = (jj << 1) | (bitsv & 1)
                    bitsv >>= 1
                rev[k] = jj
            if is_call:
                _G(0.0, b, a, b, N, u, 1, V)
            else:
                _G(a, 0.0, a, b, N, u, 0, V)
            for m in range(n_steps - 1, -1, -1):
                dt = dts[m]
                disc = exp(-r * dt)
                for k in range(N):
                    ph = cexp(1j * u[k] * (mu * dt + shifts[m]) - 0.5 * s2 * u[k] * u[k] * dt)
                    phiV[k] = ph * V[k] * (0.5 if k == 0 else 1.0)
                if m == 0:
                    break
                for k in range(N):
                    Vn[k] = 0.0
                for k in range(Lf):
                    FV[k] = 0.0
                for k in range(N):
                    FV[k] = phiV[N - 1 - k]
                _fft(FV, Lf, tw, rev)
                if not exercise:
                    _C(a, b, a, b, N, Lf, phiV, disc, tw, twi, rev, FV, bufh, buft, Vn)
                else:
                    xs = _boundary(a, b, N, u, phiV, disc, is_call, xs, have)
                    have = 1
                    if is_call:
                        _C(a, xs, a, b, N, Lf, phiV, disc, tw, twi, rev, FV, bufh, buft, Vn)
                        _G(xs, b, a, b, N, u, 1, Vn)
                    else:
                        _G(a, xs, a, b, N, u, 0, Vn)
                        _C(xs, b, a, b, N, Lf, phiV, disc, tw, twi, rev, FV, bufh, buft, Vn)
                for k in range(N):
                    V[k] = Vn[k]
            disc = exp(-r * dts[0])
            for i in range(nx):
                acc0 = 0.0; acc1 = 0.0; acc2 = 0.0
                for k in range(N):
                    ang = u[k] * (x0[i] - a)
                    c = cos(ang); sn = sin(ang)
                    acc0 += creal(phiV[k]) * c - cimag(phiV[k]) * sn
                    acc1 += -u[k] * (creal(phiV[k]) * sn + cimag(phiV[k]) * c)
                    acc2 += -u[k] * u[k] * (creal(phiV[k]) * c - cimag(phiV[k]) * sn)
                ov[i] = disc * acc0; o1[i] = disc * acc1; o2[i] = disc * acc2
    finally:
        free(u); free(V); free(Vn); free(phiV); free(tw); free(twi); free(rev); free(FV); free(bufh); free(buft)
    return out_v, out_1, out_2
