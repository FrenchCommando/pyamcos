# Maintainer notes

- **Releasing**: bump `version` in `pyproject.toml`, commit, push, then push a `v*` tag
  (e.g. `v1.0.1`). CI (`.github/workflows/publish.yml`) builds all wheels + sdist and
  publishes to PyPI via trusted publishing — no tokens anywhere.
- **Don't rename `publish.yml` or the `pypi` environment**: both names are registered
  verbatim in the PyPI trusted-publisher config.
- **`MANIFEST.in` is load-bearing despite being one line**: setuptools swaps the extension
  source from `.pyx` to `.c` after cythonizing, so without the explicit include the `.pyx`
  falls out of the sdist and building a wheel from the sdist fails.
- **Exercise is once a day, at the closes (2026-11-29), not continuous.** `exercise=` (the closes as
  fractions of the life, the last 1.0) replaced `settings=`; `FAST`, `ACCURATE`, `richardson()` and
  `european()` are gone, and with them the Crank-Nicolson goldens (they priced continuous exercise).
  The price is one exact Bermudan plus the intrinsic floor; each dividend rides on the step from the
  close before it (the market is shut between that close and the ex-date open). `_engine` leaves the
  first step out of the N rule: a snapshot just before the close forced N = 2048 to 8192 for ~3e-6.
  This breaks the API: release it as 2.0.0, not 1.0.x. Same change as fit-service 037f77f.
- **Same source as fit-service's `fitsvc/core/cos_*.py` and `forward_band.py`**, with two
  differences: the compiled extension is required here (fit-service keeps a Python fallback),
  and the implied-vol sentinels separate exercise (0.0) from below intrinsic (NaN) here,
  where fit-service does that one step later in `fit.compute_strike_vols`.
- **`explainer/` is a local teaching app, not part of the package**: FastAPI backend (`app.py`,
  `probes.py`) plus a static page, run with `explainer\run.bat` after `pip install -e .[explainer]`.
  `packages = ["pyamcos"]` keeps it out of wheels, and nothing pulls it into the sdist.
  `probes.py` reaches into private helpers (`cos_py._Cos`, `cos_pricer._market`, `_invert_on_grid`)
  and, for the forward band, temporarily swaps `cos_pricer.cos_implied_vol_chain` for a recording
  wrapper under a lock: renaming any of those breaks the explainer, not the library.
- **The explainer is deployed as `cos.volatility.fit`**, behind the volatility-auth Authelia stack on
  the Pi, the same way as fit-service: `Dockerfile` + `compose.yml` at the root, arm64 cross-built in
  WSL by `deploy\build-arm64.bat` (never on the Pi: 32-bit userspace, old Docker), tar shipped and
  loaded. Runbook: `deploy/SETUP.md`. The app allows two computations at a time (a semaphore in
  `app.py`): the forward band is a minute or more on the Pi. Not via FrenchCommando/pi-deploy: that
  builds on the Pi, which this image can't.
