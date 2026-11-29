# Maintainer notes

- **Releasing**: bump `version` in `pyproject.toml`, commit, push, then push a `v*` tag
  (e.g. `v1.0.1`). CI (`.github/workflows/publish.yml`) builds all wheels + sdist and
  publishes to PyPI via trusted publishing — no tokens anywhere.
- **Don't rename `publish.yml` or the `pypi` environment**: both names are registered
  verbatim in the PyPI trusted-publisher config.
- **`MANIFEST.in` is load-bearing despite being one line**: setuptools swaps the extension
  source from `.pyx` to `.c` after cythonizing, so without the explicit include the `.pyx`
  falls out of the sdist and building a wheel from the sdist fails.
- **Same source as fit-service's `fitsvc/core/cos_*.py` and `forward_band.py`**, with two
  differences: the compiled extension is required here (fit-service keeps a Python fallback),
  and the implied-vol sentinels separate exercise (0.0) from below intrinsic (NaN) here,
  where fit-service does that one step later in `fit.compute_strike_vols`.
