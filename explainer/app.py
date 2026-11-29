"""FastAPI backend of the pyamcos explainer: one POST endpoint per section of the page, static files for the rest.

Run from the repository root:  .venv\\Scripts\\python -m uvicorn explainer.app:app --port 8000
"""
import math
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import probes

STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(title="pyamcos explainer")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class CaseIn(BaseModel):
    spot: float = Field(default=100.0, gt=0)
    strike: float = Field(default=100.0, gt=0)
    rate: float = Field(default=0.04, ge=-0.2, le=0.5)
    borrow: float = Field(default=0.0, ge=-0.2, le=0.5)
    sigma: float = Field(default=0.25, gt=0.005, le=2.0)
    flag: Literal["c", "p"] = "p"
    divs: list[tuple[float, float]] = Field(default=[(0.2, 0.01), (0.45, 0.012), (0.7, 0.01), (0.95, 0.012)])
    closes: int = Field(default=63, ge=1, le=1000)           # exercise closes to expiry, expiry's included
    first: float = Field(default=0.5, gt=0.0, le=1.0)        # days from now to today's close

    def to_case(self) -> probes.Case:
        divs = tuple((float(frac), float(delta)) for frac, delta in self.divs if 0.0 <= frac < 1.0 and 0.0 <= delta < 0.5)
        return probes.Case(spot=self.spot, strike=self.strike, rate=self.rate, borrow=self.borrow,
                           sigma=self.sigma, flag=self.flag, divs=divs, closes=self.closes, first=self.first)


class DensityIn(CaseIn):
    n_terms: int = Field(default=32, ge=2, le=1024)


class ChainIn(CaseIn):
    lower: float = Field(default=0.6, gt=0.05, lt=1.0)
    upper: float = Field(default=1.4, gt=1.0, lt=5.0)
    count: int = Field(default=41, ge=3, le=401)


class SmileIn(CaseIn):
    skew: float = Field(default=0.10, ge=-1.0, le=1.0)
    curvature: float = Field(default=0.20, ge=-2.0, le=2.0)


class ForwardIn(CaseIn):
    spread: float = Field(default=0.02, ge=0.0, le=0.5)
    n_strikes: int = Field(default=12, ge=2, le=17)
    bad_quote: float = Field(default=0.0, ge=0.0, le=5.0)
    skew: float = Field(default=0.10, ge=-1.0, le=1.0)


def _plain(value):
    """numpy -> JSON-ready Python, NaN and inf -> null (JSON has no NaN)."""
    if isinstance(value, dict):
        return {key_name: _plain(item) for key_name, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    return value


# At most two computations at once: the probes are CPU-bound (the forward band is minutes on the Pi),
# and the rest wait their turn instead of all slowing down together.
_COMPUTE_SLOTS = threading.BoundedSemaphore(value=2)


def _respond(compute: Callable[[], dict]) -> JSONResponse:
    with _COMPUTE_SLOTS:
        payload = compute()
    return JSONResponse(content=_plain(value=payload))


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.post("/api/overview")
def overview(body: CaseIn) -> JSONResponse:
    return _respond(compute=lambda: probes.overview(case=body.to_case()))


@app.post("/api/density")
def density(body: DensityIn) -> JSONResponse:
    return _respond(compute=lambda: probes.cos_density(case=body.to_case(), n_terms=body.n_terms))


@app.post("/api/recursion")
def recursion(body: CaseIn) -> JSONResponse:
    return _respond(compute=lambda: probes.recursion(case=body.to_case()))


@app.post("/api/dividends")
def dividends(body: CaseIn) -> JSONResponse:
    return _respond(compute=lambda: probes.dividends(case=body.to_case()))


@app.post("/api/frequency")
def frequency(body: CaseIn) -> JSONResponse:
    return _respond(compute=lambda: probes.frequency(case=body.to_case()))


@app.post("/api/chain")
def chain(body: ChainIn) -> JSONResponse:
    return _respond(compute=lambda: probes.chain(case=body.to_case(), lower=body.lower, upper=body.upper,
                                         count=body.count))


@app.post("/api/implied_vols")
def implied_vols(body: SmileIn) -> JSONResponse:
    return _respond(compute=lambda: probes.implied_vols(case=body.to_case(), skew=body.skew, curvature=body.curvature))


@app.post("/api/forward")
def forward(body: ForwardIn) -> JSONResponse:
    return _respond(compute=lambda: probes.forward(case=body.to_case(), spread=body.spread, n_strikes=body.n_strikes,
                                           bad_quote=body.bad_quote, skew=body.skew))


@app.get("/api/validation")
def validation() -> JSONResponse:
    return _respond(compute=lambda: probes.validation())
