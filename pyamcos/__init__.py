"""pyamcos: American options by the COS method (Fang & Oosterlee 2009), with discrete dividends.

Exercise once a day at the closes the caller passes (one exact Bermudan). Cython backward pass; prices a
whole strike chain per recursion. Conventions as in pybaw: sigma is the
Black total vol, prices are raw premiums, time is normalised to T = 1 (r = -ln D).
"""

from .cos_pricer import (
    INTRINSIC_TOL,
    cos_implied_vol,
    cos_implied_vol_chain,
    cos_price,
    forward_band_cos,
)
from .forward_band import forward_band, usable_forward_strikes

__all__ = [
    "INTRINSIC_TOL",
    "cos_implied_vol",
    "cos_implied_vol_chain",
    "cos_price",
    "forward_band",
    "forward_band_cos",
    "usable_forward_strikes",
]
