"""Vectorized SGP4 propagation. Output frame is TEME; units km and km/s."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np
from sgp4.api import Satrec, SatrecArray, jday

SECONDS_PER_DAY = 86400.0


@dataclass
class Propagation:
    """States for the satellites that propagated cleanly over the whole grid."""
    jd: np.ndarray          # (T,) whole Julian date part
    fr: np.ndarray          # (T,) fraction of day
    states: np.ndarray      # (N_ok, T, 6): x, y, z [km], vx, vy, vz [km/s], TEME
    index: np.ndarray       # (N_ok,) indices into the input satellite list
    dropped: np.ndarray     # indices of satellites dropped for SGP4 errors
    error_codes: np.ndarray  # (N, T) raw SGP4 error codes for every input satellite

    @property
    def t_seconds(self) -> np.ndarray:
        """Seconds since the first grid point."""
        return ((self.jd - self.jd[0]) + (self.fr - self.fr[0])) * SECONDS_PER_DAY


def time_grid(start: datetime, duration_s: float, step_s: float) -> tuple[np.ndarray, np.ndarray]:
    """UTC time grid [start, start+duration] inclusive, as (jd, fr) arrays."""
    if start.tzinfo is None:
        raise ValueError("start must be timezone-aware (UTC)")
    s = start.astimezone(timezone.utc)
    jd0, fr0 = jday(s.year, s.month, s.day, s.hour, s.minute, s.second + s.microsecond * 1e-6)
    offsets = np.arange(0.0, duration_s + 0.5 * step_s, step_s) / SECONDS_PER_DAY
    fr = fr0 + offsets
    carry = np.floor(fr)
    return np.full(fr.shape, jd0) + carry, fr - carry


def propagate(sats: list[Satrec], jd: np.ndarray, fr: np.ndarray) -> Propagation:
    """Propagate all satellites over the grid; drop any with an SGP4 error at any step."""
    jd, fr = np.atleast_1d(jd), np.atleast_1d(fr)
    e, r, v = SatrecArray(sats).sgp4(jd, fr)          # (N,T), (N,T,3), (N,T,3)
    ok = ~((e != 0).any(axis=1) | ~np.isfinite(r).all(axis=(1, 2)))
    states = np.concatenate([r[ok], v[ok]], axis=2)
    return Propagation(jd, fr, states, np.flatnonzero(ok), np.flatnonzero(~ok), e)
