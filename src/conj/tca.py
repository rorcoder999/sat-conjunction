"""Time-of-closest-approach refinement for candidate windows.

Within each window the relative range-rate proxy g(t) = r_rel . v_rel is sampled
with SGP4, every - to + sign change is bracketed, and brentq finds the root using
SGP4 evaluated directly. Units: km, km/s, seconds (since the screening grid start).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import numpy as np
from scipy.optimize import brentq
from sgp4.api import Satrec

from .screen import Candidates

SECONDS_PER_DAY = 86400.0
DEFAULT_SAMPLE_S = 5.0
COORBITING_SPEED_KMS = 0.5   # below this relative speed the pair is flying in formation


@dataclass
class Encounters:
    """One row per refined closest approach. Secondary is measured relative to the primary."""
    sat_i: np.ndarray        # primary (input list index)
    sat_j: np.ndarray        # secondary
    tca_s: np.ndarray        # seconds since grid start
    jd: np.ndarray           # TCA as (jd, fr), TEME/UTC
    fr: np.ndarray
    miss_km: np.ndarray
    rel_speed_kms: np.ndarray
    ric_km: np.ndarray       # (n, 3) secondary-minus-primary in the primary's radial/in-track/cross-track frame
    jd0: float
    fr0: float

    def __len__(self) -> int:
        return len(self.sat_i)

    @property
    def coorbiting(self) -> np.ndarray:
        return self.rel_speed_kms < COORBITING_SPEED_KMS

    def tca_utc(self, k: int) -> datetime:
        return _to_datetime(self.jd[k], self.fr[k])

    def select(self, mask: np.ndarray) -> "Encounters":
        return Encounters(self.sat_i[mask], self.sat_j[mask], self.tca_s[mask], self.jd[mask],
                          self.fr[mask], self.miss_km[mask], self.rel_speed_kms[mask],
                          self.ric_km[mask], self.jd0, self.fr0)


def _to_datetime(jd: float, fr: float) -> datetime:
    # JD 2440587.5 is 1970-01-01T00:00Z
    return datetime(1970, 1, 1, tzinfo=timezone.utc) + timedelta(days=(jd - 2440587.5) + fr)


def ric_components(r_p, v_p, r_rel) -> np.ndarray:
    """Project r_rel (secondary - primary) into the primary's RIC frame."""
    rhat = r_p / np.linalg.norm(r_p)
    c = np.cross(r_p, v_p)
    chat = c / np.linalg.norm(c)
    ihat = np.cross(chat, rhat)
    return np.array([r_rel @ rhat, r_rel @ ihat, r_rel @ chat])


def _state(sat: Satrec, jd0: float, fr0: float, t: float):
    fr = fr0 + t / SECONDS_PER_DAY
    e, r, v = sat.sgp4(jd0, fr)
    if e != 0:
        raise ValueError(f"SGP4 error {e}")
    return np.array(r), np.array(v)


def refine_pair(sa: Satrec, sb: Satrec, jd0: float, fr0: float, t0: float, t1: float,
                sample_s: float = DEFAULT_SAMPLE_S):
    """All closest approaches of (sa, sb) in [t0, t1]. Returns a list of dicts."""
    n = max(int(np.ceil((t1 - t0) / sample_s)), 1) + 1
    ts = np.linspace(t0, t1, n)
    fr = fr0 + ts / SECONDS_PER_DAY
    jd = np.full(n, jd0)
    ea, ra, va = sa.sgp4_array(jd, fr)
    eb, rb, vb = sb.sgp4_array(jd, fr)
    if (ea != 0).any() or (eb != 0).any():
        return []
    g = np.einsum("ij,ij->i", rb - ra, vb - va)
    idx = np.flatnonzero((g[:-1] < 0) & (g[1:] >= 0))   # range-rate crossing zero upward = minimum

    def f(t):
        pa, qa = _state(sa, jd0, fr0, t)
        pb, qb = _state(sb, jd0, fr0, t)
        return float((pb - pa) @ (qb - qa))

    out = []
    for k in idx:
        try:
            t = brentq(f, ts[k], ts[k + 1], xtol=1e-6)
        except ValueError:
            continue
        pa, qa = _state(sa, jd0, fr0, t)
        pb, qb = _state(sb, jd0, fr0, t)
        rel = pb - pa
        out.append(dict(t=t, miss=float(np.linalg.norm(rel)), speed=float(np.linalg.norm(qb - qa)),
                        ric=ric_components(pa, qa, rel)))
    return out


def refine(sats: list[Satrec], cands: Candidates, threshold_km: float = 10.0,
           sample_s: float = DEFAULT_SAMPLE_S, prefilter_km: float | None = None) -> Encounters:
    """Refine every candidate window; keep encounters with miss <= threshold_km.

    Windows whose linearised screening distance already exceeds `prefilter_km`
    (default threshold + 0.5 km) are skipped to save SGP4 calls.
    """
    if prefilter_km is None:
        prefilter_km = threshold_km + 0.5
    rows = []
    for k in np.flatnonzero(cands.min_dist_km <= prefilter_km):
        i, j = int(cands.sat_i[k]), int(cands.sat_j[k])
        for enc in refine_pair(sats[i], sats[j], cands.jd0, cands.fr0,
                               float(cands.t_start[k]), float(cands.t_end[k]), sample_s):
            if enc["miss"] <= threshold_km:
                rows.append((i, j, enc))
    # a TCA on a window boundary can appear in two adjacent windows of the same pair
    seen, uniq = set(), []
    for i, j, e in rows:
        key = (i, j, round(e["t"], 2))
        if key not in seen:
            seen.add(key)
            uniq.append((i, j, e))
    n = len(uniq)
    tca = np.array([e["t"] for _, _, e in uniq])
    frt = cands.fr0 + tca / SECONDS_PER_DAY
    carry = np.floor(frt)
    return Encounters(
        np.array([i for i, _, _ in uniq], dtype=np.int64), np.array([j for _, j, _ in uniq], dtype=np.int64),
        tca, np.full(n, cands.jd0) + carry, frt - carry,
        np.array([e["miss"] for _, _, e in uniq]), np.array([e["speed"] for _, _, e in uniq]),
        np.array([e["ric"] for _, _, e in uniq]).reshape(n, 3), cands.jd0, cands.fr0)
