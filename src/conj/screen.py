"""Conjunction screening: altitude-shell filter, then a time-stepped KD-tree pass.

Pass 1 (`shell_bounds`, `shells_overlap`): drop pairs whose perigee/apogee shells
cannot meet (plus a margin), and drop satellites with no possible partner.

Pass 2 (`screen`): at each coarse time step build a cKDTree and query pairs within
d + margin + 0.5*dt*v_rel_max. Each candidate is then tested against straight-line
relative motion over [t-dt/2, t+dt/2] so only pairs that actually dip below the
threshold survive. Hits at consecutive steps are merged into candidate windows for
TCA refinement (tca.py). Units: km, km/s, seconds.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree
from sgp4.api import Satrec

from .propagate import propagate, time_grid

RE_KM = 6378.135          # WGS-72 radius used by SGP4
CURVATURE_SLACK_KM = 5.0  # covers orbit curvature over the linearised half-step
DEFAULT_CHUNK_STEPS = 120


@dataclass
class Candidates:
    """Candidate conjunction windows. Times are seconds since the grid start."""
    sat_i: np.ndarray       # indices into the input satellite list (i < j)
    sat_j: np.ndarray
    t_start: np.ndarray
    t_end: np.ndarray
    min_dist_km: np.ndarray  # smallest linearised distance seen (approximate)
    jd0: float
    fr0: float

    def __len__(self) -> int:
        return len(self.sat_i)


@dataclass
class ScreenStats:
    n_input: int = 0
    n_propagated: int = 0        # after isolation pruning and SGP4 error drops
    n_steps: int = 0
    pairs_total: int = 0
    pairs_after_shell_filter: int = 0
    kd_pairs_seen: int = 0       # KD-tree pairs before the linearised test
    kd_pairs_after_shell: int = 0
    seconds: dict = field(default_factory=dict)


def shell_bounds(sats: list[Satrec]) -> tuple[np.ndarray, np.ndarray]:
    """Perigee and apogee radius [km] from the mean elements."""
    a = np.array([s.a for s in sats]) * RE_KM
    e = np.array([s.ecco for s in sats])
    return a * (1 - e), a * (1 + e)


def shells_overlap(rp, ra, i, j, margin_km: float) -> np.ndarray:
    """Vectorised test for index arrays i, j: can the two radius shells intersect?"""
    return (rp[i] - margin_km <= ra[j]) & (rp[j] - margin_km <= ra[i])


def count_overlapping_pairs(rp, ra, margin_km: float, block: int = 2048) -> int:
    """Number of unordered pairs whose shells overlap (blocked N^2, no pair list kept)."""
    n, total = len(rp), 0
    for s in range(0, n, block):
        e = min(s + block, n)
        m = (rp[s:e, None] - margin_km <= ra[None, :]) & (rp[None, :] - margin_km <= ra[s:e, None])
        total += int(m.sum())
    return (total - n) // 2  # remove the diagonal, halve ordered pairs


def has_partner(rp, ra, margin_km: float) -> np.ndarray:
    """True for satellites whose shell overlaps at least one other satellite's shell."""
    n = len(rp)
    out = np.zeros(n, dtype=bool)
    for s in range(0, n, 2048):
        e = min(s + 2048, n)
        m = (rp[s:e, None] - margin_km <= ra[None, :]) & (rp[None, :] - margin_km <= ra[s:e, None])
        m[np.arange(e - s), np.arange(s, e)] = False
        out[s:e] = m.any(axis=1)
    return out


def _linear_min_dist(dr: np.ndarray, dv: np.ndarray, half_dt: float) -> np.ndarray:
    """Min |dr + dv*tau| over tau in [-half_dt, half_dt] for each row."""
    vv = np.einsum("ij,ij->i", dv, dv)
    tau = np.where(vv > 0, -np.einsum("ij,ij->i", dr, dv) / np.where(vv > 0, vv, 1), 0.0)
    tau = np.clip(tau, -half_dt, half_dt)
    return np.linalg.norm(dr + dv * tau[:, None], axis=1)


def _merge_hits(i, j, k, d, n, step_s) -> tuple:
    """Merge hits at consecutive steps for the same pair into windows."""
    if len(i) == 0:
        z = np.empty(0)
        return z.astype(np.int64), z.astype(np.int64), z, z, z
    key = i.astype(np.int64) * n + j
    order = np.lexsort((k, key))
    key, k, d = key[order], k[order], d[order]
    new = np.ones(len(key), dtype=bool)
    new[1:] = (key[1:] != key[:-1]) | (k[1:] - k[:-1] > 1)
    starts = np.flatnonzero(new)
    ends = np.append(starts[1:], len(key)) - 1
    dmin = np.minimum.reduceat(d, starts)
    half = 0.5 * step_s
    return key[starts] // n, key[starts] % n, k[starts] * step_s - half, k[ends] * step_s + half, dmin


def screen(sats: list[Satrec], start, duration_s: float, step_s: float = 30.0,
           threshold_km: float = 10.0, shell_margin_km: float | None = None,
           chunk_steps: int = DEFAULT_CHUNK_STEPS, use_shell_filter: bool = True):
    """Screen `sats` over [start, start+duration]. Returns (Candidates, ScreenStats)."""
    stats = ScreenStats(n_input=len(sats))
    timer = time.perf_counter
    t0 = timer()
    if shell_margin_km is None:
        shell_margin_km = threshold_km + CURVATURE_SLACK_KM
    n = len(sats)
    stats.pairs_total = n * (n - 1) // 2
    rp, ra = shell_bounds(sats)
    if use_shell_filter:
        keep = np.flatnonzero(has_partner(rp, ra, shell_margin_km))
        stats.pairs_after_shell_filter = count_overlapping_pairs(rp, ra, shell_margin_km)
    else:
        keep = np.arange(n)
        stats.pairs_after_shell_filter = stats.pairs_total
    stats.seconds["shell_filter"] = timer() - t0
    sub = [sats[i] for i in keep]

    jd, fr = time_grid(start, duration_s, step_s)
    stats.n_steps = len(jd)
    hi, hj, hk, hd = [], [], [], []
    dropped = set()
    t_prop = t_kd = 0.0
    half = 0.5 * step_s
    for c0 in range(0, len(jd), chunk_steps):
        ts = timer()
        p = propagate(sub, jd[c0:c0 + chunk_steps], fr[c0:c0 + chunk_steps])
        dropped.update(p.dropped.tolist())
        t_prop += timer() - ts
        ts = timer()
        ids = keep[p.index]
        pos, vel = p.states[..., :3], p.states[..., 3:]
        vmax = 2.0 * float(np.linalg.norm(vel, axis=2).max()) if len(ids) else 0.0
        radius = threshold_km + CURVATURE_SLACK_KM + half * vmax
        for t in range(pos.shape[1]):
            pairs = cKDTree(pos[:, t]).query_pairs(radius, output_type="ndarray")
            if len(pairs) == 0:
                continue
            a, b = pairs[:, 0], pairs[:, 1]
            stats.kd_pairs_seen += len(a)
            if use_shell_filter:
                ok = shells_overlap(rp, ra, ids[a], ids[b], shell_margin_km)
                a, b = a[ok], b[ok]
            stats.kd_pairs_after_shell += len(a)
            d = _linear_min_dist(pos[a, t] - pos[b, t], vel[a, t] - vel[b, t], half)
            hit = d < threshold_km + CURVATURE_SLACK_KM
            gi, gj = ids[a[hit]], ids[b[hit]]
            hi.append(np.minimum(gi, gj)); hj.append(np.maximum(gi, gj))
            hk.append(np.full(hit.sum(), c0 + t)); hd.append(d[hit])
        t_kd += timer() - ts
    stats.seconds["propagate"], stats.seconds["kdtree"] = t_prop, t_kd
    stats.n_propagated = len(keep) - len(dropped)

    cat = lambda x, dt: np.concatenate(x) if x else np.empty(0, dtype=dt)
    i, j, ts_, te_, dm = _merge_hits(cat(hi, np.int64), cat(hj, np.int64), cat(hk, np.int64),
                                     cat(hd, float), n, step_s)
    stats.seconds["total"] = timer() - t0
    return Candidates(i, j, np.maximum(ts_, 0.0), np.minimum(te_, duration_s), dm,
                      float(jd[0]), float(fr[0])), stats
