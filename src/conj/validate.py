"""Compare our conjunctions with a CelesTrak SOCRATES report (CSV, sorted by min range).

SOCRATES screens the whole public catalogue at 5 km using its own (older) element
sets, so agreement is limited by TLE age differences, not just by algorithm quality.
Units: km, km/s; times are UTC unix seconds.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .tca import Encounters

COORBITING_KMS = 0.5


@dataclass
class Socrates:
    id_a: np.ndarray
    id_b: np.ndarray
    name_a: list
    name_b: list
    tca: np.ndarray        # unix seconds UTC
    miss_km: np.ndarray
    speed_kms: np.ndarray
    max_prob: np.ndarray

    def __len__(self) -> int:
        return len(self.id_a)

    def select(self, mask: np.ndarray) -> "Socrates":
        m = np.flatnonzero(mask)
        return Socrates(self.id_a[m], self.id_b[m], [self.name_a[i] for i in m], [self.name_b[i] for i in m],
                        self.tca[m], self.miss_km[m], self.speed_kms[m], self.max_prob[m])


def _unix(s: str) -> float:
    return datetime.strptime(s, "%Y-%m-%d %H:%M:%S.%f").replace(tzinfo=timezone.utc).timestamp()


def load_socrates(path: str | Path) -> Socrates:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return Socrates(
        np.array([int(r["NORAD_CAT_ID_1"]) for r in rows]), np.array([int(r["NORAD_CAT_ID_2"]) for r in rows]),
        [r["OBJECT_NAME_1"] for r in rows], [r["OBJECT_NAME_2"] for r in rows],
        np.array([_unix(r["TCA"]) for r in rows]), np.array([float(r["TCA_RANGE"]) for r in rows]),
        np.array([float(r["TCA_RELATIVE_SPEED"]) for r in rows]), np.array([float(r["MAX_PROB"]) for r in rows]))


def enc_unix(enc: Encounters) -> np.ndarray:
    return (enc.jd - 2440587.5 + enc.fr) * 86400.0


def _key(a, b) -> np.ndarray:
    a, b = np.asarray(a, np.int64), np.asarray(b, np.int64)
    return np.minimum(a, b) * 10_000_000 + np.maximum(a, b)


@dataclass
class Match:
    matched: np.ndarray    # bool per reference row: an event of the same pair within tol_s
    dt_s: np.ndarray       # other.tca - reference.tca for matched rows (nan otherwise)
    dmiss_km: np.ndarray   # other.miss - reference.miss for matched rows (nan otherwise)
    index: np.ndarray      # matched row index in the other set (-1 otherwise)


def match_events(ref_ids, ref_tca, ref_miss, oth_ids, oth_tca, oth_miss, tol_s: float = 300.0) -> Match:
    """For every reference event find the nearest-in-time event of the same pair in the other set."""
    ref_key, oth_key = _key(*ref_ids), _key(*oth_ids)
    order = np.lexsort((oth_tca, oth_key))
    k_sorted, t_sorted = oth_key[order], oth_tca[order]
    n = len(ref_key)
    matched, dt, dm, idx = np.zeros(n, bool), np.full(n, np.nan), np.full(n, np.nan), np.full(n, -1)
    lo = np.searchsorted(k_sorted, ref_key, "left")
    hi = np.searchsorted(k_sorted, ref_key, "right")
    for r in np.flatnonzero(hi > lo):
        seg = t_sorted[lo[r]:hi[r]]
        p = int(np.argmin(np.abs(seg - ref_tca[r])))
        if abs(seg[p] - ref_tca[r]) <= tol_s:
            o = order[lo[r] + p]
            matched[r], dt[r], dm[r], idx[r] = True, seg[p] - ref_tca[r], oth_miss[o] - ref_miss[r], o
    return Match(matched, dt, dm, idx)


def scope_socrates(soc: Socrates, catalog_ids, t0: float, t1: float, drop_formation: bool = True) -> Socrates:
    """Rows we can fairly compare: both objects in our catalogue, TCA in [t0, t1], not formation flying."""
    ids = np.asarray(list(catalog_ids), np.int64)
    m = np.isin(soc.id_a, ids) & np.isin(soc.id_b, ids) & (soc.tca >= t0) & (soc.tca <= t1)
    if drop_formation:
        m &= soc.speed_kms >= COORBITING_KMS
    return soc.select(m)


def summarize(name: str, m: Match) -> str:
    n = len(m.matched)
    if n == 0:
        return f"{name}: no events"
    ok = m.matched
    line = f"{name}: {int(ok.sum())}/{n} matched ({100 * ok.mean():.1f}%)"
    if ok.any():
        adt, adm = np.abs(m.dt_s[ok]), np.abs(m.dmiss_km[ok])
        line += (f"; |dTCA| median {np.median(adt):.1f}s p90 {np.percentile(adt, 90):.1f}s; "
                 f"|dmiss| median {np.median(adm):.3f}km p90 {np.percentile(adm, 90):.3f}km")
    return line
