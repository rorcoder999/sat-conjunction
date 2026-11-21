from datetime import datetime, timedelta, timezone
from itertools import combinations

import numpy as np
import pytest

from conj import screen, tca
from conj.propagate import propagate, time_grid
from test_screen import START, make_sat, population

DURATION, THRESH = 4 * 3600, 25.0


@pytest.fixture(scope="module")
def setup():
    sats = population(40, seed=1)
    cands, _ = screen.screen(sats, START, DURATION, 30, THRESH)
    return sats, tca.refine(sats, cands, THRESH)


def brute_min(sats, i, j):
    jd, fr = time_grid(START, DURATION, 0.5)
    p = propagate([sats[i], sats[j]], jd, fr)
    d = np.linalg.norm(p.states[0, :, :3] - p.states[1, :, :3], axis=1)
    return d.min(), p.t_seconds[d.argmin()]


def test_finds_encounters(setup):
    _, enc = setup
    assert len(enc) >= 3
    assert (enc.miss_km <= THRESH).all()


def test_matches_brute_force(setup):
    sats, enc = setup
    for i, j in {(int(a), int(b)) for a, b in zip(enc.sat_i, enc.sat_j)}:
        rows = np.flatnonzero((enc.sat_i == i) & (enc.sat_j == j))
        k = rows[enc.miss_km[rows].argmin()]
        d, t = brute_min(sats, i, j)
        if d < THRESH:   # brute-force global minimum is one of the refined encounters
            # brute force samples every 0.5 s (~7 km of relative motion), so it can overshoot
            # the true minimum by up to (3.5 km)^2 / (2 d); refined must be <= and close
            assert enc.miss_km[k] <= d + 1e-6
            assert d - enc.miss_km[k] < 4.0 ** 2 / (2 * max(enc.miss_km[k], 1.0)) + 0.05
            assert enc.tca_s[k] == pytest.approx(t, abs=0.5)


def test_no_missed_pairs(setup):
    sats, enc = setup
    found = {(int(a), int(b)) for a, b in zip(enc.sat_i, enc.sat_j)}
    for i, j in combinations(range(len(sats)), 2):
        d, _ = brute_min(sats, i, j)
        if d < THRESH - 0.5:
            assert (i, j) in found


def test_geometry_at_tca(setup):
    sats, enc = setup
    for k in range(len(enc)):
        ric = enc.ric_km[k]
        assert np.linalg.norm(ric) == pytest.approx(enc.miss_km[k], rel=1e-9)
        t = enc.tca_s[k]
        fr = enc.fr0 + t / 86400
        _, ra, va = sats[enc.sat_i[k]].sgp4(enc.jd0, fr)
        _, rb, vb = sats[enc.sat_j[k]].sgp4(enc.jd0, fr)
        rel, vrel = np.array(rb) - ra, np.array(vb) - va
        assert abs(rel @ vrel) / (np.linalg.norm(rel) * np.linalg.norm(vrel)) < 1e-5   # perpendicular at TCA
        assert np.linalg.norm(vrel) == pytest.approx(enc.rel_speed_kms[k])


def test_ric_frame_orientation():
    r = np.array([7000.0, 0, 0]); v = np.array([0, 7.5, 0])
    assert tca.ric_components(r, v, np.array([1.0, 0, 0])) == pytest.approx([1, 0, 0])
    assert tca.ric_components(r, v, np.array([0, 2.0, 0])) == pytest.approx([0, 2, 0])
    assert tca.ric_components(r, v, np.array([0, 0, 3.0])) == pytest.approx([0, 0, 3])


def test_tca_utc_and_coorbiting_flag(setup):
    _, enc = setup
    t = enc.tca_utc(0)
    assert t.tzinfo is not None
    assert t == START + timedelta(seconds=float(enc.tca_s[0])) or abs(
        (t - START).total_seconds() - enc.tca_s[0]) < 1e-3
    assert enc.coorbiting.dtype == bool


def test_formation_pair_is_marked_coorbiting():
    a, b = make_sat(), make_sat(MEAN_ANOMALY=95.0)      # same orbit, offset along track
    cands, _ = screen.screen([a, b], START, 600, 30, 2000.0)
    enc = tca.refine([a, b], cands, 2000.0, prefilter_km=1e9)
    assert all(enc.coorbiting) or len(enc) == 0


def test_empty():
    cands, _ = screen.screen([make_sat(), make_sat(MEAN_MOTION=14.3)], START, 600, 30)
    assert len(tca.refine([make_sat()] * 2, cands)) == 0


def test_tca_is_true_local_minimum(setup):
    sats, enc = setup
    k = int(enc.miss_km.argmin())
    t0 = enc.tca_s[k]
    jd, fr = time_grid(START + timedelta(seconds=float(t0) - 1.0), 2.0, 0.001)
    p = propagate([sats[enc.sat_i[k]], sats[enc.sat_j[k]]], jd, fr)
    d = np.linalg.norm(p.states[0, :, :3] - p.states[1, :, :3], axis=1)
    assert enc.miss_km[k] == pytest.approx(d.min(), abs=1e-3)
    assert p.t_seconds[d.argmin()] - 1.0 == pytest.approx(0.0, abs=0.002)
