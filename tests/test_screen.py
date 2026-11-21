import json
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest
from sgp4 import omm
from sgp4.api import Satrec

from conj import screen
from conj.propagate import propagate, time_grid

FIXTURE = Path(__file__).parent / "fixtures" / "sample_omm.json"
START = datetime(2019, 12, 9, 17, 0, tzinfo=timezone.utc)
ISS = json.loads(FIXTURE.read_text())[0]


def make_sat(**over) -> Satrec:
    sat = Satrec()
    omm.initialize(sat, {**ISS, **over})
    return sat


def population(n=40, seed=1):
    """Sats in nearly the same shell with random plane/phase so close passes occur."""
    rng = np.random.default_rng(seed)
    return [make_sat(NORAD_CAT_ID=1000 + k,
                     INCLINATION=float(rng.uniform(45, 100)),
                     RA_OF_ASC_NODE=float(rng.uniform(0, 360)),
                     MEAN_ANOMALY=float(rng.uniform(0, 360)),
                     MEAN_MOTION=15.50 + float(rng.uniform(-0.02, 0.02)),
                     ECCENTRICITY=0.0005) for k in range(n)]


def test_shell_filter_rejects_disjoint_altitudes():
    low, high = make_sat(), make_sat(MEAN_MOTION=14.3)   # ~400 km vs ~800 km
    rp, ra = screen.shell_bounds([low, high])
    assert not screen.shells_overlap(rp, ra, np.array([0]), np.array([1]), 15.0)[0]
    assert screen.count_overlapping_pairs(rp, ra, 15.0) == 0
    assert not screen.has_partner(rp, ra, 15.0).any()


def test_shell_filter_keeps_overlapping():
    a, b = make_sat(), make_sat(MEAN_ANOMALY=100.0)
    rp, ra = screen.shell_bounds([a, b])
    assert screen.count_overlapping_pairs(rp, ra, 15.0) == 1
    assert screen.has_partner(rp, ra, 15.0).all()


def test_close_pair_flagged_and_far_pair_not():
    close = make_sat(MEAN_ANOMALY=ISS["MEAN_ANOMALY"] + 0.05)   # ~6 km behind, same orbit
    far = make_sat(MEAN_ANOMALY=ISS["MEAN_ANOMALY"] + 3.0)      # ~350 km apart
    cands, stats = screen.screen([make_sat(), close, far], START, 1800, 30, threshold_km=10)
    assert {(int(i), int(j)) for i, j in zip(cands.sat_i, cands.sat_j)} == {(0, 1)}
    assert cands.t_start[0] == 0 and cands.t_end[0] == pytest.approx(1800)  # one long window
    assert stats.n_propagated == 3


def test_recall_against_brute_force():
    sats = population()
    duration, threshold = 6 * 3600, 25.0
    cands, _ = screen.screen(sats, START, duration, step_s=30, threshold_km=threshold)
    flagged = {(int(i), int(j)) for i, j in zip(cands.sat_i, cands.sat_j)}

    jd, fr = time_grid(START, duration, 2.0)                 # brute force at 2 s
    p = propagate(sats, jd, fr)
    pos = p.states[..., :3]
    truth = {(i, j) for i, j in combinations(range(len(sats)), 2)
             if np.linalg.norm(pos[i] - pos[j], axis=1).min() < threshold - 1.0}
    assert len(truth) >= 3, "test population should contain real close approaches"
    assert truth <= flagged
    assert len(flagged) <= 3 * len(truth) + 10               # not flagging everything


def test_shell_filter_does_not_change_results():
    sats = population(30, seed=2) + [make_sat(MEAN_MOTION=14.0, NORAD_CAT_ID=5)]
    a, _ = screen.screen(sats, START, 3600, 30, 25.0, use_shell_filter=True)
    b, sb = screen.screen(sats, START, 3600, 30, 25.0, use_shell_filter=False)
    assert set(zip(a.sat_i, a.sat_j)) == set(zip(b.sat_i, b.sat_j))
    assert sb.pairs_after_shell_filter == sb.pairs_total


def test_chunking_gives_same_windows():
    sats = population(30, seed=3)
    a, _ = screen.screen(sats, START, 3600, 30, 25.0, chunk_steps=7)
    b, _ = screen.screen(sats, START, 3600, 30, 25.0, chunk_steps=1000)
    assert len(a) == len(b)
    assert np.allclose(np.sort(a.t_start), np.sort(b.t_start))


def test_empty_result():
    cands, _ = screen.screen([make_sat(), make_sat(MEAN_MOTION=14.3)], START, 600, 30)
    assert len(cands) == 0
