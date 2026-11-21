from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
from skyfield.api import EarthSatellite, load

from conj import data
from conj.propagate import propagate, time_grid

FIXTURE = Path(__file__).parent / "fixtures" / "sample_omm.json"
EPOCH = datetime(2019, 12, 9, 16, 38, 29, 364000, tzinfo=timezone.utc)


@pytest.fixture(scope="module")
def cat():
    return data.load_file(FIXTURE)


def test_time_grid_utc_and_shape():
    jd, fr = time_grid(EPOCH, 600, 60)
    assert jd.shape == fr.shape == (11,)
    assert ((fr >= 0) & (fr < 1)).all()
    assert ((jd[-1] - jd[0]) + (fr[-1] - fr[0])) * 86400 == pytest.approx(600)
    with pytest.raises(ValueError):
        time_grid(datetime(2020, 1, 1), 10, 1)


def test_time_grid_crosses_midnight():
    jd, fr = time_grid(datetime(2020, 1, 1, 23, 59, tzinfo=timezone.utc), 300, 60)
    assert (fr < 1).all() and jd[-1] == jd[0] + 1


def test_shape_and_iss_orbit(cat):
    jd, fr = time_grid(EPOCH, 5400, 30)
    p = propagate(cat.sats, jd, fr)
    assert p.states.shape == (2, 181, 6)
    r = np.linalg.norm(p.states[0, :, :3], axis=1)
    assert 6700 < r.min() and r.max() < 6850           # ISS, ~400 km altitude
    speed = np.linalg.norm(p.states[0, :, 3:], axis=1)
    assert speed == pytest.approx(7.66, abs=0.05)


def test_matches_skyfield_teme(cat):
    ts = load.timescale()
    sf = EarthSatellite.from_satrec(cat.sats[0], ts)  # same elements, so no TLE rounding
    start = EPOCH + timedelta(hours=3)
    jd, fr = time_grid(start, 3600, 600)
    p = propagate(cat.sats, jd, fr)
    times = ts.utc(start.year, start.month, start.day, start.hour, start.minute,
                   start.second + start.microsecond * 1e-6 + np.arange(0, 3601, 600))
    r_sf, v_sf, _ = sf._position_and_velocity_TEME_km(times)
    assert p.states[0, :, :3] == pytest.approx(r_sf.T, abs=1e-3)   # 1 m
    assert p.states[0, :, 3:] == pytest.approx(v_sf.T, abs=1e-6)


def test_drops_satellites_with_sgp4_errors(cat):
    jd, fr = time_grid(EPOCH, 86400, 3600)
    good = cat.sats[0]
    bad = data.load_file(FIXTURE).sats[0]
    bad.sgp4init(72, "i", 1, good.jdsatepoch + good.jdsatepochF - 2433281.5, 0.5, 0.0, 0.0,
                 0.9, 0.0, 0.0, 0.0, 0.0, 0.05)  # e=0.9, mm~0.05 rad/min: fails sgp4 checks
    p = propagate([good, bad, cat.sats[1]], jd, fr)
    assert list(p.dropped) == [1]
    assert list(p.index) == [0, 2]
    assert p.states.shape[0] == 2
    assert (p.error_codes[1] != 0).any() and (p.error_codes[[0, 2]] == 0).all()
