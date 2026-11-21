from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from conj import validate

SAMPLE = Path(__file__).parent / "fixtures" / "socrates_sample.csv"


def test_load_socrates_parses_fields():
    soc = validate.load_socrates(SAMPLE)
    assert len(soc) == 16
    assert soc.id_a[0] == 61016 and soc.id_b[0] == 26821
    assert soc.tca[0] == datetime(2026, 9, 29, 9, 12, 32, 889000, tzinfo=timezone.utc).timestamp()
    assert soc.miss_km[0] == pytest.approx(0.010) and soc.speed_kms[0] == pytest.approx(6.739)
    assert soc.max_prob[0] == pytest.approx(3.513e-2)


def test_scope_filters_catalogue_time_and_formation():
    soc = validate.load_socrates(SAMPLE)
    ids = {61016, 26821}
    s = validate.scope_socrates(soc, ids, 0, 1e12)
    assert len(s) == 1 and s.id_a[0] == 61016
    assert len(validate.scope_socrates(soc, ids, soc.tca[0] + 1, 1e12)) == 0
    both = set(soc.id_a) | set(soc.id_b)
    assert len(validate.scope_socrates(soc, both, 0, 1e12)) == 14          # 2 formation rows dropped
    assert len(validate.scope_socrates(soc, both, 0, 1e12, drop_formation=False)) == 16


def test_match_events_pairs_order_independent_and_nearest_time():
    ref_ids = (np.array([1, 5, 7]), np.array([2, 4, 8]))
    ref_t, ref_m = np.array([1000.0, 2000.0, 3000.0]), np.array([1.0, 2.0, 3.0])
    oth_ids = (np.array([2, 4, 4, 9]), np.array([1, 5, 5, 9]))             # pairs (1,2), (4,5) twice
    oth_t = np.array([1010.0, 2500.0, 2050.0, 3000.0])
    oth_m = np.array([1.2, 9.0, 1.5, 3.0])
    m = validate.match_events(ref_ids, ref_t, ref_m, oth_ids, oth_t, oth_m, tol_s=300)
    assert list(m.matched) == [True, True, False]
    assert m.dt_s[:2] == pytest.approx([10.0, 50.0])
    assert m.dmiss_km[:2] == pytest.approx([0.2, -0.5])
    assert list(m.index) == [0, 2, -1]


def test_match_respects_tolerance_and_empty():
    m = validate.match_events((np.array([1]), np.array([2])), np.array([0.0]), np.array([1.0]),
                              (np.array([1]), np.array([2])), np.array([500.0]), np.array([1.0]), tol_s=300)
    assert not m.matched[0]
    e = validate.match_events((np.array([], int), np.array([], int)), np.array([]), np.array([]),
                              (np.array([1]), np.array([2])), np.array([0.0]), np.array([1.0]))
    assert len(e.matched) == 0 and "no events" in validate.summarize("x", e)


def test_summarize_reports_percentages():
    m = validate.Match(np.array([True, False]), np.array([5.0, np.nan]), np.array([0.1, np.nan]), np.array([0, -1]))
    s = validate.summarize("top", m)
    assert "1/2" in s and "50.0%" in s
