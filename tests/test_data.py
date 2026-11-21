import json
from pathlib import Path

import pytest

from conj import data

FIXTURE = Path(__file__).parent / "fixtures" / "sample_omm.json"


class FakeSession:
    def __init__(self, payload):
        self.payload, self.calls = payload, 0

    def get(self, url, params=None, timeout=None):
        self.calls += 1
        payload = self.payload

        class R:
            def raise_for_status(self): pass
            def json(self): return payload
        return R()


def records():
    return json.loads(FIXTURE.read_text())


def test_load_file_parses_and_skips_bad_records():
    cat = data.load_file(FIXTURE)
    assert len(cat) == 2  # broken record dropped
    assert cat.norad_ids == [25544, 90001]
    assert cat.names[0] == "ISS (ZARYA)"
    assert cat.sats[0].no_kozai > 0 and cat.sats[0].satnum == 25544


def test_epoch_is_correct():
    sat = data.load_file(FIXTURE).sats[0]
    assert sat.jdsatepoch + sat.jdsatepochF == pytest.approx(2458826.5 + 0.69339541, abs=1e-6)


def test_cache_prevents_refetch_within_two_hours(tmp_path):
    s = FakeSession(records())
    data.fetch_group("active", tmp_path, now=1000.0, session=s)
    data.fetch_group("active", tmp_path, now=1000.0 + 7199, session=s)
    assert s.calls == 1
    data.fetch_group("active", tmp_path, now=1000.0 + 7201, session=s)
    assert s.calls == 2


def test_force_refetches(tmp_path):
    s = FakeSession(records())
    data.fetch_group("active", tmp_path, now=1.0, session=s)
    data.fetch_group("active", tmp_path, now=2.0, session=s, force=True)
    assert s.calls == 2


def test_non_list_response_raises_and_is_not_cached(tmp_path):
    with pytest.raises(RuntimeError):
        data.fetch_group("bogus", tmp_path, session=FakeSession("Invalid query"))
    assert not (tmp_path / "bogus.json").exists()


def test_load_group_uses_cache(tmp_path):
    s = FakeSession(records())
    cat = data.load_group("active", tmp_path, session=s, now=5.0)
    assert len(cat) == 2 and cat.group == "active"
