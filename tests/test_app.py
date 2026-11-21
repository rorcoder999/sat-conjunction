import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from conj import data, pipeline, risk
from test_screen import START, population

APP = str(Path(__file__).parents[1] / "src" / "conj" / "app.py")


def fake_catalog(n=40):
    sats = population(n, seed=1)
    recs = [{"OBJECT_NAME": f"SAT-{k}", "NORAD_CAT_ID": 1000 + k} for k in range(n)]
    return data.Catalog("test", sats, recs, 0.0)


def test_analyze_ranks_and_excludes_formation():
    cat = fake_catalog()
    a = pipeline.analyze(cat, START, 4, 25.0)
    assert len(a.enc) > 0 and len(a.table) == len(a.enc)
    assert a.table["pc_notional"].is_monotonic_decreasing
    assert not a.enc.coorbiting.any()
    b = pipeline.analyze(cat, START, 4, 25.0, sort_by="miss")
    assert b.table["miss_km"].is_monotonic_increasing
    assert set(a.seconds) == {"screen", "tca", "risk"}


def test_analyze_uses_covariance_and_hbr():
    cat = fake_catalog()
    small = pipeline.analyze(cat, START, 4, 25.0, hbr_km=0.005)
    big = pipeline.analyze(cat, START, 4, 25.0, hbr_km=0.05)
    assert big.res.pc.sum() > small.res.pc.sum()
    wide = pipeline.analyze(cat, START, 4, 25.0, model=risk.CovarianceModel((5, 5, 5), (0, 0, 0)))
    assert wide.res.pc.sum() != small.res.pc.sum()


def test_app_runs_end_to_end(monkeypatch):
    monkeypatch.setattr(data, "load_group", lambda group, *a, **k: fake_catalog())
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    assert not at.exception
    assert any("NOTIONAL" in w.value for w in at.warning)
    assert any("Run screening" in i.value for i in at.info)          # nothing computed before the button
    at.slider[0].set_value(1)                                        # 1 h window is enough for the fake catalogue
    at.slider[1].set_value(25.0)
    at.button[0].click().run()
    assert not at.exception
    assert any(m.label == "Encounters < 25 km" for m in at.metric)
    assert at.session_state["analysis"] is not None
    assert len(at.selectbox) >= 3                                    # group, rank, encounter picker
