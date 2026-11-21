import json
from datetime import timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

from conj import risk, screen, tca, viz
from test_screen import START, population


@pytest.fixture(scope="module")
def world():
    sats = population(40, seed=1)
    names = [f"SAT-{k}" for k in range(len(sats))]
    ids = list(range(1000, 1000 + len(sats)))
    cands, _ = screen.screen(sats, START, 4 * 3600, 30, 25.0)
    enc = tca.refine(sats, cands, 25.0)
    res = risk.assess(sats, enc)
    return sats, names, ids, enc, res


def test_gmst_at_j2000():
    assert np.rad2deg(viz.gmst_rad(2451545.0, 0.0)) == pytest.approx(280.46061837, abs=1e-6)
    # one sidereal day later it returns to the same angle
    sid = 0.99726956633
    assert np.rad2deg(viz.gmst_rad(2451545.0, sid)) == pytest.approx(280.46061837, abs=1e-3)


def test_teme_to_ecef_preserves_radius_and_z():
    r = np.array([[7000.0, 100.0, 300.0], [0.0, 6800.0, -200.0]])
    e = viz.teme_to_ecef(r, np.array([0.7, 2.1]))
    assert np.linalg.norm(e, axis=1) == pytest.approx(np.linalg.norm(r, axis=1))
    assert e[:, 2] == pytest.approx(r[:, 2])
    assert viz.teme_to_ecef(np.array([[1.0, 0, 0]]), np.pi / 2)[0] == pytest.approx([0, -1, 0], abs=1e-12)


def test_ellipse_points_have_requested_mahalanobis():
    C = np.array([[4.0, 1.0], [1.0, 2.0]])
    c = np.array([3.0, -1.0])
    pts = viz.ellipse_points(C, c, 2.5) - c
    m = np.einsum("ni,ij,nj->n", pts, np.linalg.inv(C), pts)
    assert m == pytest.approx(np.full(len(pts), 2.5 ** 2))


def test_global_view_traces_and_highlight(world):
    sats, names, _, enc, _ = world
    fig = viz.global_view(sats, names, START, enc, rows=np.array([0]))
    assert isinstance(fig, go.Figure)
    dots = next(t for t in fig.data if t.name == "satellites")
    assert len(dots.x) == len(sats)
    r = np.sqrt(np.array(dots.x) ** 2 + np.array(dots.y) ** 2 + np.array(dots.z) ** 2)
    assert r.min() > 6600 and r.max() < 7000
    hot = next(t for t in fig.data if t.name == "in a conjunction")
    assert sorted(hot.text) == sorted({names[enc.sat_i[0]], names[enc.sat_j[0]]})


def test_encounter_view_passes_through_origin_at_tca(world):
    sats, names, _, enc, _ = world
    k = int(enc.miss_km.argmin())
    fig = viz.encounter_view(sats, names, enc, k, span_s=120, step_s=5)
    a, b = fig.data[0], fig.data[2]
    assert len(a.x) == 49
    mid = 24
    assert (a.x[mid], a.y[mid], a.z[mid]) == pytest.approx((0, 0, 0), abs=1e-9)
    sep = np.linalg.norm([b.x[mid] - a.x[mid], b.y[mid] - a.y[mid], b.z[mid] - a.z[mid]])
    assert sep == pytest.approx(enc.miss_km[k], abs=0.2)     # grid TCA is within 2.5 s of the true one
    assert names[enc.sat_i[k]] in fig.layout.title.text


def test_bplane_figure_contents(world):
    fig = viz.bplane_figure(1.2, np.array([[0.5, 0.1], [0.1, 0.3]]), 0.01, pc=1e-5)
    names = [t.name for t in fig.data]
    assert {"1-sigma", "2-sigma", "3-sigma", "hard-body", "primary"} <= set(names)
    assert "NOTIONAL" in fig.layout.annotations[0].text and "notional" in fig.layout.title.text
    z = viz.bplane_figure(0.02, np.eye(2), 0.01, zoom="hardbody")
    assert z.layout.xaxis.range[1] < 0.2 < fig.layout.xaxis.range[1]


def test_risk_table_sorting_and_columns(world):
    _, names, ids, enc, res = world
    df = viz.risk_table(names, ids, enc, res, sort_by="pc")
    assert isinstance(df, pd.DataFrame) and len(df) == len(enc)
    assert df["pc_notional"].is_monotonic_decreasing
    assert viz.risk_table(names, ids, enc, res, sort_by="miss")["miss_km"].is_monotonic_increasing
    assert len(viz.risk_table(names, ids, enc, res, top=2)) == 2
    r = df.iloc[0]
    assert r["miss_km"] == pytest.approx(enc.miss_km[r["row"]])
    assert {"tca_utc", "radial_km", "in_track_km", "cross_track_km", "pc_max_notional"} <= set(df.columns)


def test_czml_structure_and_units(world):
    sats, names, _, _, _ = world
    doc = viz.to_czml(sats, names, [0, 1, 2], START, 600, 60, highlight={1})
    assert doc[0]["id"] == "document" and len(doc) == 4
    pos = doc[2]["position"]
    cart = np.array(pos["cartesian"]).reshape(-1, 4)
    assert cart.shape == (11, 4) and cart[:, 0] == pytest.approx(np.arange(0, 601, 60))
    assert 6.6e6 < np.linalg.norm(cart[0, 1:]) < 7.0e6            # metres
    assert doc[2]["label"]["show"] is True and doc[1]["label"]["show"] is False
    json.dumps(doc)                                               # serialisable
    assert "CzmlDataSource" in viz.cesium_html(doc)


def test_cesium_html_cannot_be_broken_out_of_by_names(world):
    sats, names, _, _, _ = world
    evil = list(names)
    evil[0] = "</script><script>alert(1)</script>"
    html = viz.cesium_html(viz.to_czml(sats, evil, [0], START, 60, 30))
    assert "</script><script>alert" not in html
    assert html.count("</script>") == 2          # the CDN tag and our own
