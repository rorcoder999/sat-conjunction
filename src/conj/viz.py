"""Plotly views and CZML export. This is the only module that leaves the TEME frame.

TEME -> Earth-fixed uses a single rotation by GMST about z (UT1 ~ UTC, no polar motion or
nutation): good to a few hundred metres, which is plenty for display and irrelevant to the
screening maths. Units: km unless noted.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sgp4.api import Satrec

from .propagate import propagate, time_grid
from .risk import RISK_DISCLAIMER, RiskResult
from .tca import Encounters

RE_KM = 6378.137


# ---------------------------------------------------------------- frames
def gmst_rad(jd, fr) -> np.ndarray:
    """Greenwich mean sidereal time [rad] (IAU 1982), treating UTC as UT1."""
    d = (np.asarray(jd, float) - 2451545.0) + np.asarray(fr, float)
    t = d / 36525.0
    deg = 280.46061837 + 360.98564736629 * d + 0.000387933 * t ** 2 - t ** 3 / 38710000.0
    return np.deg2rad(np.mod(deg, 360.0))


def teme_to_ecef(r: np.ndarray, gmst) -> np.ndarray:
    """Rotate (..., 3) TEME positions into the Earth-fixed frame."""
    c, s = np.cos(gmst), np.sin(gmst)
    x, y, z = r[..., 0], r[..., 1], r[..., 2]
    return np.stack([c * x + s * y, -s * x + c * y, z], axis=-1)


def _to_jd(when: datetime) -> tuple[float, float]:
    t = when.astimezone(timezone.utc)
    jd, fr = time_grid(t, 0.0, 1.0)
    return float(jd[0]), float(fr[0])


# ---------------------------------------------------------------- global view
def _earth_traces() -> list:
    u, v = np.linspace(0, 2 * np.pi, 72), np.linspace(0, np.pi, 36)
    x = RE_KM * np.outer(np.cos(u), np.sin(v))
    y = RE_KM * np.outer(np.sin(u), np.sin(v))
    z = RE_KM * np.outer(np.ones_like(u), np.cos(v))
    traces = [go.Surface(x=x, y=y, z=z, showscale=False, opacity=1.0, hoverinfo="skip",
                         colorscale=[[0, "#1b3a5c"], [1, "#2f6690"]], lighting=dict(ambient=0.7))]
    lat = np.deg2rad(np.arange(-60, 61, 30))
    lon = np.linspace(0, 2 * np.pi, 91)
    for la in lat:   # graticule so the rotation of the Earth is readable
        traces.append(go.Scatter3d(x=RE_KM * 1.001 * np.cos(la) * np.cos(lon), y=RE_KM * 1.001 * np.cos(la) * np.sin(lon),
                                   z=np.full_like(lon, RE_KM * 1.001 * np.sin(la)), mode="lines",
                                   line=dict(color="rgba(255,255,255,0.25)", width=1), hoverinfo="skip", showlegend=False))
    la = np.linspace(-np.pi / 2, np.pi / 2, 46)
    for lo in np.deg2rad(np.arange(0, 360, 45)):
        traces.append(go.Scatter3d(x=RE_KM * 1.001 * np.cos(la) * np.cos(lo), y=RE_KM * 1.001 * np.cos(la) * np.sin(lo),
                                   z=RE_KM * 1.001 * np.sin(la), mode="lines",
                                   line=dict(color="rgba(255,255,255,0.25)", width=1), hoverinfo="skip", showlegend=False))
    return traces


def positions_at(sats: list[Satrec], when: datetime) -> tuple[np.ndarray, np.ndarray]:
    """(index of healthy sats, Earth-fixed positions [km]) at `when` (UTC)."""
    jd, fr = _to_jd(when)
    p = propagate(sats, np.array([jd]), np.array([fr]))
    return p.index, teme_to_ecef(p.states[:, 0, :3], gmst_rad(jd, fr))


def global_view(sats: list[Satrec], names: list[str], when: datetime, enc: Encounters | None = None,
                rows: np.ndarray | None = None, max_dots: int = 20000) -> go.Figure:
    """Earth, all satellites as dots, and the objects of the selected encounters in red."""
    idx, ecef = positions_at(sats, when)
    fig = go.Figure(_earth_traces())
    if len(idx) > max_dots:
        keep = np.random.default_rng(0).choice(len(idx), max_dots, replace=False)
        idx, ecef = idx[keep], ecef[keep]
    fig.add_trace(go.Scatter3d(x=ecef[:, 0], y=ecef[:, 1], z=ecef[:, 2], mode="markers", name="satellites",
                               marker=dict(size=1.6, color="#e8e8e8", opacity=0.8),
                               text=[names[i] for i in idx], hoverinfo="text"))
    if enc is not None and len(enc):
        rows = np.arange(len(enc)) if rows is None else np.asarray(rows)
        hot = np.unique(np.concatenate([enc.sat_i[rows], enc.sat_j[rows]]))
        hi, hpos = positions_at([sats[i] for i in hot], when)
        hot = hot[hi]
        fig.add_trace(go.Scatter3d(x=hpos[:, 0], y=hpos[:, 1], z=hpos[:, 2], mode="markers", name="in a conjunction",
                                   marker=dict(size=5, color="#ff3b30", symbol="diamond"),
                                   text=[names[i] for i in hot], hoverinfo="text"))
    lim = 1.3 * max(RE_KM, float(np.abs(ecef).max()) if len(ecef) else RE_KM)
    ax = dict(visible=False, range=[-lim, lim])
    fig.update_layout(title=f"Catalogue at {when:%Y-%m-%d %H:%M} UTC (Earth-fixed)", showlegend=True,
                      scene=dict(xaxis=ax, yaxis=ax, zaxis=ax, aspectmode="cube"), margin=dict(l=0, r=0, t=40, b=0))
    return fig


# ---------------------------------------------------------------- encounter view
def encounter_view(sats: list[Satrec], names: list[str], enc: Encounters, k: int,
                   span_s: float = 300.0, step_s: float = 5.0) -> go.Figure:
    """Both trajectories +-span_s around TCA, in TEME axes translated to the primary at TCA."""
    tca = enc.tca_utc(k)
    jd, fr = time_grid(tca - timedelta(seconds=span_s), 2 * span_s, step_s)
    i, j = int(enc.sat_i[k]), int(enc.sat_j[k])
    p = propagate([sats[i], sats[j]], jd, fr)
    if len(p.index) < 2:
        raise ValueError("SGP4 failed for one of the objects in the encounter window")
    mid = np.argmin(np.abs(p.t_seconds - span_s))
    origin = p.states[0, mid, :3]
    a, b = p.states[0, :, :3] - origin, p.states[1, :, :3] - origin
    fig = go.Figure()
    for pos, name, color in ((a, names[i], "#3b82f6"), (b, names[j], "#f59e0b")):
        fig.add_trace(go.Scatter3d(x=pos[:, 0], y=pos[:, 1], z=pos[:, 2], mode="lines", name=name,
                                   line=dict(color=color, width=4)))
        fig.add_trace(go.Scatter3d(x=[pos[mid, 0]], y=[pos[mid, 1]], z=[pos[mid, 2]], mode="markers",
                                   name=f"{name} @ TCA", marker=dict(size=5, color=color), showlegend=False))
    fig.update_layout(
        title=f"{names[i]} / {names[j]}: TCA {tca:%Y-%m-%d %H:%M:%S} UTC, miss {enc.miss_km[k]:.3f} km, "
              f"{enc.rel_speed_kms[k]:.2f} km/s (+-{span_s / 60:.0f} min)",
        scene=dict(xaxis_title="x TEME [km]", yaxis_title="y TEME [km]", zaxis_title="z TEME [km]", aspectmode="data"),
        margin=dict(l=0, r=0, t=50, b=0))
    return fig


def ellipse_points(C2: np.ndarray, center, k_sigma: float, n: int = 200) -> np.ndarray:
    """(n, 2) points on the k-sigma ellipse of a 2x2 covariance."""
    w, V = np.linalg.eigh(C2)
    th = np.linspace(0, 2 * np.pi, n)
    circle = np.stack([np.cos(th), np.sin(th)])
    return (V @ (k_sigma * np.sqrt(w)[:, None] * circle)).T + np.asarray(center)


def bplane_figure(miss_km: float, C2: np.ndarray, hbr_km: float, pc: float | None = None,
                  zoom: str = "covariance") -> go.Figure:
    """Encounter-plane plot: hard-body circle at the origin, secondary's covariance about (miss, 0).

    zoom="covariance" frames the 3-sigma ellipse; zoom="hardbody" frames the hard-body circle.
    """
    fig = go.Figure()
    for k, alpha in ((3, 0.08), (2, 0.14), (1, 0.22)):
        e = ellipse_points(C2, (miss_km, 0.0), k)
        fig.add_trace(go.Scatter(x=e[:, 0], y=e[:, 1], mode="lines", fill="toself", name=f"{k}-sigma",
                                 line=dict(color="#3b82f6", width=1), fillcolor=f"rgba(59,130,246,{alpha})"))
    th = np.linspace(0, 2 * np.pi, 100)
    fig.add_trace(go.Scatter(x=hbr_km * np.cos(th), y=hbr_km * np.sin(th), mode="lines", fill="toself", name="hard-body",
                             line=dict(color="#ef4444", width=2), fillcolor="rgba(239,68,68,0.5)"))
    fig.add_trace(go.Scatter(x=[0], y=[0], mode="markers", name="primary", marker=dict(color="#ef4444", size=6)))
    fig.add_trace(go.Scatter(x=[miss_km], y=[0], mode="markers", name="secondary (nominal)",
                             marker=dict(color="#1d4ed8", size=7, symbol="x")))
    if zoom == "hardbody":
        half = max(3 * hbr_km, 1.5 * miss_km if miss_km < 5 * hbr_km else 3 * hbr_km)
        cx = 0.0
    else:
        e3 = ellipse_points(C2, (miss_km, 0.0), 3)
        half = 1.1 * float(max(np.abs(e3[:, 0]).max(), np.abs(e3[:, 1]).max()))
        cx = 0.0
    sub = f"Pc = {pc:.2e} (notional)" if pc is not None else "notional covariance"
    fig.update_layout(title=f"Encounter plane, miss {miss_km:.3f} km, HBR {hbr_km * 1000:.0f} m - {sub}",
                      xaxis=dict(title="along miss vector [km]", range=[cx - half, cx + half]),
                      yaxis=dict(title="km", range=[-half, half], scaleanchor="x", scaleratio=1),
                      annotations=[dict(text=RISK_DISCLAIMER, xref="paper", yref="paper", x=0, y=-0.32,
                                        showarrow=False, font=dict(size=10), align="left")],
                      margin=dict(b=110))
    return fig


# ---------------------------------------------------------------- table
def risk_table(names: list[str], norad_ids: list[int], enc: Encounters, res: RiskResult,
               sort_by: str = "pc", top: int | None = None) -> pd.DataFrame:
    """Ranked encounter table. Column `row` indexes back into `enc`. Pc columns are NOTIONAL."""
    df = pd.DataFrame({
        "row": np.arange(len(enc)),
        "primary": [names[i] for i in enc.sat_i], "secondary": [names[j] for j in enc.sat_j],
        "primary_id": [norad_ids[i] for i in enc.sat_i], "secondary_id": [norad_ids[j] for j in enc.sat_j],
        "tca_utc": [enc.tca_utc(k).strftime("%Y-%m-%d %H:%M:%S") for k in range(len(enc))],
        "miss_km": enc.miss_km, "rel_speed_kms": enc.rel_speed_kms,
        "radial_km": enc.ric_km[:, 0], "in_track_km": enc.ric_km[:, 1], "cross_track_km": enc.ric_km[:, 2],
        "mahalanobis": res.mahalanobis, "pc_notional": res.pc, "pc_max_notional": res.pc_max})
    key = {"pc": ("pc_notional", False), "pc_max": ("pc_max_notional", False), "miss": ("miss_km", True)}[sort_by]
    df = df.sort_values(key[0], ascending=key[1], kind="stable").reset_index(drop=True)
    return df.head(top) if top else df


# ---------------------------------------------------------------- CZML
def to_czml(sats: list[Satrec], names: list[str], indices: list[int], start: datetime,
            duration_s: float, step_s: float = 30.0, highlight: set | None = None) -> list[dict]:
    """CZML packets (Earth-fixed positions in metres) for animating objects in CesiumJS."""
    start = start.astimezone(timezone.utc)
    end = start + timedelta(seconds=duration_s)
    jd, fr = time_grid(start, duration_s, step_s)
    p = propagate([sats[i] for i in indices], jd, fr)
    ecef = teme_to_ecef(p.states[..., :3], gmst_rad(jd, fr)) * 1000.0
    t = p.t_seconds
    iso = lambda d: d.strftime("%Y-%m-%dT%H:%M:%SZ")
    doc = [{"id": "document", "name": "conjunctions", "version": "1.0",
            "clock": {"interval": f"{iso(start)}/{iso(end)}", "currentTime": iso(start), "multiplier": 60,
                      "range": "LOOP_STOP", "step": "SYSTEM_CLOCK_MULTIPLIER"}}]
    highlight = highlight or set()
    for row, si in enumerate(p.index):
        gi = indices[int(si)]
        hot = gi in highlight
        cart = np.column_stack([t, ecef[row]]).ravel().tolist()
        doc.append({"id": f"sat-{gi}", "name": names[gi],
                    "availability": f"{iso(start)}/{iso(end)}",
                    "position": {"epoch": iso(start), "referenceFrame": "FIXED", "cartesian": cart,
                                 "interpolationAlgorithm": "LAGRANGE", "interpolationDegree": 5},
                    "point": {"pixelSize": 9 if hot else 4,
                              "color": {"rgba": [255, 59, 48, 255] if hot else [230, 230, 230, 200]}},
                    "label": {"text": names[gi], "show": hot, "font": "12px sans-serif", "pixelOffset": {"cartesian2": [10, 0]}}})
    return doc


def cesium_html(czml: list[dict], height_px: int = 600) -> str:
    """Self-contained page embedding CesiumJS (CDN) and the CZML. Needs a free Cesium ion token for imagery."""
    import json
    payload = json.dumps(czml).replace("</", "<\/")   # names come from the network: keep them inside the script tag
    return f"""<!doctype html><html><head><meta charset="utf-8">
<script src="https://cesium.com/downloads/cesiumjs/releases/1.120/Build/Cesium/Cesium.js"></script>
<link href="https://cesium.com/downloads/cesiumjs/releases/1.120/Build/Cesium/Widgets/widgets.css" rel="stylesheet">
<style>html,body,#c{{margin:0;width:100%;height:{height_px}px}}</style></head>
<body><div id="c"></div><script>
const viewer = new Cesium.Viewer('c', {{baseLayerPicker:false, geocoder:false, timeline:true, animation:true}});
viewer.dataSources.add(Cesium.CzmlDataSource.load({payload}));
</script></body></html>"""
