"""Streamlit UI. Run with: streamlit run src/conj/app.py"""
from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # allow `streamlit run` without installing

from conj import data, risk, viz                     # noqa: E402
from conj.pipeline import analyze                    # noqa: E402

GROUPS = ["active", "starlink", "stations", "weather", "geo", "cosmos-2251-debris",
          "iridium-33-debris", "fengyun-1c-debris"]
TABLE_ROWS = 500


@st.cache_resource(ttl=2 * 3600, show_spinner="Loading catalogue (cached for 2 h)...")
def get_catalog(group: str):
    return data.load_group(group)


def sidebar() -> dict:
    sb = st.sidebar
    sb.header("Screening")
    p = dict(group=sb.selectbox("Catalogue group", GROUPS),
             hours=sb.slider("Window [hours from now]", 1, 168, 24),
             threshold=sb.slider("Screening distance [km]", 1.0, 25.0, 10.0, 0.5),
             exclude_formation=sb.checkbox("Exclude formation flyers (<0.5 km/s)", True))
    sb.header("Assumed covariance (notional)")
    sb.caption("TLEs carry no covariance. These 1-sigma position errors per object are assumptions.")
    c = sb.columns(3)
    base = [c[i].number_input(f"{ax} [km]", 0.0, 50.0, v, 0.05, key=f"b{i}") for i, (ax, v) in
            enumerate(zip("RIC", (0.3, 1.0, 0.3)))]
    sb.caption("Growth per day of TLE age [km/day]")
    g = sb.columns(3)
    grow = [g[i].number_input(f"{ax}", 0.0, 50.0, v, 0.05, key=f"g{i}") for i, (ax, v) in
            enumerate(zip("RIC", (0.1, 2.0, 0.1)))]
    p["model"] = risk.CovarianceModel(tuple(base), tuple(grow))
    p["hbr_m"] = sb.number_input("Combined hard-body radius [m]", 0.1, 500.0, 10.0, 1.0)
    p["sort_by"] = {"Pc": "pc", "Max Pc": "pc_max", "Miss distance": "miss"}[
        sb.selectbox("Rank by", ["Pc", "Max Pc", "Miss distance"])]
    return p


def run(p: dict):
    cat = get_catalog(p["group"])
    start = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    with st.spinner(f"Screening {len(cat):,} objects over {p['hours']} h..."):
        return analyze(cat, start, p["hours"], p["threshold"], p["model"], p["hbr_m"] / 1000.0,
                       p["exclude_formation"], sort_by=p["sort_by"])


def show(a) -> None:
    enc, res, cat = a.enc, a.res, a.catalog
    c = st.columns(4)
    c[0].metric("Objects", f"{len(cat):,}")
    c[1].metric("Candidate windows", f"{a.n_windows:,}")
    c[2].metric(f"Encounters < {a.threshold_km:g} km", f"{len(enc):,}")
    c[3].metric("Run time", f"{sum(a.seconds.values()):.1f} s")
    if len(enc) == 0:
        st.info("No encounters under the threshold in this window.")
        return

    st.subheader("Ranked conjunctions")
    view = a.table.head(TABLE_ROWS)
    cols = ["primary", "secondary", "tca_utc", "miss_km", "rel_speed_kms", "radial_km", "in_track_km",
            "cross_track_km", "pc_notional", "pc_max_notional"]
    event = st.dataframe(view[cols], width="stretch", hide_index=True, on_select="rerun",
                         selection_mode="single-row", height=320,
                         column_config={"pc_notional": st.column_config.NumberColumn("Pc (notional)", format="%.2e"),
                                        "pc_max_notional": st.column_config.NumberColumn("Max Pc (notional)", format="%.2e"),
                                        "miss_km": st.column_config.NumberColumn("miss [km]", format="%.3f")})
    labels = [f"{r.primary} / {r.secondary}  {r.tca_utc}  {r.miss_km:.3f} km" for r in view.itertuples()]
    picked = st.selectbox("Or pick an encounter", range(len(view)), format_func=lambda i: labels[i], key="pick")
    rows = event.selection.rows if event and event.selection else []
    sel = view.iloc[rows[0] if rows else picked]
    k = int(sel["row"])

    st.subheader(f"{sel['primary']} / {sel['secondary']}")
    m = st.columns(4)
    m[0].metric("Miss distance", f"{sel['miss_km']:.3f} km")
    m[1].metric("Relative speed", f"{sel['rel_speed_kms']:.2f} km/s")
    m[2].metric("Pc (notional)", f"{sel['pc_notional']:.2e}")
    m[3].metric("Max Pc (notional)", f"{sel['pc_max_notional']:.2e}")
    st.caption(f"TCA {sel['tca_utc']} UTC. RIC miss components: R {sel['radial_km']:+.3f}, "
               f"I {sel['in_track_km']:+.3f}, C {sel['cross_track_km']:+.3f} km. {risk.RISK_DISCLAIMER}")

    left, right = st.columns(2)
    sats, names = cat.sats, cat.names
    left.plotly_chart(viz.encounter_view(sats, names, enc, k), width="stretch")
    one = enc.select(np.arange(len(enc)) == k)
    C2 = risk.plane_covariance(sats, one, a.model)[0]
    zoom = right.radio("B-plane zoom", ["covariance", "hardbody"], horizontal=True)
    right.plotly_chart(viz.bplane_figure(enc.miss_km[k], C2, res.hbr_km, res.pc[k], zoom=zoom),
                       width="stretch")

    with st.expander("Global view at TCA"):
        top_rows = view["row"].to_numpy()[:50]
        st.plotly_chart(viz.global_view(sats, names, enc.tca_utc(k), enc, np.append(top_rows, k)),
                        width="stretch")
    with st.expander("Animated globe (CesiumJS, needs internet)"):
        pair = [int(enc.sat_i[k]), int(enc.sat_j[k])]
        czml = viz.to_czml(sats, names, pair, enc.tca_utc(k) - timedelta(minutes=10), 1200, 10.0, set(pair))
        st.iframe(viz.cesium_html(czml, 520), height=540)
    st.download_button("Download ranked table (CSV)", a.table.to_csv(index=False), "conjunctions.csv", "text/csv")


def main() -> None:
    st.set_page_config(page_title="Satellite conjunctions", layout="wide")
    st.title("Satellite conjunction screening")
    st.warning(risk.RISK_DISCLAIMER + " Sources: CelesTrak GP data, SGP4.")
    p = sidebar()
    if st.sidebar.button("Run screening", type="primary"):
        st.session_state["analysis"] = run(p)
    a = st.session_state.get("analysis")
    if a is None:
        st.info("Choose settings in the sidebar and press **Run screening**.")
        return
    show(a)

main()
