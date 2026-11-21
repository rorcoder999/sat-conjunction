"""Render demo HTML figures from the cached catalogue into results/. Usage: python scripts/render_demo.py [hours]"""
import sys
from datetime import datetime, timezone

import numpy as np

from conj import data, risk, screen, tca, viz

hours = float(sys.argv[1]) if len(sys.argv) > 1 else 2.0
cat = data.load_group("active")
start = datetime.now(timezone.utc)
cands, _ = screen.screen(cat.sats, start, hours * 3600, 30, 5.0)
enc = tca.refine(cat.sats, cands, 5.0)
enc = enc.select(~enc.coorbiting)
res = risk.assess(cat.sats, enc)
table = viz.risk_table(cat.names, cat.norad_ids, enc, res, top=15)
print(table[["primary", "secondary", "tca_utc", "miss_km", "pc_notional", "pc_max_notional"]].to_string())
k = int(table.iloc[0]["row"])
top_rows = table["row"].to_numpy()
viz.global_view(cat.sats, cat.names, start, enc, top_rows).write_html("results/global.html")
viz.encounter_view(cat.sats, cat.names, enc, k).write_html("results/encounter.html")
C2 = risk.plane_covariance(cat.sats, enc.select(np.arange(len(enc)) == k))[0]
viz.bplane_figure(enc.miss_km[k], C2, res.hbr_km, res.pc[k]).write_html("results/bplane.html")
viz.bplane_figure(enc.miss_km[k], C2, res.hbr_km, res.pc[k], zoom="hardbody").write_html("results/bplane_zoom.html")
