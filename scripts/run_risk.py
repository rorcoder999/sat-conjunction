"""Screen, refine and rank by notional Pc. Usage: python scripts/run_risk.py [group] [hours] [threshold_km]"""
import sys
import time
from datetime import datetime, timezone

import numpy as np

from conj import data, risk, screen, tca

group = sys.argv[1] if len(sys.argv) > 1 else "active"
hours = float(sys.argv[2]) if len(sys.argv) > 2 else 6.0
thr = float(sys.argv[3]) if len(sys.argv) > 3 else 10.0
cat = data.load_group(group)
cands, _ = screen.screen(cat.sats, datetime.now(timezone.utc), hours * 3600, 30, thr)
enc = tca.refine(cat.sats, cands, thr)
enc = enc.select(~enc.coorbiting)
t = time.perf_counter()
res = risk.assess(cat.sats, enc)
print(f"{len(enc)} encounters assessed in {time.perf_counter() - t:.1f}s")
print(risk.RISK_DISCLAIMER)
for k in np.argsort(-res.pc)[:10]:
    print(f"Pc={res.pc[k]:.2e}  Pcmax={res.pc_max[k]:.2e}  miss={res.miss_km[k]:.3f} km  "
          f"{res.mahalanobis[k]:.2f} sigma  {cat.names[enc.sat_i[k]]} / {cat.names[enc.sat_j[k]]}")
print("encounters with Pc > 1e-4:", int((res.pc > 1e-4).sum()), " > 1e-6:", int((res.pc > 1e-6).sum()))
