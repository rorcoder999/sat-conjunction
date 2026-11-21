"""Screen + refine a group and print the closest non-formation encounters.
Usage: python scripts/run_tca.py [group] [hours] [threshold_km]"""
import sys
import time
from datetime import datetime, timezone

import numpy as np

from conj import data, screen, tca

group = sys.argv[1] if len(sys.argv) > 1 else "active"
hours = float(sys.argv[2]) if len(sys.argv) > 2 else 6.0
thr = float(sys.argv[3]) if len(sys.argv) > 3 else 10.0
cat = data.load_group(group)
start = datetime.now(timezone.utc)
cands, stats = screen.screen(cat.sats, start, hours * 3600, 30, thr)
t = time.perf_counter()
enc = tca.refine(cat.sats, cands, thr)
dt = time.perf_counter() - t
print(f"{len(cat)} sats, {hours} h: screen {stats.seconds['total']:.1f}s, {len(cands)} windows -> "
      f"{len(enc)} encounters <= {thr} km in {dt:.1f}s; {int(enc.coorbiting.sum())} co-orbiting")
real = enc.select(~enc.coorbiting)
print(f"{len(real)} non-formation encounters")
for k in np.argsort(real.miss_km)[:10]:
    print(f"{real.tca_utc(k):%m-%d %H:%M:%S}  {real.miss_km[k]:6.3f} km  {real.rel_speed_kms[k]:5.2f} km/s  "
          f"RIC={np.round(real.ric_km[k], 2)}  {cat.names[real.sat_i[k]]} / {cat.names[real.sat_j[k]]}")
