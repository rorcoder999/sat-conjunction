"""Compare our conjunctions with a saved SOCRATES report.

Usage: python scripts/validate_socrates.py [socrates_csv] [group] [--top N]
Screens from now until the end of the SOCRATES window (<= 7 days) with the cached catalogue,
then reports (1) how many of SOCRATES' top-N closest non-formation events we reproduce,
(2) recall over all in-scope SOCRATES events, (3) precision of our <=5 km events.
Writes results/validation_socrates.md and results/top_matches.csv.
"""
import csv
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from conj import data, screen, tca, validate

args = [a for a in sys.argv[1:] if not a.startswith("--")]
csv_path = args[0] if args else "data/socrates/sort-minRange.csv"
group = args[1] if len(args) > 1 else "active"
top_n = int(sys.argv[sys.argv.index("--top") + 1]) if "--top" in sys.argv else 20
SOC_THRESH, OUR_THRESH, TOL_S = 5.0, 10.0, 300.0

soc = validate.load_socrates(csv_path)
cat = data.load_group(group)
ids = np.array(cat.norad_ids)
start = datetime.now(timezone.utc).replace(second=0, microsecond=0)
t0, t1 = start.timestamp(), soc.tca.max()
duration = t1 - t0
print(f"catalogue {group}: {len(cat)} sats (fetched {datetime.fromtimestamp(cat.fetched_utc, timezone.utc):%m-%d %H:%M} UTC)")
print(f"SOCRATES: {len(soc)} rows, {datetime.fromtimestamp(soc.tca.min(), timezone.utc):%m-%d %H:%M} -> "
      f"{datetime.fromtimestamp(t1, timezone.utc):%m-%d %H:%M} UTC; our window {duration / 86400:.2f} d from now")

tic = time.perf_counter()
cands, stats = screen.screen(cat.sats, start, duration, 30, OUR_THRESH)
enc = tca.refine(cat.sats, cands, OUR_THRESH)
enc = enc.select(~enc.coorbiting)
print(f"our run: {len(cands)} windows -> {len(enc)} non-formation encounters <= {OUR_THRESH} km in {time.perf_counter() - tic:.0f}s")

our_ids = (ids[enc.sat_i], ids[enc.sat_j])
our_t, our_miss = validate.enc_unix(enc), enc.miss_km
ref = validate.scope_socrates(soc, ids, t0, t1)
print(f"SOCRATES rows in scope (both objects in {group}, non-formation, after now): {len(ref)}")

lines = []
is_sl = np.array([n.startswith("STARLINK") for n in cat.names])
sl_ref = np.array([n.startswith("STARLINK") for n in ref.name_a]) & np.array([n.startswith("STARLINK") for n in ref.name_b])
sl_our = is_sl[enc.sat_i] & is_sl[enc.sat_j]


def top_of(mask):
    idx = np.flatnonzero(mask)
    idx = idx[np.argsort(ref.miss_km[idx])[:top_n]]
    sub = ref.select(np.isin(np.arange(len(ref)), idx))
    return sub.select(np.argsort(np.argsort(sub.miss_km)) >= 0)


def match_ref(sub):
    return validate.match_events((sub.id_a, sub.id_b), sub.tca, sub.miss_km, our_ids, our_t, our_miss, TOL_S)


top = top_of(np.ones(len(ref), bool))
m_top = match_ref(top)
lines.append(validate.summarize(f"SOCRATES top-{top_n} closest (all classes)", m_top))
top_ns = top_of(~sl_ref)
lines.append(validate.summarize(f"SOCRATES top-{top_n} closest excluding Starlink-Starlink", match_ref(top_ns)))
m_all = match_ref(ref)
lines.append(validate.summarize("All in-scope SOCRATES events (recall)", m_all))
lines.append(validate.summarize("  recall, excluding Starlink-Starlink", validate.Match(
    m_all.matched[~sl_ref], m_all.dt_s[~sl_ref], m_all.dmiss_km[~sl_ref], m_all.index[~sl_ref])))
lines.append(validate.summarize("  recall, Starlink-Starlink only", validate.Match(
    m_all.matched[sl_ref], m_all.dt_s[sl_ref], m_all.dmiss_km[sl_ref], m_all.index[sl_ref])))
mine5 = our_miss <= SOC_THRESH
m_rev = validate.match_events((our_ids[0][mine5], our_ids[1][mine5]), our_t[mine5], our_miss[mine5],
                              (soc.id_a, soc.id_b), soc.tca, soc.miss_km, TOL_S)
lines.append(validate.summarize("Our <=5 km events found in SOCRATES (precision)", m_rev))
sel = mine5 & ~sl_our
m_rev2 = validate.match_events((our_ids[0][sel], our_ids[1][sel]), our_t[sel], our_miss[sel],
                               (soc.id_a, soc.id_b), soc.tca, soc.miss_km, TOL_S)
lines.append(validate.summarize("  precision, excluding Starlink-Starlink", m_rev2))
lines.append(f"Event counts <=5 km, ours vs SOCRATES: all {int(mine5.sum())} vs {len(ref)}; "
             f"Starlink-Starlink {int((mine5 & sl_our).sum())} vs {int(sl_ref.sum())}; "
             f"others {int(sel.sum())} vs {int((~sl_ref).sum())}")
# element-set age differences grow with lead time
days = (ref.tca - t0) / 86400
for lo, hi in [(0, 1), (1, 3), (3, 7)]:
    s = (days >= lo) & (days < hi) & ~sl_ref
    lines.append(validate.summarize(f"  recall excl. Starlink-Starlink, TCA {lo}-{hi} d ahead",
                                    validate.Match(m_all.matched[s], m_all.dt_s[s], m_all.dmiss_km[s], m_all.index[s])))

Path("results").mkdir(exist_ok=True)
with open("results/top_matches.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["object_1", "object_2", "socrates_tca_utc", "socrates_miss_km", "our_tca_dt_s", "our_dmiss_km", "matched"])
    for k in np.argsort(top.miss_km):
        w.writerow([top.name_a[k], top.name_b[k], f"{datetime.fromtimestamp(top.tca[k], timezone.utc):%Y-%m-%d %H:%M:%S}",
                    top.miss_km[k], m_top.dt_s[k], m_top.dmiss_km[k], bool(m_top.matched[k])])
report = "\n".join(lines)
Path("results/validation_socrates.md").write_text(
    f"# SOCRATES validation\n\nGenerated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC. Match = same pair, |dTCA| <= {TOL_S:.0f} s.\n\n```\n{report}\n```\n")
print(report)
print("\nTop events:")
for k in np.argsort(top.miss_km):
    tag = f"dTCA {m_top.dt_s[k]:+6.1f}s dmiss {m_top.dmiss_km[k]:+.3f}km" if m_top.matched[k] else "not found"
    print(f"  {top.name_a[k]:24s} / {top.name_b[k]:24s} {datetime.fromtimestamp(top.tca[k], timezone.utc):%m-%d %H:%M:%S} "
          f"{top.miss_km[k]:.3f} km -> {tag}")
