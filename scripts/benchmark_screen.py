"""Benchmark the screening pass on a CelesTrak group.

Usage: python scripts/benchmark_screen.py [group] [hours] [--profile] [--no-shell]
Uses the disk cache (data/cache); fetches at most once per 2 hours.
"""
import cProfile
import pstats
import sys
from datetime import datetime, timezone

from conj import data, screen

args = [a for a in sys.argv[1:] if not a.startswith("--")]
group = args[0] if args else "active"
hours = float(args[1]) if len(args) > 1 else 24.0

cat = data.load_group(group)
print(f"{group}: {len(cat)} satellites (fetched {datetime.fromtimestamp(cat.fetched_utc, timezone.utc):%Y-%m-%d %H:%M} UTC)")
start = datetime.now(timezone.utc)
run = lambda: screen.screen(cat.sats, start, hours * 3600, step_s=30, threshold_km=10,
                            use_shell_filter="--no-shell" not in sys.argv)
if "--profile" in sys.argv:
    pr = cProfile.Profile()
    cands, stats = pr.runcall(run)
    pstats.Stats(pr).sort_stats("cumulative").print_stats(12)
else:
    cands, stats = run()

print(f"window {hours} h, 30 s steps ({stats.n_steps}), threshold 10 km")
print(f"satellites: {stats.n_input} in, {stats.n_propagated} propagated")
print(f"pairs total {stats.pairs_total:,}; shell-filter survivors {stats.pairs_after_shell_filter:,} "
      f"({100 * stats.pairs_after_shell_filter / max(stats.pairs_total, 1):.1f}%)")
print(f"KD-tree pairs {stats.kd_pairs_seen:,}; after shell filter {stats.kd_pairs_after_shell:,}")
print(f"candidate windows: {len(cands)}")
print("seconds:", {k: round(v, 2) for k, v in stats.seconds.items()})
