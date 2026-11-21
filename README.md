# sat-conjunction

Pull public orbital element sets, propagate them with SGP4, screen the catalogue for close approaches over a time window, estimate collision probability for the flagged pairs, and visualise the global picture and individual encounters.

> **Read this first: the probabilities are notional.** Public TLE/GP data is accurate to roughly a kilometre and comes with **no covariance**. Every Pc here is computed from an *assumed* RIC covariance that you set in the sidebar, so the numbers are illustrative and are **not** operational collision risk. Only real Conjunction Data Messages (CDMs) give operational Pc. The app labels every Pc as notional.

## Pipeline

| Module | What it does |
|---|---|
| `data.py` | Fetch CelesTrak GP (OMM JSON), cache to `data/cache/` (never refetch within 2 h), parse to `Satrec` |
| `propagate.py` | Vectorised SGP4 (`SatrecArray`) to an `(N, T, 6)` TEME state array; drops satellites with SGP4 errors |
| `screen.py` | Pass 1: perigee/apogee shell filter. Pass 2: time-stepped `cKDTree` with a linearised half-step test; windows merged |
| `tca.py` | Per window, brentq on `r_rel . v_rel` with SGP4 evaluated directly; miss distance, relative speed, RIC components |
| `risk.py` | Encounter-plane projection, Foster 2D Pc by numerical integration, max-Pc (Alfano-style) bound |
| `validate.py` | Compare against a CelesTrak SOCRATES report |
| `viz.py` | Plotly global / encounter / B-plane views, ranked table, CZML export |
| `pipeline.py`, `app.py` | End-to-end run and the Streamlit UI |

Conventions: km, km/s, seconds; UTC times; SGP4 output stays in TEME and is converted only in `viz.py`.

## Run

```
python -m venv .venv && .venv\Scripts\pip install -e . pytest
.venv\Scripts\python -m pytest -q
.venv\Scripts\streamlit run src/conj/app.py
```

Scripts in `scripts/`: `benchmark_screen.py`, `run_tca.py`, `run_risk.py`, `validate_socrates.py`, `render_demo.py`.

## Results (measured on one Windows laptop, 2026-09-29, `active` group, 16,617 objects)

- **Screening**, 24 h, 30 s steps, 10 km: 58 s (shell filter 0.75 s, SGP4 12.5 s, KD-tree 44 s). The shell filter removes 74.5 % of the 138 M pairs. 30 s was the fastest step of 10/15/30/60 s and the candidate count was stable across them.
- **End to end in the app**, 24 h: about 147 s, giving 581,955 candidate windows and 283,243 non-formation encounters under 10 km.
- **Screening check**: recall against a 2 s brute force on a synthetic population is 100 % (`tests/test_screen.py`).

### Validation against SOCRATES (`results/validation_socrates.md`)

Compared over 5.86 days against a saved SOCRATES report (5 km threshold), restricted to pairs where both objects are in the `active` group and not formation flying. Match = same pair, |dTCA| <= 300 s.

- Where we match, the TCA agrees to a median of 1.2 s (p90 6.8 s); miss distances differ by a median of 1.6 km.
- Overall recall is about 20 % (24 % excluding Starlink-Starlink pairs), falling with lead time (43 % in the first day to 16 % at 3-7 days, excluding Starlink-Starlink).
- Outside Starlink-Starlink pairs, event counts under 5 km agree within 3 % (71,623 vs 69,646).
- We find far more Starlink-Starlink events than SOCRATES lists (502,612 vs 30,942); the cause is not confirmed.
- The top-20 closest SOCRATES events matched only 3 of 20.

**Interpretation and limits.** SOCRATES used older element sets than the ones in the local cache and does not publish them, and manoeuvring satellites (Starlink especially) drift from their predicted tracks. So the match rate mixes algorithm differences with data differences, and this is a consistency check, not a proof of correctness. Comparing against real CDMs from Space-Track would be the stronger test. Debris pairs were not compared because only the `active` group was loaded.

## Known limitations

- Pc depends entirely on the assumed sigmas and hard-body radius (defaults: sigma 0.3 / 1.0 / 0.3 km RIC growing 0.1 / 2.0 / 0.1 km per day of TLE age, HBR 10 m). These defaults are illustrative, not calibrated.
- TEME to Earth-fixed conversion in `viz.py` uses GMST only (no polar motion or nutation); adequate for display.
- Most of the tightest passes in the mega-constellation era are within TLE error, so treat individual miss distances below about 1 km with caution.
- The CesiumJS view loads from a CDN and needs internet access.
