# sat-conjunction

Satellite conjunction screening: CelesTrak GP data -> SGP4 -> screening -> TCA -> Pc -> viz.

## Rules (never violate)
- Units: km, km/s, seconds. Times are UTC-aware `datetime` or Julian date, never naive local time.
- Frame: SGP4 outputs TEME. Convert to other frames only in `viz.py`.
- All propagation is vectorized (`SatrecArray`); no per-satellite Python loops in hot paths.
- Every module gets a pytest file. Run `pytest -q` after each change.
- Network downloads are cached in `data/cache/`. Never refetch a group within 2 hours (CelesTrak rate limits).
- Tests use saved fixtures in `tests/fixtures/`, never live network.
- Pc results are notional: public TLEs have no covariance and ~1 km accuracy. Label them so everywhere.

## Layout
`src/conj/{data,propagate,screen,tca,risk,viz,app}.py`, tests in `tests/`.
Use the project venv: `.venv\Scripts\python -m pytest -q`.

## Status
- [x] Phase 1 data.py
- [x] Phase 2 propagate.py
- [x] Phase 3 screen.py (benchmark: 16.6k active sats, 24 h, 30 s step, 10 km = ~58 s on this machine)
- [x] Phase 4 tca.py (6 h active catalogue: refine ~10 s)
- [x] Phase 5 risk.py (Foster 2D + max-Pc, notional)
- [x] Phase 6 validate.py + scripts/validate_socrates.py (results/validation_socrates.md)
- [x] Phase 7 viz.py (global, encounter, B-plane, risk table, CZML)
- [x] Phase 8 app.py + pipeline.py (Streamlit)
- Remaining: commit, optional Space-Track CDM validation, debris-group SOCRATES comparison, stretch ideas
