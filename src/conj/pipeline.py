"""End-to-end run used by the app and scripts: screen -> TCA -> risk -> ranked table."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd

from . import risk, screen, tca, viz
from .data import Catalog


@dataclass
class Analysis:
    catalog: Catalog
    start: datetime
    hours: float
    threshold_km: float
    enc: tca.Encounters
    res: risk.RiskResult
    model: risk.CovarianceModel
    table: pd.DataFrame
    n_windows: int
    n_formation_dropped: int
    seconds: dict


def analyze(cat: Catalog, start: datetime, hours: float, threshold_km: float,
            model: risk.CovarianceModel | None = None, hbr_km: float = 0.01,
            exclude_formation: bool = True, step_s: float = 30.0, sort_by: str = "pc") -> Analysis:
    """Screen `cat` over [start, start+hours], refine, assess. `start` must be tz-aware UTC."""
    import time
    model = model or risk.CovarianceModel()
    tic = time.perf_counter()
    cands, _ = screen.screen(cat.sats, start, hours * 3600.0, step_s, threshold_km)
    t_screen = time.perf_counter() - tic
    tic = time.perf_counter()
    enc = tca.refine(cat.sats, cands, threshold_km)
    dropped = int(enc.coorbiting.sum()) if exclude_formation else 0
    if exclude_formation:
        enc = enc.select(~enc.coorbiting)
    t_tca = time.perf_counter() - tic
    tic = time.perf_counter()
    res = risk.assess(cat.sats, enc, model, hbr_km)
    table = viz.risk_table(cat.names, cat.norad_ids, enc, res, sort_by=sort_by)
    t_risk = time.perf_counter() - tic
    return Analysis(cat, start, hours, threshold_km, enc, res, model, table, len(cands), dropped,
                    {"screen": t_screen, "tca": t_tca, "risk": t_risk})
