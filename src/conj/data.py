"""Fetch, cache and parse CelesTrak GP data (OMM JSON) into sgp4 Satrec objects."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import requests
from sgp4 import omm
from sgp4.api import Satrec

CELESTRAK_URL = "https://celestrak.org/NORAD/elements/gp.php"
CACHE_DIR = Path(__file__).resolve().parents[2] / "data" / "cache"
MIN_REFETCH_S = 2 * 3600  # CelesTrak asks for no more than one fetch per 2 hours


@dataclass
class Catalog:
    """Parsed objects. `records` are the raw OMM dicts, aligned with `sats`."""
    group: str
    sats: list[Satrec]
    records: list[dict]
    fetched_utc: float  # unix seconds (UTC) when the data was downloaded

    @property
    def names(self) -> list[str]:
        return [r.get("OBJECT_NAME", "") for r in self.records]

    @property
    def norad_ids(self) -> list[int]:
        return [int(r["NORAD_CAT_ID"]) for r in self.records]

    def __len__(self) -> int:
        return len(self.sats)


def _cache_path(group: str, cache_dir: Path) -> Path:
    return Path(cache_dir) / f"{group}.json"


def fetch_group(group: str, cache_dir: Path = CACHE_DIR, *, force: bool = False,
                now: float | None = None, session=None) -> tuple[list[dict], float]:
    """Return (OMM records, fetch unix time). Uses the disk cache if younger than 2 h."""
    now = time.time() if now is None else now
    path = _cache_path(group, cache_dir)
    if path.exists() and not force:
        cached = json.loads(path.read_text(encoding="utf-8"))
        if now - cached["fetched_utc"] < MIN_REFETCH_S:
            return cached["records"], cached["fetched_utc"]
    getter = session or requests
    resp = getter.get(CELESTRAK_URL, params={"GROUP": group, "FORMAT": "json"}, timeout=60)
    resp.raise_for_status()
    records = resp.json()
    if not isinstance(records, list):  # CelesTrak returns plain text on bad group / throttling
        raise RuntimeError(f"Unexpected CelesTrak response for group {group!r}: {str(records)[:200]}")
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"fetched_utc": now, "records": records}), encoding="utf-8")
    return records, now


def parse_omm(records: list[dict]) -> tuple[list[Satrec], list[dict]]:
    """Build Satrec objects; records that fail to initialise are skipped."""
    sats, kept = [], []
    for rec in records:
        sat = Satrec()
        try:
            omm.initialize(sat, rec)
        except (KeyError, ValueError):
            continue
        sats.append(sat)
        kept.append(rec)
    return sats, kept


def load_group(group: str, cache_dir: Path = CACHE_DIR, **kwargs) -> Catalog:
    records, fetched = fetch_group(group, cache_dir, **kwargs)
    sats, kept = parse_omm(records)
    return Catalog(group, sats, kept, fetched)


def load_file(path: str | Path, group: str = "file") -> Catalog:
    """Load a saved OMM JSON file (a bare list of records) without touching the network."""
    records = json.loads(Path(path).read_text(encoding="utf-8"))
    sats, kept = parse_omm(records)
    return Catalog(group, sats, kept, Path(path).stat().st_mtime)
