from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

import pandas as pd

from signalstack.data.models import MarketData

logger = logging.getLogger(__name__)


_FIELDS = ("open", "high", "low", "close", "volume")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_market_data(data: MarketData, cache_dir: str | Path, metadata: dict | None = None) -> None:
    directory = Path(cache_dir)
    directory.mkdir(parents=True, exist_ok=True)
    hashes: dict[str, str] = {}
    for field in _FIELDS:
        path = directory / f"{field}.parquet"
        getattr(data, field).to_parquet(path, engine="pyarrow", compression="snappy")
        hashes[path.name] = _sha256(path)
    manifest = {
        "format_version": 1,
        "dates": [data.dates.min().isoformat(), data.dates.max().isoformat()],
        "tickers": data.tickers,
        "files_sha256": hashes,
        "metadata": metadata or {},
    }
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info("Cached %d tickers and %d sessions in %s", len(data.tickers), len(data.dates), directory)


def load_market_data(cache_dir: str | Path, verify_hashes: bool = True) -> MarketData:
    directory = Path(cache_dir)
    manifest_path = directory / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"No data manifest found in {directory}; run the download command")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    fields: dict[str, pd.DataFrame] = {}
    for field in _FIELDS:
        path = directory / f"{field}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"Missing cached market-data file: {path}")
        expected = manifest.get("files_sha256", {}).get(path.name)
        if verify_hashes and expected and _sha256(path) != expected:
            raise ValueError(f"Cache integrity check failed for {path.name}")
        frame = pd.read_parquet(path, engine="pyarrow")
        frame.index = pd.to_datetime(frame.index)
        fields[field] = frame.sort_index().sort_index(axis=1)
    return MarketData(**fields)
