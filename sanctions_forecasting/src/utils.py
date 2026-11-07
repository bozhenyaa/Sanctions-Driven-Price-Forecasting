"""Small helpers: polite cached HTTP downloads and folder setup."""
from __future__ import annotations

import logging
import time
from pathlib import Path

import requests

import config

log = logging.getLogger(__name__)
_session: requests.Session | None = None


def get_session() -> requests.Session:
    global _session
    if _session is None:
        _session = requests.Session()
        _session.headers.update({"User-Agent": config.USER_AGENT})
    return _session


def fetch_cached(url: str, cache_path: Path, params: dict | None = None, refresh: bool = False) -> str:
    """Download a page once, store the raw HTML on disk, and reuse it on later runs.

    Keeping raw HTML makes the analysis reproducible and means we never hit the
    same page twice. Pass refresh=True to force a new download.
    """
    cache_path = Path(cache_path)
    if cache_path.exists() and not refresh:
        return cache_path.read_text(encoding="utf-8")
    time.sleep(config.REQUEST_DELAY_SECONDS)
    log.info("GET %s %s", url, params or "")
    resp = get_session().get(url, params=params, timeout=30)
    resp.raise_for_status()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(resp.text, encoding="utf-8")
    return resp.text


def ensure_dirs() -> None:
    for d in (config.DATA_RAW, config.DATA_PROCESSED, config.DATA_MANUAL, config.OUTPUTS):
        d.mkdir(parents=True, exist_ok=True)
