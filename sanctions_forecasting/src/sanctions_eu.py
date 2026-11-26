"""EU sanctions events.

Why two sources?
  * EU sanctions take legal effect when the act is published in the Official
    Journal, but the consolidated list (FSF) and the EU Sanctions Map have
    historically lagged by days or weeks. So we do NOT date events from those
    files. We date them from the Council press release / Official Journal date.
  * data/manual/eu_events_manual.csv is a curated calendar (date, title, sector,
    source URL). It always works, even if a website changes. Add rows by hand.
  * Optionally, scrape Council pages that list press releases (config.COUNCIL_PAGES).
    Press-release URLs contain the date: /press/press-releases/YYYY/MM/DD/slug/.
"""
from __future__ import annotations

import logging
import re
from urllib.parse import urljoin

import pandas as pd
from bs4 import BeautifulSoup

import config
from src.utils import fetch_cached

log = logging.getLogger(__name__)

COUNCIL_BASE = "https://www.consilium.europa.eu"
PRESS_HREF = re.compile(r"/press/press-releases/(\d{4})/(\d{2})/(\d{2})/([^/?#]+)")
# Council titles do not always say "sanctions" (e.g. "...fourth EU package of sectoral and individual
# measures"), so package wording is matched too. Review scraped rows by hand.
SANCTION_WORDS = re.compile(
    r"sanction|restrictive[- ]measures|asset[- ]freeze|swift|embargo|eu[- ]package|individual[- ]measures", re.I)
RENEWAL_WORDS = re.compile(r"prolong|extend|renew|until[- ]\w+[- ]20\d\d", re.I)
EASING_WORDS = re.compile(r"\blift|delist|remov|\bease|suspend", re.I)
PROGRAM_WORDS = {"Russia": r"russia|ukraine", "Belarus": r"belarus", "Iran": r"\biran"}

MANUAL_COLUMNS = ["date", "title", "programs", "tightening", "easing", "sector_tags",
                  "n_designated", "include", "source_url", "notes"]


def parse_press_links(html: str) -> pd.DataFrame:
    """Sanctions-related English press-release links found on a Council page."""
    soup = BeautifulSoup(html, "html.parser")
    rows, seen = [], set()
    for a in soup.find_all("a", href=PRESS_HREF):
        href = a["href"]
        if "/en/" not in href:
            continue
        m = PRESS_HREF.search(href)
        slug = m.group(4)
        title = a.get_text(" ", strip=True) or slug.replace("-", " ")
        if not SANCTION_WORDS.search(f"{title} {slug}"):
            continue
        url = urljoin(COUNCIL_BASE, href)
        if url in seen:
            continue
        seen.add(url)
        text = f"{title} {slug}".lower()
        renewal = bool(RENEWAL_WORDS.search(text))
        easing = bool(EASING_WORDS.search(text))
        rows.append({
            "date": pd.Timestamp(int(m.group(1)), int(m.group(2)), int(m.group(3))),
            "title": title,
            "programs": ";".join(p for p, pat in PROGRAM_WORDS.items() if re.search(pat, text)),
            "tightening": int(not renewal and not easing),
            "easing": int(easing),
            "sector_tags": "",
            "n_designated": None,
            "include": 0 if renewal else 1,   # prolongations carry little new information
            "source_url": url,
            "notes": "scraped; check classification by hand",
        })
    return pd.DataFrame(rows, columns=MANUAL_COLUMNS)


def load_manual(path=None) -> pd.DataFrame:
    path = path or config.DATA_MANUAL / "eu_events_manual.csv"
    try:
        df = pd.read_csv(path, parse_dates=["date"])
    except FileNotFoundError:
        log.warning("No manual EU calendar at %s", path)
        return pd.DataFrame(columns=MANUAL_COLUMNS)
    for col in MANUAL_COLUMNS:
        if col not in df.columns:
            df[col] = None
    return df[MANUAL_COLUMNS]


def build_eu_events(start, end, scrape: bool = False, refresh: bool = False) -> pd.DataFrame:
    """Manual calendar plus (optionally) scraped press releases, de-duplicated by URL."""
    frames = [load_manual()]
    if scrape:
        if not config.COUNCIL_PAGES:
            log.warning("--scrape-eu given but config.COUNCIL_PAGES is empty; using the manual calendar only.")
        for i, url in enumerate(config.COUNCIL_PAGES):
            try:
                html = fetch_cached(url, config.BRONZE_WEB / "eu" / f"council_page_{i}.html", refresh=refresh)
                frames.append(parse_press_links(html))
            except Exception as exc:  # a broken page should not stop the pipeline
                log.warning("Could not read %s: %s", url, exc)

    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    df = df[(df["date"] >= pd.Timestamp(start)) & (df["date"] <= pd.Timestamp(end))]
    has_url = df["source_url"].notna()
    df = pd.concat([df[has_url].drop_duplicates(subset="source_url", keep="first"), df[~has_url]])
    df["category"] = "council"
    return df.sort_values("date").reset_index(drop=True)
