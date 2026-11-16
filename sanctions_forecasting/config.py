"""Central settings for the sanctions + news forecasting pipeline.

Edit this file, not the code. Everything that is a judgement call
(tickers, windows, relevant programs, keywords) lives here so it can be
explained and changed in one place.
"""
from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
DATA_MANUAL = ROOT / "data" / "manual"
OUTPUTS = ROOT / "outputs"

# --------------------------------------------------------------------------
# Analysis window (pilot period)
# --------------------------------------------------------------------------
START = "2022-03-01"
END = "2022-03-31"
PRICE_BUFFER_DAYS = 260   # extra calendar days of history before START (estimation window + lags)
FORWARD_BUFFER_DAYS = 20  # extra calendar days after END (needed for next-day / next-week targets)

# --------------------------------------------------------------------------
# Assets (Yahoo Finance tickers)
# --------------------------------------------------------------------------
# Use sanctions-relevant sectors rather than a generic defence basket alone:
#   * defence = military contractors exposed to arms / security restrictions
#   * energy = oil & gas majors sensitive to embargoes and trade restrictions
#   * finance = banks and brokers exposed to sanctions, cross-border capital controls
#   * metals = miners / industrial materials sensitive to export restrictions
#   * commodity = direct commodity futures for energy and agricultural inputs
ASSETS = {
    "defence": ["LMT", "RTX", "NOC", "GD", "BA", "HII", "LDOS"],
    "energy": ["XOM", "CVX", "COP", "EOG", "SLB", "BP", "SHEL", "TOT"],
    "finance": ["JPM", "C", "GS", "MS", "HSBC", "UBS"],
    "metals": ["FCX", "VALE", "NEM", "BHP", "RIO", "AA"],
    "commodity": ["BZ=F", "CL=F", "NG=F", "TTF=F", "ZW=F"],
}
BENCHMARKS = ["SPY", "^STOXX50E", "^FTSE"]

# Market-model benchmark per asset. None = constant-mean model (no benchmark),
# which is the sensible choice for commodity futures.
BENCHMARK_FOR = {
    "default": "SPY",
    "RHM.DE": "^STOXX50E",
    "BA.L": "^FTSE",
    "BZ=F": None,
    "CL=F": None,
    "NG=F": None,
    "TTF=F": None,
    "ZW=F": None,
}

# --------------------------------------------------------------------------
# Event study
# --------------------------------------------------------------------------
EST_WINDOW = (-120, -20)                  # trading days relative to event used to fit the normal-return model
MIN_EST_OBS = 60                          # skip events with fewer estimation observations
CAR_WINDOWS = [(-1, 0), (0, 1), (0, 5)]   # (-1,0) = anticipation, (0,1) = reaction, (0,5) = one week

# OFAC pages show a date but no time; EU press releases are often late in the day.
# If True, an event is moved to the NEXT trading day (treated as released after the close).
AFTER_CLOSE = {"OFAC": False, "EU": False}

# --------------------------------------------------------------------------
# Which sanctions events count as relevant
# --------------------------------------------------------------------------
RELEVANT_PROGRAMS = ["Russia", "Belarus"]  # add "Iran", "Venezuela", ... for other periods
RELEVANT_CATEGORY_SLUGS = {"sanctions-list-updates", "general-licenses", "regulations-and-guidance"}

PROGRAM_NAMES = ["Russia", "Belarus", "Iran", "Venezuela", "North Korea", "Cuba", "Syria", "China",
                 "Counter Terrorism", "Counter Narcotics"]
# Program tags found inside OFAC SDN entries, e.g. [RUSSIA-EO14024], [IRAN-EO13902], [DPRK3]
TAG_PREFIX_TO_PROGRAM = {"RUSSIA": "Russia", "UKRAINE": "Russia", "BELARUS": "Belarus", "IRAN": "Iran",
                         "VENEZUELA": "Venezuela", "DPRK": "North Korea", "CUBA": "Cuba", "SYRIA": "Syria"}

# Keywords ending in * are prefix matches; others are whole-word matches.
SECTOR_KEYWORDS = {
    "energy": ["oil", "gas", "petroleum", "lng", "energy", "refiner*", "crude", "tanker*", "shadow fleet",
               "lukoil", "rosneft", "gazprom", "coal", "pipeline*"],
    "defence": ["defense", "defence", "military", "arms", "weapon*", "missile*", "drone*", "uav*", "munition*"],
    "finance": ["bank*", "swift", "central bank", "financial", "credit", "securities"],
    "grain": ["wheat", "grain*", "agricultur*", "fertili*"],
    "metals": ["steel", "iron", "nickel", "aluminum", "aluminium"],
}

# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
LAGS = 5
HORIZONS = [1, 5]       # next-day and next-week targets
TRAIN_FRAC = 0.7        # time-based split: first 70% of dates train, last 30% test
SENTIMENT_FILE = DATA_PROCESSED / "sentiment_daily.csv"   # columns: date, sentiment [, ticker]

# --------------------------------------------------------------------------
# Web scraping etiquette
# --------------------------------------------------------------------------
USER_AGENT = "UniversityResearchProject/0.1 (student project; contact: YOUR-EMAIL@example.com)"
REQUEST_DELAY_SECONDS = 1.0

# Optional Council of the EU pages that list press releases (e.g. a sanctions timeline page).
# Paste URLs here and run with --scrape-eu. Left empty on purpose: check the URL in your browser first.
COUNCIL_PAGES: list[str] = []
