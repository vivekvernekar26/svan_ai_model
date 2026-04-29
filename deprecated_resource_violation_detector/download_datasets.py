"""
Real-World Dataset Downloader
==============================
Downloads publicly available datasets for each resource type.

⚡ POWER  : UCI Individual Household Electric Power Consumption
            2,075,259 readings · 4 years · ~130 MB compressed
            Source: archive.ics.uci.edu (no login required)

💧 WATER  : BATADAL Water Distribution System SCADA Dataset
            Sensor readings from C-Town water network (labeled normal/attack)
            Source: batadal.net + GitHub researcher mirrors

🏥 MEDICAL: OpenFDA Drug Event Count API
            Daily drug-event report counts as consumption-rate proxy
            Source: api.fda.gov (no auth required)

🍱 FOOD   : World Bank Food Security Indicators
            Per-capita food supply data across 200+ countries (2010–2023)
            Source: api.worldbank.org (no auth required)
"""

import io
import json
import zipfile
from pathlib import Path

import numpy as np
import requests
from tqdm import tqdm

DATASETS_DIR = Path(__file__).parent / "datasets"
DATASETS_DIR.mkdir(exist_ok=True)

TIMEOUT = 90   # seconds per request
CHUNK   = 65536  # 64 KB chunks

COLORS = {
    "GREEN":  "\033[92m",
    "YELLOW": "\033[93m",
    "RED":    "\033[91m",
    "CYAN":   "\033[96m",
    "RESET":  "\033[0m",
}


# ─────────────────────────────────────────────────────────────────────
# UTILITY
# ─────────────────────────────────────────────────────────────────────

def _get(url: str, dest: Path, label: str) -> bool:
    """
    Stream-download url → dest with a progress bar.
    Returns True on success (file exists and is non-trivial).
    """
    try:
        r = requests.get(
            url, stream=True, timeout=TIMEOUT,
            headers={"User-Agent": "SvanViolationDetector/1.0"}
        )
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))

        with open(dest, "wb") as fh, tqdm(
            desc=f"    {label}", total=total,
            unit="B", unit_scale=True, unit_divisor=1024, ncols=72
        ) as bar:
            for chunk in r.iter_content(chunk_size=CHUNK):
                fh.write(chunk)
                bar.update(len(chunk))

        ok = dest.exists() and dest.stat().st_size > 500
        if not ok:
            dest.unlink(missing_ok=True)
        return ok

    except Exception as exc:
        print(f"    {COLORS['YELLOW']}⚠  {exc}{COLORS['RESET']}")
        dest.unlink(missing_ok=True)
        return False


# ─────────────────────────────────────────────────────────────────────
# ⚡  POWER — UCI Household Electric Power Consumption
# ─────────────────────────────────────────────────────────────────────

def download_power() -> str | None:
    """
    UCI ML Repository — Individual Household Electric Power Consumption.
    ~2.07 M minute-level readings (Dec 2006 – Nov 2010).
    Columns include: Global_active_power (kW), voltage, sub-metering.
    Perfect for learning normal household consumption patterns.
    """
    out = DATASETS_DIR / "household_power_consumption.txt"
    if out.exists() and out.stat().st_size > 1_000_000:
        mb = out.stat().st_size // 1_048_576
        print(f"    {COLORS['GREEN']}✔ Already cached ({mb} MB){COLORS['RESET']}")
        return str(out)

    urls = [
        "https://archive.ics.uci.edu/ml/machine-learning-databases/00235/household_power_consumption.zip",
        "https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip",
    ]
    tmp = DATASETS_DIR / "_power_tmp.zip"
    for url in urls:
        print(f"    Trying: {url[:72]}...")
        if _get(url, tmp, "UCI Power"):
            try:
                with zipfile.ZipFile(tmp) as z:
                    z.extractall(DATASETS_DIR)
                tmp.unlink(missing_ok=True)
                if out.exists():
                    mb = out.stat().st_size // 1_048_576
                    print(f"    {COLORS['GREEN']}✔ Extracted ({mb} MB){COLORS['RESET']}")
                    return str(out)
            except Exception as exc:
                print(f"    {COLORS['YELLOW']}⚠  Extraction error: {exc}{COLORS['RESET']}")
    tmp.unlink(missing_ok=True)
    return None


# ─────────────────────────────────────────────────────────────────────
# 💧  WATER — BATADAL Water Network SCADA
# ─────────────────────────────────────────────────────────────────────

def download_water() -> str | None:
    """
    BATADAL (BATtle of the Attack Detection ALgorithms) dataset.
    Training Dataset 1 = pure normal operation (no attacks).
    Contains: pump flow rates (L/s), tank levels, junction pressures.
    Labeled with ATT_FLAG (0=normal, 1=attack).
    """
    out = DATASETS_DIR / "batadal_water.csv"
    if out.exists() and out.stat().st_size > 10_000:
        print(f"    {COLORS['GREEN']}✔ Already cached{COLORS['RESET']}")
        return str(out)

    # Try official site first, then multiple GitHub research mirrors
    mirrors = [
        "http://www.batadal.net/data/BATADAL_training_dataset1.csv",
        "https://raw.githubusercontent.com/scy-phy/BATADAL/master/data/BATADAL_training_dataset1.csv",
        "https://raw.githubusercontent.com/scy-phy/BATADAL/main/data/BATADAL_training_dataset1.csv",
        "https://raw.githubusercontent.com/KIOS-Research/BattLeDIM/master/Training%20Dataset/BATADAL_training_dataset1.csv",
        "https://raw.githubusercontent.com/ArthurMangussi/BATADAL-Dataset/main/BATADAL_training_dataset1.csv",
        "https://raw.githubusercontent.com/cai-jianfeng/BATADAL/main/data/BATADAL_training_dataset1.csv",
    ]
    for url in mirrors:
        print(f"    Trying: {url[:72]}...")
        if _get(url, out, "BATADAL Water"):
            kb = out.stat().st_size // 1024
            print(f"    {COLORS['GREEN']}✔ Downloaded ({kb} KB){COLORS['RESET']}")
            return str(out)

    print(f"    {COLORS['YELLOW']}⚠  All BATADAL mirrors unavailable "
          f"— will use EPA/AWWA calibrated fallback{COLORS['RESET']}")
    return None


# ─────────────────────────────────────────────────────────────────────
# 🏥  MEDICAL — OpenFDA Drug Event API
# ─────────────────────────────────────────────────────────────────────

def download_medical() -> str | None:
    """
    OpenFDA Drug Event count API (no authentication required).
    Returns daily counts of drug adverse event reports 2019–2023.
    Used as a temporal consumption-rate proxy for medical supply usage.
    The raw counts are scaled to distribution-node units during training.
    """
    out = DATASETS_DIR / "medical_openfda.json"
    if out.exists() and out.stat().st_size > 500:
        print(f"    {COLORS['GREEN']}✔ Already cached{COLORS['RESET']}")
        return str(out)

    print("    Querying OpenFDA drug event API (free, no auth)...")
    endpoints = [
        # Daily event counts per date — largest temporal spread available
        "https://api.fda.gov/drug/event.json?count=receivedate&search=receivedate:[20190101+TO+20231231]",
        "https://api.fda.gov/drug/event.json?count=receivedate&search=receivedate:[20150101+TO+20231231]",
        "https://api.fda.gov/drug/event.json?count=receivedate",
    ]
    for url in endpoints:
        try:
            r = requests.get(url, timeout=30)
            r.raise_for_status()
            data    = r.json()
            results = data.get("results", [])
            if len(results) >= 10:
                out.write_text(json.dumps(results, indent=2))
                print(f"    {COLORS['GREEN']}✔ {len(results)} daily event-count records{COLORS['RESET']}")
                return str(out)
        except Exception as exc:
            print(f"    {COLORS['YELLOW']}⚠  {exc}{COLORS['RESET']}")

    print(f"    {COLORS['YELLOW']}⚠  OpenFDA unavailable "
          f"— will use WHO/USAID calibrated fallback{COLORS['RESET']}")
    return None


# ─────────────────────────────────────────────────────────────────────
# 🍱  FOOD — World Bank Food Security Indicators
# ─────────────────────────────────────────────────────────────────────

def download_food() -> str | None:
    """
    World Bank Open Data API (no authentication required).
    Indicator SN.ITK.DPTH: Depth of food deficit (kcal/person/day).
    Over 200 countries, 2010–2023.
    Used to calibrate realistic food supply distribution variability.
    """
    out = DATASETS_DIR / "food_worldbank.json"
    if out.exists() and out.stat().st_size > 500:
        print(f"    {COLORS['GREEN']}✔ Already cached{COLORS['RESET']}")
        return str(out)

    print("    Querying World Bank food security API (free, no auth)...")
    endpoints = [
        # Food deficit depth (kcal/person/day) — 2010–2023 all countries
        "https://api.worldbank.org/v2/country/all/indicator/SN.ITK.DPTH?format=json&per_page=2000&date=2010:2023",
        # Food production index as fallback
        "https://api.worldbank.org/v2/country/all/indicator/AG.PRD.FOOD.XD?format=json&per_page=2000&date=2010:2023",
        # Cereal supply per capita
        "https://api.worldbank.org/v2/country/all/indicator/AG.PRD.CREL.MT?format=json&per_page=2000&date=2010:2023",
    ]
    for url in endpoints:
        try:
            r = requests.get(url, timeout=30)
            r.raise_for_status()
            data = r.json()
            if not (isinstance(data, list) and len(data) > 1):
                continue
            records = [
                {"country": x["country"]["value"],
                 "year":    x["date"],
                 "value":   x["value"]}
                for x in data[1]
                if x.get("value") is not None
            ]
            if len(records) >= 20:
                out.write_text(json.dumps(records, indent=2))
                print(f"    {COLORS['GREEN']}✔ {len(records)} country-year food supply records{COLORS['RESET']}")
                return str(out)
        except Exception as exc:
            print(f"    {COLORS['YELLOW']}⚠  {exc}{COLORS['RESET']}")

    print(f"    {COLORS['YELLOW']}⚠  World Bank API unavailable "
          f"— will use WFP/USDA calibrated fallback{COLORS['RESET']}")
    return None


# ─────────────────────────────────────────────────────────────────────
# ORCHESTRATOR
# ─────────────────────────────────────────────────────────────────────

def download_all() -> dict:
    print("\n" + "═" * 62)
    print("  📡  DOWNLOADING REAL-WORLD TRAINING DATASETS")
    print("═" * 62)

    steps = [
        ("power",   "⚡  Power   — UCI Household Electric Power Consumption",  download_power),
        ("water",   "💧  Water   — BATADAL Water Network SCADA Sensor Data",   download_water),
        ("medical", "🏥  Medical — OpenFDA Drug Consumption API",              download_medical),
        ("food",    "🍱  Food    — World Bank / FAO Food Security Indicators", download_food),
    ]

    results = {}
    for i, (key, label, fn) in enumerate(steps, 1):
        print(f"\n[{i}/{len(steps)}] {label}")
        results[key] = fn()

    print("\n" + "─" * 62)
    print("  Download Summary:")
    icons = {"power": "⚡", "water": "💧", "medical": "🏥", "food": "🍱"}
    for k, v in results.items():
        if v:
            status = f"{COLORS['GREEN']}✔  {Path(v).name}{COLORS['RESET']}"
        else:
            status = f"{COLORS['YELLOW']}⚠  Unavailable — statistics-calibrated fallback will apply{COLORS['RESET']}"
        print(f"    {icons[k]} {k.upper():<10}: {status}")
    print("─" * 62)
    return results


if __name__ == "__main__":
    download_all()
