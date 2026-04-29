"""
Power Model Training Pipeline
=============================
Downloads the UCI Household Electric Power Consumption dataset and trains
a 1D IsolationForest to establish a baseline of normal power distribution.
"""

import os
import json
import zipfile
import warnings
from pathlib import Path
import urllib.request

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler

warnings.filterwarnings("ignore")

DATASETS_DIR = Path(__file__).parent / "datasets"
MODELS_DIR   = Path(__file__).parent / "models"
DATASETS_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

COLORS = {
    "GREEN":  "\033[92m",
    "YELLOW": "\033[93m",
    "RED":    "\033[91m",
    "CYAN":   "\033[96m",
    "BOLD":   "\033[1m",
    "RESET":  "\033[0m",
}

DOMAIN = {
    "power": {
        "source":         "US EIA RECS 2023 / UCI Household Dataset",
        "unit":           "kW",
        "normal_mean":    1.247,
        "normal_std":     0.891,
        "max_authorized": 5.0,
        "icon":           "⚡",
    }
}

def download_uci_power():
    target = DATASETS_DIR / "household_power_consumption.txt"
    if target.exists() and target.stat().st_size > 1_000_000:
        return
    
    print(f"    {COLORS['CYAN']}Downloading UCI Power Dataset (20MB zip)...{COLORS['RESET']}")
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00235/household_power_consumption.zip"
    zip_path = DATASETS_DIR / "power.zip"
    
    urllib.request.urlretrieve(url, zip_path)
    print(f"    Extracting dataset...")
    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(DATASETS_DIR)
    os.remove(zip_path)


def load_power() -> tuple[np.ndarray, dict]:
    download_uci_power()
    
    path = DATASETS_DIR / "household_power_consumption.txt"
    dom  = DOMAIN["power"]

    sz = path.stat().st_size // 1_048_576
    print(f"    Reading UCI power dataset ({sz} MB)...")
    df = pd.read_csv(
        path, sep=";", na_values=["?"], low_memory=False,
        usecols=["Global_active_power"]
    )
    vals = df["Global_active_power"].dropna().astype(float).values
    vals = vals[(vals > 0) & (vals <= np.percentile(vals, 99.5))]
    
    stats = {
        "mean":           float(np.mean(vals)),
        "std":            float(np.std(vals)),
        "median":         float(np.median(vals)),
        "p95":            float(np.percentile(vals, 95)),
        "max_authorized": dom["max_authorized"],
        "n_samples":      int(len(vals)),
        "source":         "UCI Individual Household Power Consumption (real data)",
        "unit":           dom["unit"],
    }
    
    print(f"    {COLORS['GREEN']}✔ {len(vals):,} real readings  "
          f"mean={stats['mean']:.3f} kW{COLORS['RESET']}")
    return vals.reshape(-1, 1), stats


def train_power():
    print("═" * 62)
    print("  🤖  TRAINING POWER VIOLATION DETECTION MODEL")
    print("═" * 62)

    resource = "power"
    data, stats = load_power()
    scaler = RobustScaler()
    X      = scaler.fit_transform(data)

    n_est = min(500, max(200, len(data) // 3000))
    max_s = min(len(X), 10_000)

    print(f"    Fitting IsolationForest ({n_est} trees, "
          f"{len(data):,} samples, max_samples={max_s:,})...")
    model = IsolationForest(
        n_estimators=n_est,
        contamination=0.04,
        max_samples=max_s,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X)

    joblib.dump(model,  MODELS_DIR / f"{resource}_model.pkl",  compress=3)
    joblib.dump(scaler, MODELS_DIR / f"{resource}_scaler.pkl", compress=3)
    (MODELS_DIR / f"{resource}_stats.json").write_text(json.dumps(stats, indent=2))

    s_norm = model.decision_function(scaler.transform([[stats["mean"]]]))[0]
    s_ext  = model.decision_function(scaler.transform([[stats["mean"] * 3.5]]))[0]
    sep_ok = s_ext < s_norm
    sep_tag = f"{COLORS['GREEN']}✔ Good separation{COLORS['RESET']}" if sep_ok \
              else f"{COLORS['YELLOW']}⚠ Weak separation{COLORS['RESET']}"

    print(f"    {COLORS['GREEN']}✔ Model saved  ({n_est} trees){COLORS['RESET']}")
    print(f"    Validation: normal={s_norm:+.3f} | anomaly={s_ext:+.3f}  {sep_tag}")
    print(f"  {COLORS['GREEN']}Power model ready.{COLORS['RESET']}")

if __name__ == "__main__":
    train_power()
