"""
╔══════════════════════════════════════════════════════════════╗
║       RESOURCE VIOLATION DETECTION SYSTEM  v2.0             ║
║  Universal anomaly detection for community resource supply   ║
║                                                              ║
║  Detects:                                                    ║
║  💧 Water  — illegal motor tapping, excess extraction        ║
║  ⚡ Power  — unauthorized consumption, illegal connections   ║
║  🏥 Medical— unauthorized bulk withdrawal, quota breach      ║
║  🍱 Food   — unauthorized collection, quota violations       ║
║                                                              ║
║  Engine: Isolation Forest + Flow Imbalance + Z-Score + Spike ║
║  Data  : UCI Power · BATADAL Water · OpenFDA · World Bank   ║
╚══════════════════════════════════════════════════════════════╝
"""

import json
import warnings
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler, StandardScaler

warnings.filterwarnings("ignore")

MODELS_DIR = Path(__file__).parent / "models"


# ─────────────────────────────────────────────────────────────────
# RESOURCE CONFIGURATION
# Each resource has its own normal operating parameters
# ─────────────────────────────────────────────────────────────────
RESOURCE_CONFIG = {
    "water": {
        "unit":                 "L/min",
        "baseline_mean":        30.0,       # Normal flow rate
        "baseline_std":         7.0,
        "max_authorized":       50.0,       # Maximum allowed per node
        "icon":                 "💧",
        "description":          "Water Flow Rate",
        "violation_examples": {
            "imbalance":  "Illegal motor attached — destination draws more than source supplies",
            "spike":      "Sudden pump activation — unauthorized extraction burst",
            "sustained":  "Sustained overconsumption — unauthorized tap/connection"
        }
    },
    "power": {
        "unit":                 "kW",
        "baseline_mean":        2.5,
        "baseline_std":         0.8,
        "max_authorized":       5.0,
        "icon":                 "⚡",
        "description":          "Power Consumption",
        "violation_examples": {
            "imbalance":  "Meter bypass detected — consumption exceeds metered supply",
            "spike":      "Sudden load spike — unauthorized high-power appliance",
            "sustained":  "Sustained high load — illegal connection suspected"
        }
    },
    "medical": {
        "unit":                 "units/day",
        "baseline_mean":        5.0,
        "baseline_std":         1.5,
        "max_authorized":       10.0,
        "icon":                 "🏥",
        "description":          "Medical Supply Usage",
        "violation_examples": {
            "imbalance":  "Supply depletion rate exceeds prescription/dispensing records",
            "spike":      "Sudden bulk withdrawal — unauthorized stockpiling",
            "sustained":  "Sustained overuse — unauthorized access to medical stores"
        }
    },
    "food": {
        "unit":                 "kg/day",
        "baseline_mean":        10.0,
        "baseline_std":         3.0,
        "max_authorized":       20.0,
        "icon":                 "🍱",
        "description":          "Food Supply Distribution",
        "violation_examples": {
            "imbalance":  "Distribution exceeds allocated quota for household count",
            "spike":      "Sudden demand spike — unauthorized bulk collection",
            "sustained":  "Sustained overconsumption — quota violation in progress"
        }
    }
}

COLORS = {
    "RED":      "\033[91m",
    "YELLOW":   "\033[93m",
    "GREEN":    "\033[92m",
    "BLUE":     "\033[94m",
    "CYAN":     "\033[96m",
    "MAGENTA":  "\033[95m",
    "BOLD":     "\033[1m",
    "DIM":      "\033[2m",
    "RESET":    "\033[0m"
}

SEVERITY = {
    # level: (color, icon, min_violation_ratio)
    "CRITICAL": ("RED",    "🚨", 2.5),
    "HIGH":     ("RED",    "🔴", 2.0),
    "MEDIUM":   ("YELLOW", "🟡", 1.5),
    "LOW":      ("YELLOW", "⚠️ ", 1.2),
    "SAFE":     ("GREEN",  "🟢", 0.0),
}


# ─────────────────────────────────────────────────────────────────
# CORE DETECTION ENGINE
# ─────────────────────────────────────────────────────────────────
class ResourceViolationDetector:
    """
    Universal resource violation detection model.

    One model architecture — four resource contexts.

    Detection signals (combined into a severity score):
    ┌─────────────────────────────────────────────────┐
    │ 1. Isolation Forest  — unsupervised outlier     │
    │ 2. Z-Score           — statistical deviation    │
    │ 3. Flow Imbalance    — source vs destination    │
    │ 4. Spike Detection   — sudden rate change       │
    │ 5. Limit Breach      — exceeds authorized quota │
    └─────────────────────────────────────────────────┘
    """

    def __init__(self):
        self.models   = {}                  # IsolationForest per resource
        self.scalers  = {}                  # Scaler per resource
        self.stats    = {}                  # Real training stats per resource
        self.history  = defaultdict(list)   # Reading log: "resource:node" → [values]
        self._load_or_train()

    # ── Model Loading / Training ──────────────────────────────────

    def _models_exist(self) -> bool:
        """Check if all pre-trained model files are present."""
        return all(
            (MODELS_DIR / f"{r}_model.pkl").exists() and
            (MODELS_DIR / f"{r}_scaler.pkl").exists()
            for r in RESOURCE_CONFIG
        )

    def _load_or_train(self):
        """
        Priority:
          1. Load pre-trained models from models/ (trained on real internet data)
          2. Fall back to fast synthetic training if models not yet built
        """
        if MODELS_DIR.exists() and self._models_exist():
            self._load_pretrained()
        else:
            print(f"  {COLORS['YELLOW']}ℹ  No pre-trained models found.{COLORS['RESET']}")
            print(f"  {COLORS['DIM']}  Run: python train_models.py   (downloads real data + trains){COLORS['RESET']}")
            print(f"  {COLORS['DIM']}  Using calibrated synthetic fallback for now...{COLORS['RESET']}\n")
            self._train_synthetic()

    def _load_pretrained(self):
        """Load IsolationForest models trained on real public datasets."""
        print(f"\n{COLORS['CYAN']}{COLORS['BOLD']}✔  Loading pre-trained models (real-world data)...{COLORS['RESET']}")
        for resource in RESOURCE_CONFIG:
            self.models[resource]  = joblib.load(MODELS_DIR / f"{resource}_model.pkl")
            self.scalers[resource] = joblib.load(MODELS_DIR / f"{resource}_scaler.pkl")

            stats_path = MODELS_DIR / f"{resource}_stats.json"
            if stats_path.exists():
                stats = json.loads(stats_path.read_text())
                self.stats[resource] = stats
                # Update RESOURCE_CONFIG with real statistics from training data
                RESOURCE_CONFIG[resource]["baseline_mean"]  = stats["mean"]
                RESOURCE_CONFIG[resource]["baseline_std"]   = stats["std"]
                RESOURCE_CONFIG[resource]["max_authorized"] = stats.get(
                    "max_authorized", RESOURCE_CONFIG[resource]["max_authorized"]
                )

            cfg  = RESOURCE_CONFIG[resource]
            src  = self.stats.get(resource, {}).get("source", "unknown")
            n    = self.stats.get(resource, {}).get("n_samples", "?")
            trees = self.models[resource].n_estimators
            print(f"  {cfg['icon']} {resource:<10}"
                  f" mean={cfg['baseline_mean']:.2f} {cfg['unit']}"
                  f" | {trees} trees | {n:,} training samples" if isinstance(n, int)
                  else f"  {cfg['icon']} {resource:<10}"
                       f" mean={cfg['baseline_mean']:.2f} {cfg['unit']}"
                       f" | {trees} trees")

        print(f"{COLORS['GREEN']}✔  All models loaded with real-world baselines.{COLORS['RESET']}\n")

    def _train_synthetic(self):
        """Fast fallback: train on calibrated synthetic data when no saved models exist."""
        print(f"\n{COLORS['CYAN']}{COLORS['BOLD']}⏳  Initializing models (synthetic baseline)...{COLORS['RESET']}")
        for resource in RESOURCE_CONFIG:
            cfg = RESOURCE_CONFIG[resource]
            rng = np.random.default_rng(seed=42)
            n   = 5000

            base     = rng.normal(cfg["baseline_mean"], cfg["baseline_std"], n)
            seasonal = np.sin(np.linspace(0, 6 * np.pi, n)) * cfg["baseline_std"] * 0.4
            noise    = rng.normal(0, cfg["baseline_std"] * 0.08, n)
            data     = np.clip(base + seasonal + noise, 0.05, cfg["max_authorized"]).reshape(-1, 1)

            scaler = RobustScaler()
            X      = scaler.fit_transform(data)
            model  = IsolationForest(n_estimators=300, contamination=0.04,
                                     max_samples="auto", random_state=42)
            model.fit(X)

            self.models[resource]  = model
            self.scalers[resource] = scaler

        resources_str = " | ".join(
            f"{RESOURCE_CONFIG[r]['icon']} {r}" for r in RESOURCE_CONFIG
        )
        print(f"{COLORS['GREEN']}✔  Models ready (synthetic): {resources_str}{COLORS['RESET']}\n")

    # ── Detection Signals ─────────────────────────────────────────

    def _if_anomaly_score(self, resource: str, value: float,
                          pressure_bar: float = None) -> float:
        """
        Isolation Forest anomaly score → [0.0 (normal) … 1.0 (anomalous)].
        Water model: 2D input [pressure_bar, flow_lpm] to capture
                     the pressure↔flow anti-correlation under motor tapping.
        Other models: 1D input [consumption_value].
        """
        stats    = self.stats.get(resource, {})
        features = stats.get("features", ["value"])

        if len(features) == 2 and pressure_bar is not None:
            # Water: use both pressure and flow
            X = np.array([[pressure_bar, value]])
        elif len(features) == 2:
            # Water model but no pressure given — use mean pressure as neutral
            p_mean = stats.get("pressure_mean",
                               RESOURCE_CONFIG[resource].get("baseline_mean", 3.0))
            X = np.array([[p_mean, value]])
        else:
            X = np.array([[value]])

        Xs    = self.scalers[resource].transform(X)
        raw   = self.models[resource].decision_function(Xs)[0]
        score = 1.0 / (1.0 + np.exp(raw * 3.5))   # sigmoid → [0,1]
        return float(score)

    def _z_score(self, resource: str, value: float) -> float:
        cfg = RESOURCE_CONFIG[resource]
        return abs(value - cfg["baseline_mean"]) / max(cfg["baseline_std"], 1e-9)

    def _flow_imbalance_ratio(self, source: float, destination: float) -> float:
        """
        ratio > 1.0  ⟹ destination consuming MORE than source supplies.
        This is the core water-motor / power-bypass signal.
        """
        if source is None or source <= 0:
            return None
        return destination / source

    def _spike_factor(self, resource: str, node: str, new_value: float) -> float:
        """
        Percentage increase relative to recent rolling average.
        Returns 0.0 if no enough history, positive fraction if spike.
        """
        key     = f"{resource}:{node}"
        history = self.history[key]
        if len(history) < 3:
            return 0.0
        recent_avg = float(np.mean(history[-6:]))
        if recent_avg <= 0:
            return 0.0
        change = (new_value - recent_avg) / recent_avg
        return max(0.0, change)

    # ── Severity Scoring ─────────────────────────────────────────

    def _compute_severity(self, resource: str, actual: float,
                          source: float, spike: float,
                          pressure_bar: float = None) -> dict:
        cfg          = RESOURCE_CONFIG[resource]
        if_score     = self._if_anomaly_score(resource, actual, pressure_bar)
        z            = self._z_score(resource, actual)
        imbalance    = self._flow_imbalance_ratio(source, actual)
        limit_ratio  = actual / max(cfg["max_authorized"], 1e-9)
        viol_ratio   = actual / max(cfg["baseline_mean"], 1e-9)

        # Extra water signal: pressure anomaly (low pressure with high flow = motor)
        pressure_signal = 0.0
        if pressure_bar is not None and resource == "water":
            p_mean = self.stats.get(resource, {}).get("pressure_mean",
                                    cfg.get("baseline_mean", 3.0))
            p_std  = self.stats.get(resource, {}).get("pressure_std", 0.5)
            # Pressure Z-score (how far below mean — low pressure = violation signal)
            p_z    = (p_mean - pressure_bar) / max(p_std, 0.01)
            pressure_signal = min(max(0.0, p_z / 3.0), 1.0)

        # Weighted signal combination → [0, 1]
        signals = {}
        signals["isolation_forest"] = if_score
        signals["z_score"]          = min(z / 4.0, 1.0)
        signals["limit_breach"]     = min(max(0, limit_ratio - 0.75) * 4, 1.0)
        signals["spike"]            = min(spike, 1.0)

        if pressure_signal > 0:
            signals["pressure_drop"] = pressure_signal

        if imbalance is not None:
            signals["flow_imbalance"] = min(max(0.0, imbalance - 1.0) * 2.0, 1.0)
            if pressure_signal > 0:
                weights = dict(isolation_forest=0.25, z_score=0.15,
                               limit_breach=0.15, spike=0.10,
                               flow_imbalance=0.20, pressure_drop=0.15)
            else:
                weights = dict(isolation_forest=0.25, z_score=0.20,
                               limit_breach=0.20, spike=0.15, flow_imbalance=0.20)
        else:
            if pressure_signal > 0:
                weights = dict(isolation_forest=0.30, z_score=0.20,
                               limit_breach=0.20, spike=0.15, pressure_drop=0.15)
            else:
                weights = dict(isolation_forest=0.30, z_score=0.25,
                               limit_breach=0.25, spike=0.20)

        combined = sum(signals[k] * weights[k] for k in weights)

        # Map violation_ratio to severity level
        severity = "SAFE"
        for level, (_, _, threshold) in SEVERITY.items():
            if level == "SAFE":
                continue
            # Override: very high IF score + z-score also counts
            if_override = if_score > 0.72 and z > 2.3
            if viol_ratio >= threshold or if_override:
                severity = level
                break

        return {
            "severity":       severity,
            "combined_score": combined,
            "signals":        signals,
            "viol_ratio":     viol_ratio,
            "z_score":        z,
            "if_score":       if_score,
            "imbalance":      imbalance,
            "spike":          spike
        }

    # ── Violation Typing ─────────────────────────────────────────

    def _classify_violation(self, resource: str, analysis: dict) -> str:
        imbalance = analysis["imbalance"]
        spike     = analysis["spike"]
        cfg       = RESOURCE_CONFIG[resource]
        examples  = cfg["violation_examples"]

        if imbalance is not None and imbalance > 1.25:
            return examples["imbalance"]
        elif spike > 0.40:
            return examples["spike"]
        else:
            return examples["sustained"]

    def _get_action(self, severity: str, resource: str) -> str:
        actions = {
            "CRITICAL": f"DISPATCH field team to {resource} node IMMEDIATELY",
            "HIGH":     f"ALERT supervisor — log violation and schedule urgent inspection",
            "MEDIUM":   f"INCREASE monitoring frequency for this {resource} node",
            "LOW":      f"FLAG for next scheduled inspection"
        }
        return actions.get(severity, "No immediate action required")

    # ── Public API ───────────────────────────────────────────────

    def analyze(self, resource: str, node_id: str,
                actual_value: float, source_value: float = None,
                authorized_limit: float = None,
                pressure_bar: float = None) -> dict:
        """
        Analyze a resource reading for violations.

        Args:
            resource        : 'water' | 'power' | 'medical' | 'food'
            node_id         : Node/meter identifier (e.g. 'PIPE-A1')
            actual_value    : Measured consumption or flow at node
            source_value    : Flow at source point (for imbalance detection)
            authorized_limit: Override default authorized cap

        Returns:
            dict with severity, signals, and verdict
        """
        if resource not in RESOURCE_CONFIG:
            print(f"{COLORS['RED']}❌ Unknown resource '{resource}'. "
                  f"Choose from: {list(RESOURCE_CONFIG.keys())}{COLORS['RESET']}")
            return {}

        cfg = RESOURCE_CONFIG[resource]
        if authorized_limit:
            cfg = dict(cfg)
            cfg["max_authorized"] = authorized_limit

        # Spike detection (before appending to history)
        spike = self._spike_factor(resource, node_id, actual_value)

        # Store reading
        self.history[f"{resource}:{node_id}"].append(actual_value)

        # Analyze
        analysis = self._compute_severity(resource, actual_value, source_value, spike, pressure_bar)
        severity = analysis["severity"]
        sev_color, sev_icon, _ = SEVERITY[severity]
        color = COLORS[sev_color]

        # ── Report ──────────────────────────────────────────────────

        width = 62
        print("\n" + "═" * width)
        print(f"  {cfg['icon']}  {cfg['description'].upper()}  —  VIOLATION ANALYSIS")
        print("═" * width)
        print(f"  Node      : {node_id}")
        print(f"  Resource  : {resource.upper()}")
        print(f"  Timestamp : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print()

        # ── Readings ────────────────────────────────────────────────
        print(f"--- 📊  Readings ---")
        print(f"  {'Actual Consumption':<25} {actual_value:.2f} {cfg['unit']}")
        if pressure_bar is not None and resource == "water":
            p_mean = self.stats.get('water', {}).get('pressure_mean', 3.0)
            p_std  = self.stats.get('water', {}).get('pressure_std', 0.5)
            p_color = COLORS["RED"] if pressure_bar < p_mean - 2.5*p_std else COLORS["GREEN"]
            print(f"  {'Node Pressure':<25} {p_color}{pressure_bar:.2f} bar{COLORS['RESET']} "
                  f"{COLORS['DIM']}(normal: ~{p_mean:.1f} bar){COLORS['RESET']}")

        if source_value is not None:
            imb = analysis["imbalance"]
            imb_color = COLORS["RED"] if imb > 1.15 else COLORS["GREEN"]
            print(f"  {'Source Supply':<25} {source_value:.2f} {cfg['unit']}")
            print(f"  {'Flow Imbalance Ratio':<25} "
                  f"{imb_color}{imb:.2f}x "
                  f"{'⚠ EXCESS DRAW' if imb > 1.15 else '✔ BALANCED'}{COLORS['RESET']}")
        print(f"  {'Authorized Limit':<25} {cfg['max_authorized']:.2f} {cfg['unit']}")
        print(f"  {'Normal Baseline':<25} "
              f"{cfg['baseline_mean']:.2f} ± {cfg['baseline_std']:.2f} {cfg['unit']}")

        # ── Signals ─────────────────────────────────────────────────
        print(f"\n--- 🔬  Detection Signals ---")

        def bar(score: float, maxv: float = 1.0, width: int = 28) -> str:
            pct = min(score / maxv, 1.0)
            filled = int(pct * width)
            return "█" * filled + "░" * (width - filled)

        sig = analysis["signals"]
        z   = analysis["z_score"]
        ifs = analysis["if_score"]

        if_col  = COLORS["RED"]    if ifs > 0.65 else COLORS["YELLOW"] if ifs > 0.40 else COLORS["GREEN"]
        z_col   = COLORS["RED"]    if z   > 3.0  else COLORS["YELLOW"] if z   > 2.0  else COLORS["GREEN"]
        vr_col  = COLORS["RED"]    if analysis["viol_ratio"] > 2.0 else \
                  COLORS["YELLOW"] if analysis["viol_ratio"] > 1.5 else COLORS["GREEN"]
        sp_col  = COLORS["RED"]    if spike > 0.5 else COLORS["YELLOW"] if spike > 0.3 else COLORS["GREEN"]

        print(f"  {if_col}Anomaly Score (IF)    {bar(ifs)}  {ifs*100:5.1f}%{COLORS['RESET']}")
        print(f"  {z_col}Z-Score Deviation     {bar(z, 5.0)}  {z:5.2f}σ{COLORS['RESET']}")
        print(f"  {vr_col}Violation Ratio       {bar(analysis['viol_ratio'], 3.0)}  {analysis['viol_ratio']:5.2f}x{COLORS['RESET']}")

        if spike > 0.01:
            print(f"  {sp_col}Spike Rate Change     {bar(spike, 1.5)}  +{spike*100:4.1f}%{COLORS['RESET']}")

        if "flow_imbalance" in sig:
            imb_v = sig["flow_imbalance"]
            imb_c = COLORS["RED"] if imb_v > 0.5 else COLORS["YELLOW"] if imb_v > 0.2 else COLORS["GREEN"]
            print(f"  {imb_c}Flow Imbalance Signal  {bar(imb_v)}  {imb_v:5.2f}{COLORS['RESET']}")

        # ── Verdict ─────────────────────────────────────────────────
        print(f"\n--- ⚖️   Violation Verdict ---")

        if severity == "SAFE":
            print(f"{COLORS['GREEN']}{sev_icon} SAFE — Normal {resource} consumption within authorized limits{COLORS['RESET']}")
            print(f"{COLORS['DIM']}   Violation ratio {analysis['viol_ratio']:.2f}x | "
                  f"IF anomaly {ifs*100:.1f}% | Z-score {z:.2f}σ{COLORS['RESET']}")
        else:
            vtype = self._classify_violation(resource, analysis)
            action = self._get_action(severity, resource)
            print(f"{color}{sev_icon} {severity} VIOLATION DETECTED{COLORS['RESET']}")
            print(f"{color}   Type   : {vtype}{COLORS['RESET']}")
            print(f"{color}   Stats  : {actual_value:.2f} {cfg['unit']} actual | "
                  f"{analysis['viol_ratio']:.2f}x baseline | {z:.2f}σ deviation{COLORS['RESET']}")
            print(f"{color}   Action : {action}{COLORS['RESET']}")

        print("═" * width)

        return analysis


# ─────────────────────────────────────────────────────────────────
# INTERACTIVE CLI
# ─────────────────────────────────────────────────────────────────

def print_header(detector: "ResourceViolationDetector" = None):
    print("\n" + "═" * 62)
    print("  🛡️   SVAN — RESOURCE VIOLATION DETECTION SYSTEM  v2.0")
    print("  💧 Water  ⚡ Power  🏥 Medical  🍱 Food Supply")
    print("═" * 62)
    if detector and detector.stats:
        first = next(iter(detector.stats.values()), {})
        src   = first.get("source", "synthetic")
        tag   = "real-world data" if "real data" in src else "calibrated synthetic"
        print(f"  {COLORS['GREEN']}✔ Training data: {tag}{COLORS['RESET']}")
    print(f"  {COLORS['DIM']}Engine: Isolation Forest + Flow Imbalance + Z-Score + Spike{COLORS['RESET']}")
    print("  Enter 'train' to retrain with latest data. '0' to quit.\n")


def get_float(prompt: str, default: float = None) -> float | None:
    while True:
        raw = input(prompt).strip()
        if not raw and default is not None:
            return default
        if not raw:
            return None
        try:
            return float(raw)
        except ValueError:
            print(f"  {COLORS['RED']}⚠ Please enter a valid number.{COLORS['RESET']}")


def interactive_mode(detector: ResourceViolationDetector):
    print_header(detector)
    RESOURCES = list(RESOURCE_CONFIG.keys())

    while True:
        print(f"\n{COLORS['CYAN']}{COLORS['BOLD']}What would you like to do?{COLORS['RESET']}")
        print(f"  {COLORS['BOLD']}[1]{COLORS['RESET']} Enter a single resource reading")
        print(f"  {COLORS['BOLD']}[2]{COLORS['RESET']} Run demo scenarios (all resources)")
        print(f"  {COLORS['BOLD']}[0]{COLORS['RESET']} Exit")

        choice = input(f"\n{COLORS['BOLD']}Option: {COLORS['RESET']}").strip().lower()

        if choice in {"0", "exit", "quit"}:
            print(f"\n{COLORS['GREEN']}👋 Exiting. Stay vigilant!{COLORS['RESET']}\n")
            break

        elif choice == "train":
            print(f"\n{COLORS['CYAN']}Launching training pipeline...{COLORS['RESET']}")
            try:
                from download_datasets import download_all
                from train_models import train_all
                download_all()
                train_all()
                print(f"\n{COLORS['GREEN']}✔ Reloading models...{COLORS['RESET']}")
                detector._load_pretrained()
                print_header(detector)
            except Exception as exc:
                print(f"{COLORS['RED']}⚠ Training error: {exc}{COLORS['RESET']}")
            continue

        # ── Option 1: Single Reading ──────────────────────────────
        elif choice == "1":
            print(f"\n{COLORS['CYAN']}--- Single Reading Analysis ---{COLORS['RESET']}")
            print(f"  Resources: {' | '.join(RESOURCES)}")

            resource = input("  Resource type: ").strip().lower()
            if resource not in RESOURCES:
                print(f"  {COLORS['RED']}Unknown resource. Choose from: {RESOURCES}{COLORS['RESET']}")
                continue

            cfg      = RESOURCE_CONFIG[resource]
            node_id  = input(f"  Node ID (e.g. PIPE-A1) [default: NODE-01]: ").strip() or "NODE-01"

            print(f"\n  {COLORS['DIM']}Normal range: "
                  f"{cfg['baseline_mean']:.1f} ± {cfg['baseline_std']:.1f} {cfg['unit']} | "
                  f"Max authorized: {cfg['max_authorized']:.1f} {cfg['unit']}{COLORS['RESET']}")

            actual = get_float(f"  Actual {cfg['description']} ({cfg['unit']}): ")
            if actual is None:
                print(f"  {COLORS['RED']}Actual value required.{COLORS['RESET']}")
                continue

            print(f"  {COLORS['DIM']}(Optional) Source value helps detect flow imbalance (e.g. motor tapping).{COLORS['RESET']}")
            source = get_float(f"  Source supply value ({cfg['unit']}) [Enter to skip]: ")

            auth = get_float(
                f"  Authorized limit ({cfg['unit']}) [Enter for default {cfg['max_authorized']}]: ",
                default=cfg["max_authorized"]
            )

            pressure = None
            if resource == "water":
                print(f"  {COLORS['DIM']}(Water only: Pressure helps detect motor suction anomalies).{COLORS['RESET']}")
                pressure = get_float(f"  Node pressure (bar) [Enter to skip]: ")

            detector.analyze(resource, node_id, actual, source, auth, pressure_bar=pressure)

        # ── Option 2: Demo Scenarios ──────────────────────────────
        elif choice == "2":
            print(f"\n{COLORS['MAGENTA']}{COLORS['BOLD']}Running demonstration scenarios...{COLORS['RESET']}")

            scenarios = [
                # (resource, node, actual, source, pressure, label)
                ("water",   "PIPE-A1",     85.5,  31.0, 1.2, "Motor tapping   — high extraction, low source, huge pressure drop"),
                ("water",   "PIPE-B2",     28.5,  30.0, 3.1, "Normal flow     — balanced supply and draw, normal pressure"),
                ("power",   "METER-C3",    14.8,  None, None, "Illegal tapping — 5.9× baseline consumption"),
                ("power",   "METER-D4",     2.3,  None, None, "Normal usage    — within authorized range"),
                ("medical", "WARD-E5",     19.0,   8.0, None, "Bulk theft      — depletion >> dispensing records"),
                ("medical", "WARD-F6",      5.5,  None, None, "Normal usage    — within prescription limits"),
                ("food",    "DIST-G7",     38.0,  18.0, None, "Quota breach    — distribution >> household quota"),
                ("food",    "DIST-H8",     11.0,  None, None, "Normal supply   — within authorized quota"),
            ]

            for resource, node, actual, source, pressure, label in scenarios:
                cfg = RESOURCE_CONFIG[resource]
                print(f"\n  {COLORS['MAGENTA']}▶ Scenario: {label}{COLORS['RESET']}")
                input(f"    Press Enter to analyze {cfg['icon']} {resource.upper()} @ {node}...")
                detector.analyze(resource, node, actual, source, pressure_bar=pressure)

            print(f"\n{COLORS['CYAN']}Demo complete.{COLORS['RESET']}")

        else:
            print(f"  {COLORS['YELLOW']}Invalid option. Enter 1, 2, or 0.{COLORS['RESET']}")


# ─────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    detector = ResourceViolationDetector()
    interactive_mode(detector)
