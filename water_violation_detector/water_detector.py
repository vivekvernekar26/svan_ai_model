"""
Water Violation Detector
========================
Uses Isolation Forest (2D: pressure, flow) to detect anomalies in water networks.
"""

import json
from pathlib import Path
from datetime import datetime

import joblib
import numpy as np

# ─────────────────────────────────────────────────────────────────
# CONFIG / DOMAIN ASSUMPTIONS
# ─────────────────────────────────────────────────────────────────

WATER_CONFIG = {
    "description":    "Water Flow Rate",
    "unit":           "L/min",
    "baseline_mean":  28.4,
    "baseline_std":   9.1,
    "max_authorized": 60.0,
    "icon":           "💧",
    "violation_examples": {
        "imbalance": "Illegal motor attached — destination draws more than source supplies",
        "sustained": "Sustained overconsumption — unauthorized tap/connection",
        "spike":     "Sudden burst or emergency dump"
    }
}

COLORS = {
    "GREEN":   "\033[92m",
    "YELLOW":  "\033[93m",
    "RED":     "\033[91m",
    "MAGENTA": "\033[95m",
    "CYAN":    "\033[96m",
    "DIM":     "\033[2m",
    "BOLD":    "\033[1m",
    "RESET":   "\033[0m",
}

SEVERITY = {
    "CRITICAL": ("RED",    "🚨", 0.80),
    "HIGH":     ("RED",    "🔴", 0.60),
    "MEDIUM":   ("YELLOW", "🟡", 0.40),
    "LOW":      ("YELLOW", "🟠", 0.25),
    "SAFE":     ("GREEN",  "🟢", 0.00),
}


# ─────────────────────────────────────────────────────────────────
# WATER DETECTOR CLASS
# ─────────────────────────────────────────────────────────────────

class WaterViolationDetector:
    def __init__(self):
        self.model  = None
        self.scaler = None
        self.stats  = {}
        self.history = {} # e.g. "PIPE-A1": [val1, val2]
        self._load_pretrained()

    def _load_pretrained(self):
        models_dir = Path(__file__).parent / "models"
        
        m_path = models_dir / "water_model.pkl"
        s_path = models_dir / "water_scaler.pkl"
        t_path = models_dir / "water_stats.json"

        if m_path.exists() and s_path.exists():
            self.model  = joblib.load(m_path)
            self.scaler = joblib.load(s_path)
            if t_path.exists():
                self.stats = json.loads(t_path.read_text())
                WATER_CONFIG["baseline_mean"] = self.stats.get("mean", WATER_CONFIG["baseline_mean"])
                WATER_CONFIG["baseline_std"]  = self.stats.get("std", WATER_CONFIG["baseline_std"])
                WATER_CONFIG["max_authorized"]= self.stats.get("max_authorized", WATER_CONFIG["max_authorized"])

            trees = self.model.n_estimators
            n = self.stats.get("n_samples", "?")
            print(f"✔  Loaded pretrained Water model ({trees} trees, {n} samples).")
        else:
            print(f"{COLORS['YELLOW']}⚠ Pretrained models not found. Run train_water_model.py first.{COLORS['RESET']}")

    # ── Detection Signals ─────────────────────────────────────────

    def _if_anomaly_score(self, value: float, pressure_bar: float = None) -> float:
        if self.model is None:
            return 0.0

        features = self.stats.get("features", ["pressure_bar", "flow_lpm"])
        
        if len(features) == 2 and pressure_bar is not None:
            X = np.array([[pressure_bar, value]])
        elif len(features) == 2:
            p_mean = self.stats.get("pressure_mean", 3.0)
            X = np.array([[p_mean, value]])
        else:
            X = np.array([[value]])

        Xs    = self.scaler.transform(X)
        raw   = self.model.decision_function(Xs)[0]
        score = 1.0 / (1.0 + np.exp(raw * 3.5))
        return float(score)

    def _z_score(self, value: float) -> float:
        return abs(value - WATER_CONFIG["baseline_mean"]) / max(WATER_CONFIG["baseline_std"], 1e-9)

    def _flow_imbalance_ratio(self, source: float, destination: float) -> float:
        if source is None or source <= 0:
            return None
        return destination / source

    def _spike_factor(self, node: str, new_value: float) -> float:
        history = self.history.get(node, [])
        if len(history) < 3:
            return 0.0
        recent_avg = float(np.mean(history[-6:]))
        if recent_avg <= 0:
            return 0.0
        change = (new_value - recent_avg) / recent_avg
        return max(0.0, change)

    # ── Severity Scoring ─────────────────────────────────────────

    def _compute_severity(self, actual: float, source: float, spike: float, pressure_bar: float = None) -> dict:
        if_score     = self._if_anomaly_score(actual, pressure_bar)
        z            = self._z_score(actual)
        imbalance    = self._flow_imbalance_ratio(source, actual)
        limit_ratio  = actual / max(WATER_CONFIG["max_authorized"], 1e-9)
        viol_ratio   = actual / max(WATER_CONFIG["baseline_mean"], 1e-9)

        pressure_signal = 0.0
        if pressure_bar is not None:
            p_mean = self.stats.get("pressure_mean", 3.0)
            p_std  = self.stats.get("pressure_std", 0.5)
            p_z    = (p_mean - pressure_bar) / max(p_std, 0.01)
            pressure_signal = min(max(0.0, p_z / 3.0), 1.0)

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
                weights = dict(isolation_forest=0.25, z_score=0.15, limit_breach=0.15, spike=0.10, flow_imbalance=0.20, pressure_drop=0.15)
            else:
                weights = dict(isolation_forest=0.25, z_score=0.20, limit_breach=0.20, spike=0.15, flow_imbalance=0.20)
        else:
            if pressure_signal > 0:
                weights = dict(isolation_forest=0.30, z_score=0.20, limit_breach=0.20, spike=0.15, pressure_drop=0.15)
            else:
                weights = dict(isolation_forest=0.30, z_score=0.25, limit_breach=0.25, spike=0.20)

        combined = sum(signals[k] * weights[k] for k in weights)

        sev_label = "SAFE"
        for label, (_, _, threshold) in SEVERITY.items():
            if combined >= threshold:
                sev_label = label
                break

        return {
            "severity":       sev_label,
            "overall_score":  combined,
            "signals":        signals,
            "viol_ratio":     viol_ratio,
            "z_score":        z,
            "if_score":       if_score,
            "imbalance":      imbalance,
            "spike":          spike
        }

    # ── Violation Typing ─────────────────────────────────────────

    def _classify_violation(self, analysis: dict) -> str:
        imbalance = analysis["imbalance"]
        spike     = analysis["spike"]
        examples  = WATER_CONFIG["violation_examples"]

        if imbalance is not None and imbalance > 1.25:
            return examples["imbalance"]
        elif spike > 0.40:
            return examples["spike"]
        else:
            return examples["sustained"]

    def _get_action(self, severity: str) -> str:
        actions = {
            "CRITICAL": f"DISPATCH field team to water node IMMEDIATELY",
            "HIGH":     f"ALERT supervisor — log violation and schedule urgent inspection",
            "MEDIUM":   f"INCREASE monitoring frequency for this water node",
            "LOW":      f"FLAG for next scheduled inspection"
        }
        return actions.get(severity, "No immediate action required")

    # ── Public API ───────────────────────────────────────────────

    def analyze(self, node_id: str, actual_value: float, source_value: float = None, 
                authorized_limit: float = None, pressure_bar: float = None) -> dict:
        
        cfg = dict(WATER_CONFIG)
        if authorized_limit:
            cfg["max_authorized"] = authorized_limit

        if node_id not in self.history:
            self.history[node_id] = []
        spike = self._spike_factor(node_id, actual_value)
        self.history[node_id].append(actual_value)

        analysis = self._compute_severity(actual_value, source_value, spike, pressure_bar)
        severity = analysis["severity"]
        sev_color, sev_icon, _ = SEVERITY[severity]
        color = COLORS[sev_color]

        # ── Report ──────────────────────────────────────────────────
        width = 62
        print("\n" + "═" * width)
        print(f"  {cfg['icon']}  {cfg['description'].upper()}  —  VIOLATION ANALYSIS")
        print("═" * width)
        print(f"  Node      : {node_id}")
        print(f"  Timestamp : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print()

        # ── Readings ────────────────────────────────────────────────
        print(f"--- 📊  Readings ---")
        print(f"  {'Actual Consumption':<25} {actual_value:.2f} {cfg['unit']}")
        if pressure_bar is not None:
            p_mean = self.stats.get('pressure_mean', 3.0)
            p_std  = self.stats.get('pressure_std', 0.5)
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
        print(f"  {'Normal Baseline':<25} {cfg['baseline_mean']:.2f} ± {cfg['baseline_std']:.2f} {cfg['unit']}")

        # ── Signals ─────────────────────────────────────────────────
        print(f"\n--- 🔬  Detection Signals ---")

        def bar(score: float, maxv: float = 1.0, w: int = 28) -> str:
            pct = min(score / maxv, 1.0)
            filled = int(pct * w)
            return "█" * filled + "░" * (w - filled)

        sig = analysis["signals"]
        z   = analysis["z_score"]
        ifs = analysis["if_score"]

        if_col  = COLORS["RED"] if ifs > 0.65 else COLORS["YELLOW"] if ifs > 0.40 else COLORS["GREEN"]
        z_col   = COLORS["RED"] if z   > 3.0  else COLORS["YELLOW"] if z   > 2.0  else COLORS["GREEN"]
        vr_col  = COLORS["RED"] if analysis["viol_ratio"] > 2.0 else COLORS["YELLOW"] if analysis["viol_ratio"] > 1.5 else COLORS["GREEN"]
        
        print(f"  {if_col}Anomaly Score (IF)    {bar(ifs)}  {ifs*100:5.1f}%{COLORS['RESET']}")
        print(f"  {z_col}Z-Score Deviation     {bar(z, 5.0)}  {z:5.2f}σ{COLORS['RESET']}")
        print(f"  {vr_col}Violation Ratio       {bar(analysis['viol_ratio'], 3.0)}  {analysis['viol_ratio']:5.2f}x{COLORS['RESET']}")

        if "flow_imbalance" in sig:
            imb_v = sig["flow_imbalance"]
            imb_c = COLORS["RED"] if imb_v > 0.5 else COLORS["YELLOW"] if imb_v > 0.2 else COLORS["GREEN"]
            print(f"  {imb_c}Flow Imbalance Signal  {bar(imb_v)}  {imb_v:5.2f}{COLORS['RESET']}")

        # ── Verdict ─────────────────────────────────────────────────
        print(f"\n--- ⚖️   Violation Verdict ---")

        if severity == "SAFE":
            print(f"{COLORS['GREEN']}{sev_icon} SAFE — Normal water consumption within authorized limits{COLORS['RESET']}")
        else:
            vtype = self._classify_violation(analysis)
            action = self._get_action(severity)
            print(f"{color}{sev_icon} {severity} VIOLATION DETECTED{COLORS['RESET']}")
            print(f"{color}   Type   : {vtype}{COLORS['RESET']}")
            print(f"{color}   Action : {action}{COLORS['RESET']}")

        print("═" * width)
        return analysis

# ─────────────────────────────────────────────────────────────────
# INTERACTIVE CLI
# ─────────────────────────────────────────────────────────────────

def get_float(prompt: str, default: float = None) -> float | None:
    while True:
        raw = input(prompt).strip()
        if not raw and default is not None: return default
        if not raw: return None
        try: return float(raw)
        except ValueError: print(f"  {COLORS['RED']}⚠ Please enter a valid number.{COLORS['RESET']}")

if __name__ == "__main__":
    detector = WaterViolationDetector()

    while True:
        print(f"\n{COLORS['CYAN']}{COLORS['BOLD']}What would you like to do?{COLORS['RESET']}")
        print(f"  {COLORS['BOLD']}[1]{COLORS['RESET']} Enter a single water reading")
        print(f"  {COLORS['BOLD']}[2]{COLORS['RESET']} Run demo scenarios")
        print(f"  {COLORS['BOLD']}[0]{COLORS['RESET']} Exit")

        choice = input(f"\n{COLORS['BOLD']}Option: {COLORS['RESET']}").strip().lower()

        if choice in {"0", "exit", "quit"}:
            break
        elif choice == "train":
            from train_water_model import train_water
            train_water()
            detector._load_pretrained()
        elif choice == "1":
            node_id  = input("  Node ID [default: PIPE-A1]: ").strip() or "PIPE-A1"
            actual   = get_float("  Actual Water Flow Rate (L/min): ")
            if actual is None: continue
            
            print(f"  {COLORS['DIM']}(Optional) Source value helps detect flow imbalance (e.g. motor tapping).{COLORS['RESET']}")
            source   = get_float("  Source supply value (L/min) [Enter to skip]: ")
            auth     = get_float("  Authorized limit (L/min) [Enter for default 60.0]: ", default=60.0)
            
            print(f"  {COLORS['DIM']}(Water only: Pressure helps detect motor suction anomalies).{COLORS['RESET']}")
            pressure = get_float("  Node pressure (bar) [Enter to skip]: ")

            detector.analyze(node_id, actual, source, auth, pressure_bar=pressure)

        elif choice == "2":
            scenarios = [
                ("PIPE-A1", 85.5, 31.0, 1.2, "Motor tapping   — high extraction, huge pressure drop"),
                ("PIPE-B2", 28.5, 30.0, 3.1, "Normal flow     — balanced supply and draw"),
                ("PIPE-C3", 100.0, None, None, "Sustained burst — unaccounted extreme volume")
            ]
            for node, actual, source, pressure, label in scenarios:
                print(f"\n  {COLORS['MAGENTA']}▶ Scenario: {label}{COLORS['RESET']}")
                input(f"    Press Enter to analyze 💧 WATER @ {node}...")
                detector.analyze(node, actual, source, pressure_bar=pressure)
