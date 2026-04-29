"""
Water Distribution Network — Pressure Sensor Simulator
=======================================================
Simulates a multi-node residential water distribution network with:

Network Topology
  SOURCE (reservoir/pump)
    └─── MAIN_PIPE
           ├─── NODE-A (Zone 1 — 4 households)
           ├─── NODE-B (Zone 2 — 6 households)
           ├─── NODE-C (Zone 3 — 5 households)
           └─── NODE-D (Zone 4 — 3 households)

Each node has:
  • Pressure sensor  (bar)
  • Inline flow meter (L/min)
  • Source flow meter at junction (L/min in)

Readings are generated per minute for N days.

Normal operation physics
  • Source pressure: 5.0–6.5 bar
  • Node pressure: source − pipe friction loss − elevation loss
  • Flow: demand-driven, follows time-of-day pattern
  • Pressure↑ when demand↓  (anti-correlated — key signal)

Violation physics (motor tapping)
  • Motor draws extra flow from the pipe: flow at node >> source allocation
  • This creates a local pressure DROP (Bernoulli / Darcy-Weisbach)
  • Signal: flow_imbalance > 1.3x  AND  pressure anomalously low for given flow

Output CSV columns
  timestamp, node_id, pressure_bar, flow_lpm, source_flow_lpm, is_violation
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path

DATASETS_DIR = Path(__file__).parent / "datasets"
DATASETS_DIR.mkdir(exist_ok=True)

COLORS = {
    "GREEN":  "\033[92m",
    "YELLOW": "\033[93m",
    "CYAN":   "\033[96m",
    "BOLD":   "\033[1m",
    "RESET":  "\033[0m",
}


# ─────────────────────────────────────────────────────────────────────
# NETWORK CONFIGURATION
# ─────────────────────────────────────────────────────────────────────

NODES = {
    "NODE-A": {
        "households":       4,
        "pipe_length_m":    150,     # distance from main pipe (m)
        "elevation_m":      3.0,     # elevation above source (m)
        "pipe_diameter_mm": 50,      # pipe inner diameter (mm)
    },
    "NODE-B": {
        "households":       6,
        "pipe_length_m":    280,
        "elevation_m":      5.0,
        "pipe_diameter_mm": 50,
    },
    "NODE-C": {
        "households":       5,
        "pipe_length_m":    420,
        "elevation_m":      7.0,
        "pipe_diameter_mm": 40,
    },
    "NODE-D": {
        "households":       3,
        "pipe_length_m":    560,
        "elevation_m":      10.0,
        "pipe_diameter_mm": 40,
    },
}

# Pipe friction factor (Darcy-Weisbach, typical PVC pipe)
FRICTION_FACTOR = 0.018
WATER_DENSITY   = 1000       # kg/m³
GRAVITY         = 9.81       # m/s²
MOTOR_POWER_KW  = 0.75       # Typical illegal motor: 0.75 kW → ~80 L/min extra draw


# ─────────────────────────────────────────────────────────────────────
# PHYSICS HELPERS
# ─────────────────────────────────────────────────────────────────────

def _friction_loss_bar(flow_lpm: float, length_m: float, diameter_mm: float) -> float:
    """
    Darcy-Weisbach pressure loss (bar) for a circular pipe.
    ΔP = f · (L/D) · (ρ · v²/2)
    """
    D   = diameter_mm / 1000          # m
    A   = np.pi * (D / 2) ** 2        # m²
    Q   = flow_lpm / (1000 * 60)      # L/min → m³/s
    v   = Q / A                        # m/s  (flow velocity)
    dP  = FRICTION_FACTOR * (length_m / D) * (WATER_DENSITY * v**2 / 2)
    return dP / 1e5                    # Pa → bar

def _elevation_loss_bar(elevation_m: float) -> float:
    """Static head pressure loss due to elevation."""
    return (WATER_DENSITY * GRAVITY * elevation_m) / 1e5   # bar

def _node_pressure(source_pressure: float, flow_lpm: float,
                   node_cfg: dict) -> float:
    """
    Estimate node pressure from source pressure, flow, and pipe geometry.
    node_pressure = source_pressure − friction_loss − elevation_loss
    """
    friction  = _friction_loss_bar(flow_lpm,
                                   node_cfg["pipe_length_m"],
                                   node_cfg["pipe_diameter_mm"])
    elevation = _elevation_loss_bar(node_cfg["elevation_m"])
    pressure  = source_pressure - friction - elevation
    return max(pressure, 0.0)


# ─────────────────────────────────────────────────────────────────────
# DEMAND PATTERN
# ─────────────────────────────────────────────────────────────────────

# Time-of-day demand multiplier (minute 0 = midnight)
# Peak: 7-9 AM and 6-8 PM  |  Low: 2-5 AM
_HOUR_WEIGHTS = np.array([
    0.25, 0.20, 0.18, 0.18, 0.22, 0.35,   # 0–5 AM
    0.60, 1.00, 1.00, 0.75, 0.60, 0.55,   # 6–11 AM
    0.65, 0.60, 0.55, 0.50, 0.60, 0.80,   # 12–17 (noon–5 PM)
    1.00, 0.95, 0.85, 0.70, 0.50, 0.35,   # 18–23 (6–11 PM)
])


def _demand_multiplier(minute_of_day: int, weekday: int) -> float:
    """
    Demand multiplier (0..1) based on time of day and weekday.
    Weekends have a flatter, slightly higher daytime demand.
    """
    hour   = minute_of_day // 60
    base   = _HOUR_WEIGHTS[hour]
    if weekday >= 5:  # Saturday/Sunday
        base = 0.5 + base * 0.6
    return base


# ─────────────────────────────────────────────────────────────────────
# SENSOR READING GENERATORS
# ─────────────────────────────────────────────────────────────────────

def _normal_reading(ts: datetime, node_id: str, node_cfg: dict,
                    rng: np.random.Generator) -> dict:
    """Generate one normal sensor reading for a node."""
    minute_of_day = ts.hour * 60 + ts.minute
    demand        = _demand_multiplier(minute_of_day, ts.weekday())

    # Base flow per household × households under this node × demand + noise
    base_flow_per_hh = rng.uniform(3.5, 6.5)    # L/min per household
    flow_lpm         = (base_flow_per_hh * node_cfg["households"] * demand
                        + rng.normal(0, 1.5))
    flow_lpm         = max(flow_lpm, 0.5)

    # Source allocates ~10% more than node draw (pipe network reserve)
    source_flow_lpm  = flow_lpm * rng.uniform(0.92, 1.08)

    # Source pressure varies slightly with pump cycle and demand
    source_pressure  = rng.uniform(5.0, 6.5) * (1 - demand * 0.08)

    pressure_bar     = _node_pressure(source_pressure, flow_lpm, node_cfg)
    pressure_bar    += rng.normal(0, 0.05)    # sensor noise
    pressure_bar     = max(pressure_bar, 0.1)

    return {
        "timestamp":       ts.strftime("%Y-%m-%d %H:%M:%S"),
        "node_id":         node_id,
        "pressure_bar":    round(pressure_bar, 4),
        "flow_lpm":        round(flow_lpm, 3),
        "source_flow_lpm": round(source_flow_lpm, 3),
        "is_violation":    0,
    }


def _violation_reading(ts: datetime, node_id: str, node_cfg: dict,
                        rng: np.random.Generator,
                        intensity: float = 1.0) -> dict:
    """
    Generate a violation (motor-tapping) sensor reading.
    Motor draws extra flow, causing:
      1. flow_lpm >> source_flow_lpm  (imbalance)
      2. pressure drops significantly (Bernoulli / motor suction)
    """
    minute_of_day    = ts.hour * 60 + ts.minute
    demand           = _demand_multiplier(minute_of_day, ts.weekday())

    # Normal component
    base_flow_per_hh = rng.uniform(3.5, 6.5)
    normal_flow      = base_flow_per_hh * node_cfg["households"] * demand

    # Motor extracts additional flow (0.75 kW motor ≈ 60–120 L/min extra)
    motor_extra      = rng.uniform(60, 120) * intensity
    flow_lpm         = normal_flow + motor_extra + rng.normal(0, 2.0)
    flow_lpm         = max(flow_lpm, normal_flow + 30)

    # Source only sees normal allocation — motor draws unsanctioned from pipe
    source_flow_lpm  = normal_flow * rng.uniform(0.90, 1.10)

    # Pressure drops due to excess extraction (Bernoulli effect + motor suction)
    source_pressure  = rng.uniform(5.0, 6.5) * (1 - demand * 0.08)
    base_pressure    = _node_pressure(source_pressure, normal_flow, node_cfg)
    motor_pressure_drop = rng.uniform(0.5, 2.0) * intensity   # additional drop
    pressure_bar     = base_pressure - motor_pressure_drop + rng.normal(0, 0.05)
    pressure_bar     = max(pressure_bar, 0.05)

    return {
        "timestamp":       ts.strftime("%Y-%m-%d %H:%M:%S"),
        "node_id":         node_id,
        "pressure_bar":    round(pressure_bar, 4),
        "flow_lpm":        round(flow_lpm, 3),
        "source_flow_lpm": round(source_flow_lpm, 3),
        "is_violation":    1,
    }


# ─────────────────────────────────────────────────────────────────────
# MAIN SIMULATION ENGINE
# ─────────────────────────────────────────────────────────────────────

def simulate(
    days:             int   = 90,
    sample_interval:  int   = 5,        # minutes between readings
    violation_rate:   float = 0.05,     # fraction of time periods with violations
    seed:             int   = 42,
    save_path:        str   = None,
) -> pd.DataFrame:
    """
    Simulate the full water distribution network for N days.

    Args:
        days:            Simulation duration in days
        sample_interval: Sensor polling interval in minutes
        violation_rate:  Fraction of randomly selected time windows that have violations
        seed:            Random seed for reproducibility
        save_path:       Optional path to save CSV

    Returns:
        pd.DataFrame with all sensor readings
    """
    rng    = np.random.default_rng(seed=seed)
    start  = datetime(2024, 1, 1, 0, 0, 0)
    rows   = []

    total_minutes  = days * 24 * 60
    total_readings = (total_minutes // sample_interval) * len(NODES)

    print(f"\n{COLORS['CYAN']}{COLORS['BOLD']}💧 Simulating water sensor network...{COLORS['RESET']}")
    print(f"   Network  : {len(NODES)} nodes (NODE-A → NODE-D)")
    print(f"   Duration : {days} days  ({total_minutes:,} minutes)")
    print(f"   Interval : every {sample_interval} min  → ~{total_readings:,} readings")
    print(f"   Violations: ~{violation_rate*100:.0f}% of readings\n")

    # Pre-generate violation windows (random 30–120 min bursts)
    violation_windows: set[tuple] = set()
    n_windows = int((total_minutes / sample_interval) * violation_rate / 20)
    for _ in range(n_windows):
        burst_start   = int(rng.uniform(0, total_minutes - 120))
        burst_len     = int(rng.uniform(30, 120))
        affected_node = rng.choice(list(NODES.keys()))
        for t in range(burst_start, burst_start + burst_len, sample_interval):
            violation_windows.add((t, affected_node))

    # Simulate readings
    n_violations = 0
    for t_min in range(0, total_minutes, sample_interval):
        ts = start + timedelta(minutes=t_min)
        for node_id, node_cfg in NODES.items():
            if (t_min, node_id) in violation_windows:
                intensity = rng.uniform(0.6, 1.4)
                row = _violation_reading(ts, node_id, node_cfg, rng, intensity)
                n_violations += 1
            else:
                row = _normal_reading(ts, node_id, node_cfg, rng)
            rows.append(row)

    df = pd.DataFrame(rows)

    pct = n_violations / len(df) * 100
    print(f"   {COLORS['GREEN']}✔ Generated {len(df):,} readings  "
          f"({n_violations:,} violations = {pct:.1f}%){COLORS['RESET']}")

    # Summary statistics
    normal_df    = df[df["is_violation"] == 0]
    violation_df = df[df["is_violation"] == 1]
    print(f"\n   Normal readings:    pressure {normal_df['pressure_bar'].mean():.2f} bar  "
          f"| flow {normal_df['flow_lpm'].mean():.1f} L/min")
    print(f"   Violation readings: pressure {violation_df['pressure_bar'].mean():.2f} bar  "
          f"| flow {violation_df['flow_lpm'].mean():.1f} L/min  "
          f"← {'pressure drops, flow spikes' if violation_df['pressure_bar'].mean() < normal_df['pressure_bar'].mean() else '?'}")

    if save_path is None:
        save_path = str(DATASETS_DIR / "water_pressure_sensor.csv")
    df.to_csv(save_path, index=False)
    print(f"\n   {COLORS['GREEN']}✔ Saved → {save_path}  "
          f"({Path(save_path).stat().st_size // 1024} KB){COLORS['RESET']}")

    return df


# ─────────────────────────────────────────────────────────────────────
# STANDALONE: Generate and preview data
# ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    df = simulate(days=90, sample_interval=5, violation_rate=0.05)

    print("\n" + "─" * 62)
    print("  Sample readings (first 5 normal):")
    print(df[df["is_violation"] == 0].head(5).to_string(index=False))

    print("\n  Sample readings (first 5 violations):")
    print(df[df["is_violation"] == 1].head(5).to_string(index=False))

    print("\n  Per-node statistics:")
    summary = df.groupby(["node_id", "is_violation"]).agg(
        pressure_mean=("pressure_bar", "mean"),
        pressure_std=("pressure_bar", "std"),
        flow_mean=("flow_lpm", "mean"),
        count=("flow_lpm", "count")
    ).round(3)
    print(summary.to_string())
    print("─" * 62)
