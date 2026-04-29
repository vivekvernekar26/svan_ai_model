# 🛡️ Resource Violation Detection System

Universal anomaly detection for community resource supply violations.

## What it detects

| Resource | Violation Type |
|---|---|
| 💧 **Water** | Illegal motor tapping — destination draws more than source supplies |
| ⚡ **Power** | Unauthorized consumption — illegal connections, meter bypass |
| 🏥 **Medical** | Unauthorized bulk withdrawal — depletion exceeds prescription rate |
| 🍱 **Food** | Quota breach — distribution exceeds household allocation |

## Detection Engine

One unified model architecture works across all resource types:

1. **Isolation Forest** — unsupervised outlier detection trained on normal patterns
2. **Flow Imbalance** — source vs destination mismatch (motor tapping signal)
3. **Z-Score Deviation** — statistical distance from baseline
4. **Spike Detection** — sudden rate-of-change from rolling history
5. **Limit Breach** — exceeds authorized quota threshold

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python violation_detector.py
```

## Interactive Options

- **[1] Single Reading** — enter resource type, node ID, actual value, optional source value
- **[2] Demo Scenarios** — runs 8 pre-built scenarios across all 4 resource types
- **[0] Exit**

## Violation Severity Levels

| Level | Description |
|---|---|
| 🚨 CRITICAL | ≥ 2.5× baseline — dispatch field team immediately |
| 🔴 HIGH | ≥ 2.0× — alert supervisor, urgent inspection |
| 🟡 MEDIUM | ≥ 1.5× — increase monitoring frequency |
| ⚠️ LOW | ≥ 1.2× — flag for next inspection cycle |
| 🟢 SAFE | Normal consumption, within limits |
