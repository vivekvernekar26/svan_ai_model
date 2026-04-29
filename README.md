# SVAN Core AI Models Documentation

This document explains the three core Artificial Intelligence models powering the SVAN Resource and Behavior dashboards. It details exactly **how** they analyze data (the basis of analysis) and **what** explicit data points they evaluate to trigger violations.

---

## 1. 💧 Water Theft Detection Model

This model detects unauthorized water consumption, specifically targeting illegal motor attachments that suck water from the grid.

### A. Basis of Analysis
The model does not simply look at "high water volume." It uses an Unsupervised Machine Learning algorithm (`Isolation Forest`) trained on a 90-day physical simulation of the **Darcy-Weisbach flow equation**. 
* **The Physics Basis**: Under normal conditions, as more water flows, pipe pressure drops smoothly and linearly. However, if a household attaches an illegal suction motor, it creates a massive unnatural vacuum. The volume spikes, but the pressure crashes exponentially. The algorithm isolates this broken physics relationship to declare an anomaly.

### B. Input Metrics
The model requires two 2D data points to function:
1. `Actual Flow` (Liters per Minute / L/m)
2. `Node Pressure` (bar)

### C. Evaluation Metrics & Thresholds
The analysis engine calculates the following metrics to reach a verdict::
1. **Flow Imbalance Ratio:** Evaluates `Actual Flow / Supplied Source Flow`. 
   * *Threshold:* If this ratio is **`> 1.25x`**, the system flags an "Illegal Motor Attached" because the node is sucking 25% more volume than legitimately exists in the supply pipe.
2. **Pressure Z-Score Drop:** Evaluates how far the pressure has crashed below historical normal levels.
   * *Threshold:* A drop of **`> 3.0σ`** (Standard Deviations) flags extreme motor suction.
3. **Anomaly Confidence (IF Score):** The AI's confidence that the physics are broken.
   * *Threshold:* A score **`> 65%`** combined with high flow triggers a high-severity violation.

![Water Metrics](./graphs/water_behavior_ml_graph.png)

---

## 2. ⚡ Power Theft & Outlier Model

This model detects massive grid overloads, likely caused by direct line bypassing, commercial machinery in residential zones, or crypto mining.

### A. Basis of Analysis
This model works purely on **Statistical Anomaly Bounding**. It uses an `Isolation Forest` trained on 2,040,000 real-world residential electricity readings (UCI Household Dataset). 
* **The Statistical Basis**: The AI maps the precise hourly and daily cycles of 99.9% of normal homes (the baseline). Rather than setting arbitrary human rules, the algorithm dynamically identifies readings that belong to the remaining 0.1% of statistically impossible residential loads.

### B. Input Metrics
The model requires a 1D datapoint:
1. `Global Active Power Draw` (Kilowatts / kW)

### C. Evaluation Metrics & Thresholds
The analysis engine calculates the following metrics to reach a verdict:
1. **Z-Score Deviation:** Evaluates purely how extreme the Kw draw is compared to the historical neighborhood average (`Mean: ~1.24 kW`).
   * *Threshold:* A deviation of **`> 3.0σ`** triggers an anomaly label.
2. **Limit Breach Ratio:** Evaluates Kw draw versus the physical safety rating of the local transformer/hub.
   * *Threshold:* Reaching **`> 75%`** of the maximum limit (e.g. `5.0 kW`) scales the violation to CRITICAL.
3. **Hub Imbalance Ratio:** Evaluates if a single node is drawing more Kw than the central hub says it is supplying.
   * *Threshold:* Any imbalance **`> 1.15x`** immediately flags "Illegal line bypass."

![Power Metrics](./graphs/power_behavior_ml_graph.png)

---

## 3. 🗣️ Threat & Behavior Model

This model transcribes operator or community calls and detects both overt threats and subtle psychological aggression or revenge intents.

### A. Basis of Analysis
Simple keyword scanners fail because of sarcasm and slang. This model uses a **Dual-Engine Architecture**:
* **The Semantic Basis:** Uses a Zero-Shot intent classifier (`BART-Large-MNLI Transformer`). Instead of looking for specific words, it reads the entire sentence and uses Deep Learning to map the sentence to abstract psychological concepts (e.g., "Joy", "Anger", "Threat").
* **The Lexicon Basis:** As a fail-safe, a regex lexicon scans for immediate physical danger words (e.g., "destroy", "bomb").

### B. Input Metrics
The model requires text:
1. `Transcript of conversation` (String)

### C. Evaluation Metrics & Thresholds
The engine cross-references the following metrics to declare danger:
1. **NLP Zero-Shot Confidence:** The Transformer's mathematical certainty that the sentence contains hostile intent.
   * *Threshold:* **`> 50% (0.50)`** certainty on "Threat" or "Revenge" immediately escalates the call for human review, *even if no bad words were used*.
2. **Explicit Keyword Count:** The total number of overt threat words detected based on the safety dictionary.
   * *Threshold:* **`>= 1`** triggers a yellow flag. If combined with a High NLP Confidence, it becomes a Red CRITICAL flag.

![Behavior Metrics](./graphs/threat_behavior_nlp_graph.png)
