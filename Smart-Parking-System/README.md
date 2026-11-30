# Wireless Telemetry Network for Smart Parking

**Event-Driven Wireless Telemetry with Exponential Adaptive Heartbeats over IEEE 802.15.4 CSMA/CA**

*Course:* Computer Networks (`CSD301A`) — B.Tech CSE, 5th Semester  
*Institution:* Ramaiah University of Applied Sciences, Bengaluru, India  
*Team Members:* `[Author 1 Name]`, `[Author 2 Name]`, `[Author 3 Name]`, `[Author 4 Name]`, `[Author 5 Name]`

---

## Overview

Smart parking deployments rely on wireless sensor networks to report real-time slot occupancy to a central server. However, fixed-interval periodic polling saturates low-power wireless channels as node density scales, leading to collisions, backoff drops, and degraded Packet Delivery Ratio (PDR).

This repository contains the reproducible Python discrete-event simulator used to evaluate an **Event-Driven + Adaptive Heartbeat** telemetry protocol over IEEE 802.15.4 unslotted CSMA/CA (250 kbps) against two baselines:

1. **Proposed (Event + Adaptive Heartbeat):** Transmits immediately on vehicle arrival/departure state transitions, resets the heartbeat timer to $T_{\min} = 10\,\text{s}$, and exponentially relaxes the heartbeat interval ($\min(2 \cdot T_{\text{hb}}, 120\,\text{s})$) during idle periods.
2. **Baseline 1 (Fixed-Interval Periodic Polling):** Every sensor transmits its slot state every $T_{\text{fixed}} = 0.6\,\text{s}$ regardless of occupancy changes.
3. **Baseline 2 (Uncoordinated Event + Fixed Heartbeat):** Transmits on state change plus a fixed $10\,\text{s}$ heartbeat using a small uncoordinated backoff without exponential CSMA/CA adaptation.

---

## Repository Structure

```text
Smart Parking System/
├── smart_parking_telemetry_sim.py   # Discrete-event simulator & 300 dpi plot generator
├── requirements.txt                 # Python dependencies (numpy, matplotlib)
├── pyproject.toml                   # Project metadata (uv)
├── uv.lock                          # Locked dependency graph
├── sim_results.json                 # Generated 30-seed mean & 95% CI metrics
└── output_figures/                  # Generated 300 dpi figures for the IEEE paper
    ├── fig1_system_model.png
    ├── fig2_delay_vs_load.png
    └── fig3_pdr_and_overhead.png
```

---

## Quickstart

### Option 1: Using `uv` (Recommended)

```powershell
uv add -r requirements.txt
uv run smart_parking_telemetry_sim.py
```

### Option 2: Using `pip` inside `.venv`

```powershell
# Windows PowerShell (if .venv is not already active)
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
python smart_parking_telemetry_sim.py
```

---

## Key Simulation Results ($N = 240$ Nodes, 30 Runs/Point, 95% CI)

| Scheme | Packet Delivery Ratio (%) | Avg. End-to-End Delay (ms) | Channel Overhead (kbps) |
| :--- | :---: | :---: | :---: |
| **Proposed (Event + Adaptive HB)** | **99.99 ± 0.01** | **3.42 ± 0.01** | **4.43 ± 0.02** |
| Baseline 1 (Fixed Periodic, 0.6 s) | 71.13 ± 0.36 | 11.05 ± 0.05 | 156.48 ± 0.33 |
| Baseline 2 (Uncoordinated Event + Fixed HB) | 89.49 ± 0.39 | 2.71 ± 0.00 | 13.28 ± 0.12 |

At 240 nodes, the proposed protocol reduces average delay by **69.0%** and channel overhead by **97.2%** compared to fixed periodic polling while sustaining **99.99% PDR**.

---

## v2 Simulator (improved model)

An improved simulator lives in [`v2/`](v2/README_v2.md). It fixes Baseline 2 (now uses carrier sensing),
models a real single-radio CSMA/CA transaction, and adds server staleness, update latency,
dead-sensor detection, random frame loss and a rush-hour traffic profile. v1 above is unchanged.

```bash
cd v2 && python run_experiments_v2.py --quick
```

---

## Acknowledgment

AI assistance (Gemini) was used to help structure the discrete-event simulation script, experimental framing, and documentation, with all parameters and outputs verified by the team.
