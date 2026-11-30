# Smart Parking Telemetry Simulator — v2

v2 is a rewritten and extended version of `smart_parking_telemetry_sim.py` (v1).
v1 is left untouched in the repository root so the original paper numbers can still be reproduced.

```text
v2/
├── sim_core_v2.py          # the network model (sensors, CSMA/CA, gateway, server)
├── run_experiments_v2.py   # runs experiments, writes CSV/JSON, draws figures
├── tests/test_sim_v2.py    # 10 sanity tests (pytest)
└── results_v2/             # generated: raw_runs_v2.csv, summary_v2.csv/json, figures/
```

## Quick start

```bash
pip install numpy matplotlib pytest          # scipy optional
python -m pytest v2/tests -q                 # ~1 s
cd v2
python run_experiments_v2.py --quick         # ~1-2 min sanity run (5 seeds, 300 s)
python run_experiments_v2.py                 # full run (30 seeds, 600 s) ~15 min on 2 cores
python run_experiments_v2.py --exp loss --runs 10
python run_experiments_v2.py --include-aloha # also show v1's Baseline 2 (no carrier sense)
python run_experiments_v2.py --plot-only     # redraw figures from saved results
```

## What changed from v1

| Area | v1 | v2 |
|---|---|---|
| Baseline 2 | No carrier sensing at all (pure ALOHA) — unfair | Carrier sensing on; only the small fixed backoff + fixed 10 s heartbeat differ. v1 behaviour kept as `aloha` |
| Periodic baseline | Only 0.6 s | 0.6, 2, 5 and 10 s |
| Sensor radio | A node could send several frames at once | One radio + FIFO queue (8 frames) per sensor |
| MAC timing | Retry immediately after a collision | Backoff → CCA → turnaround → frame → turnaround → ACK; retry after `macAckWaitDuration` |
| Collisions | One global "collision" flag | Pair-wise overlap check; a frame hitting another node's ACK destroys that ACK (duplicate removed by sequence number) |
| Connectivity | Perfect link only | Random frame loss 0–20 % (interference / weak signal) |
| Traffic | Constant 0.02 changes/s/slot | Same "stress" profile + a "quiet lot with rush hour" profile |
| Randomness | Car arrivals differed between schemes | Same cars and failures for every scheme (common random numbers) |
| End of run | In-flight packets counted as lost | 60 s warm-up excluded, 2 s drain at the end |
| Metrics | PDR, mean delay, overhead | + 95th-pct delay, utilisation, drop causes, **server staleness**, **update latency**, **missed changes**, **dead-sensor detection time**, **false alarms**, transmissions per sensor-hour |
| Speed / output | Single core, JSON only | Parallel workers, CSV + JSON, CLI options, tests |

## Metric definitions

* **PDR** — unique frames received by the gateway ÷ frames generated (after warm-up).
* **Delay** — frame generation → frame fully received at the gateway.
* **Channel overhead** — data-frame bits put on air (all attempts, incl. collisions) per second.
* **Staleness** — % of slot-time where the server shows a different occupancy than the real slot.
* **Update latency** — time from a real car arrival/departure until the server shows it
  (a change that is overtaken by the next change before the server sees it counts as *missed*).
* **Dead-sensor detection** — 10 % of sensors die at a random time. The server declares a sensor
  dead after `2 × (interval announced in its last packet) + 1 s` of silence. Every packet carries its
  next heartbeat/poll interval so this works for the adaptive scheme too.
* **False alarms** — times a sensor that is still alive was declared dead (per sensor-hour).

## Model assumptions / limitations

Single-hop star, every node hears every other node (no hidden terminals), no capture effect,
random loss applied to data frames only, fixed 47-byte frames, sensors read occupancy perfectly.
State the same limitations in the report.
