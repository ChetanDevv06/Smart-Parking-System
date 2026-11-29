"""
Event-Driven Wireless Telemetry Network with Adaptive Heartbeats for Smart Parking
Reproducible Discrete-Event Simulation (IEEE 802.15.4 Unslotted CSMA/CA)

Requirements:
    pip install numpy matplotlib

Usage:
    python smart_parking_telemetry_sim.py

Outputs (saved in ./output_figures/ and ./sim_results.json):
    - fig1_system_model.png
    - fig2_delay_vs_load.png
    - fig3_pdr_and_overhead.png
    - sim_results.json
"""

import heapq
import json
import math
import os
import random
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = "output_figures"
os.makedirs(OUT_DIR, exist_ok=True)

# IEEE 802.15.4 parameters (250 kbps, 2.4 GHz)
BIT_RATE = 250_000.0
PKT_BITS = (32 + 15) * 8       # 32B payload + 15B MAC/PHY header = 376 bits
T_TX = PKT_BITS / BIT_RATE     # 0.001504 s
T_ACK = (11 * 8) / BIT_RATE    # 0.000352 s
T_TURNAROUND = 0.000192        # 12 symbols
T_CCA = 0.000128               # 8 symbols
T_BACKOFF_UNIT = 0.000320      # 20 symbols
T_DATA_SUCCESS = T_TX + T_TURNAROUND + T_ACK

# Traffic & Protocol parameters
T_SIM = 300.0                  # 300 seconds simulated peak window per run
LAMBDA_EVENT = 0.02            # 0.02 events/sec/node (peak turnover)
T_FIXED_POLL = 0.6             # Baseline 1: fixed 0.6s polling
T_HB_FIXED = 10.0              # Baseline 2: fixed 10s heartbeat (uncoordinated)
T_MIN = 10.0                   # Proposed: min heartbeat
T_MAX = 120.0                  # Proposed: max heartbeat
ALPHA = 2.0


def simulate_run(n_nodes, mode, seed):
    """
    Discrete-event simulation of N parking sensors sharing one IEEE 802.15.4 channel.
    mode: 'proposed' | 'periodic' | 'uncoord'
    """
    rng = random.Random(seed)
    ev_q = []

    channel_busy_until = 0.0
    active_tx_end = 0.0
    active_tx_collision = False

    n_tx_logical = 0
    n_rx = 0
    delays = []
    tx_frames = 0

    t_hb = [T_MIN] * n_nodes
    # Stagger initial phase uniformly so nodes do not synchronize at t=0
    if mode == "periodic":
        last_tx_time = [-rng.uniform(0, T_FIXED_POLL) for _ in range(n_nodes)]
    else:
        last_tx_time = [-rng.uniform(0, T_MIN) for _ in range(n_nodes)]

    for i in range(n_nodes):
        t_ev = rng.expovariate(LAMBDA_EVENT)
        if t_ev < T_SIM:
            heapq.heappush(ev_q, (t_ev, "VEH_EVENT", i, 0, t_ev, 0, 3, 0))

        if mode == "periodic":
            t_t = last_tx_time[i] + T_FIXED_POLL
            heapq.heappush(ev_q, (t_t, "TIMER", i, 0, t_t, 0, 3, 0))
        elif mode == "uncoord":
            t_t = last_tx_time[i] + T_HB_FIXED
            heapq.heappush(ev_q, (t_t, "TIMER", i, 0, t_t, 0, 3, 0))
        elif mode == "proposed":
            t_t = last_tx_time[i] + T_MIN
            heapq.heappush(ev_q, (t_t, "TIMER", i, 0, t_t, 0, 3, 0))

    def schedule_csma(now, nid, gen_time, nb, be, retries, is_event):
        if mode == "uncoord":
            bo = rng.randint(0, 3) * T_BACKOFF_UNIT
        else:
            bo = rng.randint(0, (1 << be) - 1) * T_BACKOFF_UNIT
        heapq.heappush(
            ev_q,
            (now + bo, "CCA", nid, 0, gen_time, nb, be, retries if is_event else -retries - 1),
        )

    while ev_q:
        now, etype, nid, _, gen_time, nb, be, r_tag = heapq.heappop(ev_q)
        if now > T_SIM:
            break

        is_event = r_tag >= 0
        retries = r_tag if is_event else (-r_tag - 1)

        if etype == "VEH_EVENT":
            t_next = now + rng.expovariate(LAMBDA_EVENT)
            if t_next < T_SIM:
                heapq.heappush(ev_q, (t_next, "VEH_EVENT", nid, 0, t_next, 0, 3, 0))

            if mode in ("proposed", "uncoord"):
                n_tx_logical += 1
                if mode == "proposed":
                    t_hb[nid] = T_MIN
                last_tx_time[nid] = now
                schedule_csma(now, nid, now, 0, 3, 0, True)

        elif etype == "TIMER":
            if mode == "periodic":
                n_tx_logical += 1
                schedule_csma(now, nid, now, 0, 3, 0, False)
                t_next = now + T_FIXED_POLL
                if t_next < T_SIM:
                    heapq.heappush(ev_q, (t_next, "TIMER", nid, 0, t_next, 0, 3, 0))
            elif mode == "uncoord":
                if (now - last_tx_time[nid]) >= T_HB_FIXED - 1e-9:
                    n_tx_logical += 1
                    last_tx_time[nid] = now
                    schedule_csma(now, nid, now, 0, 3, 0, False)
                t_next = last_tx_time[nid] + T_HB_FIXED
                if t_next < T_SIM:
                    heapq.heappush(ev_q, (t_next, "TIMER", nid, 0, t_next, 0, 3, 0))
            elif mode == "proposed":
                if (now - last_tx_time[nid]) >= t_hb[nid] - 1e-9:
                    n_tx_logical += 1
                    last_tx_time[nid] = now
                    schedule_csma(now, nid, now, 0, 3, 0, False)
                    t_hb[nid] = min(ALPHA * t_hb[nid], T_MAX)
                t_next = last_tx_time[nid] + t_hb[nid]
                if t_next < T_SIM:
                    heapq.heappush(ev_q, (t_next, "TIMER", nid, 0, t_next, 0, 3, 0))

        elif etype == "CCA":
            if mode == "uncoord":
                heapq.heappush(ev_q, (now + T_CCA, "TX_START", nid, 0, gen_time, nb, be, r_tag))
            else:
                if now >= channel_busy_until:
                    heapq.heappush(ev_q, (now + T_CCA, "TX_START", nid, 0, gen_time, nb, be, r_tag))
                else:
                    nb += 1
                    be = min(be + 1, 5)
                    if nb <= 4:
                        schedule_csma(now + T_CCA, nid, gen_time, nb, be, retries, is_event)

        elif etype == "TX_START":
            tx_frames += 1
            tx_end = now + T_DATA_SUCCESS
            if now < active_tx_end:
                active_tx_collision = True
                if tx_end > active_tx_end:
                    active_tx_end = tx_end
                    channel_busy_until = tx_end
                if retries < 3:
                    schedule_csma(tx_end, nid, gen_time, 0, 3, retries + 1, is_event)
            else:
                active_tx_end = tx_end
                channel_busy_until = tx_end
                active_tx_collision = False
                heapq.heappush(ev_q, (tx_end, "TX_END", nid, 0, gen_time, nb, be, r_tag))

        elif etype == "TX_END":
            if not active_tx_collision:
                n_rx += 1
                delays.append((now - gen_time) * 1000.0)
            else:
                if retries < 3:
                    schedule_csma(active_tx_end, nid, gen_time, 0, 3, retries + 1, is_event)

    pdr = (n_rx / n_tx_logical) if n_tx_logical > 0 else 1.0
    avg_delay = (sum(delays) / len(delays)) if delays else 0.0
    overhead_bps = (tx_frames * PKT_BITS) / T_SIM
    return pdr, avg_delay, overhead_bps, n_tx_logical


def main():
    node_counts = [40, 80, 120, 160, 200, 240]
    modes = ["proposed", "periodic", "uncoord"]
    labels = {
        "proposed": "Proposed (Event + Adaptive HB)",
        "periodic": "Baseline 1 (Fixed Periodic)",
        "uncoord": "Baseline 2 (Uncoordinated Event + Fixed HB)",
    }
    n_runs = 30
    t_crit = 2.045  # 95% CI t-value for df=29

    results = {
        m: {"n": node_counts, "pdr_m": [], "pdr_ci": [], "del_m": [], "del_ci": [], "ovh_m": [], "ovh_ci": []}
        for m in modes
    }

    for n in node_counts:
        for m in modes:
            pdrs, dels, ovhs = [], [], []
            for s in range(1, n_runs + 1):
                pdr, delay, ovh, _ = simulate_run(n, m, seed=1000 * n + s)
                pdrs.append(pdr * 100.0)
                dels.append(delay)
                ovhs.append(ovh / 1000.0)
            for key, arr in [("pdr", pdrs), ("del", dels), ("ovh", ovhs)]:
                mean = float(np.mean(arr))
                ci = t_crit * float(np.std(arr, ddof=1)) / math.sqrt(n_runs)
                results[m][f"{key}_m"].append(mean)
                results[m][f"{key}_ci"].append(ci)

    with open("sim_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("Simulation Summary (Mean +/- 95% CI across 30 runs/point):")
    for idx, n in enumerate(node_counts):
        print(f"N={n}:")
        for m in modes:
            print(
                f"  {m:10s}: PDR={results[m]['pdr_m'][idx]:.2f}+/-{results[m]['pdr_ci'][idx]:.2f}%, "
                f"Delay={results[m]['del_m'][idx]:.2f}+/-{results[m]['del_ci'][idx]:.2f} ms, "
                f"Overhead={results[m]['ovh_m'][idx]:.2f}+/-{results[m]['ovh_ci'][idx]:.2f} kbps"
            )

    # --- Fig. 2: Delay vs Offered Load ---
    plt.rcParams.update({"font.family": "serif", "font.size": 10})
    fig, ax = plt.subplots(figsize=(5.5, 3.6), dpi=300)
    styles = {
        "proposed": ("#1f77b4", "o", "-"),
        "periodic": ("#d62728", "s", "--"),
        "uncoord": ("#2ca02c", "^", "-."),
    }
    for m in modes:
        c, mk, ls = styles[m]
        ax.errorbar(
            node_counts, results[m]["del_m"], yerr=results[m]["del_ci"],
            label=labels[m], color=c, marker=mk, linestyle=ls, capsize=3, linewidth=1.8, markersize=5,
        )
    ax.set_xlabel("Number of Parking Sensor Nodes ($N$)")
    ax.set_ylabel("Average End-to-End Delay (ms)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, fontsize=8.5, loc="upper left")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig2_delay_vs_load.png"), dpi=300)
    plt.close()

    # --- Fig. 3: PDR and Channel Overhead ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.2), dpi=300)
    for m in modes:
        c, mk, ls = styles[m]
        ax1.errorbar(
            node_counts, results[m]["pdr_m"], yerr=results[m]["pdr_ci"],
            label=labels[m], color=c, marker=mk, linestyle=ls, capsize=3, linewidth=1.6, markersize=4.5,
        )
        ax2.errorbar(
            node_counts, results[m]["ovh_m"], yerr=results[m]["ovh_ci"],
            label=labels[m], color=c, marker=mk, linestyle=ls, capsize=3, linewidth=1.6, markersize=4.5,
        )

    ax1.set_xlabel("Number of Nodes ($N$)")
    ax1.set_ylabel("Packet Delivery Ratio (%)")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax2.set_xlabel("Number of Nodes ($N$)")
    ax2.set_ylabel("Channel Overhead (kbps)")
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    handles, leg_labels = ax1.get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", ncol=1, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 1.02))
    plt.tight_layout(rect=[0, 0, 1, 0.78])
    plt.savefig(os.path.join(OUT_DIR, "fig3_pdr_and_overhead.png"), dpi=300)
    plt.close()

    # --- Fig. 1: System Model Diagram ---
    fig, ax = plt.subplots(figsize=(6.0, 2.2), dpi=300)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.6)
    ax.axis("off")

    def draw_box(x, y, w, h, title, sub, fc="#f4f6f9", ec="#2b5b84", lw=1.4):
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.12,rounding_size=0.15",
            facecolor=fc, edgecolor=ec, linewidth=lw,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h * 0.62, title, ha="center", va="center", fontsize=9.5, fontweight="bold", color="#111111")
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=7.8, color="#444444")

    draw_box(0.3, 1.0, 2.4, 1.5, "Parking Slot Sensors\n(N Nodes)", "Occupancy State s_i(t)\nEvent + Adaptive HB", fc="#f2f4f8", ec="#4a5568")
    draw_box(3.8, 1.0, 2.4, 1.5, "Edge Gateway\n(Coordinator)", "IEEE 802.15.4 Sink\nCSMA/CA Receiver", fc="#e6f0fa", ec="#1e40af", lw=1.8)
    draw_box(7.3, 1.0, 2.4, 1.5, "Central Parking\nServer", "MQTT Broker & DB\nLive Slot Availability", fc="#f2f4f8", ec="#4a5568")

    ax.annotate("", xy=(3.65, 1.75), xytext=(2.85, 1.75), arrowprops=dict(arrowstyle="->", lw=1.5, color="#1e293b"))
    ax.text(3.25, 2.05, "250 kbps\nCSMA/CA", ha="center", va="bottom", fontsize=7.5, color="#1e293b")

    ax.annotate("", xy=(7.15, 1.75), xytext=(6.35, 1.75), arrowprops=dict(arrowstyle="->", lw=1.5, color="#1e293b"))
    ax.text(6.75, 2.05, "MQTT / IP\nBackhaul", ha="center", va="bottom", fontsize=7.5, color="#1e293b")

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig1_system_model.png"), dpi=300)
    plt.close()
    print(f"Saved figures to ./{OUT_DIR}/ and results to ./sim_results.json")


if __name__ == "__main__":
    main()