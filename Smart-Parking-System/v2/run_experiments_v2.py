"""
Smart Parking Telemetry Simulator - v2 experiment runner
=========================================================

Runs the experiments, writes CSV/JSON results and draws the figures.

Usage
-----
    python run_experiments_v2.py                 # everything, 30 runs per point
    python run_experiments_v2.py --quick         # fast check (5 runs, shorter sim)
    python run_experiments_v2.py --exp load      # only one experiment
    python run_experiments_v2.py --runs 10 --workers 4
    python run_experiments_v2.py --include-aloha # also show v1's no-carrier-sense Baseline 2

Experiments
-----------
    load  : node count 40..240, all schemes, perfect link        (Figs 2, 3, 4, 5, 6)
    loss  : N = 240, random frame loss 0 / 5 / 10 / 20 %          (Fig 7)
    rush  : N = 240, quiet lot with a rush hour vs. stress traffic (Fig 8)

Output (default folder ./results_v2/)
------
    raw_runs_v2.csv      one row per simulation run
    summary_v2.csv       mean and 95 % confidence interval per point
    summary_v2.json      same as summary, nested
    figures/*.png        300 dpi figures
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from collections import defaultdict
from dataclasses import replace
from multiprocessing import Pool

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sim_core_v2 import (PROPOSED, UNCOORD, ALOHA, PROFILES, Scenario, periodic,
                         scheme_by_name, simulate, SCHEME_LABELS)

NODE_COUNTS = [40, 80, 120, 160, 200, 240]
LOSS_PROBS = [0.0, 0.05, 0.10, 0.20]
POLL_INTERVALS = [0.6, 2.0, 5.0, 10.0]

METRICS = ["pdr", "delay_mean_ms", "delay_p95_ms", "overhead_kbps", "utilisation",
           "staleness_pct", "update_lat_mean_s", "update_lat_p95_s", "missed_changes_pct",
           "detect_mean_s", "detect_max_s", "detect_censored", "false_alarms_per_node_hr",
           "tx_frames_per_node_hr", "drop_channel_busy", "drop_retry_limit", "drop_queue_full"]

STYLE = {   # colour, marker, line style  (colour-blind friendly palette)
    "proposed":     ("#0072B2", "o", "-"),
    "uncoord":      ("#009E73", "^", "-."),
    "aloha":        ("#999999", "x", ":"),
    "periodic_0p6": ("#D55E00", "s", "--"),
    "periodic_2":   ("#E69F00", "D", "--"),
    "periodic_5":   ("#CC79A7", "v", "--"),
    "periodic_10":  ("#56B4E9", "P", "--"),
}

# t-distribution 0.975 quantiles for small samples (df -> t)
_T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306,
         9: 2.262, 10: 2.228, 14: 2.145, 19: 2.093, 24: 2.064, 29: 2.045, 39: 2.023,
         49: 2.010, 99: 1.984}


def t_crit(df: int) -> float:
    try:
        from scipy.stats import t
        return float(t.ppf(0.975, df))
    except Exception:
        keys = sorted(_T975)
        for k in keys:
            if df <= k:
                return _T975[k]
        return 1.96


def mean_ci(values):
    vals = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if not vals:
        return float("nan"), float("nan")
    m = float(np.mean(vals))
    if len(vals) < 2:
        return m, 0.0
    return m, t_crit(len(vals) - 1) * float(np.std(vals, ddof=1)) / math.sqrt(len(vals))


# ---------------------------------------------------------------------------
# Experiment definitions
# ---------------------------------------------------------------------------
def scheme_list(include_aloha: bool):
    s = [PROPOSED, UNCOORD] + [periodic(iv) for iv in POLL_INTERVALS]
    if include_aloha:
        s.insert(2, ALOHA)
    return s


def build_jobs(exp: str, runs: int, base: Scenario, include_aloha: bool):
    jobs = []
    schemes = scheme_list(include_aloha)
    if exp == "load":
        for n in NODE_COUNTS:
            for sch in schemes:
                for s in range(1, runs + 1):
                    jobs.append(("load", replace(base, n_nodes=n, scheme=sch, seed=1000 * n + s)))
    elif exp == "loss":
        for p in LOSS_PROBS:
            for sch in schemes:
                for s in range(1, runs + 1):
                    jobs.append(("loss", replace(base, n_nodes=240, scheme=sch, loss_prob=p,
                                                 seed=240_000 + s)))
    elif exp == "rush":
        for prof in ("stress", "rush"):
            for sch in schemes:
                for s in range(1, runs + 1):
                    jobs.append(("rush", replace(base, n_nodes=240, scheme=sch,
                                                 profile=PROFILES[prof], seed=500_000 + s)))
    else:
        raise ValueError(exp)
    return jobs


def _run_job(job):
    exp, sc = job
    r = simulate(sc).as_dict()
    r["experiment"] = exp
    return r


def summarise(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["experiment"], r["scheme"], r["n_nodes"], r["loss_prob"], r["profile"])].append(r)
    out = []
    for (exp, sch, n, p, prof), rs in sorted(groups.items()):
        rec = {"experiment": exp, "scheme": sch, "label": SCHEME_LABELS.get(sch, sch),
               "n_nodes": n, "loss_prob": p, "profile": prof, "runs": len(rs)}
        for m in METRICS:
            mu, ci = mean_ci([r[m] for r in rs])
            rec[m] = mu
            rec[m + "_ci"] = ci
        out.append(rec)
    return out


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def _setup_style():
    plt.rcParams.update({
        "font.family": "serif", "font.size": 12, "axes.labelsize": 13,
        "axes.titlesize": 13, "legend.fontsize": 10.5, "xtick.labelsize": 11,
        "ytick.labelsize": 11, "axes.spines.top": False, "axes.spines.right": False,
    })


def _sel(summary, exp, **kw):
    return [r for r in summary if r["experiment"] == exp and all(r[k] == v for k, v in kw.items())]


def _schemes_in(rows):
    order = list(STYLE)
    present = {r["scheme"] for r in rows}
    return [s for s in order if s in present]


def _line(ax, rows, scheme, x_key, y_key, scale=1.0):
    rr = sorted([r for r in rows if r["scheme"] == scheme], key=lambda r: r[x_key])
    if not rr:
        return
    c, mk, ls = STYLE.get(scheme, ("k", "o", "-"))
    x = [r[x_key] * scale for r in rr]
    ax.errorbar(x, [r[y_key] for r in rr], yerr=[r[y_key + "_ci"] for r in rr],
                label=SCHEME_LABELS.get(scheme, scheme), color=c, marker=mk, linestyle=ls,
                capsize=3, linewidth=1.8, markersize=5.5)


def _legend_below(fig, axes, ncol=2):
    ax0 = axes[0] if isinstance(axes, (list, tuple, np.ndarray)) else axes
    h, l = ax0.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=ncol, frameon=False, bbox_to_anchor=(0.5, 0.0))


def _save(fig, path, bottom):
    fig.tight_layout(rect=[0, bottom, 1, 1])
    fig.savefig(path, dpi=300)
    plt.close(fig)


def plot_load(summary, figdir):
    rows = _sel(summary, "load")
    if not rows:
        return
    schemes = _schemes_in(rows)

    # Fig 2: delay (mean and 95th percentile)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    for s in schemes:
        _line(axes[0], rows, s, "n_nodes", "delay_mean_ms")
        _line(axes[1], rows, s, "n_nodes", "delay_p95_ms")
    axes[0].set_ylabel("Mean end-to-end delay (ms)")
    axes[1].set_ylabel("95th-percentile delay (ms)")
    for ax in axes:
        ax.set_xlabel("Number of parking sensor nodes (N)")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.set_yscale("log")
    _legend_below(fig, axes, ncol=2)
    _save(fig, os.path.join(figdir, "fig2_delay_vs_load_v2.png"), 0.20)

    # Fig 3: PDR and channel overhead
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    for s in schemes:
        _line(axes[0], rows, s, "n_nodes", "pdr")
        _line(axes[1], rows, s, "n_nodes", "overhead_kbps")
    axes[0].set_ylabel("Packet delivery ratio (%)")
    axes[1].set_ylabel("Channel overhead (kbps)")
    axes[1].set_yscale("log")
    for ax in axes:
        ax.set_xlabel("Number of nodes (N)")
        ax.grid(True, linestyle=":", alpha=0.6)
    _legend_below(fig, axes, ncol=2)
    _save(fig, os.path.join(figdir, "fig3_pdr_and_overhead_v2.png"), 0.20)

    # Fig 4: freshness of the server view
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    for s in schemes:
        _line(axes[0], rows, s, "n_nodes", "staleness_pct")
        _line(axes[1], rows, s, "n_nodes", "update_lat_p95_s")
    axes[0].set_ylabel("Wrong state shown (% of time)")
    axes[1].set_ylabel("95th-pct update latency (s)")
    for ax in axes:
        ax.set_xlabel("Number of nodes (N)")
        ax.set_yscale("log")
        ax.grid(True, linestyle=":", alpha=0.6)
    _legend_below(fig, axes, ncol=2)
    _save(fig, os.path.join(figdir, "fig4_staleness_vs_load_v2.png"), 0.20)

    # Fig 5: failure detection at N = 240
    r240 = sorted([r for r in rows if r["n_nodes"] == 240], key=lambda r: list(STYLE).index(r["scheme"]))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    names = [SCHEME_LABELS[r["scheme"]].replace(" (", "\n(") for r in r240]
    cols = [STYLE[r["scheme"]][0] for r in r240]
    y = np.arange(len(r240))
    axes[0].barh(y, [r["detect_mean_s"] for r in r240], xerr=[r["detect_mean_s_ci"] for r in r240],
                 color=cols, capsize=3)
    axes[0].set_xlabel("Time to detect dead sensor (s)")
    axes[1].barh(y, [r["false_alarms_per_node_hr"] for r in r240],
                 xerr=[r["false_alarms_per_node_hr_ci"] for r in r240], color=cols, capsize=3)
    axes[1].set_xlabel("False alarms per sensor-hour")
    axes[0].set_yticks(y, names, fontsize=9.5)
    axes[1].set_yticks(y, [""] * len(y))
    for ax in axes:
        ax.invert_yaxis()
        ax.grid(True, axis="x", linestyle=":", alpha=0.6)
    _save(fig, os.path.join(figdir, "fig5_failure_detection_v2.png"), 0.0)

    # Fig 6: trade-off - channel cost vs freshness vs detection, N = 240
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    for r in r240:
        c, mk, _ = STYLE[r["scheme"]]
        ax.scatter(r["overhead_kbps"], r["update_lat_p95_s"], s=110, color=c, marker=mk,
                   label=SCHEME_LABELS[r["scheme"]], zorder=3)
        ax.annotate(f"PDR {r['pdr']:.1f}%\ndetect {r['detect_mean_s']:.0f} s",
                    (r["overhead_kbps"], r["update_lat_p95_s"]), textcoords="offset points",
                    xytext=(8, 6), fontsize=9)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Channel overhead (kbps)  <- cheaper")
    ax.set_ylabel("95th-pct update latency (s)  <- fresher")
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    _legend_below(fig, ax, ncol=2)
    _save(fig, os.path.join(figdir, "fig6_tradeoff_N240_v2.png"), 0.22)


def plot_loss(summary, figdir):
    rows = _sel(summary, "loss")
    if not rows:
        return
    schemes = _schemes_in(rows)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
    for s in schemes:
        _line(axes[0], rows, s, "loss_prob", "pdr", scale=100)
        _line(axes[1], rows, s, "loss_prob", "staleness_pct", scale=100)
        _line(axes[2], rows, s, "loss_prob", "false_alarms_per_node_hr", scale=100)
    axes[0].set_ylabel("Packet delivery ratio (%)")
    axes[1].set_ylabel("Wrong state shown (% of time)")
    axes[1].set_yscale("log")
    axes[2].set_ylabel("False alarms / sensor-hour")
    axes[2].set_yscale("symlog", linthresh=0.01)
    for ax in axes:
        ax.set_xlabel("Random frame loss (%)  [N = 240]")
        ax.grid(True, linestyle=":", alpha=0.6)
    _legend_below(fig, axes, ncol=3)
    _save(fig, os.path.join(figdir, "fig7_loss_sweep_v2.png"), 0.18)


def plot_rush(summary, figdir):
    rows = _sel(summary, "rush")
    if not rows:
        return
    schemes = _schemes_in(rows)
    metrics = [("pdr", "Packet delivery ratio (%)", False),
               ("update_lat_p95_s", "95th-pct update latency (s)", True),
               ("overhead_kbps", "Channel overhead (kbps)", True)]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8))
    width = 0.38
    x = np.arange(len(schemes))
    for ax, (m, lab, log) in zip(axes, metrics):
        for k, (prof, hatch) in enumerate((("stress", ""), ("rush", "//"))):
            vals, errs = [], []
            for s in schemes:
                r = [q for q in rows if q["scheme"] == s and q["profile"] == prof]
                vals.append(r[0][m] if r else np.nan)
                errs.append(r[0][m + "_ci"] if r else 0)
            ax.bar(x + (k - 0.5) * width, vals, width, yerr=errs, capsize=2,
                   color=[STYLE[s][0] for s in schemes], hatch=hatch, edgecolor="black",
                   linewidth=0.6, label=("Constant stress traffic" if prof == "stress"
                                         else "Quiet lot + rush hour"))
        ax.set_ylabel(lab)
        if log:
            ax.set_yscale("log")
        ax.set_xticks(x, [s.replace("periodic_", "Per ").replace("p6", ".6").replace("proposed", "Proposed")
                          .replace("uncoord", "Base 2").replace("aloha", "ALOHA") for s in schemes],
                      rotation=30, fontsize=10)
        ax.grid(True, axis="y", linestyle=":", alpha=0.6)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False)
    _save(fig, os.path.join(figdir, "fig8_rush_hour_v2.png"), 0.10)


# ---------------------------------------------------------------------------
def print_table(summary):
    def fmt(r, m, d=2):
        return f"{r[m]:.{d}f}±{r[m + '_ci']:.{d}f}"
    for exp in ("load", "loss", "rush"):
        rows = [r for r in summary if r["experiment"] == exp]
        if not rows:
            continue
        print(f"\n=== Experiment: {exp} ===")
        print(f"{'scheme':14s} {'N':>4s} {'loss':>5s} {'profile':>7s} | {'PDR %':>12s} {'delay ms':>11s} "
              f"{'ovh kbps':>13s} {'stale %':>12s} {'lat95 s':>11s} {'detect s':>11s} {'FA/n-h':>10s}")
        for r in rows:
            print(f"{r['scheme']:14s} {r['n_nodes']:4d} {r['loss_prob']:5.2f} {r['profile']:>7s} | "
                  f"{fmt(r, 'pdr'):>12s} {fmt(r, 'delay_mean_ms'):>11s} {fmt(r, 'overhead_kbps'):>13s} "
                  f"{fmt(r, 'staleness_pct', 3):>12s} {fmt(r, 'update_lat_p95_s', 3):>11s} "
                  f"{fmt(r, 'detect_mean_s', 1):>11s} {fmt(r, 'false_alarms_per_node_hr'):>10s}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", choices=["all", "load", "loss", "rush"], default="all")
    ap.add_argument("--runs", type=int, default=30, help="independent seeds per point (default 30)")
    ap.add_argument("--t-sim", type=float, default=600.0, help="simulated seconds per run (default 600)")
    ap.add_argument("--fail-frac", type=float, default=0.10, help="fraction of sensors that die (default 0.10)")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out", default="results_v2")
    ap.add_argument("--quick", action="store_true", help="5 runs, 300 s - for a fast check")
    ap.add_argument("--include-aloha", action="store_true",
                    help="also run v1's Baseline 2 without carrier sensing")
    ap.add_argument("--plot-only", action="store_true", help="redraw figures from existing summary_v2.json")
    args = ap.parse_args()

    if args.quick:
        args.runs, args.t_sim = 5, 300.0

    os.makedirs(os.path.join(args.out, "figures"), exist_ok=True)
    figdir = os.path.join(args.out, "figures")
    _setup_style()

    if args.plot_only:
        with open(os.path.join(args.out, "summary_v2.json")) as f:
            summary = json.load(f)
    else:
        base = Scenario(n_nodes=1, scheme=PROPOSED, seed=0, t_sim=args.t_sim, fail_frac=args.fail_frac)
        exps = ["load", "loss", "rush"] if args.exp == "all" else [args.exp]
        jobs = []
        for e in exps:
            jobs += build_jobs(e, args.runs, base, args.include_aloha)
        # biggest jobs first so the worker pool stays balanced
        jobs.sort(key=lambda j: -j[1].n_nodes / (j[1].scheme.interval if j[1].scheme.kind == "periodic" else 10))
        print(f"Running {len(jobs)} simulations on {args.workers} worker(s) "
              f"({args.runs} runs/point, T_SIM = {args.t_sim:g} s)...")
        t0 = time.time()
        rows = []
        with Pool(args.workers) as pool:
            for k, r in enumerate(pool.imap_unordered(_run_job, jobs, chunksize=1), 1):
                rows.append(r)
                if k % max(1, len(jobs) // 20) == 0 or k == len(jobs):
                    print(f"  {k}/{len(jobs)} done  ({time.time() - t0:.0f} s)", flush=True)
        rows.sort(key=lambda r: (r["experiment"], r["scheme"], r["n_nodes"], r["loss_prob"], r["profile"], r["seed"]))
        summary = summarise(rows)
        write_csv(os.path.join(args.out, "raw_runs_v2.csv"), rows)
        write_csv(os.path.join(args.out, "summary_v2.csv"), summary)
        with open(os.path.join(args.out, "summary_v2.json"), "w") as f:
            json.dump(summary, f, indent=1)

    print_table(summary)
    plot_load(summary, figdir)
    plot_loss(summary, figdir)
    plot_rush(summary, figdir)
    print(f"\nSaved results to {args.out}/ and figures to {figdir}/")


if __name__ == "__main__":
    main()
