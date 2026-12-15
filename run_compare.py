"""Compare a spiking backend (Brian2 or Lava) with the Python version.

The backend and the Python SPF see the same scenarios, the same random maps,
the same sensor readings, the same N and the same spike-time step dt_q.
The runs use pose tracking (start known to about 0.3 m), because global
localization needs thousands of particles, which is too slow in Brian2 and Lava.
Each finished run is saved in compare_runs/, so the script can stop and resume.

Usage:
    python run_compare.py --backend brian2               # 10 runs, N = 300, dt_q = 1/8
    python run_compare.py --backend lava                 # 4 runs, N = 100, dt_q = 1/2
    python run_compare.py --backend lava --runs 2        # fewer runs
    python run_compare.py --backend brian2 --report      # only make the table and plot
Writes results_<backend>.json and figures/<backend>_vs_python.png.
Lava needs Python 3.10 (pip install lava-nc). Brian2 needs pip install brian2.
"""
import argparse
import json
import os
import time
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

from filters import SpikingPF, run_filter
from scenarios import SCENARIOS, SensorModel

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "compare_runs")
DEFAULTS = {"brian2": dict(runs=10, n=300, dt_q=1 / 8), "lava": dict(runs=4, n=100, dt_q=1 / 2)}
BURN_IN = 100


def run_path(scen, kind, n, dt_q, seed):
    return os.path.join(RUNS, f"{scen}_{kind}_n{n}_dq{dt_q:g}_s{seed}.npz")


def one(args):
    scen, seed, n, kind, dt_q = args
    path = run_path(scen, kind, n, dt_q, seed)
    if os.path.exists(path):
        return path
    from run_experiments import default_sensor
    sc = SCENARIOS[scen](sensor=SensorModel(**default_sensor(scen)))
    truth = sc.simulate(np.random.default_rng(10_000 + seed))
    made = []

    def make(s, n_, g):
        if kind == "brian2":
            from brian2_spf import Brian2SPF
            f = Brian2SPF(s, n_, g, dt_q=dt_q)
        elif kind == "lava":
            import warnings
            warnings.filterwarnings("ignore")
            from lava_spf import LavaSPF
            f = LavaSPF(s, n_, g, dt_q=dt_q)
        else:  # Python SPF with the same spike-time step
            f = SpikingPF(s, n_, g, dt_q=dt_q)
        made.append(f)
        return f
    t0 = time.time()
    try:
        r = run_filter(make, sc, truth, n, seed, tracking=True)
    finally:
        if made and hasattr(made[0], "close"):
            made[0].close()
    np.savez(path, err=r["err"], resample_frac=r["resample_frac"], secs=time.time() - t0)
    return path


def report(backend, n, runs, dt_q):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from run_experiments import style, TEXT2
    colors = {"python": "#257de0", backend: "#f47230"}
    out = {}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, scen in zip(axes, SCENARIOS):
        out[scen] = {}
        for kind in ("python", backend):
            files = [run_path(scen, kind, n, dt_q, s) for s in range(runs)]
            files = [f for f in files if os.path.exists(f)]
            if not files:
                continue
            d = [np.load(f) for f in files]
            E = np.array([x["err"] for x in d])
            rm = np.sqrt((E[:, BURN_IN:] ** 2).mean(1))
            fail = E[:, -200:].mean(1) > 2.0
            out[scen][kind] = dict(runs=len(d), rmse_median=float(np.median(rm)),
                                   rmse_per_run=[float(v) for v in rm],
                                   fail_rate=float(fail.mean()),
                                   resample_frac=float(np.mean([x["resample_frac"] for x in d])),
                                   secs_per_run=float(np.mean([x["secs"] for x in d])))
            t = np.arange(E.shape[1]) * 0.1
            label = {"python": "Python SPF", "brian2": "Brian2 SPF", "lava": "Lava SPF"}[kind]
            ax.plot(t, np.median(E, 0), color=colors[kind], lw=2, label=label)
            ax.fill_between(t, np.percentile(E, 25, 0), np.percentile(E, 75, 0),
                            color=colors[kind], alpha=0.12, lw=0)
        ax.set_yscale("log")
        ax.set_ylim(0.03, 20)
        ax.set_xlabel("time [s]", color=TEXT2)
        ax.set_ylabel("position error [m] (median, IQR band)", color=TEXT2)
        ax.set_title({"robot2d": "2D ground robot", "drone3d": "3D drone"}[scen]
                     + f", N = {n}", loc="left")
        style(ax)
    axes[0].legend(fontsize=9, frameon=False)
    fig.tight_layout()
    os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
    fig.savefig(os.path.join(HERE, "figures", f"{backend}_vs_python.png"), dpi=130)
    with open(os.path.join(HERE, f"results_{backend}.json"), "w") as f:
        json.dump(dict(backend=backend, n=n, dt_q=dt_q, results=out), f, indent=1)
    for scen, d in out.items():
        for kind, s in d.items():
            print(f"{scen:8s} {kind:7s} runs {s['runs']:2d}  median RMSE {s['rmse_median']:.3f} m  "
                  f"fail {s['fail_rate']:.0%}  resample {s['resample_frac']:.0%}  "
                  f"{s['secs_per_run']:.1f} s/run")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["brian2", "lava"])
    ap.add_argument("--runs", type=int)
    ap.add_argument("--n", type=int)
    ap.add_argument("--dt_q", type=float)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--scenarios", default="robot2d,drone3d")
    ap.add_argument("--report", action="store_true", help="only build the report")
    ap.add_argument("--one", nargs=5, help=argparse.SUPPRESS)  # internal: one run
    a = ap.parse_args()
    if a.one:
        scen, seed, n, kind, dt_q = a.one
        one((scen, int(seed), int(n), kind, float(dt_q)))
        return
    d = DEFAULTS[a.backend]
    runs, n, dt_q = a.runs or d["runs"], a.n or d["n"], a.dt_q or d["dt_q"]
    os.makedirs(RUNS, exist_ok=True)
    if not a.report:
        jobs = [(s, seed, n, k, dt_q) for s in a.scenarios.split(",") for seed in range(runs)
                for k in (a.backend, "python")]
        # each run is a fresh Python process (Lava starts its own processes)
        def launch(j):
            args = [sys.executable, os.path.abspath(__file__), "--one", *map(str, j)]
            r = subprocess.run(args, capture_output=True, text=True)
            if r.returncode:
                print(r.stderr[-2000:], flush=True)
            return run_path(j[0], j[3], j[2], j[4], j[1])
        with ThreadPoolExecutor(a.workers) as ex:
            for fut in as_completed([ex.submit(launch, j) for j in jobs]):
                p = fut.result()
                print("done" if os.path.exists(p) else "FAILED", os.path.basename(p), flush=True)
    report(a.backend, n, runs, dt_q)


if __name__ == "__main__":
    main()
