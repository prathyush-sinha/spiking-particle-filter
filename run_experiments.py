"""Monte Carlo experiments for the spiking particle filter.

Usage:  python run_experiments.py [--runs 30] [--quick] [--parts main,particles,outliers,hardware] [--out DIR]
Writes figures/*.png and results.json next to this file (the published results).
With --quick (6 runs) the output goes to quick_check/ instead, so the published
results are not overwritten. --out DIR sets another output folder.
"""
import argparse
import json
import os
from multiprocessing import Pool

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from filters import FILTERS, SpikingPF, StandardPF, run_filter  # noqa: E402
from scenarios import SCENARIOS, SensorModel  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")

# Fixed colour per filter (categorical slots in fixed order, never cycled).
COLORS = {
    "SPF proposed (latency-STDP + spiking resampling)": "#257de0",
    "Standard PF (Gaussian)": "#f47230",
    "Tuned PF (robust + ESS resampling + roughening + recovery)": "#00b894",
    "Standard PF (robust)": "#f2a600",
    "SPF latency-STDP, no resampling": "#ee7fac",
    "SPF paper (additive STDP, no resampling)": "#008a17",
    "SPF, no surprise recovery": "#6a4ce2",
}
SHORT = {
    "SPF proposed (latency-STDP + spiking resampling)": "SPF proposed",
    "Standard PF (Gaussian)": "Standard PF (Gaussian)",
    "Tuned PF (robust + ESS resampling + roughening + recovery)": "Tuned PF",
    "Standard PF (robust)": "Standard PF (robust)",
    "SPF latency-STDP, no resampling": "SPF, no resampling",
    "SPF paper (additive STDP, no resampling)": "SPF as in paper",
    "SPF, no surprise recovery": "SPF, no recovery",
}
TEXT2 = "#666666"
CONV_M = 0.5           # "locked on": error < 0.5 m for 5 s in a row
FAIL_M = 1.0           # a run fails if it never locks on, or mean error over the last 20 s > 1 m


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT2, labelsize=8)
    ax.grid(True, color="#eeeeee", lw=0.8)
    ax.set_axisbelow(True)


def conv_time(err, dt, thr=CONV_M, hold=50):
    """First time after which the error stays below thr for hold steps."""
    ok = err < thr
    for t in range(len(err) - hold):
        if ok[t:t + hold].all():
            return t * dt
    return np.nan


# ---------------------------------------------------------------------------
# job runner (one Monte Carlo run = one job)
# ---------------------------------------------------------------------------
def make_filter(spec):
    kind, kw = spec
    if kind in FILTERS:
        return FILTERS[kind]
    if kind == "spf":
        return lambda sc, n, rng: SpikingPF(sc, n, rng, **kw)
    if kind == "pf":
        return lambda sc, n, rng: StandardPF(sc, n, rng, **kw)
    raise ValueError(kind)


def job(args):
    scen, sensor_kw, spec, n, seed, keep = args
    sc = SCENARIOS[scen](sensor=SensorModel(**sensor_kw))
    truth = sc.simulate(np.random.default_rng(10_000 + seed))
    r = run_filter(make_filter(spec), sc, truth, n, seed)
    err = r["err"]
    conv = conv_time(err, sc.dt)
    k0 = int(round(conv / sc.dt)) if np.isfinite(conv) else 0
    out = dict(
        rmse=float(np.sqrt(np.mean(err[k0:] ** 2))),       # tracking RMSE after lock-on
        fail=bool(not np.isfinite(conv) or np.mean(err[-200:]) > FAIL_M),
        conv=float(conv),
        resample_frac=r["resample_frac"], wall_ms=r["wall"] * 1e3,
        spikes=r["spikes_per_step"],
    )
    if keep:
        out.update(err=err, ess=r["ess"], est=r["est"], truth=truth[0])
        if seed == 0:  # keep the map of run 0 for the trajectory plot
            occ = sc.map.occ
            out["map"] = occ if sc.dim == 2 else occ[:, :, int(1.6 / sc.map.res)]
            out["map_size"] = sc.map.size[:2]
    return out


def run_many(pool, scen, spec, n, runs, sensor_kw=None, keep=False):
    sensor_kw = sensor_kw or default_sensor(scen)
    return pool.map(job, [(scen, sensor_kw, spec, n, s, keep) for s in range(runs)])


def default_sensor(scen):
    return dict(sigma=0.03, sigma_rel=0.01, p_short=0.05, p_drop=0.05,
                max_range=8.0 if scen == "robot2d" else 12.0, sigma_filter=0.15)


def nn(v):
    return np.nan if v is None else v


def summary(rs):
    rm = np.array([r["rmse"] for r in rs])
    fl = np.array([r["fail"] for r in rs])
    cv = np.array([r["conv"] for r in rs])
    good = ~fl
    return dict(
        rmse_median=float(np.median(rm[good])) if good.any() else None,
        rmse_mean_success=float(rm[good].mean()) if good.any() else None,
        fail_rate=float(fl.mean()),
        conv_median_s=float(np.nanmedian(cv[good])) if np.isfinite(cv[good]).any() else None,
        resample_frac=float(np.mean([r["resample_frac"] for r in rs])),
        wall_ms=float(np.mean([r["wall_ms"] for r in rs])),
        spikes_per_step=float(np.mean([r["spikes"] for r in rs])),
    )


# ---------------------------------------------------------------------------
# experiments
# ---------------------------------------------------------------------------
def exp_main(pool, runs, n=1000):
    res = {}
    for scen in SCENARIOS:
        res[scen] = {}
        for name in FILTERS:
            rs = run_many(pool, scen, (name, {}), n, runs, keep=True)
            res[scen][name] = rs
            s = summary(rs)
            print(f"[main] {scen:8s} {SHORT[name]:24s} rmse {s['rmse_median']}  "
                  f"fail {s['fail_rate']:.2f}  conv {s['conv_median_s']}  "
                  f"resample {s['resample_frac']:.2f}", flush=True)
    return res


def plot_main(res):
    sc_objs = {k: SCENARIOS[k]() for k in SCENARIOS}
    # 1. error vs time (median and inter-quartile band)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, scen in zip(axes, SCENARIOS):
        dt = sc_objs[scen].dt
        for name, rs in res[scen].items():
            E = np.array([r["err"] for r in rs])
            t = np.arange(E.shape[1]) * dt
            med = np.nanmedian(E, 0)
            ax.plot(t, med, color=COLORS[name], lw=2, label=SHORT[name])
            ax.fill_between(t, np.nanpercentile(E, 25, 0), np.nanpercentile(E, 75, 0),
                            color=COLORS[name], alpha=0.12, lw=0)
        ax.set_yscale("log")
        ax.set_ylim(0.005, 30)
        ax.set_xlabel("time [s]", color=TEXT2)
        ax.set_ylabel("position error [m] (median, IQR band)", color=TEXT2)
        ax.set_title({"robot2d": "2D ground robot", "drone3d": "3D drone"}[scen], loc="left")
        style(ax)
    axes[1].legend(fontsize=8, frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "error_vs_time.png"), dpi=130)
    plt.close(fig)

    # 2. ESS vs time
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))
    for ax, scen in zip(axes, SCENARIOS):
        dt = sc_objs[scen].dt
        for name, rs in res[scen].items():
            S = np.array([r["ess"] for r in rs])
            t = np.arange(S.shape[1]) * dt
            ax.plot(t, np.nanmedian(S, 0), color=COLORS[name], lw=1.5, label=SHORT[name])
        ax.set_yscale("log")
        ax.set_xlabel("time [s]", color=TEXT2)
        ax.set_ylabel("ESS / N before resampling (median)", color=TEXT2)
        ax.set_title({"robot2d": "2D ground robot", "drone3d": "3D drone"}[scen], loc="left")
        style(ax)
    axes[0].legend(fontsize=8, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "ess_vs_time.png"), dpi=130)
    plt.close(fig)

    # 3. example trajectories (run 0) on the map of run 0
    show = ["SPF proposed (latency-STDP + spiking resampling)", "Standard PF (Gaussian)"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.4),
                             gridspec_kw=dict(width_ratios=[1, 1, 1.1]))
    for ax, scen in zip(axes[:2], SCENARIOS):
        r0 = res[scen][show[0]][0]
        sx, sy = r0["map_size"]
        ax.imshow(r0["map"].T, origin="lower", extent=[0, sx, 0, sy], cmap="Greys",
                  vmin=0, vmax=1.4, interpolation="nearest")
        tr = r0["truth"]
        ax.plot(tr[:, 0], tr[:, 1], color="#191919", lw=2.2, label="true path")
        for name in show:
            e = res[scen][name][0]["est"]
            ax.plot(e[:, 0], e[:, 1], color=COLORS[name], lw=1.2, label=SHORT[name])
        ax.plot(*tr[0, :2], "o", color="#191919", ms=7)
        ax.set_xlim(0, sx); ax.set_ylim(0, sy); ax.set_aspect("equal")
        ax.set_title({"robot2d": "2D robot, run 0 (map, metres)",
                      "drone3d": "3D drone, run 0 (top view, walls at z = 1.6 m)"}[scen],
                     loc="left", fontsize=10)
        ax.tick_params(colors=TEXT2, labelsize=8)
    axes[0].legend(fontsize=8, frameon=True, loc="lower left")
    ax = axes[2]
    tr = res["drone3d"][show[0]][0]["truth"]
    t = np.arange(len(tr)) * 0.1
    ax.plot(t, tr[:, 2], color="#191919", lw=2.2, label="true height")
    for name in show:
        e = res["drone3d"][name][0]["est"]
        ax.plot(t, e[:, 2], color=COLORS[name], lw=1.2, label=SHORT[name])
    ax.set_ylim(0, 6)
    ax.set_xlabel("time [s]", color=TEXT2)
    ax.set_ylabel("height z [m]", color=TEXT2)
    ax.set_title("3D drone, run 0: height", loc="left", fontsize=10)
    style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "trajectories.png"), dpi=130)
    plt.close(fig)


def plot_sweep_n(ns, out, names):
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5))
    for j, scen in enumerate(SCENARIOS):
        for name in names:
            rm = [nn(s["rmse_median"]) for s in out[scen][name]]
            fr = [s["fail_rate"] * 100 for s in out[scen][name]]
            axes[0, j].plot(ns, rm, "o-", color=COLORS[name], lw=2, ms=6, label=SHORT[name])
            axes[1, j].plot(ns, fr, "o-", color=COLORS[name], lw=2, ms=6, label=SHORT[name])
        for i in range(2):
            axes[i, j].set_xscale("log")
            axes[i, j].set_xticks(ns, [str(n) for n in ns])
            style(axes[i, j])
        axes[0, j].set_yscale("log")
        axes[1, j].set_ylim(-3, 103)
        axes[0, j].set_ylabel("median RMSE [m]", color=TEXT2)
        axes[1, j].set_ylabel("failed runs [%]", color=TEXT2)
        axes[1, j].set_xlabel("number of particles N", color=TEXT2)
        axes[0, j].set_title({"robot2d": "2D ground robot", "drone3d": "3D drone"}[scen], loc="left")
    axes[0, 1].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "sweep_particles.png"), dpi=130)
    plt.close(fig)


def exp_sweep_n(pool, runs):
    names = ["SPF proposed (latency-STDP + spiking resampling)", "Standard PF (Gaussian)",
             "Tuned PF (robust + ESS resampling + roughening + recovery)"]
    ns = [100, 300, 1000, 3000, 10000]
    out = {}
    for scen in SCENARIOS:
        out[scen] = {name: [summary(run_many(pool, scen, (name, {}), n, runs)) for n in ns]
                     for name in names}
        print(f"[sweep N] {scen} done", flush=True)
    plot_sweep_n(ns, out, names)
    return dict(N=ns, results=out)


def exp_sweep_outliers(pool, runs, n=1000):
    names = ["SPF proposed (latency-STDP + spiking resampling)", "Standard PF (Gaussian)",
             "Tuned PF (robust + ESS resampling + roughening + recovery)"]
    ps = [0.0, 0.1, 0.2, 0.3]
    scen = "drone3d"
    out = {}
    for name in names:
        out[name] = []
        for p in ps:
            kw = default_sensor(scen)
            kw["p_short"] = p
            out[name].append(summary(run_many(pool, scen, (name, {}), n, runs, sensor_kw=kw)))
    print("[sweep outliers] done", flush=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    for name in names:
        ax.plot([p * 100 for p in ps], [nn(s["rmse_median"]) for s in out[name]], "o-",
                color=COLORS[name], lw=2, ms=6, label=SHORT[name])
    ax.set_xlabel("short (clutter) readings per beam [%]", color=TEXT2)
    ax.set_ylabel("median RMSE [m]", color=TEXT2)
    ax.set_title("3D drone, N = 1000: robustness to outliers", loc="left")
    style(ax)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "sweep_outliers.png"), dpi=130)
    plt.close(fig)
    return dict(p_short=ps, results=out)


def exp_hardware(pool, runs, n=1000):
    """Neuromorphic non-idealities: spike-time resolution and spike jitter."""
    scen = "drone3d"
    dts = [1 / 64, 1 / 16, 1 / 4, 1.0, 2.0, 4.0]
    jits = [0.0, 0.1, 0.5, 1.0, 2.0, 4.0]
    out = dict(dt_q=dts, jitter=jits, by_dt=[], by_jitter=[])
    for d in dts:
        out["by_dt"].append(summary(run_many(pool, scen, ("spf", dict(dt_q=d)), n, runs)))
    for j in jits:
        out["by_jitter"].append(summary(run_many(pool, scen, ("spf", dict(jitter=j)), n, runs)))
    print("[hardware] done", flush=True)
    ref = summary(run_many(pool, scen, ("Tuned PF (robust + ESS resampling + roughening + recovery)", {}), n, runs))
    out["tuned_pf_reference"] = ref
    c = COLORS["SPF proposed (latency-STDP + spiking resampling)"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    axes[0].plot(dts, [nn(s["rmse_median"]) for s in out["by_dt"]], "o-", color=c, lw=2, ms=6)
    axes[0].set_xscale("log", base=2)
    axes[0].set_xlabel("spike-time resolution dt_q [units of tau]", color=TEXT2)
    axes[1].plot(jits, [nn(s["rmse_median"]) for s in out["by_jitter"]], "o-", color=c, lw=2, ms=6)
    axes[1].set_xlabel("spike-time jitter std [units of tau]", color=TEXT2)
    axes[0].set_ylabel("median RMSE [m]", color=TEXT2)
    top = np.nanmax([nn(s["rmse_median"]) for s in out["by_dt"] + out["by_jitter"]])
    axes[0].set_ylim(0, 1.3 * top)
    for ax in axes:
        ax.axhline(ref["rmse_median"], color=COLORS["Tuned PF (robust + ESS resampling + roughening + recovery)"],
                   lw=1.5, ls="--")
        style(ax)
    axes[1].text(jits[-1], ref["rmse_median"], "Tuned PF (float64)", fontsize=8, color=TEXT2,
                 ha="right", va="bottom")
    fig.suptitle("3D drone, N = 1000: SPF accuracy under spiking hardware limits", x=0.02,
                 ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "hardware_sensitivity.png"), dpi=130)
    plt.close(fig)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--parts", default="main,particles,outliers,hardware",
                    help="comma list of: main, particles, outliers, hardware")
    ap.add_argument("--out", default=None,
                    help="output folder for results.json and figures/ "
                         "(default: this folder; with --quick: quick_check/)")
    a = ap.parse_args()
    runs = 6 if a.quick else a.runs
    parts = a.parts.split(",")
    global FIG
    out_dir = a.out or (os.path.join(HERE, "quick_check") if a.quick else HERE)
    FIG = os.path.join(out_dir, "figures")
    os.makedirs(FIG, exist_ok=True)
    path = os.path.join(out_dir, "results.json")
    out = json.load(open(path)) if os.path.exists(path) else {}
    with Pool(os.cpu_count()) as pool:
        if "main" in parts:
            main_res = exp_main(pool, runs)
            plot_main(main_res)
            out["runs"] = runs
            out["main"] = {s: {SHORT[k]: summary(v) for k, v in d.items()}
                           for s, d in main_res.items()}
            del main_res
        if "particles" in parts:
            out["sweep_particles"] = exp_sweep_n(pool, max(runs * 2 // 5, 4))
        if "outliers" in parts:
            out["sweep_outliers"] = exp_sweep_outliers(pool, max(runs * 2 // 5, 4))
        if "hardware" in parts:
            out["hardware"] = exp_hardware(pool, max(runs * 2 // 5, 4))
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    if "main" in out:
        print(json.dumps(out["main"], indent=1))
    print(f"Results: {path}")


if __name__ == "__main__":
    main()
