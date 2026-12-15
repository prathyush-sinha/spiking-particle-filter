"""Localisation demo: a target that does NOT move, in a random walled map.

The particles start uniform over the whole free space (the filter has no idea
where the target is). Each step the target takes a new noisy range scan from
the same place. Step by step the spiking particle filter concentrates the
particles on the true position.

Outputs (in figures/):
  localize_2d_steps.png   snapshots of the 2D particle cloud
  localize_3d_steps.png   snapshots of the 3D particle cloud (top and side view)
  localize_2d.gif, localize_3d.gif   animations of all steps
  localize_convergence.png  error and particle spread vs step, many random maps

Usage:  python localize.py [--maps 20] [--seed 3]
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

from filters import SpikingPF, StandardPF  # noqa: E402
from run_experiments import COLORS, SHORT, TEXT2, style  # noqa: E402
from scenarios import SCENARIOS  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
STEPS = 30
N = {"robot2d": 10000, "drone3d": 3000}
SPF_NAME = "SPF proposed (latency-STDP + spiking resampling)"


def make_static(sc):
    """The target does not move. The filter only adds small jitter."""
    if sc.dim == 2:
        q = np.array([0.03, 0.03, 0.02])

        def prop(x, u, rng):
            y = x + rng.normal(size=x.shape) * q
            y[:, 2] = (y[:, 2] + np.pi) % (2 * np.pi) - np.pi
            return y
    else:
        def prop(x, u, rng):
            y = x.copy()
            y[:, :3] += rng.normal(0, 0.03, (len(x), 3))
            y[:, 3:] = 0.0
            return y
    sc.propagate = prop
    return sc


def setup(scen, seed):
    rng = np.random.default_rng(seed)
    sc = make_static(SCENARIOS[scen](steps=STEPS))
    sc.new_map(rng)
    if sc.dim == 2:
        p = sc.map.sample_free(1, rng, min_clear=0.5)[0]
        pose = np.array([p[0], p[1], rng.uniform(-np.pi, np.pi)])
    else:
        p = sc.map.sample_free(1, rng, min_clear=0.5, lo=sc.fly_lo, hi=sc.fly_hi)[0]
        pose = np.r_[p, 0, 0, 0]
    truth = np.repeat(pose[None], STEPS, 0)
    z, m = sc.measure_truth(truth, rng)
    return sc, pose, z, m


def run(sc, z, m, make, n, seed, snapshots=False):
    """Run the filter for STEPS scans. Returns estimates, and optional snapshots
    (particles + weights after each measure phase)."""
    rng = np.random.default_rng(seed)
    f = make(sc, n, rng)
    snaps = [(np.asarray(f.x, float).copy(), np.asarray(f.w, float).copy())] if snapshots else None
    est = []
    u = np.zeros(0)
    for t in range(STEPS):
        if isinstance(f, SpikingPF):
            f.predict(u)
            f.measure(z[t], m[t])
            x, w = np.asarray(f.x, float), np.asarray(f.w, float)
            if snapshots:
                snaps.append((x.copy(), w.copy()))
            est.append((w[:, None] * x).sum(0))
            f.maybe_resample()
            f.maybe_inject()
        else:
            e, _ = f.step(u, z[t], m[t])
            est.append(e)
    return np.array(est), snaps


def spread(x, w, dim):
    mu = (w[:, None] * x[:, :dim]).sum(0)
    return float(np.sqrt((w * ((x[:, :dim] - mu) ** 2).sum(1)).sum()))


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
PART = "#257de0"
TRUE = "#ec4647"


def dot_size(w):
    """Dot area grows with the synaptic weight (w * N = 1 is an average particle)."""
    return 1.0 + 2.0 * np.minimum(w * len(w), 30.0)


def draw_2d(ax, sc, pose, x, w, k):
    occ = sc.map.occ
    sx, sy = sc.map.size
    ax.clear()
    ax.imshow(occ.T, origin="lower", extent=[0, sx, 0, sy], cmap="Greys", vmin=0, vmax=1.4,
              interpolation="nearest")
    s = dot_size(w)
    order = np.argsort(w)
    ax.scatter(x[order, 0], x[order, 1], s=s[order], color=PART, alpha=0.55, lw=0, zorder=2)
    ax.plot(*pose[:2], marker="o", ms=16, mfc="none", mec=TRUE, mew=2.0, zorder=3)
    ax.arrow(pose[0], pose[1], 0.9 * np.cos(pose[2]), 0.9 * np.sin(pose[2]),
             color=TRUE, width=0.06, length_includes_head=True, zorder=3)
    mu = (w[:, None] * x[:, :2]).sum(0)
    err = np.linalg.norm(mu - pose[:2])
    ax.set_xlim(0, sx); ax.set_ylim(0, sy); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    title = "start: uniform prior" if k == 0 else f"step {k}"
    ax.set_title(f"{title}\nspread {spread(x, w, 2):.2f} m, error {err:.2f} m", fontsize=9,
                 loc="left")


def draw_3d(ax_top, ax_side, sc, pose, x, w, k):
    sx, sy, sz = sc.map.size
    zi = int(pose[2] / sc.map.res)
    yi = int(pose[1] / sc.map.res)
    s = dot_size(w)
    order = np.argsort(w)
    for ax in (ax_top, ax_side):
        ax.clear()
    ax_top.imshow(sc.map.occ[:, :, zi].T, origin="lower", extent=[0, sx, 0, sy], cmap="Greys",
                  vmin=0, vmax=1.4, interpolation="nearest")
    ax_top.scatter(x[order, 0], x[order, 1], s=s[order], color=PART, alpha=0.5, lw=0)
    ax_top.plot(pose[0], pose[1], "o", ms=14, mfc="none", mec=TRUE, mew=2.0, zorder=3)
    ax_top.set_xlim(0, sx); ax_top.set_ylim(0, sy); ax_top.set_aspect("equal")
    ax_side.imshow(sc.map.occ[:, yi, :].T, origin="lower", extent=[0, sx, 0, sz], cmap="Greys",
                   vmin=0, vmax=1.4, interpolation="nearest")
    ax_side.scatter(x[order, 0], x[order, 2], s=s[order], color=PART, alpha=0.5, lw=0)
    ax_side.plot(pose[0], pose[2], "o", ms=14, mfc="none", mec=TRUE, mew=2.0, zorder=3)
    ax_side.set_xlim(0, sx); ax_side.set_ylim(0, sz); ax_side.set_aspect("equal")
    for ax in (ax_top, ax_side):
        ax.set_xticks([]); ax.set_yticks([])
    mu = (w[:, None] * x[:, :3]).sum(0)
    err = np.linalg.norm(mu - pose[:3])
    title = "start: uniform prior" if k == 0 else f"step {k}"
    ax_top.set_title(f"{title}\nspread {spread(x, w, 3):.2f} m, error {err:.2f} m", fontsize=9,
                     loc="left")


def snapshots_2d(seed):
    sc, pose, z, m = setup("robot2d", seed)
    _, snaps = run(sc, z, m, lambda s, n, g: SpikingPF(s, n, g), N["robot2d"], seed, True)
    ks = [0, 1, 2, 3, 5, 8, 12, 20, 30]
    fig, axes = plt.subplots(3, 3, figsize=(12, 12.6))
    for ax, k in zip(axes.flat, ks):
        draw_2d(ax, sc, pose, *snaps[k], k)
    fig.suptitle("2D localisation of a fixed robot (red ring and arrow = true position and "
                 "heading).\nBlue dots = particle neurons, dot size = synaptic weight.",
                 x=0.02, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "localize_2d_steps.png"), dpi=110)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 6.3))
    anim = FuncAnimation(fig, lambda k: draw_2d(ax, sc, pose, *snaps[k], k),
                         frames=len(snaps), interval=600)
    anim.save(os.path.join(FIG, "localize_2d.gif"), writer=PillowWriter(fps=2), dpi=80)
    plt.close(fig)


def snapshots_3d(seed):
    sc, pose, z, m = setup("drone3d", seed)
    _, snaps = run(sc, z, m, lambda s, n, g: SpikingPF(s, n, g), N["drone3d"], seed, True)
    ks = [0, 1, 2, 3, 5, 10]
    fig, axes = plt.subplots(2, len(ks), figsize=(3.3 * len(ks), 5.6),
                             gridspec_kw=dict(height_ratios=[4, 1.2]))
    for j, k in enumerate(ks):
        draw_3d(axes[0, j], axes[1, j], sc, pose, *snaps[k], k)
    axes[0, 0].set_ylabel("top view (x-y)", color=TEXT2)
    axes[1, 0].set_ylabel("side view (x-z)", color=TEXT2)
    fig.suptitle("3D localisation of a hovering drone (red ring = true position). "
                 "Walls are cut at the drone's height (top) and y-position (side).",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "localize_3d_steps.png"), dpi=110)
    plt.close(fig)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(5.5, 7.4), gridspec_kw=dict(height_ratios=[4, 1.4]))
    anim = FuncAnimation(fig, lambda k: draw_3d(a1, a2, sc, pose, *snaps[k], k),
                         frames=len(snaps), interval=600)
    anim.save(os.path.join(FIG, "localize_3d.gif"), writer=PillowWriter(fps=2), dpi=80)
    plt.close(fig)


def convergence(n_maps):
    filters = {
        SPF_NAME: lambda s, n, g: SpikingPF(s, n, g),
        "Standard PF (Gaussian)": lambda s, n, g: StandardPF(s, n, g, likelihood="gaussian"),
        "Tuned PF (robust + ESS resampling + roughening + recovery)":
            lambda s, n, g: StandardPF(s, n, g, likelihood="robust", ess_frac=0.5,
                                       roughen_k=0.2, surprise=2.0),
    }
    out = {}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, scen in zip(axes, ("robot2d", "drone3d")):
        out[scen] = {}
        for name, make in filters.items():
            E = []
            for seed in range(n_maps):
                sc, pose, z, m = setup(scen, 1000 + seed)
                est, _ = run(sc, z, m, make, N[scen], seed)
                E.append(np.linalg.norm(est[:, :sc.dim] - pose[:sc.dim], axis=1))
            E = np.array(E)
            ok = E[:, -1] < 0.3
            out[scen][SHORT[name]] = dict(
                maps=n_maps, success_rate=float(ok.mean()),
                median_error_by_step=[float(v) for v in np.median(E, 0)],
                steps_to_30cm_median=float(np.median([np.argmax(e < 0.3) + 1 for e in E[ok]]))
                if ok.any() else None)
            k = np.arange(1, STEPS + 1)
            ax.plot(k, np.median(E, 0), color=COLORS[name], lw=2,
                    label=f"{SHORT[name]} ({ok.mean():.0%} localised)")
            ax.fill_between(k, np.percentile(E, 25, 0), np.percentile(E, 75, 0),
                            color=COLORS[name], alpha=0.12, lw=0)
            print(f"[localize] {scen} {SHORT[name]:24s} success {ok.mean():.0%}", flush=True)
        ax.set_yscale("log")
        ax.set_xlabel("scan number (target does not move)", color=TEXT2)
        ax.set_ylabel("position error [m] (median, IQR band)", color=TEXT2)
        ax.set_title({"robot2d": f"2D, N = {N['robot2d']}, {n_maps} random maps",
                      "drone3d": f"3D, N = {N['drone3d']}, {n_maps} random maps"}[scen], loc="left")
        ax.legend(fontsize=8, frameon=False)
        style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "localize_convergence.png"), dpi=130)
    plt.close(fig)
    with open(os.path.join(HERE, "results_localize.json"), "w") as f:
        json.dump(out, f, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=3)
    a = ap.parse_args()
    os.makedirs(FIG, exist_ok=True)
    snapshots_2d(a.seed)
    snapshots_3d(a.seed)
    convergence(a.maps)


if __name__ == "__main__":
    main()
