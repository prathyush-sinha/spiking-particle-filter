"""Spiking particle filter (improved) and a standard particle filter baseline.

Spiking particle filter, one time step ("epoch") = predict + measure + (resample):

1. Predict ("update phase" in the paper).
   Each particle is a small group of state neurons. Their membrane potentials
   hold the particle state (position, heading or velocity) as continuous values.
   The motion model is applied to the membranes. Noise comes from the randomized
   leak and from noisy input currents.

2. Measure (latency coding + multiplicative STDP).
   For every beam k of the range scanner, a distance neuron holds the predicted
   range r_k(x_i): the ray cast from particle i to the first wall in the map
   (the paper's N_m^k membrane). An error neuron compares it with the sensor
   spike train. A particle inside a wall is inhibited by the map and never fires. Each particle neuron then fires ONE spike with latency
       t_i = tau * sum_k min(e_ik^2 / (2 sigma^2), c_clip) + jitter
   i.e. good particles fire early. The latency is quantized to the simulator
   time step dt_q. Then a multiplicative STDP rule with the sensor reference
   spike at t = 0 sets
       w_i <- w_i * exp(-t_i / tau)          (= w_i * likelihood_i)
   and divisive lateral inhibition normalizes the weights. This IS Bayes' rule.
   Per-beam clipping (c_clip = 4.5 = 3 sigma) makes the update robust to short
   (clutter) readings.

3. Resample only when needed (spiking systematic resampling).
   An ESS monitor checks N_eff = 1 / sum w_i^2. If N_eff < N * ess_frac,
   an integrate-and-fire "resampling neuron" reads the weights in order. Its
   membrane integrates w_i, and it fires once per 1/N of integrated weight.
   Each spike copies the particle being read. This is exactly systematic
   resampling. The copies get small noise (roughening) to avoid impoverishment.

4. Recover when lost (surprise neuron).
   If even the earliest particle spike is late (best per-beam cost > 2, i.e.
   no particle explains the readings), a surprise neuron fires. It re-seeds the
   10 % weakest particle neurons from the prior (the global spike generator).
   Without this, clipping makes a lost filter blind: all weights stay equal.

5. Adaptive STDP window (annealing).
   If the best particle fits poorly, the STDP time constant gets wider:
   w_i <- w_i * exp(-beta * t_i / tau), beta = min(1, 0.5 k / best cost).
   So one lucky wrong particle cannot take over during global localisation.
   When a particle fits well, beta = 1 and the update is exact Bayes again.

The paper-literal variant (``update='paper_additive'``, ``resample='none'``)
uses the additive pair-based STDP of Algorithm 1 (line 10) with the output
neuron firing after the y-th input spike, and never resamples.
"""
import time

import numpy as np


def weighted_mean(x, w):
    return (w[:, None] * x).sum(0)


def systematic_counts(w, u0):
    """Spike counts of an IF neuron that integrates w_1..w_N in order and fires
    each time its membrane crosses u0 + j/N (j = 0..N-1)."""
    n = len(w)
    c = np.cumsum(w)
    c[-1] = 1.0
    thresholds = u0 + np.arange(n) / n
    # spikes emitted while reading particle i = thresholds in (c_{i-1}, c_i]
    idx = np.searchsorted(c, thresholds, side="left")
    return np.minimum(idx, n - 1)


def particle_costs(sc, x, z, mask, c_clip):
    """Clipped cost of each particle (the drive of the error neurons).

    For each valid beam k the distance neurons hold the expected range of
    particle i (ray cast in the map). The error neurons compare it with the
    measured range. cost_i = sum_k min(e_ik^2 / (2 sigma^2), c_clip).
    A particle inside a wall gets cost = inf: the map inhibits it, so it never
    fires. Returns (cost (N,), number of valid beams), or (None, 0)."""
    k = int(mask.sum())
    if k == 0:
        return None, 0
    e, inside = sc.residuals(x, z, mask)
    sig = sc.sensor.sigma_filter
    cost = np.minimum(e ** 2 / (2 * sig ** 2), c_clip).sum(1)
    cost[inside] = np.inf
    return cost, k


class SpikingPF:
    def __init__(self, scenario, n, rng, update="latency_mult", resample="if_systematic",
                 tau=1.0, dt_q=1 / 32, c_clip=4.5, jitter=0.05, ess_frac=0.5,
                 roughen_k=0.2, surprise=2.0, inject_frac=0.1, temper=True,
                 y_frac=0.1, a_plus=0.5, a_minus=0.5):
        self.sc, self.n, self.rng = scenario, n, rng
        self.update, self.resample = update, resample
        self.tau, self.dt_q, self.c_clip, self.jitter = tau, dt_q, c_clip, jitter
        self.surprise, self.inject_frac = surprise, inject_frac
        self.temper = temper
        self.beta = 1.0
        self.lost = False
        self.n_inject = 0
        self.ess_frac, self.roughen_k = ess_frac, roughen_k
        self.y_frac, self.a_plus, self.a_minus = y_frac, a_plus / n, a_minus / n
        self.x = scenario.init_particles(n, rng).astype(np.float32)
        self.w = np.full(n, 1.0 / n, np.float32)
        self.n_resample = 0
        self.spikes = 0

    # ---- phase 1: predict ---------------------------------------------------
    def predict(self, u):
        self.x = self.sc.propagate(self.x.astype(np.float64), u, self.rng).astype(np.float32)

    # ---- phase 2: measure ---------------------------------------------------
    def spike_latencies(self, z, mask):
        """Time-to-first-spike of each particle neuron in the measure phase."""
        cost, k = particle_costs(self.sc, self.x, z, mask, self.c_clip)
        if cost is None or not np.isfinite(cost).any():
            return None
        # Surprise neuron: fires if even the earliest particle spike is late,
        # i.e. no particle explains the readings (track lost).
        self.lost = cost.min() / k > self.surprise if self.surprise else False
        # Homeostatic STDP window: if even the first spike is late (the best
        # particle fits poorly), widen the STDP time constant by 1/beta. This
        # tempers the update (annealing), so that one lucky wrong particle
        # cannot take over during global localization. A correct particle
        # has a per-beam cost of about 0.5, so then beta = 1 (exact Bayes).
        self.beta = min(1.0, 0.5 * k / max(cost.min(), 1e-9)) if self.temper else 1.0
        t = self.tau * cost
        if self.jitter > 0:
            t = t + self.rng.normal(0, self.jitter * self.tau, self.n)
        t = np.maximum(np.round(t / self.dt_q) * self.dt_q, 0.0)          # time quantization
        self.spikes += int(np.isfinite(t).sum()) + k                      # particle + sensor spikes
        return t.astype(np.float32)

    def measure(self, z, mask):
        t = self.spike_latencies(z, mask)
        if t is None:
            return
        if self.update == "latency_mult":
            # Multiplicative STDP with reference spike at t=0: w *= exp(-t/tau).
            # Shift by min(t) first: divisive inhibition removes it anyway, and
            # it keeps the synaptic values in range (no underflow).
            w = self.w * np.exp(-self.beta * (t - t.min()) / self.tau)
        elif self.update == "paper_additive":
            # Output neuron fires once y input spikes have arrived (paper III-A).
            y = max(1, int(self.y_frac * self.n))
            t_post = np.partition(t, y - 1)[y - 1]
            if not np.isfinite(t_post):                       # fewer than y spikes: no post spike, no update
                return
            dt = t_post - t                                   # post - pre
            dw = np.where(dt >= 0, self.a_plus * np.exp(-dt / self.tau),
                          -self.a_minus * np.exp(dt / self.tau))
            w = np.maximum(self.w + dw, 1e-6 / self.n)
        else:
            raise ValueError(self.update)
        if not np.isfinite(w.sum()) or w.sum() <= 0:          # no particle fired: keep the weights
            return
        self.w = (w / w.sum()).astype(np.float32)            # divisive inhibition

    # ---- phase 3: resample (event-triggered) ---------------------------------
    def maybe_resample(self):
        if self.resample == "none":
            return
        ess = 1.0 / np.sum(self.w.astype(np.float64) ** 2)
        if ess >= self.ess_frac * self.n:
            return
        self.n_resample += 1
        idx = systematic_counts(self.w.astype(np.float64), self.rng.uniform(0, 1.0 / self.n))
        self.spikes += self.n
        x = self.x[idx]
        if self.roughen_k > 0:
            spread = x.max(0) - x.min(0)
            sig = self.roughen_k * spread * self.n ** (-1.0 / x.shape[1])
            x = x + self.rng.normal(size=x.shape).astype(np.float32) * sig.astype(np.float32)
        self.x = x
        self.w = np.full(self.n, 1.0 / self.n, np.float32)

    # ---- recovery: re-seed particles from the prior when surprised ----------
    def maybe_inject(self):
        if not self.lost or not self.inject_frac:
            return
        self.n_inject += 1
        k = int(self.inject_frac * self.n)
        idx = np.argpartition(self.w, k)[:k]                  # weakest synapses
        self.x[idx] = self.sc.init_global(k, self.rng).astype(np.float32)
        self.w[idx] = 1.0 / self.n
        self.w /= self.w.sum()

    def step(self, u, z, mask):
        self.predict(u)
        self.measure(z, mask)
        est = weighted_mean(self.x.astype(np.float64), self.w.astype(np.float64))
        ess = 1.0 / np.sum(self.w.astype(np.float64) ** 2)
        self.maybe_resample()
        self.maybe_inject()
        return est, ess


class StandardPF:
    """Bootstrap SIR particle filter in float64 with log-weights.

Default: systematic resampling every step (textbook SIR).
With ess_frac / roughen_k it becomes a tuned conventional PF that uses the same
algorithmic tricks as the proposed SPF, but no spiking non-idealities.
"""

    def __init__(self, scenario, n, rng, likelihood="gaussian", eps=0.1,
                 ess_frac=None, roughen_k=0.0, surprise=None, inject_frac=0.1, temper=False):
        self.sc, self.n, self.rng = scenario, n, rng
        self.likelihood, self.eps = likelihood, eps
        self.ess_frac, self.roughen_k = ess_frac, roughen_k
        self.surprise, self.inject_frac = surprise, inject_frac
        self.temper = temper
        self.x = scenario.init_particles(n, rng)
        self.w = np.full(n, 1.0 / n)
        self.n_resample = 0
        self.spikes = 0

    def step(self, u, z, mask):
        self.x = self.sc.propagate(self.x, u, self.rng)
        lost = False
        if mask.any():
            sig = self.sc.sensor.sigma_filter
            e, inside = self.sc.residuals(self.x, z, mask)
            k = e.shape[1]
            if self.likelihood == "gaussian":
                ll = -(e ** 2 / (2 * sig ** 2)).sum(1)
            else:  # robust Gaussian + uniform outlier mixture
                g = np.exp(-e ** 2 / (2 * sig ** 2)) / (np.sqrt(2 * np.pi) * sig)
                ll = np.log((1 - self.eps) * g + self.eps / self.sc.sensor.max_range).sum(1)
            ll[inside] = -np.inf                       # particles inside walls
            if self.temper:                             # same annealing rule as the SPF
                c = np.minimum(e ** 2 / (2 * sig ** 2), 4.5).sum(1)
                c[inside] = np.inf
                if np.isfinite(c).any():
                    ll = ll * min(1.0, 0.5 * k / max(c.min(), 1e-9))
            if self.surprise:
                c = np.minimum(e ** 2 / (2 * sig ** 2), 4.5).sum(1)
                c[inside] = np.inf
                lost = c.min() / k > self.surprise
            with np.errstate(divide="ignore"):
                lw = np.log(self.w) + ll
            if np.isfinite(lw).any():
                lw -= lw.max()
                w = np.exp(lw)
                self.w = w / w.sum()
        est = weighted_mean(self.x, self.w)
        ess = 1.0 / np.sum(self.w ** 2)
        if self.ess_frac is None or ess < self.ess_frac * self.n:
            idx = systematic_counts(self.w, self.rng.uniform(0, 1.0 / self.n))
            self.x, self.w = self.x[idx], np.full(self.n, 1.0 / self.n)
            if self.roughen_k > 0:
                spread = self.x.max(0) - self.x.min(0)
                sig = self.roughen_k * spread * self.n ** (-1.0 / self.x.shape[1])
                self.x = self.x + self.rng.normal(size=self.x.shape) * sig
            self.n_resample += 1
        if lost:
            k = int(self.inject_frac * self.n)
            idx = np.argpartition(self.w, k)[:k]
            self.x[idx] = self.sc.init_global(k, self.rng)
            self.w[idx] = 1.0 / self.n
            self.w /= self.w.sum()
        return est, ess


FILTERS = {
    "SPF paper (additive STDP, no resampling)":
        lambda sc, n, rng: SpikingPF(sc, n, rng, update="paper_additive", resample="none",
                                     surprise=None),
    "SPF latency-STDP, no resampling":
        lambda sc, n, rng: SpikingPF(sc, n, rng, update="latency_mult", resample="none",
                                     surprise=None),
    "SPF, no surprise recovery":
        lambda sc, n, rng: SpikingPF(sc, n, rng, surprise=None),
    "SPF proposed (latency-STDP + spiking resampling)":
        lambda sc, n, rng: SpikingPF(sc, n, rng),
    "Standard PF (Gaussian)":
        lambda sc, n, rng: StandardPF(sc, n, rng, likelihood="gaussian"),
    "Standard PF (robust)":
        lambda sc, n, rng: StandardPF(sc, n, rng, likelihood="robust"),
    "Tuned PF (robust + ESS resampling + roughening + recovery)":
        lambda sc, n, rng: StandardPF(sc, n, rng, likelihood="robust", ess_frac=0.5,
                                      roughen_k=0.2, surprise=2.0, temper=True),
}


def run_filter(make, scenario, truth, n, seed, tracking=False):
    """tracking=False: global localization (start unknown).
    tracking=True: pose tracking (start known to about 0.3 m)."""
    x, u, z, m = truth
    scenario.init_state = x[0].copy() if tracking else None
    rng = np.random.default_rng(seed)
    f = make(scenario, n, rng)
    T = len(x)
    est = np.zeros((T, x.shape[1]))
    ess = np.zeros(T)
    t0 = time.perf_counter()
    for t in range(T):
        est[t], ess[t] = f.step(u[t], z[t], m[t])
    wall = (time.perf_counter() - t0) / T
    err = np.linalg.norm(scenario.position(est) - scenario.position(x), axis=1)
    return dict(err=err, ess=ess / n, est=est, wall=wall,
                resample_frac=f.n_resample / T, spikes_per_step=f.spikes / T)
