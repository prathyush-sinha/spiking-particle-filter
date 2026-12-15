"""Brian2 version of the spiking particle filter.

The Python version (filters.SpikingPF) computes the spike times directly.
This version runs the spiking phases with real neurons in Brian2:

* Measure phase. N particle neurons are leaky integrate-and-fire neurons.
  At the start of the phase, the error neurons give each particle neuron an
  inhibitory charge equal to its (clipped) cost. A constant drive then ramps the
  membrane up. So the spike latency is about tau * cost. Membrane noise gives
  spike jitter. Spike times fall on the simulation grid dt.
* STDP. The sensor spike sets a trace x_ref = 1 in the estimation neuron. The
  trace decays with time constant tau / beta (adaptive window, see filters.py). When particle i spikes, its synapse does
  w = w * x_ref, which is w * exp(-t_i / tau). A summed variable gives the
  total weight for divisive (lateral) inhibition.
* Surprise neuron. It ramps up to threshold at T_s. Any particle spike vetoes
  it. If it fires, no particle explains the readings, and the filter is lost.
* Resampling. A readout wave makes the particle neurons fire one after the
  other. An accumulator neuron integrates their weights. A bank of N threshold
  neurons (thresholds u0 + j/N) fires when the accumulator crosses each
  threshold. The slot of each spike gives the particle to copy. This is
  systematic resampling (the same as one IF neuron with subtractive reset).

The predict phase (motion model), the distance neurons and the ESS monitor stay
in NumPy. They are the same as in the Python version.
"""
import numpy as np
from brian2 import (linked_var, NeuronGroup, Synapses, SpikeGeneratorGroup, SpikeMonitor, Network,
                    network_operation, ms, defaultclock, prefs, start_scope)

from filters import SpikingPF, particle_costs


class Brian2SPF(SpikingPF):
    def __init__(self, scenario, n, rng, dt_q=1 / 8, tau_m=50.0, v_noise=0.05,
                 target="numpy", **kw):
        super().__init__(scenario, n, rng, dt_q=dt_q, jitter=0.0, **kw)
        prefs.codegen.target = target
        start_scope()
        self.tau_ms = 1.0                              # tau = 1 ms of model time
        tau = self.tau_ms * ms
        defaultclock.dt = dt_q * tau
        self.dt = dt_q * tau
        ns = {"tau": tau, "tau_m": tau_m * tau, "sig": v_noise}

        # ---- measure phase -------------------------------------------------
        self.P = NeuronGroup(
            n, """dv/dt = 1/tau - v/tau_m + sig*xi*tau**-0.5 : 1 (unless refractory)
                  fired : 1""",
            threshold="v > 0", reset="v = 0; fired = 1", refractory=1e6 * ms,
            method="euler", namespace=ns, name="particles")
        # tau_ref = tau / beta: the adaptive (annealed) STDP window
        self.E = NeuronGroup(1, "dx_ref/dt = -x_ref/tau_ref : 1\ntau_ref : second",
                             method="exact", namespace=ns, name="estimator")
        self.E.tau_ref = tau
        self.S = Synapses(self.P, self.E, "w : 1", on_pre="w = w * x_ref_post",
                          name="stdp")
        self.S.connect(i=np.arange(n), j=0)
        self.S.w = self.w.astype(float)
        # surprise neuron, vetoed by any particle spike
        self.U = NeuronGroup(1, "dv/dt = rate : 1\nrate : Hz", threshold="v > 1",
                             reset="v = -1e9", method="euler", name="surprise")
        self.SU = Synapses(self.P, self.U, on_pre="v_post = -1e9", name="veto")
        self.SU.connect(i=np.arange(n), j=0)
        self.Umon = SpikeMonitor(self.U)

        @network_operation(dt=2 * tau)
        def stop_when_all_fired():
            if self._phase == "measure" and self.P.fired[:].sum() >= self._n_live:
                self.net_measure.stop()
        self._phase = "idle"
        self._n_live = n

        self.net_measure = Network(self.P, self.E, self.S, self.U, self.SU, self.Umon,
                                   stop_when_all_fired)

        # ---- resampling ----------------------------------------------------
        self.R = SpikeGeneratorGroup(n, [0], [0] * ms, name="readout")
        self.A = NeuronGroup(1, "v : 1", name="accumulator")
        self.RA = Synapses(self.R, self.A, "w : 1", on_pre="v_post += w", name="read")
        self.RA.connect(i=np.arange(n), j=0)
        self.C = NeuronGroup(n, "c : 1 (linked)\nth : 1", threshold="c > th",
                             refractory=1e6 * ms, name="comparators")
        self.C.c = linked_var(self.A, "v", index=np.zeros(n, int))
        self.Cmon = SpikeMonitor(self.C)
        self.net_resample = Network(self.R, self.A, self.RA, self.C, self.Cmon)
        self.brian_steps = 0

    # Override the measure phase -------------------------------------------
    def measure(self, z, mask):
        cost, k = particle_costs(self.sc, self.x, z, mask, self.c_clip)  # distance + error neurons
        if cost is None or not np.isfinite(cost).any():
            return
        self._n_live = int(np.isfinite(cost).sum())
        cost = np.where(np.isfinite(cost), cost, 1e9)                   # inside a wall: never fires
        tau = self.tau_ms * ms
        # inhibitory charge from the error neurons; small offset so cost 0 still waits 1 dt
        self.P.v = -cost - 1e-9
        self.P.fired = 0
        self.P.lastspike = -1e9 * ms                                    # end refractory period
        self.E.x_ref = 1.0                                              # sensor reference spike
        live = cost[cost < 1e8]
        self.beta = min(1.0, 0.5 * k / max(live.min(), 1e-9)) if self.temper else 1.0
        self.E.tau_ref = tau / self.beta                                # adaptive STDP window
        self.S.w = self.w.astype(float)
        self.U.v = 0.0
        self.U.rate = 1.0 / (self.surprise * k * tau) if self.surprise else 0 / ms
        n_lost = self.Umon.num_spikes
        self._phase = "measure"
        t_max = (k * self.c_clip + 2) * tau
        t0 = self.net_measure.t
        self.net_measure.run(t_max, namespace={})
        self._phase = "idle"
        self.brian_steps += int(round((self.net_measure.t - t0) / self.dt))
        self.lost = self.Umon.num_spikes > n_lost
        w = np.asarray(self.S.w[:], float)
        w[self.P.fired[:] == 0] = 0.0                                   # never fired: no support
        if w.sum() <= 0:
            return
        self.w = (w / w.sum()).astype(np.float32)                      # divisive inhibition
        self.spikes += self._n_live + k

    def resample_indices(self):
        n = self.n
        t0 = self.net_resample.t
        self.A.v = 0.0
        self.RA.w = self.w.astype(float)
        u0 = self.rng.uniform(0, 1.0 / n)
        self.C.th = u0 + np.arange(n) / n - 1e-12
        # reset the comparator refractory state: long gap since last use
        self.C.lastspike = -1e9 * ms
        self.R.set_spikes(np.arange(n), t0 + np.arange(n) * self.dt)
        k0 = self.Cmon.num_spikes
        self.net_resample.run((n + 2) * self.dt, namespace={})
        self.brian_steps += n + 2
        t = np.asarray(self.Cmon.t[k0:] / self.dt) - t0 / self.dt
        j = np.asarray(self.Cmon.i[k0:])
        slot = np.round(t).astype(int) - 1                               # one step synaptic lag
        idx = np.empty(n, int)
        idx[j] = np.clip(slot, 0, n - 1)
        return idx

    def maybe_resample(self):
        if self.resample == "none":
            return
        ess = 1.0 / np.sum(self.w.astype(np.float64) ** 2)
        if ess >= self.ess_frac * self.n:
            return
        self.n_resample += 1
        idx = np.sort(self.resample_indices())
        self.spikes += self.n
        x = self.x[idx]
        if self.roughen_k > 0:
            spread = x.max(0) - x.min(0)
            sig = self.roughen_k * spread * self.n ** (-1.0 / x.shape[1])
            x = x + self.rng.normal(size=x.shape).astype(np.float32) * sig.astype(np.float32)
        self.x = x
        self.w = np.full(self.n, 1.0 / self.n, np.float32)
