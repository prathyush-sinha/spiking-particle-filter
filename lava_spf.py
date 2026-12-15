"""Lava version of the spiking particle filter (CPU simulation of Loihi 2).

Lava runs the spiking phases with its own processes, in Loihi-style
discrete time steps (one step = dt_q * tau):

* Measure phase. N Lava LIF neurons. At phase start the error neurons put an
  inhibitory charge (-cost_i) on each membrane. A bias drive of dt_q per step
  ramps the membrane up. Each neuron fires at about step cost_i / dt_q.
  A small random offset on the start voltage models spike jitter.
* STDP. A custom Lava process (MultSTDP) receives the particle spikes. It holds
  the synaptic weights w and a reference trace x_ref. x_ref starts at 1 with the
  sensor spike and decays by exp(-beta * dt_q) per step (adaptive window). On the first spike of
  particle i it does w_i = w_i * x_ref. Loihi 2 can run this kind of rule with
  its programmable learning engine. Here it is a Python process model.
* Surprise neuron. One Lava LIF neuron with a bias ramp. Dense synapses from all
  particle neurons inhibit it very strongly. If it fires, the filter is lost.
* Resampling. A RingBuffer plays a readout wave: particle i spikes at step i.
  A Dense layer sends weight w_i to a bank of N LIF comparator neurons. Each
  comparator integrates the cumulative weight and fires when it passes its own
  threshold u0 + j/N. The step of that spike gives the particle to copy.

The predict phase, the distance neurons, the ESS monitor and the weight
normalization stay in NumPy, as in the other versions.

Needs Python 3.10 and `pip install lava-nc`.
"""
import numpy as np
from lava.magma.core.decorator import implements, requires, tag
from lava.magma.core.model.py.model import PyLoihiProcessModel
from lava.magma.core.model.py.ports import PyInPort
from lava.magma.core.model.py.type import LavaPyType
from lava.magma.core.process.ports.ports import InPort
from lava.magma.core.process.process import AbstractProcess
from lava.magma.core.process.variable import Var
from lava.magma.core.resources import CPU
from lava.magma.core.run_conditions import RunSteps
from lava.magma.core.run_configs import Loihi2SimCfg
from lava.magma.core.sync.protocols.loihi_protocol import LoihiProtocol
from lava.proc.dense.process import Dense
from lava.proc.io.source import RingBuffer
from lava.proc.lif.process import LIF

from filters import SpikingPF, particle_costs


# ---------------------------------------------------------------------------
# Custom Lava processes
# ---------------------------------------------------------------------------
class MultSTDP(AbstractProcess):
    """Multiplicative STDP gated by a decaying sensor reference trace."""

    def __init__(self, n, decay):
        super().__init__()
        self.s_in = InPort(shape=(n,))
        self.w = Var(shape=(n,), init=np.full(n, 1.0 / n))
        self.t_first = Var(shape=(n,), init=-np.ones(n))
        self.x_ref = Var(shape=(1,), init=np.ones(1))
        self.step = Var(shape=(1,), init=np.zeros(1))
        self.decay = Var(shape=(1,), init=np.array([decay]))


@implements(proc=MultSTDP, protocol=LoihiProtocol)
@requires(CPU)
@tag("floating_pt")
class PyMultSTDPModel(PyLoihiProcessModel):
    s_in: PyInPort = LavaPyType(PyInPort.VEC_DENSE, float)
    w: np.ndarray = LavaPyType(np.ndarray, float)
    t_first: np.ndarray = LavaPyType(np.ndarray, float)
    x_ref: np.ndarray = LavaPyType(np.ndarray, float)
    step: np.ndarray = LavaPyType(np.ndarray, float)
    decay: np.ndarray = LavaPyType(np.ndarray, float)

    def run_spk(self):
        s = self.s_in.recv() > 0
        self.step[0] += 1
        self.x_ref[0] *= self.decay[0]
        new = s & (self.t_first < 0)
        self.t_first[new] = self.step[0]
        self.w[new] *= self.x_ref[0]


class SpikeLatch(AbstractProcess):
    """Records the step of the first spike of each input neuron."""

    def __init__(self, n):
        super().__init__()
        self.s_in = InPort(shape=(n,))
        self.t_first = Var(shape=(n,), init=-np.ones(n))
        self.step = Var(shape=(1,), init=np.zeros(1))


@implements(proc=SpikeLatch, protocol=LoihiProtocol)
@requires(CPU)
@tag("floating_pt")
class PySpikeLatchModel(PyLoihiProcessModel):
    s_in: PyInPort = LavaPyType(PyInPort.VEC_DENSE, float)
    t_first: np.ndarray = LavaPyType(np.ndarray, float)
    step: np.ndarray = LavaPyType(np.ndarray, float)

    def run_spk(self):
        s = self.s_in.recv() > 0
        self.step[0] += 1
        new = s & (self.t_first < 0)
        self.t_first[new] = self.step[0]


# ---------------------------------------------------------------------------
# Filter
# ---------------------------------------------------------------------------
class LavaSPF(SpikingPF):
    def __init__(self, scenario, n, rng, dt_q=1 / 4, tau_m=50.0, **kw):
        super().__init__(scenario, n, rng, dt_q=dt_q, **kw)
        self.cfg = Loihi2SimCfg(select_tag="floating_pt")
        k_max = scenario.n_beams
        self.win = int(np.ceil((k_max * self.c_clip + 2) / dt_q))   # steps per measure phase

        # measure graph: particles -> STDP, particles -> surprise (veto)
        self.P = LIF(shape=(n,), du=1.0, dv=dt_q / tau_m, bias_mant=dt_q, vth=0.0,
                     v=np.zeros(n), name="particles")
        self.stdp = MultSTDP(n, decay=np.exp(-dt_q))
        self.P.s_out.connect(self.stdp.s_in)
        self.U = LIF(shape=(1,), du=1.0, dv=0.0, bias_mant=0.0, vth=1.0, name="surprise")
        self.veto = Dense(weights=np.full((1, n), -1e9))
        self.P.s_out.connect(self.veto.s_in)
        self.veto.a_out.connect(self.U.a_in)
        self.U_latch = SpikeLatch(1)
        self.U.s_out.connect(self.U_latch.s_in)

        # resample graph: readout wave -> Dense(w) -> comparator bank -> latch
        self.rs_steps = n + 3
        wave = np.zeros((n, self.rs_steps))
        wave[np.arange(n), np.arange(n)] = 1.0
        self.R = RingBuffer(data=wave)
        self.RD = Dense(weights=np.zeros((n, n)))
        self.C = LIF(shape=(n,), du=1.0, dv=0.0, bias_mant=0.0, vth=0.0, name="comparators")
        self.C_latch = SpikeLatch(n)
        self.R.s_out.connect(self.RD.s_in)
        self.RD.a_out.connect(self.C.a_in)
        self.C.s_out.connect(self.C_latch.s_in)
        self.lava_steps = 0
        # compile and start both graphs once; later calls only set the states
        self.P.run(condition=RunSteps(num_steps=1), run_cfg=self.cfg)
        self.R.run(condition=RunSteps(num_steps=self.rs_steps), run_cfg=self.cfg)

    def _run(self, proc, steps):
        proc.run(condition=RunSteps(num_steps=steps), run_cfg=self.cfg)
        self.lava_steps += steps

    def measure(self, z, mask):
        cost, k = particle_costs(self.sc, self.x, z, mask, self.c_clip)    # distance + error neurons
        if cost is None or not np.isfinite(cost).any():
            return
        n_live = int(np.isfinite(cost).sum())
        v0 = -np.where(np.isfinite(cost), cost, 1e9)                        # inside a wall: never fires
        if self.jitter > 0:
            v0 = v0 + self.rng.normal(0, self.jitter, self.n)
        # Flush: silence the particles for 2 steps so that no spike from the last
        # phase is still in flight in the Dense synapses when the new phase starts.
        self.P.v.set(np.full(self.n, -1e9))
        self._run(self.P, 2)
        self.P.v.set(np.minimum(v0, 0.0))                                   # error-neuron charge
        self.P.u.set(np.zeros(self.n))
        self.stdp.w.set(self.w.astype(float))
        self.stdp.t_first.set(-np.ones(self.n))
        self.stdp.x_ref.set(np.ones(1))                                     # sensor reference spike
        live = -v0[v0 > -1e8]
        self.beta = min(1.0, 0.5 * k / max(live.min(), 1e-9)) if self.temper else 1.0
        self.stdp.decay.set(np.array([np.exp(-self.beta * self.dt_q)]))   # adaptive STDP window
        self.U.v.set(np.zeros(1))
        self.U.u.set(np.zeros(1))
        self.U_latch.t_first.set(-np.ones(1))
        t_s = self.surprise * k / self.dt_q if self.surprise else 1e12  # steps to threshold
        self.U.bias_mant.set(np.array([1.0 / t_s]))
        steps = int(np.ceil((k * self.c_clip + 2) / self.dt_q))
        self._run(self.P, steps)
        self.lost = bool(self.U_latch.t_first.get()[0] >= 0)
        w = np.asarray(self.stdp.w.get(), float)
        w[self.stdp.t_first.get() < 0] = 0.0
        if w.sum() <= 0:
            return
        self.w = (w / w.sum()).astype(np.float32)                          # divisive inhibition
        self.spikes += n_live + k

    def resample_indices(self):
        n = self.n
        u0 = self.rng.uniform(0, 1.0 / n)
        th = u0 + np.arange(n) / n - 1e-12
        W = np.tile(self.w.astype(float)[None, :], (n, 1))                 # W[j, i] = w_i
        self.RD.weights.set(W)
        self.C.v.set(-th)
        self.C.u.set(np.zeros(n))
        self.C_latch.t_first.set(-np.ones(n))
        self.C_latch.step.set(np.zeros(1))
        self._run(self.R, self.rs_steps)
        t = self.C_latch.t_first.get()
        return np.clip(t.astype(int) - self.slot_lag, 0, n - 1)

    slot_lag = 2          # RingBuffer -> Dense -> LIF -> latch delay, checked in tests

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

    def close(self):
        self.P.stop()
        self.R.stop()
