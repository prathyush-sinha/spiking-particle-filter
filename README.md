# Spiking particle filter in random walled maps (2D and 3D)

[![tests](https://github.com/prathyush-sinha/spiking-particle-filter/actions/workflows/tests.yml/badge.svg)](https://github.com/prathyush-sinha/spiking-particle-filter/actions/workflows/tests.yml)
![Python 3.10](https://img.shields.io/badge/python-3.10-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

A neuromorphic (spiking neural network) particle filter for robot localisation and tracking.
It runs in plain Python, in [Brian2](https://briansimulator.org/) and in Intel's [Lava](https://lava-nc.org/) framework (Loihi 2 simulation).

![2D localisation: the particles concentrate on the robot in a random walled map](figures/localize_2d.gif)

## Highlights

- **From 1D to 2D and 3D.** The original project paper ("Neural Localization In Non-Linear Stochastic Environment") tests only a 1D case with beacons. This version uses random 2D floor plans and 3D building floors with rooms, walls, doors and obstacles, and a noisy range scanner.
- **A spiking filter that is exact Bayes.** Latency coding + multiplicative STDP gives the Bayes weight update. An integrate-and-fire neuron does systematic resampling. A "surprise" neuron recovers a lost filter.
- **Better than a textbook particle filter.** Global localisation on 20 random maps: 85 % success in 2D and 95 % in 3D. A tuned standard particle filter gets 45 % and 65 %.
- **Three backends, same result.** Brian2 and Lava versions match the Python reference (about 2 cm error in 2D and 7 cm in 3D).
- **Honest evaluation.** Ablations, particle-count sweeps, outlier sweeps and hardware-limit tests (spike-time rounding and jitter) are included.

| 2D localisation, step by step | 3D localisation, step by step |
|---|---|
| ![2D steps](figures/localize_2d_steps.png) | ![3D steps](figures/localize_3d_steps.png) |

## About this repository

This folder has a spiking particle filter (SPF) for realistic 2D and 3D localisation and tracking.
It starts from the project paper ("Neural Localization In Non-Linear Stochastic Environment").
The paper tests only a 1D case with beacons. This version uses random 2D and 3D maps with rooms, walls, doors and obstacles.

There are two kinds of simulation:

1. **Localisation** (`localize.py`). The target does not move. The particles start everywhere in the map. Step by step they concentrate on the true position.
2. **Tracking** (`run_experiments.py`). The target moves through the map for 60 s. The filter must first find it and then follow it.

## Files

| File | What it has |
|---|---|
| `maps.py` | Random 2D and 3D maps, ray casting, and path planning. |
| `scenarios.py` | The 2D robot and 3D drone, the range scanner sensor, and the motion models. |
| `filters.py` | The Python spiking particle filter, its ablations, and the standard particle filter baselines. |
| `localize.py` | The localisation demo (fixed target). |
| `run_experiments.py` | The tracking experiments for the Python version. |
| `brian2_spf.py` | The Brian2 version. The spiking phases run with real LIF neurons in Brian2. |
| `lava_spf.py` | The Lava version. The spiking phases run as Lava processes (CPU simulation of Loihi 2). |
| `run_compare.py` | Runs Brian2 or Lava next to the Python version on the same data. |
| `tests/` | Fast unit and smoke tests (pytest). They run on GitHub Actions at each push. |
| `requirements.txt` | The Python packages. |
| `results*.json` | All numbers from the last runs. |
| `figures/` | All plots and animations. |

## How to run

All three versions can use one environment with **Python 3.10**. Lava needs exactly Python 3.10.
The Python version and the tests also run on newer Python (checked on 3.13).
SciPy is optional. Without it, `maps.py` uses a slower built-in distance transform with the same result.
With Miniconda or Anaconda (Windows, Linux or macOS), type:

```
conda create -n spf python=3.10 -y
conda activate spf
git clone https://github.com/prathyush-sinha/spiking-particle-filter.git
cd spiking-particle-filter
pip install -r requirements.txt
```

Then run what you need:

| What | Command | Time (4 cores) |
|---|---|---|
| Localisation demo (pictures, GIFs, 20 maps) | `python localize.py` | about 3 min |
| Unit and smoke tests | `pip install pytest` then `python -m pytest -q` | about 10 s |
| Tracking, quick check | `python run_experiments.py --quick --parts main` | about 3 min |
| Tracking, main table only | `python run_experiments.py --parts main` | about 15 min |
| Tracking, everything | `python run_experiments.py` | about 60 min |
| Brian2 vs Python | `python run_compare.py --backend brian2 --runs 6` | about 15 min |
| Lava vs Python | `python run_compare.py --backend lava` | about 20 min |

The quick check uses 6 runs instead of 30. It writes its results to `quick_check/`, so the published `results.json` and figures stay the same.
The other parts of `run_experiments.py` are `particles`, `outliers` and `hardware` (for example `--parts particles`).
`run_compare.py` saves each finished run in `compare_runs/`. If you stop it, run the same command again. It continues where it stopped.

## How the filter works

Each particle is a small group of neurons. Their membrane potentials hold the particle state (position, heading or velocity).
One time step has three phases. Two extra mechanisms make it work in large maps.

1. **Predict.** The motion model moves the membrane potentials: x(t+1) = f(x(t), u(t)) + noise. The noise comes from a randomized leak and noisy input currents.
2. **Measure (latency coding + multiplicative STDP).** For each scanner beam, a distance neuron holds the range that the particle expects (a ray cast in the map). An error neuron compares it with the measured range. Each particle neuron then fires one spike. Its latency is t_i = tau x cost_i, with cost_i = sum over beams of min(e^2 / (2 sigma^2), 4.5). Good particles fire early. A multiplicative STDP rule, with the sensor spike as reference, sets w_i = w_i x exp(-t_i / tau). This is the likelihood. Divisive lateral inhibition then normalizes the weights. So the update is Bayes' rule. The clip at 4.5 (3 sigma per beam) stops one bad reading from killing a good particle.
3. **Resample, only when needed.** An ESS monitor checks N_eff = 1 / sum(w_i^2). If N_eff < N / 2, one integrate-and-fire neuron reads the weights in order and fires once per 1/N of weight. Each spike copies a particle. This is exactly systematic resampling. The copies get small noise (roughening).
4. **Surprise neuron (recovery).** If even the first particle spike is late, no particle explains the scan. Then the surprise neuron fires, and 10 % of the weakest particles are re-seeded anywhere in the map.
5. **Adaptive STDP window (annealing).** In a large map, the first scan can make one wrong particle the winner. So if the first spike is late, the STDP window gets wider: w_i = w_i x exp(-beta t_i / tau), with beta = 0.5 x (number of beams) / (cost of the best particle), at most 1. When a particle fits well, beta = 1 and the update is exact Bayes again.

The map also inhibits particle neurons that are inside a wall. They never fire, so their weight becomes 0.
The simulation includes spiking hardware limits: spike times are rounded to a time step, they have random jitter, and the weights are float32.

The tests in `tests/` check the main claims: the resampling neuron gives the same indices as systematic resampling, and the STDP update equals Bayes' rule.

## The maps

Each run makes a new random map.

- **2D:** a 20 m x 20 m floor plan. Rooms come from random splits (binary space partitioning). Each wall has 1 or 2 doors (1.2 m wide). Then 6 to 12 obstacles: boxes, tables, shelves and pillars.
- **3D:** a 24 m x 24 m x 6 m building floor with floor and ceiling. Rooms and walls go from floor to ceiling. Doors are 1.6 m wide and 2.4 m high, with a wall above them. Then 10 to 18 obstacles: pillars, tables (0.8 m high), shelves (1.6 to 2.4 m high) and ducts that hang from the ceiling.
- No obstacle is put in front of a door, so all rooms can be reached.

## The sensor: a range scanner

The beacons are gone. The sensor is now a range scanner (like a small lidar or a ring of time-of-flight sensors).
Each beam measures the distance to the first wall. This matches the paper's idea that "the membrane potential of the particle neuron holds the distance to the k-th obstacle".

- 2D robot: 12 beams, every 30°, in the robot frame. Maximum range 8 m.
- 3D drone: 10 beams along fixed world directions (±x, ±y, up, down and 4 horizontal diagonals). The drone knows its attitude from its IMU and compass. Maximum range 12 m.

The sensor has the problems that real range sensors have:

- Noise: 3 cm + 1 % of the range.
- Short readings (a person, dust or clutter in front of the wall): 5 % of beams.
- Lost returns: 5 % of beams. Beyond the maximum range there is no return.

The filters assume a range error of 15 cm, to cover map and model errors.

## The targets

- **2D ground robot.** A unicycle robot drives between random goals. A planner finds a path through the doors. The state is (x, y, heading). The filter gets wheel odometry (speed, yaw rate) with noise and a gyro bias. This is the B u(t) input term of the paper.
- **3D drone.** The drone flies between random goals at 1 to 2 m/s, through doors and over or under obstacles, with wind gusts. The state is (position, velocity). The filter has no control input. It uses a random-acceleration motion model.


## 1. Localisation of a fixed target

`localize.py` puts the target at a random place in a random map. The target does not move.
The particles start uniform over the whole free space. Each step the target takes a new scan from the same place.

- `figures/localize_2d_steps.png` and `figures/localize_2d.gif`: 2D, 10,000 particles. Dot size shows the synaptic weight.
- `figures/localize_3d_steps.png` and `figures/localize_3d.gif`: 3D, 3,000 particles, top view and side view.
- `figures/localize_convergence.png`: error vs scan number over 20 random maps (below).

In the example maps, the particles spread over many look-alike places after scan 1 and 2. By scan 3 to 5 they are concentrated in a cloud of a few centimetres at the true position.

Results over 20 random maps (localised = error < 0.3 m after 30 scans):

| Filter | 2D (N = 10,000) | 3D (N = 3,000) |
|---|---|---|
| **SPF proposed** | **85 %** | **95 %** |
| Standard PF (Gaussian) | 20 % | 75 % |
| Tuned PF | 45 % | 65 % |

![Localisation error vs scan number over 20 random maps](figures/localize_convergence.png)

When the SPF localises, it needs a median of 3 scans to get within 30 cm.
The 2D case is harder, because the heading is also unknown and 12 beams see little. The SPF needs about 10,000 particles there. With 3,000 particles it succeeded only in about 30 % of the maps in a test.

The SPF did better than the tuned float64 filter here. I did not prove the cause. Two likely reasons: the hard clip makes far-away particles all equally bad (so the annealing works better), and the spike jitter keeps more variety in the particles.

## 2. Tracking a moving target

N = 1000 particles. 30 runs per case, each in a new random map. The filter does not know the start position.

- "Locked on" = the error stays below 0.5 m for 5 s.
- "Failed" = the filter never locks on, or its mean error in the last 20 s is above 1 m.
- RMSE = the position error after lock-on, median over the runs that did not fail.

The filters in the tables:

- **SPF as in paper**: additive STDP and no resampling, as in Algorithm 1 of the paper.
- **SPF, no resampling**: latency coding + multiplicative STDP, but no resampling.
- **SPF, no recovery**: the proposed SPF without the surprise neuron.
- **SPF proposed**: all parts in "How the filter works".
- **Standard PF (Gaussian)**: a textbook bootstrap particle filter in float64, with a Gaussian likelihood.
- **Standard PF (robust)**: the same, with a Gaussian + uniform outlier likelihood.
- **Tuned PF**: the robust standard PF with the same extras as the SPF (ESS resampling, roughening, recovery and annealing), in float64.

**2D ground robot**

| Filter | Failed runs | Time to lock on (median) | RMSE after lock-on | Steps that resample |
|---|---|---|---|---|
| SPF as in paper | 100 % | never | – | 0 % |
| SPF, no resampling | 100 % | never | – | 0 % |
| SPF, no recovery | 57 % | 0.3 s | 0.023 m | 67 % |
| **SPF proposed** | **13 %** | **4.4 s** | **0.023 m** | **87 %** |
| Standard PF (Gaussian) | 80 % | 0.2 s | 0.069 m | 100 % |
| Standard PF (robust) | 87 % | 0.1 s | 0.024 m | 100 % |
| Tuned PF | 20 % | 5.0 s | 0.023 m | 85 % |

**3D drone**

| Filter | Failed runs | Time to lock on (median) | RMSE after lock-on | Steps that resample |
|---|---|---|---|---|
| SPF as in paper | 100 % | never | – | 0 % |
| SPF, no resampling | 100 % | never | – | 0 % |
| SPF, no recovery | 3 % | 0.2 s | 0.064 m | 92 % |
| **SPF proposed** | **0 %** | **0.2 s** | **0.063 m** | **94 %** |
| Standard PF (Gaussian) | 87 % | 14 s | 0.258 m | 100 % |
| Standard PF (robust) | 43 % | 0.6 s | 0.066 m | 100 % |
| Tuned PF | 0 % | 0.3 s | 0.066 m | 94 % |

The lock-on time is the median over the runs that did not fail. A filter that fails often can have a short lock-on time in its few good runs.

![Median tracking error vs time for all filters, 2D and 3D](figures/error_vs_time.png)

### What the tracking results show

1. **The paper method does not work.** The additive STDP rule does not apply Bayes' rule, and without resampling the weights collapse. Both variants fail in every run.
2. **The proposed SPF works.** After lock-on it tracks with 2 cm error in 2D and 6 cm in 3D. The textbook particle filter (Gaussian) fails in 80 to 87 % of the runs, because short (clutter) readings kill its good particles.
3. **The proposed SPF is as good as a tuned float64 particle filter.** The spiking limits cost nothing measurable.
4. **Recovery matters in 2D.** Without the surprise neuron, 57 % of the 2D runs stay lost in a wrong room. With it, 13 % fail.
5. **2D global localisation needs more particles.** With 1000 particles, 13 % of the 2D runs fail. With 3000 particles, 8 % fail. With 10,000 particles, none fail (`figures/sweep_particles.png`, below). The 3D drone never failed, even with 100 particles, because it knows its heading and has 10 beams in 3D.
6. **Resampling is still necessary.** A precise range scanner makes the weights collapse in almost every step (87 to 94 % of steps).
7. **It is robust to clutter.** At 30 % short readings per beam, the SPF error in 3D is 0.11 m. The Gaussian PF fails in every run (`figures/sweep_outliers.png`).
8. **It is robust to spiking hardware limits.** Spike-time steps up to 4 tau change the 3D RMSE by less than 5 %. Spike jitter of 1 tau changes it by about 1 %. Jitter of 4 tau makes it 20 % worse (`figures/hardware_sensitivity.png`).

![Accuracy and failed runs vs number of particles](figures/sweep_particles.png)

### Figures

- `figures/error_vs_time.png`: median error vs time for all filters.
- `figures/trajectories.png`: one example run in 2D and 3D, on its map.
- `figures/ess_vs_time.png`: effective sample size. It shows weight collapse without resampling.
- `figures/sweep_particles.png`: accuracy and failures vs number of particles.
- `figures/sweep_outliers.png`: accuracy vs rate of short (clutter) readings.
- `figures/hardware_sensitivity.png`: accuracy vs spike-time resolution and jitter.

## Brian2 and Lava versions

The Python version calculates the spike times with a formula.
The Brian2 and Lava versions make real neurons produce them. Both versions replace the same parts:

| Part | Brian2 | Lava |
|---|---|---|
| Particle neurons (measure phase) | LIF `NeuronGroup` with leak (tau_m = 50 tau) and membrane noise | Lava `LIF` process with leak (tau_m = 50 tau) |
| Error neurons | Inhibitory charge = clipped cost, put on the membrane at phase start | Same |
| Map inhibition | A particle inside a wall gets a very large inhibitory charge and never fires | Same |
| Multiplicative STDP | `Synapses` with `on_pre: w = w * x_ref`. The sensor spike starts the trace `x_ref`. | Custom Lava process `MultSTDP` |
| Divisive inhibition | Normalization of the synaptic weights after the phase | Same |
| Surprise neuron | LIF ramp neuron. Particle spikes veto it. | Lava `LIF` + `Dense` veto synapses |
| Resampling neuron | Readout wave + accumulator + bank of N threshold neurons | `RingBuffer` readout wave + `Dense` + `LIF` comparator bank |
| Predict phase, ray casting, ESS monitor | NumPy (same as Python) | NumPy (same as Python) |

Both spiking resamplers were tested against the NumPy systematic resampler. They give the same particle indices.

Global localisation needs thousands of particles. This is too slow in Brian2 and Lava on a CPU.
So these comparisons use **pose tracking**: the start is known to about 0.3 m. Python and the spiking backend see the same maps, the same scans, the same N and the same spike-time step.

| Scenario | Python SPF | Brian2 SPF | Runs, N, spike step | Brian2 time per run |
|---|---|---|---|---|
| 2D robot | 0.022 m, 0 % fail | 0.022 m, 0 % fail | 6 runs, N = 300, tau/8 | about 80 s |
| 3D drone | 0.066 m, 0 % fail | 0.065 m, 0 % fail | 6 runs, N = 300, tau/8 | about 80 s |

| Scenario | Python SPF | Lava SPF | Runs, N, spike step | Lava time per run |
|---|---|---|---|---|
| 2D robot | 0.024 m, 0 % fail | 0.024 m, 0 % fail | 4 runs, N = 100, tau/2 | about 280 s |
| 3D drone | 0.075 m, 0 % fail | 0.073 m, 0 % fail | 4 runs, N = 100, tau/2 | about 280 s |

Figures: `figures/brian2_vs_python.png` and `figures/lava_vs_python.png`.

The real neurons give the same accuracy as the formula.

Lava has one trap. A `Dense` synapse holds the spikes of the last step. If you start a new phase, these old spikes arrive first. In this filter they vetoed the surprise neuron. The fix is 2 silent steps between phases.

**Speed.** On a CPU, Brian2 and Lava are much slower than the Python version (minutes per run instead of about 1 s). This is normal for a simulator. It says nothing about speed on neuromorphic hardware.

## Running on real Loihi hardware

- The Lava software is free and open source (BSD-3). It runs on Windows, Linux and macOS. It simulates Loihi on a CPU. This is what `lava_spf.py` uses.
- Real Loihi 2 hardware is only available to members of the Intel Neuromorphic Research Community (INRC). Membership is free.
- To get hardware access, a Principal Investigator (a permanent employee of a university or research lab, for example a professor) must join, send a project proposal and be approved. The university must then sign an agreement with Intel. Contact: inrc_interest@intel.com.
- For hardware, the custom Python processes (`MultSTDP`, `SpikeLatch`) must be ported to Loihi 2 (its learning engine and microcode). The LIF, Dense and RingBuffer parts already exist for Loihi 2.

## Limits of this work

- The Python version is a functional simulation. It computes the spike times with a formula. The Brian2 and Lava versions check that real neurons give the same result.
- In all three versions, the predict phase (motion model) and the ray casting (the "distance neurons") are in NumPy. On neuromorphic hardware, ray casting needs a neural circuit or a lookup table.
- The weighted-mean readout (the estimation neuron) and the ESS monitor are not neural in this code.
- The adaptive STDP window (see "How the filter works") reads the time of the first particle spike. In Brian2 and Lava this value is computed in Python and then set as the trace time constant.
- Wall-clock time in NumPy says nothing about neuromorphic speed or energy. `results.json` has spike counts per step. These are a better cost measure.

## Possible next steps

- Run the Lava version on real Loihi 2 hardware (needs INRC access) to measure speed and energy.
- Move the ray casting into neurons (for example a precomputed distance field stored in synapses).
- Add a camera or a 360-beam lidar, and a "kidnapped robot" test (the target is moved without warning).

## Author

Pratyush Sinha ([@prathyush-sinha](https://github.com/prathyush-sinha)).
Questions and comments are welcome as GitHub issues.

## License

MIT. See [`LICENSE`](LICENSE).
