"""Realistic 2D and 3D tracking scenarios in random walled maps.

Each run makes a NEW random map (rooms, walls, doors, furniture; see maps.py).
The sensor is a range scanner (like a small lidar or a ring of ToF sensors).
Each beam measures the distance to the first wall. This follows the paper's
idea that each particle holds "the distance to the k-th obstacle".

The range scanner has the problems that real range sensors have:
* Gaussian noise: sigma = 3 cm + 1 % of the range.
* Short readings (clutter, people, dust): with probability p_short a beam
  returns a random range shorter than the true range.
* Lost returns: with probability p_drop a beam returns nothing.
* Limited range: beyond max_range there is no return.
Lost returns are flagged as invalid and the filters ignore them.

Scenario 2D: a ground robot (unicycle) drives between random goals in a
    20 m x 20 m floor plan. State x = [px, py, heading]. 12 beams in the robot
    frame (every 30 deg). Input u = noisy wheel odometry with a gyro bias.

Scenario 3D: a drone flies between random goals in a 24 x 24 x 6 m building
    floor with rooms, door openings, pillars, tables, shelves and ceiling ducts.
    State x = [px, py, pz, vx, vy, vz]. The drone knows its attitude from its
    IMU and compass, so its 10 beams point along fixed world directions
    (+-x, +-y, +-z and 4 horizontal diagonals). No control input is known to
    the filter (random-acceleration motion model).

The filter motion models (``propagate``) are shared by every filter.
"""
from dataclasses import dataclass

import numpy as np

from maps import plan_path, random_map_2d, random_map_3d


@dataclass
class SensorModel:
    sigma: float = 0.03         # range noise std [m]
    sigma_rel: float = 0.01     # extra noise, fraction of the range
    p_short: float = 0.05       # probability of a short (clutter) reading per beam
    p_drop: float = 0.05        # probability of a lost return per beam
    max_range: float = 8.0      # no return beyond this range [m]
    sigma_filter: float = 0.15  # range std assumed by the filters (map + model error)

    def measure(self, true_r, rng):
        z = true_r + rng.normal(0, 1, true_r.shape) * (self.sigma + self.sigma_rel * true_r)
        short = rng.random(true_r.shape) < self.p_short
        z = np.where(short, rng.uniform(0.1, 1.0, true_r.shape) * true_r, z)
        valid = (rng.random(true_r.shape) >= self.p_drop) & (true_r < self.max_range)
        return np.maximum(z, 0.0), valid


class Scenario:
    name = ""
    dim = 0
    state_dim = 0
    n_beams = 0
    dt = 0.1

    def __init__(self, steps=600, sensor=None):
        self.steps = steps
        self.sensor = sensor or SensorModel()
        self.map = None
        # None = global localization (particles uniform over the free space).
        # A state = pose tracking (particles start around this known state).
        self.init_state = None
        self.init_sigma = None

    def init_particles(self, n, rng):
        if self.init_state is None:
            return self.init_global(n, rng)
        x = self.init_state + rng.normal(size=(n, self.state_dim)) * self.init_sigma
        bad = ~self.map.is_free(self.position(x))
        while bad.any():
            x[bad] = self.init_state + rng.normal(size=(bad.sum(), self.state_dim)) * self.init_sigma
            bad = ~self.map.is_free(self.position(x))
        return x

    def position(self, x):
        return x[..., : self.dim]

    # beams ------------------------------------------------------------------
    def beam_dirs(self, x):
        raise NotImplementedError

    def expected(self, x):
        """Expected ranges (N, K) for states x (N, state_dim)."""
        pos = self.position(x)
        d = self.beam_dirs(x)                                   # (N, K, D)
        n, k = d.shape[:2]
        o = np.repeat(pos[:, None, :], k, axis=1).reshape(-1, self.dim)
        r = self.map.raycast(o, d.reshape(-1, self.dim), self.sensor.max_range + 1.0)
        return r.reshape(n, k)

    def residuals(self, x, z, mask):
        """Range errors e (N, K_valid) and a flag (N,) for particles inside walls."""
        x = np.asarray(x, np.float64)
        inside = ~self.map.is_free(self.position(x))
        e = z[mask][None, :] - self.expected(x)[:, mask]
        return e, inside

    def measure_truth(self, x, rng):
        r = self.expected(x)
        z = np.zeros_like(r)
        m = np.zeros(r.shape, bool)
        for t in range(len(x)):
            z[t], m[t] = self.sensor.measure(r[t], rng)
        return z, m


# ---------------------------------------------------------------------------
# 2D ground robot
# ---------------------------------------------------------------------------
class Robot2D(Scenario):
    name, dim, state_dim = "robot2d", 2, 3
    n_beams = 12

    def __init__(self, steps=600, sensor=None):
        super().__init__(steps, sensor or SensorModel(max_range=8.0))
        self.angles = np.arange(self.n_beams) * 2 * np.pi / self.n_beams
        # odometry noise used by the truth generator
        self.v_noise_rel, self.v_noise_abs = 0.05, 0.02
        self.w_noise, self.gyro_bias_std = 0.05, 0.02
        # filter process noise (larger than the truth: a tuned filter)
        self.q_v, self.q_w, self.q_pos = 0.15, 0.30, 0.03
        self.init_sigma = np.array([0.3, 0.3, 0.2])            # for pose tracking

    def new_map(self, rng):
        self.map = random_map_2d(rng)
        return self.map

    def beam_dirs(self, x):
        a = x[:, 2:3] + self.angles[None, :]
        return np.stack([np.cos(a), np.sin(a)], axis=-1)

    def simulate(self, rng):
        self.new_map(rng)
        dt, T = self.dt, self.steps
        x = np.zeros((T, 3))
        u = np.zeros((T, 2))
        p = self.map.sample_free(1, rng, navigable=0.4)[0]
        state = np.array([p[0], p[1], rng.uniform(-np.pi, np.pi)])
        gyro_bias = rng.normal(0, self.gyro_bias_std)
        path = []
        v_cmd = 1.0
        for t in range(T):
            while len(path) == 0:
                goal = self.map.sample_free(1, rng, navigable=0.4)[0]
                pp = plan_path(self.map, state[:2], goal, 0.35)
                path = [] if pp is None else list(pp[1:])
                v_cmd = rng.uniform(0.6, 1.2)
            while len(path) > 1 and np.linalg.norm(path[0] - state[:2]) < 0.6:
                path.pop(0)
            target = path[0]
            if len(path) == 1 and np.linalg.norm(target - state[:2]) < 0.3:
                path = []
            err = np.arctan2(target[1] - state[1], target[0] - state[0]) - state[2]
            err = (err + np.pi) % (2 * np.pi) - np.pi
            w = np.clip(2.0 * err, -1.5, 1.5)
            v = v_cmd * max(0.15, np.cos(err)) if abs(err) < 1.3 else 0.05
            state = state + dt * np.array([v * np.cos(state[2]), v * np.sin(state[2]), w])
            state[2] = (state[2] + np.pi) % (2 * np.pi) - np.pi
            x[t] = state
            u[t] = [v + rng.normal(0, self.v_noise_rel * v + self.v_noise_abs),
                    w + gyro_bias + rng.normal(0, self.w_noise)]
        z, m = self.measure_truth(x, rng)
        return x, u, z, m

    def init_global(self, n, rng):
        p = self.map.sample_free(n, rng)
        h = rng.uniform(-np.pi, np.pi, size=(n, 1))
        return np.hstack([p, h])

    def propagate(self, x, u, rng):
        n = len(x)
        v = u[0] + rng.normal(0, self.q_v, n)
        w = u[1] + rng.normal(0, self.q_w, n)
        h = x[:, 2] + self.dt * w
        out = np.empty_like(x)
        out[:, 0] = x[:, 0] + self.dt * v * np.cos(h) + rng.normal(0, self.q_pos, n)
        out[:, 1] = x[:, 1] + self.dt * v * np.sin(h) + rng.normal(0, self.q_pos, n)
        out[:, 2] = (h + np.pi) % (2 * np.pi) - np.pi
        return out


# ---------------------------------------------------------------------------
# 3D drone
# ---------------------------------------------------------------------------
class Drone3D(Scenario):
    name, dim, state_dim = "drone3d", 3, 6
    n_beams = 10

    def __init__(self, steps=600, sensor=None):
        super().__init__(steps, sensor or SensorModel(max_range=12.0))
        d = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
             [1, 1, 0], [1, -1, 0], [-1, 1, 0], [-1, -1, 0]]
        d = np.array(d, float)
        self.dirs = d / np.linalg.norm(d, axis=1, keepdims=True)
        self.leak_mean = 0.3      # mean velocity leak rate [1/s] (randomized LIF leak)
        self.sigma_a = 1.0        # random acceleration std [m/s^2]
        self.fly_lo, self.fly_hi = np.array([0, 0, 0.8]), np.array([24, 24, 4.5])
        self.init_sigma = np.array([0.3, 0.3, 0.3, 0.3, 0.3, 0.3])  # for pose tracking

    def new_map(self, rng):
        self.map = random_map_3d(rng)
        return self.map

    def beam_dirs(self, x):
        return np.broadcast_to(self.dirs[None], (len(x),) + self.dirs.shape)

    def simulate(self, rng):
        self.new_map(rng)
        dt, T = self.dt, self.steps
        x = np.zeros((T, 6))
        p = self.map.sample_free(1, rng, lo=self.fly_lo, hi=self.fly_hi, navigable=0.6)[0]
        v = np.zeros(3)
        gust = np.zeros(3)
        path = []
        speed = 1.5
        for t in range(T):
            while len(path) == 0:
                goal = self.map.sample_free(1, rng, lo=self.fly_lo, hi=self.fly_hi,
                                            navigable=0.6)[0]
                pp = plan_path(self.map, p, goal, 0.5, stride=2)
                path = [] if pp is None else list(pp[1:])
                speed = rng.uniform(1.0, 2.0)
            while len(path) > 1 and np.linalg.norm(path[0] - p) < 0.8:
                path.pop(0)
            target = path[0]
            if len(path) == 1 and np.linalg.norm(target - p) < 0.4:
                path = []
            d = target - p
            v_des = speed * d / max(np.linalg.norm(d), 1e-6)
            gust = 0.97 * gust + rng.normal(0, 0.08, 3)            # wind (coloured noise)
            a = 2.0 * (v_des - v) + gust
            a = a * min(1.0, 4.0 / max(np.linalg.norm(a), 1e-6))    # max 4 m/s^2
            v = v + dt * a
            p = p + dt * v
            x[t, :3], x[t, 3:] = p, v
        z, m = self.measure_truth(x, rng)
        u = np.zeros((T, 0))
        return x, u, z, m

    def init_global(self, n, rng):
        p = self.map.sample_free(n, rng)
        v = rng.normal(0, 0.5, size=(n, 3))
        return np.hstack([p, v])

    def propagate(self, x, u, rng):
        n = len(x)
        dt = self.dt
        # Randomized leak per particle (the paper models noise via a random LIF
        # leak). Here the leak is the velocity decay rate of an OU process.
        leak = rng.uniform(0.0, 2 * self.leak_mean, size=(n, 1))
        v = x[:, 3:] * (1 - leak * dt) + self.sigma_a * np.sqrt(dt) * rng.normal(size=(n, 3))
        p = x[:, :3] + dt * v
        return np.hstack([p, v])


SCENARIOS = {"robot2d": Robot2D, "drone3d": Drone3D}
