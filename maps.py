"""Random walled maps in 2D and 3D, ray casting, and path planning.

A map is an occupancy grid (True = wall / obstacle). It has:
* outer walls,
* rooms made by random binary space partitioning (BSP), with door gaps,
* random obstacles (furniture, pillars; in 3D also tables, shelves and ducts),
* in 3D a floor and a ceiling.
Only the largest connected free region is kept as free space.

Ray casting uses sphere tracing on a Euclidean distance field: each step moves
the ray forward by the distance to the nearest wall. This is fast and accurate
to about one grid cell.
"""
from collections import deque

import numpy as np

try:
    from scipy import ndimage
except ImportError:          # fallback without SciPy (same results, slower)
    ndimage = None


def _edt(free):
    """Exact Euclidean distance (in cells) from each cell to the nearest
    occupied cell. Separable: a brute-force 1D squared-distance transform
    along each axis."""
    if ndimage is not None:
        return ndimage.distance_transform_edt(free)
    big = 1e12
    f = np.where(free, big, 0.0)
    for ax in range(free.ndim):
        g = np.moveaxis(f, ax, -1)
        n = g.shape[-1]
        lines = g.reshape(-1, n)
        idx = np.arange(n, dtype=float)
        d2 = (idx[:, None] - idx[None, :]) ** 2          # (i, j)
        out = np.empty_like(lines)
        for a in range(0, len(lines), 256):
            chunk = lines[a:a + 256]
            out[a:a + 256] = np.min(chunk[:, None, :] + d2[None], axis=2)
        f = np.moveaxis(out.reshape(g.shape), -1, ax)
    return np.sqrt(np.minimum(f, big))


def _label_largest(mask):
    """Boolean mask of the largest face-connected component of mask."""
    if ndimage is not None:
        lab, n = ndimage.label(mask)
        if n == 0:
            return mask
        sizes = np.bincount(lab.ravel())[1:]
        return lab == 1 + int(np.argmax(sizes))
    shape = mask.shape
    flat = mask.ravel()
    lab = np.zeros(flat.size, np.int32)
    strides = np.array([int(np.prod(shape[i + 1:])) for i in range(len(shape))])
    coords = np.indices(shape).reshape(len(shape), -1).T if flat.size < 2_000_000 else None
    best, best_size, cur = 0, 0, 0
    for start in np.flatnonzero(flat):
        if lab[start]:
            continue
        cur += 1
        lab[start] = cur
        stack, size = [start], 0
        while stack:
            c = stack.pop()
            size += 1
            cc = coords[c]
            for ax in range(len(shape)):
                for step in (-1, 1):
                    q = cc[ax] + step
                    if 0 <= q < shape[ax]:
                        nb = c + step * strides[ax]
                        if flat[nb] and not lab[nb]:
                            lab[nb] = cur
                            stack.append(nb)
        if size > best_size:
            best, best_size = cur, size
    return (lab == best).reshape(shape)


class GridMap:
    def __init__(self, occ, res):
        self.occ = occ.astype(bool)
        self.res = float(res)
        self.dim = occ.ndim
        self.shape = np.array(occ.shape)
        self.size = self.shape * self.res
        # distance [m] from each cell centre to the nearest occupied cell centre
        self.dist = _edt(~self.occ) * self.res

    # ---- queries -------------------------------------------------------------
    def cell(self, p):
        return np.floor(np.asarray(p) / self.res).astype(int)

    def _lookup(self, arr, p, outside):
        c = self.cell(p)
        ok = np.all((c >= 0) & (c < self.shape), axis=-1)
        c = np.clip(c, 0, self.shape - 1)
        val = arr[tuple(c[..., i] for i in range(self.dim))]
        return np.where(ok, val, outside)

    def is_free(self, p):
        return ~self._lookup(self.occ, p, True)

    def clearance(self, p):
        return self._lookup(self.dist, p, 0.0)

    def navigable(self, clearance):
        """Largest connected region where the clearance to walls is > clearance."""
        key = round(clearance, 3)
        if not hasattr(self, "_nav"):
            self._nav = {}
        if key not in self._nav:
            self._nav[key] = _label_largest(self.dist > clearance)
        return self._nav[key]

    def sample_free(self, n, rng, min_clear=0.0, lo=None, hi=None, navigable=None):
        """Uniform samples in free space with at least min_clear to walls.
        With navigable=c, only points in the largest region with clearance > c."""
        lo = np.zeros(self.dim) if lo is None else np.asarray(lo, float)
        hi = self.size if hi is None else np.asarray(hi, float)
        nav = None if navigable is None else self.navigable(navigable)
        out = np.zeros((0, self.dim))
        while len(out) < n:
            p = rng.uniform(lo, hi, size=(max(2 * n, 64), self.dim))
            p = p[self.clearance(p) > max(min_clear, 0.5 * self.res)]
            if nav is not None:
                p = p[self._lookup(nav, p, False)]
            out = np.vstack([out, p])
        return out[:n]

    # ---- ray casting -----------------------------------------------------------
    def raycast(self, origins, dirs, max_range, iters=80):
        """origins (M, D), dirs (M, D) unit vectors -> ranges (M,).
        A ray that starts inside a wall returns 0. No hit returns max_range."""
        o = np.asarray(origins, float)
        d = np.asarray(dirs, float)
        t = np.zeros(len(o))
        active = np.ones(len(o), bool)
        eps = 0.5 * self.res
        for _ in range(iters):
            if not active.any():
                break
            idx = np.nonzero(active)[0]
            p = o[idx] + t[idx, None] * d[idx]
            c = self.clearance(p)
            hit = c < eps
            far = t[idx] >= max_range
            step = np.maximum(c - eps, eps)
            t[idx[~hit & ~far]] += step[~hit & ~far]
            active[idx[hit | far]] = False
        return np.minimum(t, max_range)


# ---------------------------------------------------------------------------
# Map generation
# ---------------------------------------------------------------------------
def _bsp_walls(rng, lo, hi, min_room, wall, door, depth=0, avoid_x=(), avoid_y=()):
    """Return a list of ((x0, y0, x1, y1), is_door) wall pieces.
    avoid_x / avoid_y: door centres of parent walls. A child wall is never put
    in front of a door, so that all doors stay passable."""
    w, h = hi[0] - lo[0], hi[1] - lo[1]
    if depth > 4 or (w < 2 * min_room and h < 2 * min_room):
        return []
    split_x = w > h if abs(w - h) > 1 else rng.random() < 0.5
    if split_x and w < 2 * min_room:
        split_x = False
    if not split_x and h < 2 * min_room:
        split_x = True
    keep_off = door / 2 + 0.6
    out = []
    a0, a1 = (lo[0], hi[0]) if split_x else (lo[1], hi[1])
    avoid = avoid_x if split_x else avoid_y
    for _ in range(20):
        pos = rng.uniform(a0 + min_room, a1 - min_room)
        if all(abs(pos - c) > keep_off for c in avoid):
            break
    else:
        return []
    if split_x:
        segs = _with_doors(rng, lo[1], hi[1], door)
        out += [((pos - wall / 2, a, pos + wall / 2, b), dr) for a, b, dr in segs]
        doors = tuple((a + b) / 2 for a, b, dr in segs if dr)
        ay = tuple(avoid_y) + doors
        out += _bsp_walls(rng, lo, (pos, hi[1]), min_room, wall, door, depth + 1, avoid_x, ay)
        out += _bsp_walls(rng, (pos, lo[1]), hi, min_room, wall, door, depth + 1, avoid_x, ay)
    else:
        segs = _with_doors(rng, lo[0], hi[0], door)
        out += [((a, pos - wall / 2, b, pos + wall / 2), dr) for a, b, dr in segs]
        doors = tuple((a + b) / 2 for a, b, dr in segs if dr)
        ax = tuple(avoid_x) + doors
        out += _bsp_walls(rng, lo, (hi[0], pos), min_room, wall, door, depth + 1, ax, avoid_y)
        out += _bsp_walls(rng, (lo[0], pos), hi, min_room, wall, door, depth + 1, ax, avoid_y)
    return out


def _with_doors(rng, a, b, door):
    """Split the wall span [a, b] into wall and door pieces (1 or 2 doors)."""
    n_doors = 1 if (b - a) < 8 or rng.random() < 0.5 else 2
    centres = np.sort(rng.uniform(a + door + 0.3, b - door - 0.3, n_doors))
    if n_doors == 2 and centres[1] - centres[0] < 2 * door:
        centres = centres[:1]
    segs, start = [], a
    for c in centres:
        segs.append((start, c - door / 2, False))
        segs.append((c - door / 2, c + door / 2, True))
        start = c + door / 2
    segs.append((start, b, False))
    return [(s, e, dr) for s, e, dr in segs if e - s > 0.05]


def _away_from(rng, doors, lo, hi, dmin=2.0):
    for _ in range(50):
        c = rng.uniform(lo, hi)
        if len(doors) == 0 or np.min(np.linalg.norm(doors - c, axis=1)) > dmin:
            return c
    return c


def _fill_box(occ, res, lo, hi):
    a = np.floor(np.asarray(lo) / res).astype(int)
    b = np.ceil(np.asarray(hi) / res).astype(int)
    a = np.clip(a, 0, occ.shape)
    b = np.clip(b, 0, occ.shape)
    occ[tuple(slice(i, j) for i, j in zip(a, b))] = True


def _keep_largest_free(occ):
    return occ | ~_label_largest(~occ)


def random_map_2d(rng, size=(20.0, 20.0), res=0.1, n_obstacles=(6, 12)):
    nx, ny = int(round(size[0] / res)), int(round(size[1] / res))
    occ = np.zeros((nx, ny), bool)
    wall = 0.2
    # outer walls
    _fill_box(occ, res, (0, 0), (size[0], wall))
    _fill_box(occ, res, (0, size[1] - wall), size)
    _fill_box(occ, res, (0, 0), (wall, size[1]))
    _fill_box(occ, res, (size[0] - wall, 0), size)
    pieces = _bsp_walls(rng, (wall, wall), (size[0] - wall, size[1] - wall),
                        min_room=3.5, wall=0.15, door=1.2)
    for (x0, y0, x1, y1), is_door in pieces:
        if not is_door:
            _fill_box(occ, res, (x0, y0), (x1, y1))
    doors = np.array([((x0 + x1) / 2, (y0 + y1) / 2) for (x0, y0, x1, y1), d in pieces if d])
    # furniture, pillars, boxes (not within 1.5 m of a door)
    for _ in range(rng.integers(*n_obstacles)):
        c = _away_from(rng, doors, 1.0, np.array(size) - 1.0)
        if rng.random() < 0.3:      # round-ish pillar
            r = rng.uniform(0.15, 0.35)
            _fill_box(occ, res, c - r, c + r)
        else:                       # box / table / shelf
            half = rng.uniform([0.2, 0.2], [0.9, 0.6])
            if rng.random() < 0.5:
                half = half[::-1]
            _fill_box(occ, res, c - half, c + half)
    return GridMap(_keep_largest_free(occ), res)


def random_map_3d(rng, size=(24.0, 24.0, 6.0), res=0.2, n_obstacles=(10, 18)):
    n = np.round(np.array(size) / res).astype(int)
    occ = np.zeros(n, bool)
    sx, sy, sz = size
    wall = 0.2
    _fill_box(occ, res, (0, 0, 0), (sx, sy, wall))                 # floor
    _fill_box(occ, res, (0, 0, sz - wall), (sx, sy, sz))           # ceiling
    _fill_box(occ, res, (0, 0, 0), (sx, wall, sz))
    _fill_box(occ, res, (0, sy - wall, 0), (sx, sy, sz))
    _fill_box(occ, res, (0, 0, 0), (wall, sy, sz))
    _fill_box(occ, res, (sx - wall, 0, 0), (sx, sy, sz))
    door_h = 2.4
    pieces = _bsp_walls(rng, (wall, wall), (sx - wall, sy - wall), min_room=5.0, wall=0.2, door=1.6)
    for (x0, y0, x1, y1), is_door in pieces:
        # a door piece is open up to door height; above it there is a lintel
        _fill_box(occ, res, (x0, y0, door_h if is_door else 0), (x1, y1, sz))
    doors = np.array([((x0 + x1) / 2, (y0 + y1) / 2) for (x0, y0, x1, y1), d in pieces if d])
    for _ in range(rng.integers(*n_obstacles)):
        c = _away_from(rng, doors, 1.0, np.array([sx, sy]) - 1.0)
        kind = rng.random()
        if kind < 0.25:            # pillar, floor to ceiling
            r = rng.uniform(0.2, 0.4)
            _fill_box(occ, res, (*(c - r), 0), (*(c + r), sz))
        elif kind < 0.55:          # table
            half = rng.uniform([0.4, 0.3], [1.0, 0.7])
            _fill_box(occ, res, (*(c - half), 0), (*(c + half), 0.8))
        elif kind < 0.8:           # shelf
            half = rng.uniform([0.3, 0.2], [1.5, 0.4])
            if rng.random() < 0.5:
                half = half[::-1]
            _fill_box(occ, res, (*(c - half), 0), (*(c + half), rng.uniform(1.6, 2.4)))
        else:                      # ceiling duct / hanging box
            half = rng.uniform([0.3, 0.3], [2.5, 0.5])
            if rng.random() < 0.5:
                half = half[::-1]
            z0 = rng.uniform(3.8, 4.8)
            _fill_box(occ, res, (*(c - half), z0), (*(c + half), sz))
    return GridMap(_keep_largest_free(occ), res)


# ---------------------------------------------------------------------------
# Path planning (breadth-first search on a coarse grid with wall clearance)
# ---------------------------------------------------------------------------
def _snap(free, p, res, radius=4):
    """Nearest free coarse cell to point p (within radius cells), or None."""
    c = np.clip(np.round(np.asarray(p) / res - 0.5).astype(int), 0, np.array(free.shape) - 1)
    best, best_d = None, np.inf
    for off in np.ndindex(*(2 * radius + 1,) * free.ndim):
        q = c + np.array(off) - radius
        if np.all(q >= 0) and np.all(q < free.shape) and free[tuple(q)]:
            dd = np.sum((q - c) ** 2)
            if dd < best_d:
                best, best_d = tuple(int(v) for v in q), dd
    return best


def plan_path(gmap, start, goal, clearance, stride=1):
    """Shortest grid path from start to goal through cells with enough clearance.
    Returns an array of waypoints (metres), or None."""
    free = gmap.dist[tuple(slice(None, None, stride) for _ in range(gmap.dim))] > clearance
    res = gmap.res * stride
    shape = free.shape
    s, g = _snap(free, start, res), _snap(free, goal, res)
    if s is None or g is None:
        return None
    steps = [d for d in np.ndindex(*(3,) * gmap.dim)]
    steps = [tuple(np.array(d) - 1) for d in steps if any(np.array(d) != 1)]
    prev = -np.ones(shape + (gmap.dim,), int)
    seen = np.zeros(shape, bool)
    seen[s] = True
    q = deque([s])
    while q:
        c = q.popleft()
        if c == g:
            break
        for d in steps:
            nb = tuple(int(a + b) for a, b in zip(c, d))
            if all(0 <= nb[i] < shape[i] for i in range(gmap.dim)) and free[nb] and not seen[nb]:
                seen[nb] = True
                prev[nb] = c
                q.append(nb)
    if not seen[g]:
        return None
    path = [g]
    while path[-1] != s:
        path.append(tuple(prev[path[-1]]))
    return (np.array(path[::-1], float) + 0.5) * res
