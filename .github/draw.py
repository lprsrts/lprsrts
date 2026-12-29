"""One world for the README, with five laws that fade into each other and the same stones lying everywhere.

A line grows, its end looks for the shortest way through rough ground, the way ends in a light, the light bends a rope,
the rope shakes the sand under it, and at its other end something moves about that can only be guessed at.

    python .github/draw.py --seed 7 --out pictures
"""

import argparse
import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.linalg import solve_banded
from scipy.ndimage import distance_transform_edt, gaussian_filter, label, map_coordinates, shift, zoom
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import eigsh
from scipy.spatial import cKDTree

GRAIN = 3
SHAPE = H, W = 500, 423
FRAMES, TICK = 190, 80
Y, X = np.mgrid[0:H, 0:W] + 0.5
LINE, WAY, LIGHT, SAND, GUESS = range(5)


# printing

def smooth_noise(rng, shape, size):
    n = gaussian_filter(rng.standard_normal(shape), size, mode="reflect")
    return (n - n.mean()) / n.std()


def blue_noise(rng, shape):
    """Thresholds that spread the grains evenly, so a flat tone has no clumps."""
    n = rng.random(shape)
    for _ in range(12):
        n = n - gaussian_filter(n, 1.4, mode="wrap")
        n = n.ravel().argsort().argsort().reshape(shape) / n.size
    return n


def ramp(v):
    v = np.clip(v, 0, 1)
    return v * v * (3 - 2 * v)


def at(field, points):
    return map_coordinates(field, [points[:, 1] - 0.5, points[:, 0] - 0.5], order=1, mode="nearest")


def curve(knots, rounds=4):
    """A smooth line that starts at the first knot and ends at the last."""
    p = np.asarray(knots, float)
    for _ in range(rounds):
        p = np.concatenate([p[:1], np.stack([0.75 * p[:-1] + 0.25 * p[1:], 0.25 * p[:-1] + 0.75 * p[1:]], 1).reshape(-1, 2), p[-1:]])
    return respace(p, 1.0)


def make_place(seed):
    """Where each law holds, where the stones lie, and the few points the laws hand over to each other."""
    rng = np.random.default_rng([seed, 0])
    near = lambda x, y, d=12: np.array([x, y]) + rng.uniform(-d, d, 2)
    centres = [near(108, 92), near(322, 118), near(140, 262), near(92, 446), near(336, 384)]
    sizes = [(128, 92), (122, 142), (150, 100), (150, 78), (112, 118)]
    wx, wy = X + 26 * smooth_noise(rng, SHAPE, 30), Y + 26 * smooth_noise(rng, SHAPE, 30)
    pull = np.array([-3.4 * (((wx - c[0]) / a) ** 2 + ((wy - c[1]) / b) ** 2) for c, (a, b) in zip(centres, sizes)])
    laws = np.exp(pull - pull.max(0))
    laws /= laws.sum(0)
    p = {"laws": laws, "edge": paper_edge(rng), "grain": blue_noise(rng, SHAPE)}

    def between(one, other, x, y):
        """The place closest to (x, y) where two laws are equally strong."""
        far = np.hypot(X - x, Y - y) + 400 * np.abs(laws[one] - laws[other]) + 200 * (1 - laws[one] - laws[other])
        row, col = np.unravel_index(far.argmin(), SHAPE)
        return np.array([col + 0.5, row + 0.5])

    p["start"] = np.array([-4.0, rng.uniform(48, 84)])
    p["source"], p["lamp"], door = between(LINE, WAY, *near(226, 108)), between(WAY, LIGHT, *near(236, 214, 9)), between(SAND, GUESS, *near(262, 392, 8))
    p["rope"] = curve([(-4, rng.uniform(318, 340)), (rng.uniform(40, 70), rng.uniform(352, 372)), (rng.uniform(115, 140), rng.uniform(366, 384)), (door[0] - rng.uniform(50, 70), rng.uniform(376, 390)), door])
    keys = np.concatenate([[p["source"], p["lamp"]], p["rope"]])
    stones = []
    for law, count, small, large in ((GUESS, 5, 4.6, 4.6), (LIGHT, 9, 3.5, 10), (WAY, 5, 4, 10), (SAND, 3, 4, 7)):
        tries = 0
        while count and tries < 4000:
            tries += 1
            x, y, r = rng.uniform(16, W - 16), rng.uniform(16, H - 16), rng.uniform(small, large)
            if laws[law, int(y), int(x)] > 0.62 and np.hypot(*(keys - (x, y)).T).min() > r + 13 and all(math.hypot(x - a, y - b) > (30 if law != LIGHT else 15) + r + c for a, b, c in stones):
                stones.append((x, y, r))
                count -= 1
    p["stones"] = np.array(stones)
    p["marks"] = p["stones"][:5]
    p["quiet"] = np.minimum.reduce([np.hypot(X - a, Y - b) - r for a, b, r in stones])
    p["flip"] = bool(rng.integers(2))
    return p


def paper_edge(rng):
    """The world thins out towards the edges of the picture instead of being cut off."""
    n = 9 * smooth_noise(rng, SHAPE, 14)
    return ramp((np.minimum(X, W - X) + n) / 36) * ramp((np.minimum(Y, H - Y) + n) / 28)


def contours(field, levels):
    """The cells where the field crosses one of the levels."""
    slope = np.hypot(*np.gradient(field)) + 1e-3
    return np.logical_or.reduce([np.abs(field - level) < 0.55 * slope for level in levels])


def stroke(points, width=2):
    """The cells a line runs through."""
    points = np.asarray(points, float)
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    t = np.linspace(0, s[-1], max(2, int(s[-1] * 3)))
    x, y = np.interp(t, s, points[:, 0]), np.interp(t, s, points[:, 1])
    mask = np.zeros(SHAPE, bool)
    for dx in range(width):
        for dy in range(width):
            i, j = np.floor(y + dy - width / 2 + 0.5).astype(int), np.floor(x + dx - width / 2 + 0.5).astype(int)
            ok = (i >= 0) & (i < H) & (j >= 0) & (j < W)
            mask[i[ok], j[ok]] = True
    return mask


def part(points, share):
    """The first share of a line."""
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    t = np.linspace(0, s[-1] * share, max(2, int(s[-1] * share)))
    return np.column_stack([np.interp(t, s, points[:, 0]), np.interp(t, s, points[:, 1])])


# 1. a line that grows and then pulls itself straight

def respace(p, ds):
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    t = np.linspace(0, s[-1], max(8, int(round(s[-1] / ds))))
    return np.column_stack([np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])])


def length(p):
    return np.hypot(*np.diff(p, axis=0).T).sum()


def line(seed, place):
    """Differential growth, then curve shortening. It never crosses itself in either direction."""
    rng = np.random.default_rng([seed, 1])
    a, b, law = place["start"], place["source"], gaussian_filter(place["laws"][LINE], 5)
    slope_y, slope_x = np.gradient(law)
    steep = np.hypot(slope_x, slope_y) + 1e-6
    u = np.linspace(0, 1, 130)[:, None]
    p = a + (b - a) * u
    chord = (b - a) / np.hypot(*(b - a))
    normal = np.array([-chord[1], chord[0]])
    vigour = lambda q: sum(k * np.exp(-((q[:, 0] - c) / s) ** 2) for c, k, s in spots)
    centres = np.array([rng.uniform(45, 95), rng.uniform(100, 150), rng.uniform(150, 180)]) * b[0] / 226
    spots = [(c, rng.uniform(0.6, 1.0), rng.uniform(16, 32)) for c in centres]
    reach, target = 10.0, 0.062 * (law > 0.5).sum() + rng.uniform(300, 700)
    grown = [p.copy()]
    for step in range(2600):
        n = len(p)
        i, j = cKDTree(p).query_pairs(reach, output_type="ndarray").T
        d = p[i] - p[j]
        r = np.hypot(*d.T) + 1e-6
        f = d / r[:, None] * (1 - r / reach)[:, None]
        push = np.column_stack([np.bincount(i, f[:, k], n) - np.bincount(j, f[:, k], n) for k in (0, 1)])
        pull = np.zeros_like(p)
        pull[1:-1] = (p[:-2] + p[2:]) / 2 - p[1:-1]
        move = 0.32 * push + 0.55 * pull + rng.normal(0, 0.02, p.shape)
        out = np.clip(0.5 - at(law, p), 0, 0.3) * 4
        out *= ramp((np.hypot(*(p - b).T) - 12) / 24)
        move += out[:, None] * np.column_stack([at(slope_x / steep, p), at(slope_y / steep, p)])
        # Nothing may get past the two fixed ends, or the line would wrap around them and run into itself.
        move += 0.4 * (np.clip((a - p) @ chord + 4, 0, 3) - np.clip((p - b) @ chord + 4, 0, 3))[:, None] * chord
        move[:, 1] += 0.25 * np.clip(12 - p[:, 1], 0, 4)
        move[:, 0] += 0.25 * np.clip(18 - p[:, 0], 0, 1) * (np.abs(p[:, 1] - a[1]) > 14)
        size = np.hypot(*move.T)
        move *= np.minimum(1, 0.8 / (size + 1e-9))[:, None]
        move[[0, -1]] = 0
        p = p + move
        mid = (p[1:] + p[:-1]) / 2
        gap = np.hypot(*np.diff(p, axis=0).T)
        split = np.flatnonzero((gap > 3.2) | (rng.random(len(gap)) < 0.010 * vigour(mid)))
        p = np.insert(p, split + 1, mid[split], axis=0)
        if step % 4 == 0:
            grown.append(p.copy())
        if length(p) > target:
            break
    grown.append(p.copy())

    off = lambda q: np.abs((q - a) @ normal).max()
    shrunk, q = [p.copy()], respace(p, 1.6)
    while off(q) > 0.6 and len(shrunk) < 6000:
        q = respace(q, 1.6)
        ds = length(q) / (len(q) - 1)
        k = (1.5 if length(q) > 1.4 * length(grown[0]) else 12 + 400 / (off(q) + 1)) / ds**2
        n = len(q)
        band = np.zeros((3, n))
        band[1] = 1 + 2 * k
        band[0, 1:] = band[2, :-1] = -k
        band[1, [0, -1]] = 1
        band[0, 1] = band[2, -2] = 0
        q = solve_banded((1, 1), band, q)
        shrunk.append(q.copy())

    def pick(path, count):
        """Frames spread by how much line there is, not by simulation time."""
        size = np.array([math.log(length(c)) + 0.004 * off(c) for c in path])
        sign = 1 if size[-1] > size[0] else -1
        order = np.maximum.accumulate(sign * size)
        at = np.searchsorted(order, np.linspace(order[0], order[-1], count))
        return [path[min(k, len(path) - 1)] for k in at]

    grow, back = pick(grown, 104), pick(shrunk, 62)
    return grow + [grow[-1]] * 14 + back + [back[-1]] * (FRAMES - 104 - 14 - 62)


# 2. the shortest way down through rough ground

FOUND, LIT = 78, 80


def way(seed, place):
    """Dijkstra from the end of the line to every other place. The stones are in the way."""
    rng = np.random.default_rng([seed, 2])
    shape = h, w = SHAPE
    law, quiet = place["laws"][WAY], place["quiet"]
    rough = 0.75 * smooth_noise(rng, shape, 2.2) + 0.75 * smooth_noise(rng, shape, 9)
    ground = gaussian_filter(rough, 5)
    ground = ground / ground.std() + 1.6 * np.exp(-np.maximum(quiet, 0) / 9)
    slow = np.exp(rough + 2.5 * ramp((0.35 - law) / 0.3))
    open_ground = (quiet > 1.5) & (law > 0.08) | (np.hypot(X - place["lamp"][0], Y - place["lamp"][1]) < 12) | (np.hypot(X - place["source"][0], Y - place["source"][1]) < 12)
    open_ground &= quiet > 1.5
    parts, _ = label(open_ground)
    open_ground = parts == parts[int(place["source"][1]), int(place["source"][0])]
    slow[~open_ground] = 4000
    ids = np.arange(h * w).reshape(shape)
    rows, cols, cost = [], [], []
    for dy, dx in [(0, 1), (1, 0), (1, 1), (1, -1), (1, 2), (2, 1), (1, -2), (2, -1)]:
        a = (slice(0, h - dy), slice(max(0, -dx), w - max(0, dx)))
        b = (slice(dy, h), slice(max(0, dx), w - max(0, -dx)))
        rows.append(ids[a].ravel())
        cols.append(ids[b].ravel())
        cost.append((math.hypot(dx, dy) * (slow[a] + slow[b]) / 2).ravel())
    graph = coo_matrix((np.concatenate(cost), (np.concatenate(rows), np.concatenate(cols))), (h * w, h * w)).tocsr()
    source = ids[int(place["source"][1]), int(place["source"][0])]
    when, parent = dijkstra(graph, directed=False, indices=source, return_predecessors=True)
    free = open_ground.ravel()
    when = np.where(free, when, when[free].max() * 5)
    order, parents, times = [v for v in np.argsort(when)[::-1].tolist() if free[v]], parent.tolist(), when.tolist()
    route = [ids[int(place["lamp"][1]), int(place["lamp"][0])]]
    while route[-1] != source:
        route.append(parents[route[-1]])
    route = np.array([(i % w + 0.5, i // w + 0.5) for i in route[::-1]])
    yy, xx = np.divmod(np.arange(h * w), w)
    ok = parent >= 0
    py, px = np.divmod(parent[ok], w)
    middle = (yy[ok] + py) // 2, (xx[ok] + px) // 2

    def flow(limit):
        load = [0] * (h * w)
        for v in order:
            if times[v] <= limit and v != source:
                load[v] += 1
                load[parents[v]] += load[v]
        out = np.array(load, float).reshape(shape)
        full = out.copy()
        np.maximum.at(full, middle, out.ravel()[ok])
        return np.log(full + 1e-9)

    def tone(load, limit, thin=0.0):
        thick = np.clip((load - 6.4 - thin) / 1.5, 0, 1)
        wide = np.maximum(thick, np.maximum(shift(thick, (0, 1)), shift(thick, (1, 0))))
        front = 0.55 * np.exp(-((when.reshape(shape) - limit) / (span * 0.012)) ** 2)
        out = np.maximum.reduce([np.clip((load - 2.3 - thin) / 2.8, 0, 1), wide, front])
        out[~free.reshape(shape)] = 0
        return out

    # Paced by the ground it has covered, because one steep spot can take longer than everything else together.
    span, over = np.quantile(when[free], 0.6) * 1.5, when.max() * 9
    first, last, gone, steps = 6, 142, 174, 60
    out = np.zeros((FRAMES, *SHAPE), np.float16)
    load = None
    for i in range(1, FRAMES):
        if first < i <= first + steps:
            limit = np.quantile(when[free], min(1, ((i - first) / steps) ** 1.3))
            load = flow(limit)
            out[i] = tone(load, limit)
        elif first + steps < i <= last:
            out[i] = tone(load, over)
        elif last < i < gone:
            out[i] = tone(load, over, 8.5 * (i - last) / (gone - last))
    share = np.zeros(FRAMES)
    for i in range(FRAMES):
        share[i] = ramp((i - 58) / (FOUND - 58)) if i < gone else 1 - ramp((i - gone) / 13)
    return out, route, share, ground


# 3. light from the end of the way

def light(place):
    """The wave equation in 2D. The stones are in the way, and the rope is bent by whatever gets past them."""
    law, lamp_at, rope, pad = place["laws"][LIGHT], place["lamp"], place["rope"], 16
    metal = np.pad(place["quiet"] < 0, pad)
    y, x = np.mgrid[0:H + 2 * pad, 0:W + 2 * pad]
    rim = np.minimum.reduce([x, W + 2 * pad - 1 - x, y, H + 2 * pad - 1 - y])
    damp = np.clip(1 - rim / pad, 0, 1) ** 2 * 0.22 + 0.045 * np.clip(1 - 2.2 * np.pad(gaussian_filter(law, 6), pad, mode="edge"), 0, 1) ** 2
    wavelength, per_frame, burst = 11.0, 4, 96
    omega = 2 * math.pi * 0.5 / wavelength
    lamp = np.exp(-(((x - pad + 0.5 - lamp_at[0]) ** 2 + (y - pad + 0.5 - lamp_at[1]) ** 2) / 5.0))
    u, v, lap = np.zeros(x.shape), np.zeros(x.shape), np.zeros(x.shape)
    fields, got = np.zeros((FRAMES, H, W), np.float32), np.zeros((FRAMES, len(rope)))
    here = rope.astype(int).clip(0, (W - 1, H - 1)) + pad
    for turn in range(2):
        for i in range(FRAMES):
            since, heard = (i - LIT) % FRAMES, np.zeros(len(rope))
            gate = 0.5 * ramp(since / 10) * ramp((burst - since) / 10)
            for k in range(per_frame):
                lap[1:-1, 1:-1] = u[:-2, 1:-1] + u[2:, 1:-1] + u[1:-1, :-2] + u[1:-1, 2:] - 4 * u[1:-1, 1:-1]
                nxt = (2 * u - (1 - damp) * v + 0.25 * lap) / (1 + damp)
                nxt[metal] = 0
                nxt += gate * math.sin(omega * (i * per_frame + k)) * lamp
                u, v = nxt, u
                heard += u[here[:, 1], here[:, 0]] ** 2
            fields[i], got[i] = u[pad:-pad, pad:-pad], heard
    got = gaussian_filter(got, (2.5, 2.4), mode=("wrap", "nearest"))
    bend, bends = np.zeros(len(rope)), np.zeros(got.shape)
    for turn in range(3):
        for i in range(FRAMES):
            bend = 0.965 * bend + got[i]
            bends[i] = bend
    bends *= 20 / bends.max()
    # Light gets weaker with distance. The print is turned up to match, or only the lamp would be visible.
    far = np.hypot(X - lamp_at[0], Y - lamp_at[1]).astype(int)
    peak = np.abs(fields).max(0)
    inside = law > 0.25
    level = np.array([np.quantile(peak[(far == r) & inside], 0.8) if ((far == r) & inside).any() else 0 for r in range(far.max() + 1)])
    level = np.maximum(gaussian_filter(level, 8), level[20:60].mean() * 0.06)[far]
    tone = (np.clip(fields / level, 0, 1) ** 1.2 * 0.95).astype(np.float16)
    loud = np.sqrt(gaussian_filter(fields**2, (3, 2, 2), mode=("wrap", "nearest", "nearest")))
    return tone, bends, np.clip(loud / level, 0, 1).astype(np.float16)


# 4. sand under the string

def under(rope):
    """How far every place lies under the rope."""
    order = np.argsort(rope[:, 0])
    return Y - np.interp(X, rope[order, 0], rope[order, 1])


def tones_of(rng, plate):
    """Three ways this piece of ground can ring: eigenmodes of its own odd shape, held still by the stones."""
    small = plate[::2, ::2]
    parts, _ = label(small)
    small = parts == np.bincount(parts[small]).argmax()
    ids = np.full(small.shape, -1)
    ids[small] = np.arange(small.sum())
    pairs = [(ids[:, :-1], ids[:, 1:]), (ids[:-1], ids[1:])]
    a = np.concatenate([p[(p >= 0) & (q >= 0)] for p, q in pairs])
    b = np.concatenate([q[(p >= 0) & (q >= 0)] for p, q in pairs])
    n = small.sum()
    links = coo_matrix((np.ones(len(a)), (a, b)), (n, n)).tocsr()
    links = links + links.T
    laplace = (diags(np.asarray(links.sum(1)).ravel()) - links).tocsc()
    out = []
    for wavelength in rng.permutation([rng.uniform(23, 28), rng.uniform(30, 36), rng.uniform(38, 46)]):
        _, modes = eigsh(laplace, k=4, sigma=(2 * math.pi / wavelength) ** 2, v0=rng.random(n))
        mode = modes @ rng.normal(size=4)
        full = np.zeros(small.shape)
        full[small] = np.abs(mode) / np.quantile(np.abs(mode), 0.98)
        full = full[tuple(distance_transform_edt(~small, return_distances=False, return_indices=True))]
        out.append((np.clip(zoom(full, 2, order=1, grid_mode=True, mode="nearest")[:H, :W], 0, 1), int(round(2 * 240 / wavelength / 2))))
    return out


def sand(seed, place, shake_of_light):
    """Chladni figures. Every grain hops as far as the ground shakes under it, so they end up where it stands still."""
    rng = np.random.default_rng([seed, 4])
    law, quiet, rope = place["laws"][SAND], place["quiet"], place["rope"]
    below = under(rope)
    ground = (law > 0.12) & (below > 5) & (quiet > 2)
    tones = tones_of(rng, ground)
    light_law = place["laws"][LIGHT]
    spots = np.argwhere(ground)
    count = int(0.27 * len(spots))
    pos = spots[rng.integers(len(spots), size=count)][:, ::-1] + rng.random((count, 2))
    luck = rng.random(count)
    inks = np.zeros((FRAMES, *SHAPE), bool)
    strings = np.zeros((FRAMES, len(rope)))
    along = np.linspace(0, 1, len(rope))
    changes = [(LIT + 72 + k) % FRAMES for k in (0, 63, 126)]
    for i in range(-FRAMES, FRAMES):
        f = i % FRAMES
        ages = [(f - c) % FRAMES for c in changes]
        k = int(np.argmin(ages))
        plate, bumps = tones[k]
        ring = plate * law + 0.7 * shake_of_light[f] * light_law
        slope_y, slope_x = np.gradient(gaussian_filter(plate**2, 1)) * law
        for _ in range(3):
            c, r = pos[:, 0].astype(int), pos[:, 1].astype(int)
            new = pos + rng.standard_normal((count, 2)) * (0.05 + 2.5 * ring[r, c] ** 1.1)[:, None]
            new[:, 0] -= 9 * slope_x[r, c]
            new[:, 1] -= 9 * slope_y[r, c]
            new = np.clip(new, 0, (W - 1e-3, H - 1e-3))
            fine = ground[new[:, 1].astype(int), new[:, 0].astype(int)]
            pos[fine] = new[fine]
        if i >= 0:
            c, r = pos[:, 0].astype(int), pos[:, 1].astype(int)
            seen = luck < law[r, c] * 1.15
            inks[f, r[seen], c[seen]] = True
            loud = 5.5 * math.exp(-min(ages) / 16) + 0.8
            strings[f] = loud * np.sin(np.pi * bumps * along) * math.cos(1.9 * f)
    return inks, strings


# 5. where is it, if every landmark sounds the same

def guess(seed, place):
    """A Bayes filter on a grid. It hears how far away a stone is but not which one, so it has to keep every
    explanation alive until the movement rules them out."""
    rng = np.random.default_rng([seed, 5])
    law, quiet, marks = place["laws"][GUESS], place["quiet"], place["marks"]
    travel, home = 168, 186
    rope = place["rope"]
    ahead = (rope[-1] - rope[-12]) / np.hypot(*(rope[-1] - rope[-12]))
    inner = np.argwhere((gaussian_filter(law, 4) > 0.6) & (quiet > 7) & (place["edge"] > 0.9))[:, ::-1] + 0.5
    best = None
    for _ in range(400):
        knots = [rope[-1], rope[-1] + 26 * ahead]
        for _ in range(6):
            some = inner[rng.integers(len(inner), size=12)]
            step = np.hypot(*(some - knots[-1]).T)
            some = some[np.argmin(np.abs(step - 75))]
            knots.append(some)
        path = curve(knots)
        turns = np.abs(np.diff(np.unwrap(np.arctan2(*np.diff(path[::6], axis=0).T)))).max()
        room = min(at(quiet, path).min(), 7) + 6 * min(at(law, path[20:]).min(), 0.6) - 3 * max(0, turns - 0.5)
        if best is None or room > best[0]:
            best = room, path
    path = best[1]
    t = np.linspace(0, 1, travel)
    way = path[np.rint((0.35 * ramp(t) + 0.65 * t) * (len(path) - 1)).astype(int)]
    x, y, calm = X, Y, quiet
    away = [np.hypot(x - m[0], y - m[1]) for m in marks]
    heard = min(range(5), key=lambda k: abs(np.hypot(*(way - marks[k][:2]).T).mean() - 80))
    room = (quiet > 1.5) * ramp((law - 0.05) / 0.4)
    flat = room / room.sum()
    trust = flat.copy()
    tone = np.zeros((FRAMES, *SHAPE), np.float16)
    fars, trails = np.zeros(FRAMES), []
    for i in range(FRAMES):
        if i < travel:
            step = way[i] - way[max(0, i - 1)]
            trust = gaussian_filter(shift(trust, (step[1], step[0]), order=1, cval=0), 0.9)
            far = np.hypot(*(way[i] - marks[heard][:2])) + rng.normal(0, 0.8)
            rings = np.maximum.reduce([np.exp(-0.5 * ((d - far) / 4.5) ** 2) for d in away])
            trust = trust * (rings + 0.004) ** min(0.24, max(0, 0.012 * (i - 8)))
            fars[i] = far
            trails.append(way[: i + 1])
        else:
            trust = gaussian_filter(trust, 3 + 1.6 * (i - travel))
            blend = ramp((i - travel) / (FRAMES - 4 - travel))
            trust = trust / trust.sum() * (1 - blend) + flat * blend
            fars[i] = -1
            left = 1 - ramp((i - travel) / (home - travel))
            trails.append(way[: max(2, int(left * travel))])
        trust = np.maximum(trust * room, 1e-10)
        trust /= trust.sum()
        tone[i] = np.clip(1 - np.exp(-0.13 * room.sum() * trust) - 0.01, 0, 1)
    return tone, trails, fars


# all of it on one page

INK = {"light": (31, 35, 40), "dark": (241, 239, 233)}
GOLD = {"light": (255, 200, 0), "dark": (255, 214, 10)}
ALPHA = [0, 24, 44, 64, 255]
WORLD = {}


def page(i):
    """One frame as palette numbers: 0 nothing, 1 to 3 faint lines, 4 ink, 5 yellow."""
    w = WORLD
    laws, edge, grain, quiet, rope = w["laws"], w["edge"], w["grain"], w["quiet"], w["rope"]
    line_now, trail = w["line"][i], w["trails"][i]
    gold = stroke(line_now)
    if w["share"][i] > 0.01:
        gold |= stroke(part(w["route"], w["share"][i]))
    if w["share"][i] > 0.98 and i >= LIT:
        gold |= np.hypot(X - w["lamp"][0], Y - w["lamp"][1]) < 3.2
    along = np.gradient(gaussian_filter(rope, (6, 0), mode="nearest"), axis=0)
    away = np.column_stack([-along[:, 1], along[:, 0]]) / np.hypot(*along.T)[:, None]
    held = ramp(np.linspace(0, 1, len(rope)) * 9) * ramp(np.linspace(1, 0, len(rope)) * 5)
    gold |= stroke(np.concatenate([rope + away * ((w["bends"][i] + w["strings"][i]) * held)[:, None], trail]))
    if len(trail) > 2:
        gold |= np.hypot(X - trail[-1][0], Y - trail[-1][1]) < 3
    gold &= grain < edge * 1.6 + 0.02

    tone = np.maximum(w["way"][i] * ramp(laws[WAY] * 1.7), np.maximum(w["light"][i] * ramp(laws[LIGHT] * 2.6), w["guess"][i])) * edge
    ink = ((tone - 0.012 > grain) | (w["sand"][i] & (grain < edge * 1.3))) & (quiet > 1.5)
    ink |= (np.abs(quiet + 0.6) < 0.75) | np.logical_or.reduce([np.hypot(X - a, Y - b) < 1.5 for a, b, _ in w["stones"]])

    apart = gaussian_filter(distance_transform_edt(~stroke(line_now)), 1.6)
    both = laws[LINE] + laws[WAY] + 1e-9
    hills = (laws[LINE] * (apart / 17 + 0.25 * w["ground"]) + laws[WAY] * (1.1 * w["ground"] + 1.5)) / both
    near = ramp(both * 1.4 - 0.2) * edge * ramp((quiet - 2) / 4)
    faint = contours(hills, np.arange(-3, 12) + 0.72) * near * (0.75 + (np.exp(-apart / 95) * ramp((apart - 7) / 4) - 0.75) * ramp((laws[LINE] / both - 0.3) / 0.4))
    if w["fars"][i] > 0:
        rings = np.minimum.reduce([np.abs(np.hypot(X - a, Y - b) - w["fars"][i]) for a, b, _ in w["marks"]])
        faint = np.maximum(faint, (rings < 0.55) * 0.8 * ramp(laws[GUESS] * 1.5) * edge * ramp((quiet - 2) / 4))
    out = np.where(gold, 5, np.where(ink, 4, np.rint(faint * 3))).astype(np.uint8)
    if w["flip"]:
        out = out[:, ::-1]
    return np.kron(out, np.ones((GRAIN, GRAIN), np.uint8))


def save(theme, out):
    ink, gold = INK[theme], GOLD[theme]
    alpha = ALPHA
    colours = np.array([(*(ink if a else (0, 0, 0)), a) for a in alpha] + [(*gold, 255)], np.uint8)
    images = [Image.fromarray(colours[p]) for p in WORLD["pages"]]
    file = out / f"world-{theme}.webp"
    images[0].save(file, save_all=True, append_images=images[1:], duration=TICK, loop=0, lossless=True, quality=40, method=1, background=(0, 0, 0, 0))
    return f"{file.name} {file.stat().st_size / 1e6:.2f} MB"


def build(seed):
    place = make_place(seed)
    world = dict(place)
    with ProcessPoolExecutor(4) as pool:
        jobs = pool.submit(line, seed, place), pool.submit(way, seed, place), pool.submit(light, place), pool.submit(guess, seed, place)
        world["light"], world["bends"], shake = jobs[2].result()
        world["sand"], world["strings"] = sand(seed, place, shake)
        world["line"] = jobs[0].result()
        world["way"], world["route"], world["share"], world["ground"] = jobs[1].result()
        world["guess"], world["trails"], world["fars"] = jobs[3].result()
    return world


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--seed", type=int, required=True)
    args.add_argument("--out", type=Path, default=Path("."))
    args.add_argument("--frames", type=int, nargs="*", help="only save these frames, as PNG")
    args = args.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    WORLD.update(build(args.seed))
    if args.frames:
        for i in args.frames:
            p = page(i)
            for theme, ground in (("light", (255, 255, 255)), ("dark", (13, 17, 23))):
                a = np.array(ALPHA + [255])[p][..., None] / 255
                rgb = np.where((p == 5)[..., None], GOLD[theme], INK[theme])
                Image.fromarray((rgb * a + np.array(ground) * (1 - a)).astype(np.uint8)).save(args.out / f"{theme}-{i:03}.png")
    else:
        import multiprocessing
        fork = multiprocessing.get_context("fork")
        with fork.Pool(min(6, os.cpu_count())) as pool:
            WORLD["pages"] = pool.map(page, range(FRAMES), 4)
        for key in ("way", "light", "guess", "sand"):
            del WORLD[key]
        with fork.Pool(2) as pool:
            print(*pool.starmap(save, [("light", args.out), ("dark", args.out)]), sep="\n")
