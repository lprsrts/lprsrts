"""One plate with loose sand for the README. The ground shakes, the grains are thrown, and they stay where it is still.

A thread grows through the sand and its end looks for the shortest way through rough ground. A pulse runs down the thread
and along the way and lights a lamp. The light rocks the sand, makes a stone hum until the ground around it rings, and tells
the stones on the other side where they are. A network of neighbours finds its place from there and comes to rest.

    python .github/draw.py --seed 7 --out pictures
"""

import argparse
import math
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.fft import dctn, idctn
from scipy.linalg import solve_banded
from scipy.ndimage import distance_transform_edt, gaussian_filter, label, map_coordinates, shift, zoom
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import eigsh
from scipy.spatial import Delaunay, cKDTree

GRAIN = 2
SHAPE = H, W = 500, 423
FRAMES, TICK = 190, 80
Y, X = np.mgrid[0:H, 0:W] + 0.5
LINE, WAY, LIGHT, RING, BELIEF = range(5)
GRAINS = 48000
STEPS = 3
DENSE = 1.6, 1.25, 0.85, 1.1, 1.15


# small tools

def smooth_noise(rng, shape, size):
    n = gaussian_filter(rng.standard_normal(shape), size, mode="reflect")
    return (n - n.mean()) / n.std()


def ramp(v):
    v = np.clip(v, 0, 1)
    return v * v * (3 - 2 * v)


def at(field, points):
    return map_coordinates(field, [points[:, 1] - 0.5, points[:, 0] - 0.5], order=1, mode="nearest")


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
    p = {"laws": laws, "edge": paper_edge(rng)}

    def between(one, other, x, y):
        """The place closest to (x, y) where two laws are equally strong."""
        far = np.hypot(X - x, Y - y) + 400 * np.abs(laws[one] - laws[other]) + 200 * (1 - laws[one] - laws[other])
        row, col = np.unravel_index(far.argmin(), SHAPE)
        return np.array([col + 0.5, row + 0.5])

    p["start"] = np.array([-4.0, rng.uniform(48, 84)])
    p["source"], p["lamp"] = between(LINE, WAY, *near(226, 108)), between(WAY, LIGHT, *near(236, 214, 9))
    keys = np.array([p["source"], p["lamp"]])
    stones = []
    for law, count, small, large in ((BELIEF, 5, 4.6, 4.6), (LIGHT, 9, 3.5, 10), (WAY, 5, 4, 10), (RING, 3, 4, 7)):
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


def stroke(points, width=1):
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
    reach, target = 10.5, 0.052 * (law > 0.5).sum() + rng.uniform(300, 700)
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
    slow = np.exp(rough + 2.5 * ramp((0.35 - law) / 0.3) + 3 * ramp((place["laws"][LINE] - law) * 4 + 0.3))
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
    smooth = gaussian_filter(route, (3, 0), mode="nearest")
    smooth[[0, -1]] = route[[0, -1]]
    return out, smooth, share


# 3. light from the end of the way

def light(place):
    """The wave equation in 2D. The stones are in the way."""
    law, lamp_at, pad = place["laws"][LIGHT], place["lamp"], 16
    metal = np.pad(place["quiet"] < 0, pad)
    y, x = np.mgrid[0:H + 2 * pad, 0:W + 2 * pad]
    rim = np.minimum.reduce([x, W + 2 * pad - 1 - x, y, H + 2 * pad - 1 - y])
    damp = np.clip(1 - rim / pad, 0, 1) ** 2 * 0.22 + 0.045 * np.clip(1 - 2.2 * np.pad(gaussian_filter(law, 6), pad, mode="edge"), 0, 1) ** 2
    wavelength, per_frame, burst = 11.0, 4, 96
    omega = 2 * math.pi * 0.5 / wavelength
    lamp = np.exp(-(((x - pad + 0.5 - lamp_at[0]) ** 2 + (y - pad + 0.5 - lamp_at[1]) ** 2) / 5.0))
    u, v, lap = np.zeros(x.shape), np.zeros(x.shape), np.zeros(x.shape)
    fields = np.zeros((FRAMES, H, W), np.float32)
    for turn in range(2):
        for i in range(FRAMES):
            since = (i - LIT) % FRAMES
            gate = 0.5 * ramp(since / 10) * ramp((burst - since) / 10)
            for k in range(per_frame):
                lap[1:-1, 1:-1] = u[:-2, 1:-1] + u[2:, 1:-1] + u[1:-1, :-2] + u[1:-1, 2:] - 4 * u[1:-1, 1:-1]
                nxt = (2 * u - (1 - damp) * v + 0.25 * lap) / (1 + damp)
                nxt[metal] = 0
                nxt += gate * math.sin(omega * (i * per_frame + k)) * lamp
                u, v = nxt, u
            fields[i] = u[pad:-pad, pad:-pad]
    # Light gets weaker with distance. The print is turned up to match, or only the lamp would be visible.
    far = np.hypot(X - lamp_at[0], Y - lamp_at[1]).astype(int)
    peak = np.abs(fields).max(0)
    inside = law > 0.25
    level = np.array([np.quantile(peak[(far == r) & inside], 0.8) if ((far == r) & inside).any() else 0 for r in range(far.max() + 1)])
    level = np.maximum(gaussian_filter(level, 8), level[20:60].mean() * 0.06)[far]
    return np.clip(fields / level, -1.2, 1.2).astype(np.float16)


# 4. the ground rings

SOUND, HELD, EVERY = 14.0, 46, FRAMES / 3


def ring(seed, place):
    """A plate of an odd shape with holes where the stones are. One stone hums three tones, one after the other. Every
    way the plate can swing is a damped oscillator that the stone pushes, so a tone takes time to build up and to fade."""
    rng = np.random.default_rng([seed, 4])
    law, stones = place["laws"][RING], place["stones"][-3:]
    humming = stones[np.hypot(*(stones[:, :2] - place["lamp"]).T).argmin()]
    begin = LIT + 9 + (np.hypot(*(humming[:2] - place["lamp"])) - humming[2]) / 2
    small = ((law > 0.10) & (place["quiet"] > 1))[::2, ::2]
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
    far = np.hypot(X - humming[0], Y - humming[1])[::2, ::2][small] - humming[2]
    touching = far < 5
    fine = 8
    late = np.round(np.clip(far, 0, None) / SOUND * fine).astype(int)
    loud = np.zeros((FRAMES, n))
    tones = rng.permutation([rng.uniform(28, 32), rng.uniform(35, 41), rng.uniform(45, 53)])
    for k, wavelength in enumerate(tones):
        pitch, modes = eigsh(laplace, k=12, sigma=(4 * math.pi / wavelength) ** 2, v0=rng.random(n))
        order = np.argsort(pitch)
        pitch, modes = pitch[order], modes[:, order]
        pushed = modes[touching].mean(0)
        # The tone is tuned until one way of swinging answers loudest. Its neighbours answer too, but out of step.
        best = 2 + np.abs(pushed[2:-2]).argmax()
        off = (pitch - pitch[best]) / np.median(np.diff(pitch)) * 4
        fade = 0.24 + 1j * off
        swing, now = np.zeros((FRAMES * fine, 12), complex), np.zeros(12, complex)
        for step in range(FRAMES * fine):
            hum = ramp(step / fine / 4) * ramp((HELD - step / fine) / 3)
            now = now * np.exp(-fade / fine) + hum * pushed * (1 - np.exp(-fade / fine)) / fade
            swing[step] = now
        full = np.abs(modes @ (pushed / fade))
        swing *= 1 / np.quantile(full, 0.97)
        for i in range(FRAMES):
            step = np.round(((i - begin - EVERY * k) % FRAMES) * fine).astype(int) - late
            loud[i] += np.where(step >= 0, np.abs((swing[np.clip(step, 0, FRAMES * fine - 1)] * modes).sum(1)), 0) ** 2
    out = np.zeros((FRAMES, *small.shape), np.float16)
    out[:, small] = np.sqrt(loud)
    beyond = distance_transform_edt(~small, return_distances=False, return_indices=True)
    return out[:, beyond[0], beyond[1]], humming, begin


# 5. a network that finds out where it is

def believe(seed, place):
    """Gaussian belief propagation. Every node has only a vague idea of where it is and knows roughly how far its
    neighbours are. The light tells the stones their place, and the certainty is passed on from node to node."""
    rng = np.random.default_rng([seed, 5])
    law, quiet, lamp, marks = place["laws"][BELIEF], place["quiet"], place["lamp"], place["marks"]
    room = np.argwhere((law > 0.5) & (quiet > 10) & (place["edge"] > 0.85))[:, ::-1] + 0.5
    spots = [np.array(m[:2]) for m in marks]
    for spot in room[rng.permutation(len(room))[:3000]]:
        if len(spots) < 21 and min(np.hypot(*(spot - s)) for s in spots) > 27:
            spots.append(spot)
    spots, stones, vague = np.array(spots), len(marks), 90.0
    n = len(spots)
    told = [int(LIT + 8 + np.hypot(*(m[:2] - lamp)) / 2) for m in marks]
    pairs = np.array(sorted({tuple(sorted(pair)) for t in Delaunay(spots).simplices.tolist() for pair in ((t[0], t[1]), (t[1], t[2]), (t[0], t[2]))}))
    gaps = spots[pairs[:, 1]] - spots[pairs[:, 0]]
    far = np.hypot(*gaps.T)
    for k, (i, j) in enumerate(pairs):
        between = spots[i] + gaps[k] * np.linspace(0, 1, 40)[:, None]
        if min(np.hypot(*(between - spots[m]).T).min() - marks[m][2] for m in range(stones) if m not in (i, j)) < 5:
            far[k] += 500
    kept = far < 60
    ties = []
    for (i, j), gap in zip(pairs[kept].tolist(), gaps[kept]):
        turn = np.array([gap, (-gap[1], gap[0])]).T / np.hypot(*gap)
        noise = turn @ np.diag([1.2**2, 2.6**2]) @ turn.T
        seen = gap + turn @ rng.normal(0, (0.5, 0.9))
        ties += [(i, j, seen, noise), (j, i, -seen, noise)]
    idea = spots + rng.normal(0, 9, (n, 2))
    sure, says = np.zeros((len(ties), 2, 2)), np.zeros((len(ties), 2))
    back = [next(k for k, u in enumerate(ties) if u[0] == t[1] and u[1] == t[0]) for t in ties]
    into = [[k for k, t in enumerate(ties) if t[1] == i] for i in range(n)]
    middles, spreads = np.zeros((FRAMES, n, 2)), np.zeros((FRAMES, n, 2, 2))
    for f in range(-FRAMES, FRAMES):
        own = np.repeat(np.eye(2)[None] / vague**2, n, 0)
        for k in range(stones):
            if (f - told[k]) % FRAMES < 110:
                own[k], idea[k] = np.eye(2), spots[k]
        # Later the neighbours hear each other less and less, and everybody gets lost again.
        quieter = 1 + 900 * ramp(((f - min(told)) % FRAMES - 118) / 34) ** 3
        total = own + np.array([sure[k].sum(0) for k in into])
        lean = np.einsum("nij,nj->ni", own, idea) + np.array([says[k].sum(0) for k in into])
        new_sure, new_says = np.empty_like(sure), np.empty_like(says)
        for k, (i, j, seen, noise) in enumerate(ties):
            spread = np.linalg.inv(total[i] - sure[back[k]])
            new_sure[k] = np.linalg.inv(spread + noise * quieter)
            new_says[k] = new_sure[k] @ (spread @ (lean[i] - says[back[k]]) + seen)
        sure, says = sure + 0.16 * (new_sure - sure), says + 0.16 * (new_says - says)
        if f >= 0:
            spreads[f] = np.linalg.inv(total)
            middles[f] = np.einsum("nij,nj->ni", spreads[f], lean)
    size = np.sqrt(np.trace(spreads, axis1=2, axis2=3) / 2)
    known = ramp(np.log(16 / size) / math.log(16 / 3))
    out, sparks = np.zeros((FRAMES, *SHAPE), bool), np.zeros((FRAMES, *SHAPE), bool)
    for f in range(FRAMES):
        for i in range(stones, n):
            if known[f, i] > 0.1:
                out[f] |= np.hypot(X - middles[f, i, 0], Y - middles[f, i, 1]) < 3.2 * known[f, i]
        for i, j, _, _ in ties:
            reach, before = known[f, i], known[f - 2, i]
            if reach > 0.04:
                a = spots[i] if i < stones else middles[f, i]
                b = spots[j] if j < stones else middles[f, j]
                out[f] |= stroke([a, a + (b - a) * reach / 2])
                if reach - before > 0.015:
                    sparks[f] |= stroke([a + (b - a) * max(0, reach / 2 - 0.2), a + (b - a) * reach / 2], 3)
    return out, sparks, 1 - known[:, stones:].mean(1)


# the sand

INK = {"light": (31, 35, 40), "dark": (241, 239, 233)}
AIR = {"light": (132, 138, 146), "dark": (134, 136, 138)}
GOLD = {"light": (245, 185, 0), "dark": (255, 214, 10)}
WORLD = {}


def pulse(i):
    """The one yellow thing. It runs down the line, along the way, out with the light and into the stones."""
    w, tail = WORLD, 34
    glow, path = np.zeros(SHAPE), None
    if 22 <= i < 60:
        path, head = w["line"][i], (i - 22) / 36
    elif 60 <= i < LIT + 6:
        path, head = w["route"], w["share"][i]
    if path is not None:
        run = part(path, min(1, head))
        run = run[max(0, len(run) - tail):] if i < LIT else run[len(run) - max(2, tail - 6 * (i - LIT)):]
        glow = np.exp(-((distance_transform_edt(~stroke(run)) / 1.6) ** 2))
    since, heard = (i - LIT) % FRAMES, (i - w["begin"]) % FRAMES
    if 6 <= since < w["begin"] - LIT + 3:
        far = np.hypot(X - w["lamp"][0], Y - w["lamp"][1])
        glow = np.maximum(glow, np.exp(-(((far - 2 * since + 18) / 6.5) ** 4)) * ramp((w["laws"][LIGHT] + w["laws"][RING]) * 3))
    if heard < 18:
        far = np.hypot(X - w["humming"][0], Y - w["humming"][1]) - w["humming"][2]
        glow = np.maximum(glow, np.exp(-(((far - SOUND * heard) / 7) ** 4)) * ramp(w["laws"][RING] * 3))
    return np.maximum(glow, w["sparks"][i])


def calm():
    """How the sand lies before anything has happened."""
    quiet = WORLD["quiet"]
    want = (1 + 0.4 * np.tanh(WORLD["hills"] / 1.9)) * np.tensordot(DENSE, WORLD["laws"], 1) * ramp((quiet - 1) / 5) + 6 * np.exp(-((quiet - 1.6) ** 2))
    want = gaussian_filter(np.where(quiet < 0.6, 0, want) * WORLD["edge"], 0.7)
    return want * GRAINS / want.sum()


def shake(i):
    """How hard the ground is driven in two ways, by things that hold it still and by sound, and which share of each
    arrives at every place. Where nothing arrives, the ground is still."""
    w = WORLD
    far = distance_transform_edt(~(stroke(w["line"][i]) | (w["way"][i] > 0.4) | w["belief"][i])) + 7 * (1 - w["edge"])
    near = np.exp(-((far / 17) ** 4))
    grows, shrinks = ramp(i / 5) * ramp((122 - i) / 6), ramp((i - 116) / 6) * ramp((185 - i) / 5)
    tree, falls = ramp((i - 4) / 6) * ramp((150 - i) / 8), ramp((i - 142) / 8) * ramp((187 - i) / 6)
    inside = lambda law: ramp((w["laws"][law] - 0.06) * 1.7) ** 2
    held = (3.0 * grows * near + 1.8 * shrinks) ** 2 * inside(LINE) + (3.6 * tree * near + 2 * falls) ** 2 * inside(WAY)
    held += 5.8 * np.maximum(near, ramp(1.5 * w["lost"][i])) * inside(BELIEF)
    still = 1 - (1 - 0.2 * ramp((i - 116) / 8) * w["laws"][LINE]) * np.exp(-((np.maximum(far - 0.7, 0) / 5) ** 2))
    swing = zoom(w["ring"][i].astype(np.float32), 2, order=1, grid_mode=True, mode="nearest")[:H, :W]
    free = ramp((w["quiet"] - 2) / 2)
    fields = held * free, still, 16 * inside(RING) * free, swing**2 * np.minimum(1, still * 3)
    return [f.astype(np.float16) for f in fields], pulse(i).astype(np.float16)


def push(grains, want):
    """Moves the grains by the shortest flow that gives every place what it wants."""
    x, y = grains[:, 0] - 0.5, grains[:, 1] - 0.5
    c, r = np.floor(x).astype(int), np.floor(y).astype(int)
    have = np.zeros(H * W)
    for dy, wy in ((0, r + 1 - y), (1, y - r)):
        for dx, wx in ((0, c + 1 - x), (1, x - c)):
            have += np.bincount(np.clip(r + dy, 0, H - 1) * W + np.clip(c + dx, 0, W - 1), wx * wy, H * W)
    have = gaussian_filter(have.reshape(SHAPE), 0.9)
    bumps = 2 * np.cos(np.pi * np.arange(H) / H)[:, None] + 2 * np.cos(np.pi * np.arange(W) / W) - 4
    bumps[0, 0] = -np.inf
    down, right = np.gradient(idctn(dctn(have - want, norm="ortho") / bumps, norm="ortho"))
    thick = np.maximum(np.maximum(have, want), 0.05)
    move = 0.8 * np.column_stack([at(right / thick, grains), at(down / thick, grains)])
    size = np.hypot(*move.T)
    move *= (np.minimum(1, 2.6 / (size + 1e-9)) * (size > 0.05))[:, None]
    return np.clip(grains + move, 0.5, (W - 0.5, H - 0.5))


def pair(some, others):
    """A partner nearby for everyone. Whoever is closest gets the place, the rest keep asking."""
    partner, alone, free = np.full(len(some), -1), np.arange(len(some)), np.arange(len(others))
    while len(alone):
        gap, choice = cKDTree(others[free]).query(some[alone])
        order = np.argsort(gap)
        taken, first = np.unique(choice[order], return_index=True)
        partner[alone[order[first]]] = free[taken]
        alone, free = np.delete(alone, order[first]), np.delete(free, taken)
    return partner


def crowd(grains):
    c, r = grains.astype(int).T
    return gaussian_filter(np.bincount(r * W + c, minlength=H * W).reshape(SHAPE).astype(np.float32), 1.0)


def pour(seed, shakes):
    """Every grain for itself. Where the ground throws it, it flies in some direction, a bit more often away from the
    louder side, lands and is thrown again. It only stays where the ground is still. Nothing tells it where to go."""
    rng = np.random.default_rng([seed, 7])
    want = calm()
    cells = rng.choice(H * W, GRAINS, p=want.ravel() / want.sum(), replace=False)
    grains = np.column_stack([cells % W, cells // W]) + rng.random((GRAINS, 2))
    for _ in range(40):
        grains = push(grains, want)
    inside = lambda g: np.clip(g, 0.5, (W - 0.5, H - 0.5))
    speed, flight, ways, paths = np.zeros((GRAINS, 2)), np.zeros(GRAINS, int), [], []
    out_y, out_x = np.gradient(WORLD["quiet"])
    room = gaussian_filter(want, 3)
    room = np.minimum(room, 0.5 * np.median(room)) + 1e-5
    # Heavy grains need a stronger push than light ones, so nothing ends in a sharp edge.
    weight = np.exp(rng.normal(math.log(0.3), 0.9, GRAINS)).clip(0.1, 2.5)
    ropes = [cKDTree(respace(p, 0.5)) for p in WORLD["line"]]
    for i in range(-FRAMES, FRAMES + 1):
        held, still, hum, swing = (f.astype(np.float32) for f in shakes[i % FRAMES])
        slope_y, slope_x = (held * a + hum * b for a, b in zip(*(np.gradient(gaussian_filter(f, 0.5)) for f in (still, swing))))
        many = crowd(grains)
        heap_y, heap_x = np.gradient(many)
        before = grains.copy()
        # The line is a thread that takes the sand it touches along, and the sand slides along the thread to where there
        # is less of it. On its way back the thread loses some.
        close = np.flatnonzero(WORLD["laws"][LINE][tuple(grains.astype(int).T[::-1])] > 0.2)
        old, new = ropes[(i - 1) % FRAMES], ropes[i % FRAMES]
        touched = close[(old.query(grains[close], distance_upper_bound=1.9)[0] < 1.9) & (rng.random(len(close)) < (1 if i % FRAMES < 118 else 0.7))]
        if i % FRAMES and len(touched):
            gap, k = new.query(grains[touched])
            grains[touched] += ((new.data[k] - grains[touched]) * np.clip((gap - 0.9) / (gap + 1e-9), 0, 1)[:, None]) * (gap < 9)[:, None]
            along = gaussian_filter(np.bincount(k, minlength=new.n).astype(float), 10) + 0.02
            slide = np.clip(-70 * np.gradient(along) / along, -9, 9)[k]
            grains[touched] += new.data[np.clip(np.round(k + slide), 0, new.n - 1).astype(int)] - new.data[k]
        for _ in range(STEPS):
            grains[flight > 0] += speed[flight > 0]
            grains = inside(grains)
            flight -= 1
            c, r = grains.astype(int).T
            power = held[r, c] * still[r, c] + hum[r, c] * swing[r, c]
            up = np.flatnonzero((flight <= 0) & ((power > weight) | (many[r, c] > 1.3)))
            c, r, power = c[up], r[up], power[up]
            hop = 0.42 * np.minimum(power, 10) + 1e-3
            lean = 1.6 * np.array([slope_x[r, c], slope_y[r, c]])
            tight = 1.8 * np.minimum(1, power + (many[r, c] - 0.9).clip(0, 1)) * np.array([heap_x[r, c], heap_y[r, c]])
            spin = rng.standard_normal((len(up), 2))
            go = hop[:, None] * spin - np.clip(lean + tight, -3, 3).T
            # Between two regions as many grains fly over as come back, so no wall of sand builds up there.
            c2, r2 = inside(grains[up] + go).astype(int).T
            other = 0.42 * np.minimum(held[r2, c2] * still[r, c] + hum[r2, c2] * swing[r, c], 10) + 1e-3
            fair = 2 * np.log(hop / other) - 0.5 * (spin**2).sum(1) * ((hop / other) ** 2 - 1) + np.log(room[r2, c2] / room[r, c])
            ok = (np.log(rng.random(len(up))) < fair) | (many[r, c] > 1.3)
            up, go, power = up[ok], go[ok], power[ok]
            go *= np.minimum(1, 9 / (np.hypot(*go.T) + 1e-9))[:, None]
            flight[up] = time = 1 + (power > 2.5) + (power > 6)
            speed[up] = go / time[:, None]
            c, r = grains.astype(int).T
            deep = np.flatnonzero(WORLD["quiet"][r, c] < 1)
            c, r = c[deep], r[deep]
            grains[deep] += (1.6 - WORLD["quiet"][r, c])[:, None] * np.column_stack([out_x[r, c], out_y[r, c]])
            grains = inside(grains)
        if i >= 0:
            ways.append(grains.copy())
            paths.append(np.hypot(*(grains - before).T))
    # Every grain ends where one of them began. It makes up the difference on its own last jumps, never while it lies still.
    start, end = ways[0], ways.pop()
    home_of = pair(end, start)
    back = start[home_of] - end
    share = np.cumsum(np.array(paths)[1:] * np.exp(np.arange(FRAMES) / 6)[:, None], 0)
    share = np.vstack([np.zeros(GRAINS), share / np.maximum(share[-1], 1e-9)])
    # The few that would have to cross half the picture trade places in the middle of a jump instead.
    distant = np.hypot(*back.T) > 10
    share[:, distant] = share[:, distant] > rng.uniform(0.02, 0.98, distant.sum())
    WORLD["thrown"] = np.array(paths[1:]) > 1.2
    ways = [np.clip(g + s[:, None] * back, 0.5, (W - 0.5, H - 0.5)) for g, s in zip(ways, share)]
    # Light only rocks the sand to and fro. The rings are the places where it is pressed together.
    shown = []
    for g, wave in zip(ways, WORLD["light"]):
        rock = 3.2 * wave.astype(np.float32) * ramp(WORLD["laws"][LIGHT] * 2) * ramp((WORLD["quiet"] - 1.5) / 3)
        down, right = np.gradient(rock)
        shown.append(np.clip(g - np.column_stack([at(right, g), at(down, g)]), 0.5, (W - 0.5, H - 0.5)))
    return shown


def page(i):
    """One frame on the grid of grains: 0 nothing, 1 a grain in the air, 2 a grain on the ground, 3 a yellow one."""
    grains, out = WORLD["grains"][i], np.zeros(SHAPE, np.uint8)
    col, row = grains.astype(int).T
    lit = at(WORLD["glow"][i].astype(np.float32), grains) > 0.5
    out[row, col] = 1
    rest = ~WORLD["thrown"][i]
    out[row[rest], col[rest]] = 2
    out[row[lit], col[lit]] = 3
    return out[:, ::-1] if WORLD["flip"] else out


def painted(page, theme):
    colours = np.array([(0, 0, 0, 0), (*AIR[theme], 255), (*INK[theme], 255), (*GOLD[theme], 255)], np.uint8)
    return Image.fromarray(colours[np.kron(page, np.ones((GRAIN, GRAIN), np.uint8))])


def save(theme, out):
    images, file = (painted(p, theme) for p in WORLD["pages"]), out / f"world-{theme}.webp"
    next(images).save(file, save_all=True, append_images=images, duration=TICK, loop=0, lossless=True, quality=75, method=4, background=(0, 0, 0, 0))
    return f"{file.name} {file.stat().st_size / 1e6:.2f} MB"


def build(seed):
    place = make_place(seed)
    rng = np.random.default_rng([seed, 6])
    world = dict(place, hills=1.9 * smooth_noise(rng, SHAPE, 34) + 0.3 * smooth_noise(rng, SHAPE, 12))
    with ProcessPoolExecutor(5) as pool:
        jobs = pool.submit(line, seed, place), pool.submit(way, seed, place), pool.submit(light, place), pool.submit(ring, seed, place), pool.submit(believe, seed, place)
        world["line"], (world["way"], world["route"], world["share"]), world["light"], (world["ring"], world["humming"], world["begin"]), (world["belief"], world["sparks"], world["lost"]) = (job.result() for job in jobs)
    return world


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--seed", type=int, required=True)
    args.add_argument("--out", type=Path, default=Path("."))
    args.add_argument("--frames", type=int, nargs="*", help="only save these frames, as PNG")
    args = args.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    WORLD.update(build(args.seed))
    fork = multiprocessing.get_context("fork")
    crew = min(6, os.cpu_count())
    with fork.Pool(crew) as pool:
        shakes, WORLD["glow"] = zip(*pool.map(shake, range(FRAMES), 4))
    for key in ("way", "ring", "belief", "sparks", "lost"):
        del WORLD[key]
    WORLD["grains"] = pour(args.seed, shakes)
    if args.frames:
        for i in args.frames:
            p = page(i)
            for theme, ground in (("light", (255, 255, 255)), ("dark", (13, 17, 23))):
                back = Image.new("RGBA", (W * GRAIN, H * GRAIN), ground)
                back.alpha_composite(painted(p, theme))
                back.convert("RGB").save(args.out / f"{theme}-{i:03}.png")
    else:
        with fork.Pool(crew) as pool:
            WORLD["pages"] = pool.map(page, range(FRAMES), 4)
        del WORLD["grains"], WORLD["glow"]
        with fork.Pool(2) as pool:
            print(*pool.starmap(save, [("light", args.out), ("dark", args.out)]), sep="\n")
