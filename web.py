"""A spider's orb web, and something flying into it.

Every thread is a chain of point masses joined by silk that only pulls. Silk follows its measured curve (stiff, then it gives, then it stiffens again until it
snaps) and gives back only part of the energy when it relaxes. What hits the web is rigid and turns freely. The silk's numbers are
published measurements (README.md, Sources); check.py compares the outcome with real webs that were really hit.

    W = orb(**DARWIN)                     the web of a Darwin's bark spider, metres
    B = Body.ball(mass, radius) ...       what flies into it
    R = hit(W, B, speed, scale=1)         scale multiplies every length of the web, its threads' thickness included
"""

import math

import numpy as np
from numba import njit

RHO = 1300.0  # silk's density, kg/m3
AIR = 1.2  # air's density, kg/m3
FAST, FAST0 = (
    0.2,
    0.1,
)  # silk pulled faster is stiffer: its toughness grows 10 times over 100,000 times the speed (Denny 1976, Gosline et al. 1999) = speed^0.2; our silk numbers were measured at 0.1 a second
RING = 0.10  # damping of ringing between neighbouring masses, as a share of the thread's own impedance; it fades as the pieces get smaller
OUT = 2.0  # past this many web sizes, it has gone through
RAD, SPI, FRA, ANC, HUB = 0, 1, 2, 3, 4  # what each thread is


def dragline(E, true_strength, true_strain, toughness, ey=0.02):
    """Radial silk from its four published numbers. They are true stress and strain; the curve here is force over the first area against stretch.
    Stiff to ey, then up to the snapping point as (stretch)^p, p set so the area under the curve is the published toughness.
    """
    eb = math.exp(true_strain) - 1
    sb = true_strength / (1 + eb)
    sy = E * ey
    left = toughness - 0.5 * sy * ey - sy * (eb - ey)
    p = (sb - sy) * (eb - ey) / left - 1
    assert left > 0 and p > 0, "these four numbers don't make a curve"
    return np.array([0.0, E, ey, sy, eb, sb, p])


def capture(true_strength, true_strain, toughness):
    """Sticky spiral silk: soft at first, then stiffer and stiffer (stretch)^n."""
    eb = math.exp(true_strain) - 1
    sb = true_strength / (1 + eb)
    n = sb * eb / toughness - 1
    return np.array([1.0, 0.0, 0.0, 0.0, eb, sb, n])


NT = 512  # points in each silk's table


def curve(m, e):
    """Stress at stretch e, and the energy put in to get there, the first time a thread is stretched."""
    e = np.asarray(e, float)
    if m[0] == 0.0:
        E, ey, sy, eb, sb, p = m[1:7]
        u = np.clip((e - ey) / (eb - ey), 0, None)
        return np.where(e <= ey, E * e, sy + (sb - sy) * u**p), np.where(
            e <= ey, 0.5 * E * e * e, 0.5 * sy * ey + sy * (e - ey) + (sb - sy) * (e - ey) / (p + 1) * u**p
        )
    if m[0] == 2.0:
        E, eb = m[1], m[4]
        sy = m[3]
        ey = sy / E
        H = (m[5] - sy) / (eb - ey)
        return np.where(e <= ey, E * e, sy + H * (e - ey)), np.where(
            e <= ey, 0.5 * E * e * e, 0.5 * sy * ey + sy * (e - ey) + 0.5 * H * (e - ey) ** 2
        )
    eb, sb, n = m[4:7]
    s = sb * (e / eb) ** n
    return s, s * e / (n + 1)


def tables(mats, loss):
    """Per silk: stress on the way out; where it goes slack on the way back (a straight line from the furthest stretch), so that `loss` of the energy stays in the
    silk: none while it is springy, all of `loss` well past that (measured: under 0.2 below 5% stretch, about 0.5 near breaking).
    """
    S, R = np.zeros((len(mats), NT)), np.zeros((len(mats), NT))
    eb = np.array([m[4] for m in mats])
    for i, m in enumerate(mats):
        e = np.linspace(0, m[4], NT)
        s, w = curve(m, e)
        S[i] = s
        h = (
            loss * np.clip((e - m[2]) / 0.08, 0, 1)
            if m[0] == 0.0
            else loss * np.clip((e - 0.2) / 0.8, 0, 1) if m[0] == 1.0 else np.zeros(NT)
        )
        back = 2 * (1 - h) * w / np.maximum(s, 1e-9)
        R[i] = np.maximum(e - back, 0) if m[0] != 2.0 else np.maximum(e - s / m[1], 0)
    return S, R, eb


# ---------------------------------------------------------------- the web


def orb(
    width,
    height,
    radii,
    mesh,
    d_radius,
    d_spiral,
    silk,
    sticky,
    up=0.41,
    doubled=True,
    free=0.05,
    hub=0.004,
    frame=7.0,
    anchor=10.0,
    bridge=None,
    corners=None,
    step=0.006,
    fine=0.0015,
    tight=0.01,
    seed=1,
    sticky_step=None,
    sticky_tight=0.05,
    extra=0,
    ring_at=0.035,
    closed=False,
    foot=None,
    square=None,
):
    """An orb web in the y (across) z (up) plane, its hub at the origin; it is hit along x.
    width, height: the sticky part; mesh: between its turns; up: how much of the height is above the hub; doubled: two threads in each upper radius (Darwin's bark spider)
    bridge: the length of its bridge line -> three anchors, as Darwin's bark spider ties it (foot: how far below the web the third one is); else `corners` (square: tied to a square frame this far from its middle)
    anchors all round, as in a laboratory frame
    frame, anchor: their cross-section, in radii (7 and 10 are our estimate; with half and double that, the jumbo is still stopped)
    extra: how many more spokes stand between each two that reach the middle; they start at a strong ring `ring_at` metres out, as in the webs of golden orb weavers (most of
    their spokes don't reach the hub: Agnarsson et al. 2010, Table 2). Give a smaller `mesh` with them for smaller holes; the frame and anchors grow with the number of spokes
    closed: no bare ring round the hub (real webs have one, spokes only): the spiral starts at the hub, and the extra spokes join in ring by ring (extra 1 or 3) as soon as the gaps
    between spokes would be wider than the mesh, so that the holes are small everywhere
    step, fine: distance between masses, away from the hub and near it; tight: how far every thread is stretched before the hit.
    """
    rng = np.random.default_rng(seed)
    A1, As = math.pi / 4 * d_radius**2, math.pi / 4 * d_spiral**2
    P, EL = [], []

    def node(p):
        P.append(np.array(p, float))
        return len(P) - 1

    def line(a, b, kind, area, h):
        """Masses about h apart from node a to node b; the nodes in between."""
        n = max(1, int(round(np.linalg.norm(P[b] - P[a]) / h)))
        ids = [a] + [node(P[a] + (P[b] - P[a]) * i / n) for i in range(1, n)] + [b]
        EL.extend((i, j, kind, area) for i, j in zip(ids, ids[1:]))
        return ids

    zt, zb = up * height, -(1 - up) * height
    edge = lambda t: np.array([math.cos(t) * width / 2, math.sin(t) * (zt if math.sin(t) >= 0 else -zb)])
    fixed = []
    if bridge:  # its three anchors: the bridge line's two ends, and one below
        top, low, half = zt * 1.28, zb * 1.30, width * 0.80
        C = [np.array([half, top * 1.05]), np.array([0, low]), np.array([-half, top * 1.05])]
        out = [
            np.array([bridge / 2, top * 1.05 + 0.09 * (bridge / 2 - half)]),
            np.array([0, low - (0.6 * height if foot is None else foot)]),
            np.array([-bridge / 2, top * 1.05 + 0.09 * (bridge / 2 - half)]),
        ]
    else:
        C = [1.22 * edge(t) for t in np.arange(corners) * 2 * math.pi / corners + 0.3]
        out = [1.35 * c if square is None else c * square / np.abs(c).max() for c in C]
    m = len(C)
    th = (
        np.arange(radii) * 2 * math.pi / radii
        + math.pi / 2
        + (rng.uniform(-0.12, 0.12, radii) * 2 * math.pi / radii)
    )
    main = {float(q) for q in th}
    if extra:
        nx = np.append(th[1:], th[0] + 2 * math.pi)
        lev = (
            {
                float(q): (extra + 1).bit_length() - 1 - ((e & -e).bit_length() - 1)
                for e in range(1, extra + 1)
                for q in th + (nx - th) * e / (extra + 1)
            }
            if extra
            else {}
        )
        th = np.concatenate([th] + [th + (nx - th) * e / (extra + 1) for e in range(1, extra + 1)])
        frame *= extra + 1
        anchor *= extra + 1

    def on_frame(t):
        """Where a radius at angle t meets the frame: which side, and where along it. The sides bow in, as they do under the radii's pull."""
        d = np.array([math.cos(t), math.sin(t)])
        best = None
        for i in range(m):
            a, b = C[i], C[(i + 1) % m]
            M = np.array([d, a - b]).T
            if abs(np.linalg.det(M)) < 1e-12:
                continue
            r, u = np.linalg.solve(M, a)
            if r > 0 and -1e-9 <= u <= 1 + 1e-9 and (best is None or r < best[0]):
                best = (r, i, u)
        r, i, u = best
        bow = 0.10 if bridge else 0.06
        return i, u, d * r * (1 - bow * 4 * u * (1 - u))

    J = sorted((on_frame(t) + (t,) for t in th), key=lambda j: (j[0], j[1]))
    ends = {}
    cor = [node((0, *c)) for c in C]
    for i in range(m):  # the frame, side by side, through the foot of every radius
        prev = cor[i]
        for k, u, q, t in [j for j in J if j[0] == i]:
            if np.linalg.norm(P[prev][1:] - q) < step:
                ends[t] = prev
                continue
            if np.linalg.norm(C[(i + 1) % m] - q) < step:
                ends[t] = cor[(i + 1) % m]
                continue
            n = node((0, *q))
            line(prev, n, FRA, frame * A1, step * 2)
            ends[t] = n
            prev = n
        line(prev, cor[(i + 1) % m], FRA, frame * A1, step * 2)
    for c, o in zip(cor, out):
        f = node((0, *o))
        fixed.append(f)
        line(c, f, ANC, anchor * A1, step * 4 if bridge else step * 2)
    # radii, with a mass wherever a turn of the spiral crosses; the ones between (extra) start at a strong ring, turn `jr`
    order = sorted(ends, key=lambda t: t % (2 * math.pi))
    N = len(order)
    R = {t: np.linalg.norm(edge(t)) for t in order}
    ring = []
    turns = int(round(np.mean(list(R.values())) * (1 - (0 if closed else free)) / mesh))
    cross = []
    where = lambda k, j: (lambda r0: r0 + (R[order[k]] - r0) * (j + k / N) / turns)(
        (free * R[order[k]] + 2 * hub) if not closed else hub + mesh
    )
    first_turn = lambda r: next(j for j in range(turns) if min(where(k, j) for k in range(N)) >= r)
    jr = first_turn(ring_at) if extra else 0
    mains = [k for k, t in enumerate(order) if t in main]
    begin = [
        0 if t in main else (first_turn(radii * 2 ** (lev[t] - 1) * mesh / (2 * math.pi)) if closed else jr)
        for t in order
    ]
    rings = {b for b in begin if b} or set()
    for k, t in enumerate(order):
        d = np.array([math.cos(t), math.sin(t)])
        a = A1 * (2 if doubled and math.sin(t) > 0.05 else 1)
        L = np.linalg.norm(P[ends[t]])
        X = {}
        prev = None
        at = 0.0
        if t in main:
            prev = node((0, *(d * hub)))
            ring.append(prev)
            at = hub
        for j in range(begin[k], turns):
            r = where(k, j)
            if r >= L * 0.985:
                break
            n = node((0, *(d * r)))
            if prev is not None:
                line(prev, n, RAD, a, fine if at < 0.06 * width else step)
            X[j] = n
            prev = n
            at = r
        if prev is not None:
            line(prev, ends[t], RAD, a, step)
        cross.append(X)
    c = node((0, 0, 0))
    first = []
    for i, k in enumerate(
        mains
    ):  # the hub: every main radius runs on to the middle, and the spider goes round it several times more (Gregoric et al. 2011)
        t = order[k]
        ar = A1 * (2 if doubled and math.sin(t) > 0.05 else 1)
        mid = node((0, *(np.array([math.cos(t), math.sin(t)]) * hub / 2)))
        line(c, mid, HUB, ar, hub)
        line(mid, ring[i], HUB, ar, hub)
        first.append(mid)
    for loop in (first, ring):
        for i in range(radii):
            line(loop[i], loop[(i + 1) % radii], HUB, 3 * A1, hub)
    if all(0 in cross[k] for k in mains):
        for i in range(radii):
            line(cross[mains[i]][0], cross[mains[(i + 1) % radii]][0], HUB, 2 * A1, step)
    for j in range(
        turns
    ):  # the sticky spiral, turn by turn, from each spoke to the next; where the frame cuts a spoke short, the spider turns back
        on = [k for k in range(N) if begin[k] <= j]
        strong = extra and j in rings
        for u, v, jj in [(u, v, j) for u, v in zip(on, on[1:])] + [
            (on[-1], on[0], j if strong else j + 1)
        ]:  # (the strong ring closes on itself)
            if j in cross[u] and jj in cross[v]:
                line(
                    cross[u][j],
                    cross[v][jj],
                    HUB if strong else SPI,
                    3 * (extra + 1) * A1 if strong else As,
                    sticky_step or step * 1.6,
                )
    P = np.array(P)
    I = np.array([(i, j) for i, j, _, _ in EL])
    kind = np.array([k for _, _, k, _ in EL])
    area = np.array([a for *_, a in EL], float)
    L0 = np.linalg.norm(P[I[:, 1]] - P[I[:, 0]], axis=1)
    slack = np.where(
        kind == SPI, sticky_tight, tight
    )  # the spiral is soft: a little more stretch, hardly any pull
    fix = np.zeros(len(P), bool)
    fix[fixed] = True
    return dict(
        P=P,
        I=I,
        kind=kind,
        area=area,
        L0=L0 / (1 + slack),
        fix=fix,
        mats=np.array([silk, sticky, silk, silk, silk]),
        hub=ring,
        mid=c,
        info=dict(width=width, height=height, d=d_radius, radii=radii, turns=turns),
    )


def volume(W, kinds):
    k = np.isin(W["kind"], kinds)
    return float((W["area"] * W["L0"])[k].sum())


# ---------------------------------------------------------------- what flies into it: a union of simple solids, each (type, 9 numbers), nose towards +x

BALL, BOX, ROD, WING, WHEEL = 0, 1, 2, 3, 4


class Body:
    """mass, inertia about its centre (three axes), and its solids. ROD: ends a, b and radius. WING: a flat slab from root to tip: root (x, y, z), tip (x, y, z), chord
    at the root and the tip, half thickness. WHEEL: a standing disc, its axle across: centre, radius, half width, rounding.
    """

    def __init__(s, mass, inertia, solids, wing=None, area_drag=0.0):
        s.mass, s.inertia = float(mass), np.array(inertia, float)
        s.solids = np.array([[t, *v, *([0.0] * (9 - len(v)))] for t, v in solids], float)
        s.wing, s.drag = wing, area_drag

    @staticmethod
    def ball(mass, r):
        return Body(mass, [0.4 * mass * r * r] * 3, [(BALL, (0, 0, 0, r))], area_drag=0.4 * math.pi * r * r)

    @staticmethod
    def box(mass, lx, ly, lz, edge=0.0):
        return Body(
            mass,
            [mass / 12 * (ly**2 + lz**2), mass / 12 * (lx**2 + lz**2), mass / 12 * (lx**2 + ly**2)],
            [(BOX, (0, 0, 0, lx / 2, ly / 2, lz / 2, edge))],
            area_drag=1.0 * ly * lz,
        )

    def air(s, speed, g, rho):
        """What run() needs to fly it: wing area, lift coefficient that carries its weight at this speed, how lift grows with angle, where it stalls, the tail's pull and its damping."""
        if not s.wing:
            return np.zeros(6)
        S, slope, most, tail, damp = s.wing
        c0 = s.mass * g / (0.5 * rho * speed**2 * S)
        return np.array(
            [S, c0, slope, max(most, 1.69 * c0) if most is None or most <= 0 else most, tail, damp], float
        )


@njit(cache=True, fastmath=True, error_model="numpy")
def _solid(s, x, y, z):
    t = int(s[0])
    if t == 0:
        return math.sqrt((x - s[1]) ** 2 + (y - s[2]) ** 2 + (z - s[3]) ** 2) - s[4]
    if t == 1:
        r = s[7]
        a, b, c = abs(x - s[1]) - s[4] + r, abs(y - s[2]) - s[5] + r, abs(z - s[3]) - s[6] + r
        return math.sqrt(max(a, 0.0) ** 2 + max(b, 0.0) ** 2 + max(c, 0.0) ** 2) + min(max(a, b, c), 0.0) - r
    if t == 2:
        ax, ay, az = s[4] - s[1], s[5] - s[2], s[6] - s[3]
        px, py, pz = x - s[1], y - s[2], z - s[3]
        h = min(max((px * ax + py * ay + pz * az) / (ax * ax + ay * ay + az * az), 0.0), 1.0)
        return math.sqrt((px - h * ax) ** 2 + (py - h * ay) ** 2 + (pz - h * az) ** 2) - s[7]
    if t == 4:  # a wheel: a disc standing up, its axle across (centre, radius, half width, rounding)
        a, b = math.sqrt((x - s[1]) ** 2 + (z - s[3]) ** 2) - s[4] + s[6], abs(y - s[2]) - s[5] + s[6]
        return math.sqrt(max(a, 0.0) ** 2 + max(b, 0.0) ** 2) + min(max(a, b), 0.0) - s[6]
    # a wing: across the span, the chord slides and shrinks from root to tip (y may run either way)
    y0, y1 = s[2], s[5]
    h = min(max((y - y0) / (y1 - y0), 0.0), 1.0)
    xc, zc, c, th = s[1] + h * (s[4] - s[1]), s[3] + h * (s[6] - s[3]), s[7] + h * (s[8] - s[7]), s[9]
    a, b, d = (
        abs(x - xc) - c / 2 + th,
        max(y0, y1) * 0 + (abs(y - 0.5 * (y0 + y1)) - 0.5 * abs(y1 - y0)),
        abs(z - zc),
    )
    return math.sqrt(max(a, 0.0) ** 2 + max(b, 0.0) ** 2 + d * d) - th


@njit(cache=True, fastmath=True, error_model="numpy")
def solid(S, x, y, z):
    d = 1e30
    for i in range(len(S)):
        d = min(d, _solid(S[i], x, y, z))
    return d


@njit(cache=True, fastmath=True, error_model="numpy")
def run(
    P,
    V,
    I,
    kind,
    area,
    L0,
    mass,
    fix,
    TS,
    TR,
    eb,
    emax,
    alive,
    snap,
    S,
    M,
    J,
    X,
    U,
    Q,
    O,
    reach,
    T,
    dt,
    mu,
    G,
    air,
    slow,
    AE,
    dragA,
    u0,
    every,
    rec,
    recb,
    hair,
    log,
    out,
    ring,
    fast,
    tau,
):
    """Steps the web and the body together. Q: the body's turn (quaternion), O: its spin (body axes). slow > 0: only the web, slowed, to find its shape.
    Contact: a thread can't enter the body and rubs on it (Coulomb), by impulses between the masses, so nothing about it is a setting but mu.
    log: 0 work done on the silk, 1 lost to the air by the threads, 2 rubbing, 3 the body's own drag, 4 to 8 furthest stretch per kind, 9 when it stopped, 10 went through, 11 end at the stop, 12 lost to damping, 13 how hard the web pulls on the body (N, smoothed).
    """
    n, m = len(P), len(I)
    F = np.zeros((n, 3))
    steps = int(T / dt)
    fr = 0
    cd = np.zeros(m)
    Lp = np.zeros(m)
    fp = np.zeros(m)
    near = np.zeros(m, np.int64)
    nn = 0
    ks = np.zeros(m)
    top = np.zeros(m)
    NTm = TS.shape[1] - 1
    pk = np.zeros(m)
    rate = np.zeros(m)
    fac = np.ones(m)
    for e in range(m):
        i, j = I[e, 0], I[e, 1]
        Lp[e] = math.sqrt((P[j, 0] - P[i, 0]) ** 2 + (P[j, 1] - P[i, 1]) ** 2 + (P[j, 2] - P[i, 2]) ** 2)
        top[e] = -1.0
    for st in range(steps):
        w, a, b, c = Q[0], Q[1], Q[2], Q[3]
        R00, R01, R02 = 1 - 2 * (b * b + c * c), 2 * (a * b - w * c), 2 * (a * c + w * b)
        R10, R11, R12 = 2 * (a * b + w * c), 1 - 2 * (a * a + c * c), 2 * (b * c - w * a)
        R20, R21, R22 = 2 * (a * c - w * b), 2 * (b * c + w * a), 1 - 2 * (a * a + b * b)
        if st % every == 0 and fr < len(rec):
            for i in range(n):
                rec[fr, i, 0] = P[i, 0]
                rec[fr, i, 1] = P[i, 1]
                rec[fr, i, 2] = P[i, 2]
            recb[fr, 0:3] = X
            recb[fr, 3:7] = Q
            recb[fr, 7:10] = U
            k = 0
            for e in range(m):
                k += alive[e]
            recb[fr, 10] = st * dt
            recb[fr, 11] = k
            fr += 1
        F[:] = 0.0
        drag_now = air > 0 and st % 8 == 0
        for e in range(m):
            if not alive[e]:
                continue
            i, j = I[e, 0], I[e, 1]
            dx, dy, dz = P[j, 0] - P[i, 0], P[j, 1] - P[i, 1], P[j, 2] - P[i, 2]
            L = math.sqrt(dx * dx + dy * dy + dz * dz)
            s = L / L0[e] - 1
            f = 0.0
            kd = kind[e]
            va = ((V[j, 0] - V[i, 0]) * dx + (V[j, 1] - V[i, 1]) * dy + (V[j, 2] - V[i, 2]) * dz) / L
            if fast > 0:
                rate[e] += (max(va, 0.0) / L0[e] - rate[e]) * dt / tau
                if st % 16 == 0:
                    fac[e] = max(1.0, (rate[e] / 0.1) ** fast)
            if s > 0:
                if s >= eb[kd]:
                    alive[e] = False
                    snap[e] = st * dt
                    continue
                if s >= emax[e]:  # further than ever: on the measured curve
                    x = s / eb[kd] * NTm
                    q = int(x)
                    f = (TS[kd, q] + (TS[kd, min(q + 1, NTm)] - TS[kd, q]) * (x - q)) * area[e] * fac[e]
                    emax[e] = s
                    pk[e] = f
                    if s > log[4 + kd]:
                        log[4 + kd] = s
                else:  # on the way back, or stretched again
                    if top[e] != emax[e]:
                        x = emax[e] / eb[kd] * NTm
                        q = int(x)
                        q1 = min(q + 1, NTm)
                        sm = (
                            pk[e] if pk[e] > 0 else (TS[kd, q] + (TS[kd, q1] - TS[kd, q]) * (x - q)) * area[e]
                        )
                        er = TR[kd, q] + (TR[kd, q1] - TR[kd, q]) * (x - q)
                        ks[e] = sm / max(emax[e] - er, 1e-12)
                        top[e] = emax[e]
                    x = emax[e] / eb[kd] * NTm
                    q = int(x)
                    er = TR[kd, q] + (TR[kd, min(q + 1, NTm)] - TR[kd, q]) * (x - q)
                    f = max(0.0, ks[e] * (s - er))
                fd = ring * area[e] * va
                log[12] += fd * va * dt  # damps ringing at the size of one piece
                k = (f + fd) / L
                F[i, 0] += k * dx
                F[i, 1] += k * dy
                F[i, 2] += k * dz
                F[j, 0] -= k * dx
                F[j, 1] -= k * dy
                F[j, 2] -= k * dz
            log[0] += 0.5 * (f + fp[e]) * (L - Lp[e])
            fp[e] = f
            Lp[e] = L
            if air > 0:  # drag across each thread (a cylinder: 1 + 10 / Re^(2/3))
                vx, vy, vz = 0.5 * (V[i, 0] + V[j, 0]), 0.5 * (V[i, 1] + V[j, 1]), 0.5 * (V[i, 2] + V[j, 2])
                al = (vx * dx + vy * dy + vz * dz) / (L * L)
                vx -= al * dx
                vy -= al * dy
                vz -= al * dz
                u2 = vx * vx + vy * vy + vz * vz
                if drag_now:
                    u = math.sqrt(u2) + 1e-9
                    d = math.sqrt(4 * area[e] / math.pi)
                    q3 = np.cbrt(u * d / 16e-6)
                    cd[e] = 0.25 * air * (1 + 10 / (q3 * q3)) * d * L * u
                k = cd[e]
                F[i, 0] -= k * vx
                F[i, 1] -= k * vy
                F[i, 2] -= k * vz
                F[j, 0] -= k * vx
                F[j, 1] -= k * vy
                F[j, 2] -= k * vz
                log[1] += 2 * k * u2 * dt
        for i in range(n):
            if fix[i]:
                continue
            k = dt / mass[i]
            V[i, 0] += k * F[i, 0] + G[0] * dt
            V[i, 1] += k * F[i, 1] + G[1] * dt
            V[i, 2] += k * F[i, 2] + G[2] * dt
            if slow > 0:
                q = 1 - slow * dt
                V[i, 0] *= q
                V[i, 1] *= q
                V[i, 2] *= q
        if slow > 0:
            for i in range(n):
                P[i, 0] += dt * V[i, 0]
                P[i, 1] += dt * V[i, 1]
                P[i, 2] += dt * V[i, 2]
            continue
        if st % 24 == 0:  # which pieces are close enough to touch before the next look
            nn = 0
            more = 24 * dt * 4 * u0
            for e in range(m):
                if not alive[e]:
                    continue
                i, j = I[e, 0], I[e, 1]
                mx, my, mz = (
                    0.5 * (P[i, 0] + P[j, 0]) - X[0],
                    0.5 * (P[i, 1] + P[j, 1]) - X[1],
                    0.5 * (P[i, 2] + P[j, 2]) - X[2],
                )
                r = 0.5 * Lp[e] + more
                if mx * mx + my * my + mz * mz > (reach + r) ** 2:
                    continue
                if (
                    solid(
                        S,
                        R00 * mx + R10 * my + R20 * mz,
                        R01 * mx + R11 * my + R21 * mz,
                        R02 * mx + R12 * my + R22 * mz,
                    )
                    < r
                ):
                    near[nn] = e
                    nn += 1
        BF0 = BF1 = BF2 = BT0 = BT1 = BT2 = 0.0
        ox, oy, oz = (
            R00 * O[0] + R01 * O[1] + R02 * O[2],
            R10 * O[0] + R11 * O[1] + R12 * O[2],
            R20 * O[0] + R21 * O[1] + R22 * O[2],
        )
        for ii in range(nn):
            e = near[ii]
            if not alive[e]:
                continue
            i, j = I[e, 0], I[e, 1]
            dx, dy, dz = P[j, 0] - P[i, 0], P[j, 1] - P[i, 1], P[j, 2] - P[i, 2]
            L = Lp[e]
            ns = min(16, max(1, int(L / hair)))
            for q in range(ns):
                h = (q + 0.5) / ns
                px, py, pz = P[i, 0] + h * dx - X[0], P[i, 1] + h * dy - X[1], P[i, 2] + h * dz - X[2]
                bx, by, bz = (
                    R00 * px + R10 * py + R20 * pz,
                    R01 * px + R11 * py + R21 * pz,
                    R02 * px + R12 * py + R22 * pz,
                )
                d = solid(S, bx, by, bz)
                if d >= 0:
                    continue
                o = 0.02 * hair
                nx = solid(S, bx + o, by, bz) - solid(S, bx - o, by, bz)
                ny = solid(S, bx, by + o, bz) - solid(S, bx, by - o, bz)
                nz = solid(S, bx, by, bz + o) - solid(S, bx, by, bz - o)
                q1 = math.sqrt(nx * nx + ny * ny + nz * nz)
                if q1 < 1e-30:
                    continue
                nx /= q1
                ny /= q1
                nz /= q1
                wx, wy, wz = (
                    R00 * nx + R01 * ny + R02 * nz,
                    R10 * nx + R11 * ny + R12 * nz,
                    R20 * nx + R21 * ny + R22 * nz,
                )
                rx = V[i, 0] * (1 - h) + V[j, 0] * h - U[0] - (oy * pz - oz * py)
                ry = V[i, 1] * (1 - h) + V[j, 1] * h - U[1] - (oz * px - ox * pz)
                rz = V[i, 2] * (1 - h) + V[j, 2] * h - U[2] - (ox * py - oy * px)
                vn = rx * wx + ry * wy + rz * wz
                want = min(0.03 * max(-d - 0.03 * hair, 0.0) / dt, 0.1 * u0)
                if vn >= want:
                    continue
                mi, mj = (0.0 if fix[i] else 1 / mass[i]), (0.0 if fix[j] else 1 / mass[j])
                ms = (1 - h) ** 2 * mi + h * h * mj
                if ms <= 0:
                    continue
                jn = (want - vn) / ms
                tx, ty, tz = rx - vn * wx, ry - vn * wy, rz - vn * wz
                vt = math.sqrt(tx * tx + ty * ty + tz * tz)
                jt = min(mu * jn, vt / ms) / (vt + 1e-30)
                fx, fy, fz = jn * wx - jt * tx, jn * wy - jt * ty, jn * wz - jt * tz
                log[2] += jt * vt * vt
                if not fix[i]:
                    k = (1 - h) * mi
                    V[i, 0] += k * fx
                    V[i, 1] += k * fy
                    V[i, 2] += k * fz
                if not fix[j]:
                    k = h * mj
                    V[j, 0] += k * fx
                    V[j, 1] += k * fy
                    V[j, 2] += k * fz
                BF0 -= fx
                BF1 -= fy
                BF2 -= fz
                BT0 -= py * fz - pz * fy
                BT1 -= pz * fx - px * fz
                BT2 -= px * fy - py * fx
        for i in range(n):
            if not fix[i]:
                P[i, 0] += dt * V[i, 0]
                P[i, 1] += dt * V[i, 1]
                P[i, 2] += dt * V[i, 2]
        q = math.sqrt(BF0 * BF0 + BF1 * BF1 + BF2 * BF2) / dt
        log[13] += (q - log[13]) * dt / (20 * tau)  # how hard the web is pulling, smoothed
        u2 = U[0] * U[0] + U[1] * U[1] + U[2] * U[2]
        uu = math.sqrt(u2) + 1e-30
        kd_ = 0.5 * air * dragA * uu
        lx = ly = lz = 0.0
        if (
            AE[0] > 0
        ):  # it flies: lift grows with the angle to the air until the wing stalls; the tail turns it into the wind and slows its turning
            vx, vy, vz = U[0] / uu, U[1] / uu, U[2] / uu
            al = R02 * vx + R12 * vy + R22 * vz
            q = 0.5 * air * u2
            cl = min(max(AE[1] - AE[2] * al, -0.6 * AE[3]), AE[3])
            lf = q * AE[0] * cl
            nx, ny, nz = R02 - al * vx, R12 - al * vy, R22 - al * vz
            nn_ = math.sqrt(nx * nx + ny * ny + nz * nz) + 1e-30
            lx, ly, lz = lf * nx / nn_, lf * ny / nn_, lf * nz / nn_
            k = AE[4] * q
            wx, wy, wz = (
                R00 * O[0] + R01 * O[1] + R02 * O[2],
                R10 * O[0] + R11 * O[1] + R12 * O[2],
                R20 * O[0] + R21 * O[1] + R22 * O[2],
            )
            kq = AE[5] * air * uu
            BT0 += dt * (k * (R10 * vz - R20 * vy) - kq * wx)
            BT1 += dt * (k * (R20 * vx - R00 * vz) - kq * wy)
            BT2 += dt * (k * (R00 * vy - R10 * vx) - kq * wz)
        U[0] += (BF0 + dt * (lx - kd_ * U[0])) / M + dt * G[0]
        U[1] += (BF1 + dt * (ly - kd_ * U[1])) / M + dt * G[1]
        U[2] += (BF2 + dt * (lz - kd_ * U[2])) / M + dt * G[2]
        log[3] += kd_ * u2 * dt
        X[0] += dt * U[0]
        X[1] += dt * U[1]
        X[2] += dt * U[2]
        t0, t1, t2 = (
            R00 * BT0 + R10 * BT1 + R20 * BT2,
            R01 * BT0 + R11 * BT1 + R21 * BT2,
            R02 * BT0 + R12 * BT1 + R22 * BT2,
        )
        O[0] += (t0 - dt * (J[2] - J[1]) * O[1] * O[2]) / J[0]
        O[1] += (t1 - dt * (J[0] - J[2]) * O[2] * O[0]) / J[1]
        O[2] += (t2 - dt * (J[1] - J[0]) * O[0] * O[1]) / J[2]
        Q[0] += 0.5 * dt * (-a * O[0] - b * O[1] - c * O[2])
        Q[1] += 0.5 * dt * (w * O[0] + b * O[2] - c * O[1])
        Q[2] += 0.5 * dt * (w * O[1] + c * O[0] - a * O[2])
        Q[3] += 0.5 * dt * (w * O[2] + a * O[1] - b * O[0])
        k = 1 / math.sqrt(Q[0] ** 2 + Q[1] ** 2 + Q[2] ** 2 + Q[3] ** 2)
        Q[0] *= k
        Q[1] *= k
        Q[2] *= k
        Q[3] *= k
        if out > 0:
            if X[0] > out:
                log[10] = 1.0
                return st, fr  # through
            if U[0] < 0 and log[9] == 0:
                log[9] = st * dt  # stopped: the first moment it goes backwards
                if log[11] > 0:
                    return st, fr
    return steps, fr


def _g(g):
    return np.array([0.0, 0.0, -g]) if np.isscalar(g) else np.array(g, float)


def settle(W, scale=1.0, g=9.81, loss=0.5, T=None, heavy=1.0):
    """The web hung up and left to find its shape (scaled), before anything flies: slowed, no air. Returns the positions and how far each thread has stretched."""
    P = W["P"] * scale
    L0 = W["L0"] * scale
    area = W["area"] * scale**2
    m = _masses(W, P, L0, area) * heavy
    em = np.zeros(len(L0))
    al = np.ones(len(L0), bool)
    z = np.zeros
    run(
        P,
        z(P.shape),
        W["I"],
        W["kind"],
        area,
        L0,
        m,
        W["fix"],
        *tables(W["mats"], loss),
        em,
        al,
        z(len(al)),
        z((1, 10)),
        1.0,
        np.ones(3),
        z(3),
        z(3),
        np.array([1.0, 0, 0, 0]),
        z(3),
        0.0,
        T or 0.03 * scale * math.sqrt(heavy),
        _dt(W, L0) * math.sqrt(heavy),
        0.0,
        _g(g) / heavy,
        0.0,
        300.0 / scale / math.sqrt(heavy),
        z(6),
        0.0,
        1.0,
        10**12,
        z((0, len(P), 3)),
        z((0, 12)),
        1.0,
        z(16),
        0.0,
        RING * _z(W) * math.sqrt(heavy),
        0.0,
        1.0
    )
    assert al.all(), "the web broke under its own weight"
    return P, em


def _z(W):
    return math.sqrt(W["mats"][0][1] * RHO)


def _masses(W, P, L0, area):
    m = np.zeros(len(P))
    q = RHO * area * L0 / 2
    np.add.at(m, W["I"][:, 0], q)
    np.add.at(m, W["I"][:, 1], q)
    return m


def _dt(W, L0, safe=0.45):
    """The time a pull needs to cross the shortest piece, with room to spare."""
    k = []
    for mt in W["mats"]:
        e = np.linspace(1e-4, mt[4], 400)
        s, _ = curve(mt, e)
        k.append(max(mt[1], np.gradient(s, e).max() * 3 if mt[0] == 1.0 else 0))
    return float(safe * (L0 / np.sqrt(np.array(k)[W["kind"]] / RHO)).min())


def hit(
    W,
    B,
    speed,
    scale=1.0,
    at=(0.0, 0.0),
    T=None,
    g=9.81,
    loss=0.5,
    mu=0.3,
    air=AIR,
    frames=0,
    until_stop=True,
    pose=None,
    hair=None,
    tilt=(0.0, 0.0, 0.0),
    heavy=1.0,
    fast=FAST,
    nose=(0.0, 0.0),
    out=OUT,
):
    """Flies body B into web W (every length times `scale`) at `speed` along +x, aimed at `at` (across, up; metres on the unscaled web, from
    where its hub hangs). nose: where the body's foremost point sits beside its centre (across, up; m), so that point does the hitting.
    heavy: the silk's weight times this, for longer steps; only while the web stays a trifle beside the body and the hit is slow beside waves in the silk (we checked).
    g: how strong, or a vector (a web lying flat, hit from above: (9.81, 0, 0)). Returns a dict: through or stopped,
    speed left, energy taken, threads broken, how far it went; and the recorded frames if asked for. out: the run ends when the body is this many web sizes past (0: never)
    """
    I, kind = W["I"], W["kind"]
    P, em = (pose[0].copy(), pose[1].copy()) if pose is not None else settle(W, scale, g, loss, heavy=heavy)
    L0 = W["L0"] * scale
    area = W["area"] * scale**2
    m = _masses(W, P, L0, area) * heavy
    ref0 = max(speed, 1e-9)
    stiff = (
        max(1.0, (10 * ref0 / (max(W["info"]["width"], W["info"]["height"]) * scale) / FAST0)) ** fast
        if fast
        else 1.0
    )
    dt = _dt(W, L0) * math.sqrt(heavy) / max(1.0, math.sqrt(stiff) / 1.5)
    al = np.ones(len(L0), bool)
    ext = _extent(B.solids)
    hair = hair or min(0.35 * ext[1], 0.004 * scale)
    X = np.array(
        [
            -ext[0] - 1e-3 * scale + P[:, 0].min(),
            P[W["mid"], 1] + at[0] * scale - nose[0],
            P[W["mid"], 2] + at[1] * scale - nose[1],
        ]
    )
    U = np.array([speed, 0.0, 0.0])
    Q = _quat(tilt)
    size = max(W["info"]["width"], W["info"]["height"]) * scale
    G = _g(g)
    ref = max(speed, math.sqrt(2 * float(np.linalg.norm(G)) * size)) if G[0] > 0 else speed
    T = T or 4.0 * size / ref
    N = int(T / dt)
    every = max(1, N // frames) if frames else 10**12
    rec = np.zeros((frames + 2 if frames else 0, len(P), 3), np.float32)
    rb = np.zeros((len(rec), 12))
    snap = np.full(len(L0), 1e9)
    tab = tables(W["mats"], loss)
    log = np.zeros(16)
    log[11] = 1.0 if until_stop else 0.0
    X0 = X.copy()
    st, fr = run(
        P,
        np.zeros_like(P),
        I,
        kind,
        area,
        L0,
        m,
        W["fix"],
        *tab,
        em,
        al,
        snap,
        B.solids,
        B.mass,
        B.inertia,
        X,
        U,
        Q,
        np.zeros(3),
        ext[2],
        T,
        dt,
        mu,
        G,
        air,
        0.0,
        B.air(speed, float(np.linalg.norm(G)), air),
        B.drag,
        ref,
        every,
        rec,
        rb,
        hair,
        log,
        out * size,
        RING * _z(W) * math.sqrt(heavy),
        fast,
        0.01 * size / ref
    )
    e0 = 0.5 * B.mass * speed**2
    took = e0 - 0.5 * B.mass * float(U @ U) + B.mass * float(G @ (X - X0))
    return dict(
        through=bool(log[10]),
        stopped=log[9] > 0,
        t_stop=log[9],
        left=float(U[0]),
        took=took - log[3],
        e0=e0,
        work=log[0],
        air=log[1],
        rub=log[2],
        body_drag=log[3],
        ringing=log[12],
        pull=log[13] / (B.mass * max(float(np.linalg.norm(G)), 1e-9)),
        depth=float(X[0]),
        broken={
            k: int(((~al) & (kind == i)).sum())
            for i, k in enumerate(("radii", "spiral", "frame", "anchor", "hub"))
        },
        stretch=dict(zip(("radii", "spiral", "frame", "anchor", "hub"), np.round(log[4:9], 3))),
        steps=st,
        dt=dt,
        rec=rec[:fr],
        body=rb[:fr],
        alive=al,
        snap=snap,
        eb=tab[2],
        L0=L0,
        emax=em,
        X=X,
        U=U,
        Q=Q,
    )


def _quat(t):
    a, b, c = (x / 2 for x in t)
    ca, sa, cb, sb, cc, sc = math.cos(a), math.sin(a), math.cos(b), math.sin(b), math.cos(c), math.sin(c)
    return np.array(
        [
            ca * cb * cc + sa * sb * sc,
            sa * cb * cc - ca * sb * sc,
            ca * sb * cc + sa * cb * sc,
            ca * cb * sc - sa * sb * cc,
        ]
    )


def _extent(S):
    """(how far ahead of its centre it reaches, its smallest rounding, its furthest point)"""
    nose, small, far = 0.0, 1e30, 0.0
    for s in S:
        t = int(s[0])
        if t == BALL:
            nose = max(nose, s[1] + s[4])
            small = min(small, s[4])
            far = max(far, math.sqrt(s[1] ** 2 + s[2] ** 2 + s[3] ** 2) + s[4])
        elif t == BOX:
            nose = max(nose, s[1] + s[4])
            small = min(small, min(s[4:7]))
            far = max(far, math.sqrt(sum((abs(s[1 + i]) + s[4 + i]) ** 2 for i in range(3))))
        elif t == WHEEL:
            nose = max(nose, s[1] + s[4])
            small = min(small, s[5])
            far = max(
                far, math.sqrt((abs(s[1]) + s[4]) ** 2 + (abs(s[2]) + s[5]) ** 2 + (abs(s[3]) + s[4]) ** 2)
            )
        elif t == ROD:
            nose = max(nose, max(s[1], s[4]) + s[7])
            small = min(small, s[7])
            far = max(
                far,
                max(
                    math.sqrt(s[1] ** 2 + s[2] ** 2 + s[3] ** 2), math.sqrt(s[4] ** 2 + s[5] ** 2 + s[6] ** 2)
                )
                + s[7],
            )
        else:
            far = max(
                far,
                math.sqrt((abs(s[1]) + s[7]) ** 2 + s[2] ** 2 + s[3] ** 2),
                math.sqrt((abs(s[4]) + s[8]) ** 2 + s[5] ** 2 + s[6] ** 2),
            )
            nose = max(nose, s[1] + s[7] / 2)
    return nose, small, far


# ---------------------------------------------------------------- the spider in the video: Darwin's bark spider (Agnarsson et al. 2010, Gregoric et al. 2011)

SILK = dragline(11.5e9, 1850e6, 0.33, 271e6)
STICKY = capture(1400e6, 1.01, 270e6)
DARWIN = dict(
    width=0.81,
    height=0.96,
    radii=24,
    mesh=0.0096,
    d_radius=7.9e-6,
    d_spiral=1.5e-6,
    silk=SILK,
    sticky=STICKY,
    bridge=3.5,
)
