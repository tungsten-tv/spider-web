"""Fly one thing into a giant spider web.

    python one.py                        a jumbo at landing speed, threads as thick as a broom handle (30 mm)
    python one.py jumbo 7                the same with threads as thick as a pencil
    python one.py jumbo 75 --full        a fully loaded jumbo at full speed, threads as thick as an arm
    python one.py plane 2.5              a small plane (add --steel for the same web made of steel)
    python one.py car 2.5                a car (add --holes 4 for holes four times smaller)
    python one.py dragonfly              the real thing: a dragonfly and a real-sized web
    python one.py jumbo 30 --after 90    keep watching for 90 seconds
    python one.py jumbo 30 --web 3       another web and another aim (the video's flights are webs 0, 1, 2 ...)

It says what happened and draws it in out/. The first run compiles the solver, which takes a minute."""

import argparse
import math
import time
from pathlib import Path

import numpy as np

import things
import web

HELD = (
    0.25  # stopped = brought to a halt while the web still pulls on it with a quarter of its weight or more
)
FRICTION = 0.3  # how silk rubs on metal and skin: a guess; from 0.15 to 0.6 the answers stay the same


def spider_web(k=0, holes=1, steel=False, frame=7.0, anchor=10.0):
    """One web of a Darwin's bark spider, freshly spun: k is its number. holes: how many times smaller its holes are."""
    more = dict(extra=holes - 1, mesh=web.DARWIN["mesh"] / holes, closed=True) if holes > 1 else {}
    if steel:
        more.update(tight=0.001, sticky_tight=0.001)
    a = {
        **web.DARWIN,
        "d_radius": things.THREAD,
        "step": 0.010,
        "fine": 0.002,
        "sticky_step": 0.030,
        "hub": 0.006,
    }
    w = web.orb(**{**a, "seed": 10 + k if holes == 1 else 1 + k, "frame": frame, "anchor": anchor, **more})
    if steel:
        w["mats"] = np.array([things.STEEL] * 5)
    return w


def fly(what, mm=None, k=0, full=False, steel=False, holes=1, after=None, frames=240, friction=FRICTION):
    """what: a name in things.THINGS. mm: how thick the web's spokes are; the whole web grows with them, except the jumbo's,
    which is always 709 m wide (the size at which a real web's spokes would be as thick as a pencil)."""
    make, kmh = things.THINGS[what]
    big = what == "jumbo"
    body = things.jumbo(396893.0, False) if big and full else make()
    v = things.FULL if big and full else kmh / 3.6
    w = spider_web(k, holes, steel)
    if big:
        scale = things.PENCIL
        w["area"] = w["area"] * (mm / 7.0) ** 2
    else:
        scale = (mm * 1e-3 / things.THREAD) if mm else 1.0
    rng = np.random.default_rng(1000 + 17 * k if holes == 1 else (1 + k) * 10 + holes)
    r = (6 / scale if big else 0.002) * math.sqrt(
        rng.uniform()
    )  # aimed near the middle: within 6 m of it, for the jumbo
    q = rng.uniform(0, 2 * math.pi)
    heavy = (
        6.0 if steel else 2.0 if scale > 50 else 1.0
    )  # the silk's own weight, up to this many times: longer steps, same answer
    hung = web.settle(w, scale, heavy=heavy, T=0.010 * scale * math.sqrt(heavy))
    more = dict(until_stop=False, T=float(after), out=0.0) if after else {}
    h = web.hit(
        w,
        body,
        v,
        scale=scale,
        pose=hung,
        heavy=heavy,
        fast=0.0 if steel else web.FAST,
        mu=friction,
        frames=frames,
        at=(r * math.cos(q), r * math.sin(q)),
        nose=things.NOSE if big else (0.0, 0.0),
        **more,
    )
    b = h["body"]
    slow = np.convolve(np.gradient(b[:, 7], b[:, 10]), np.ones(5) / 5, "same") if len(b) > 8 else np.zeros(1)
    return dict(
        what=what,
        mm=mm or scale * things.THREAD * 1e3,
        kmh=v * 3.6,
        web=k,
        wide=web.DARWIN["width"] * scale,
        w=w,
        h=h,
        body=body,
        stopped=bool(h["stopped"] and h["pull"] > HELD),
        seconds=float(h["t_stop"]),
        metres=float(b[:, 0].max()),
        g=float(-slow.min() / 9.81),
        left=float(np.linalg.norm(h["U"]) * 3.6),
        pull=float(h["pull"]),
        broken=h["broken"],
        there=bool(h["pull"] > HELD),
    )


def outline(body, at, turn):
    """The body's solids seen from the side, as polygons."""
    a, b, c, d = turn
    M = np.array(
        [
            [1 - 2 * (c * c + d * d), 2 * (b * c - a * d), 2 * (b * d + a * c)],
            [2 * (b * c + a * d), 1 - 2 * (b * b + d * d), 2 * (c * d - a * b)],
            [2 * (b * d - a * c), 2 * (c * d + a * b), 1 - 2 * (b * b + c * c)],
        ]
    )
    ring = np.linspace(0, 2 * math.pi, 24)
    for s in body.solids:
        t, v = int(s[0]), s[1:]
        round_ = lambda c, r: np.array(c) + r * np.stack([np.cos(ring), 0 * ring, np.sin(ring)], 1)
        if t == web.BALL:
            P = round_(v[:3], v[3])
        elif t == web.ROD:
            P = np.concatenate([round_(v[:3], v[6]), round_(v[3:6], v[6])])
        elif t == web.WHEEL:
            P = round_(v[:3], v[3])
        elif t == web.BOX:
            P = np.array(
                [
                    [v[0] + i * v[3], v[1] + j * v[4], v[2] + k * v[5]]
                    for i in (1, -1)
                    for j in (1, -1)
                    for k in (1, -1)
                ]
            )
        else:  # a wing: root and tip, front and back
            P = np.array(
                [
                    [v[q] + i * c / 2, v[q + 1], v[q + 2] + k * v[8]]
                    for q, c in ((0, v[6]), (3, v[7]))
                    for i in (1, -1)
                    for k in (1, -1)
                ]
            )
        yield hull((P @ M.T + at)[:, [0, 2]])


def hull(P):
    """The outline round a set of points."""
    P = sorted(map(tuple, P))
    out = []
    for Q in (P, P[::-1]):
        side = []
        for p in Q:
            while len(side) > 1 and (side[-1][0] - side[-2][0]) * (p[1] - side[-2][1]) <= (
                side[-1][1] - side[-2][1]
            ) * (p[0] - side[-2][0]):
                side.pop()
            side.append(p)
        out += side[:-1]
    return np.array(out)


def draw(r, path):
    """Four moments from the side. The brighter a thread, the closer it is to snapping."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection, PolyCollection

    h, w = r["h"], r["w"]
    b, R, I, L0 = h["body"], h["rec"], w["I"], h["L0"]
    end = int(np.argmin(np.abs(b[:, 10] - (r["seconds"] or b[-1, 10]))))
    fig, axes = plt.subplots(1, 4, figsize=(16, 5.2), facecolor="#0b0f14", sharey=True)
    size = np.ptp(R[0][:, 1]) * 0.30  # the web's own height, without its long anchor lines
    x0, x1 = -0.25 * size, max(b[: end + 1, 0].max() * 1.15, 0.8 * size)
    z = b[: end + 1, 2]
    for ax, f in zip(axes, [int(end * x) for x in (0.05, 0.35, 0.7, 1.0)]):
        P = R[f]
        alive = h["snap"] > b[f, 10]
        s = np.clip((np.linalg.norm(P[I[:, 0]] - P[I[:, 1]], axis=1) / L0 - 1) / h["eb"][w["kind"]], 0, 1)[
            alive
        ]
        lines = np.stack([P[I[alive, 0]][:, [0, 2]], P[I[alive, 1]][:, [0, 2]]], 1)
        o = np.argsort(s)
        ax.add_collection(
            LineCollection(lines[o], colors=plt.cm.YlOrBr_r(0.25 + 0.7 * np.sqrt(s[o])), linewidths=0.7)
        )
        ax.add_collection(
            PolyCollection(
                list(outline(r["body"], b[f, :3], b[f, 3:7])),
                facecolors="w",
                edgecolors="w",
                linewidths=0.8,
                zorder=3,
            )
        )
        ax.set(
            xlim=(x0, x1),
            ylim=(min(z.min() - 0.25 * size, -0.75 * size), max(z.max(), 0) + 0.6 * size),
            aspect="equal",
            facecolor="#0b0f14",
        )
        ax.set_title(f"{b[f, 10]:.3g} s, {np.linalg.norm(b[f, 7:10]) * 3.6:.0f} km/h", color="w", fontsize=12)
        ax.set_xlabel("metres", color="#99a")
        ax.tick_params(colors="#99a")
    fig.tight_layout()
    fig.savefig(path, dpi=110, facecolor=fig.get_facecolor())
    print("drawn:", path)


def say(r):
    how = f"{r['what']} at {r['kmh']:.0f} km/h, threads {r['mm']:.3g} mm, web {r['wide']:.3g} m wide: "
    if r["stopped"]:
        how += f"STOPPED in {r['seconds']:.2f} s and {r['metres']:.3g} m, at most {r['g']:.1f} g"
    else:
        how += "not stopped"
    return (
        how + f"; threads broken: {sum(r['broken'].values())} pieces, {r['broken']['radii']} of them spokes"
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("what", nargs="?", default="jumbo", choices=list(things.THINGS))
    a.add_argument("mm", nargs="?", type=float)
    a.add_argument("--web", type=int, default=0)
    a.add_argument("--holes", type=int, default=1)
    a.add_argument("--after", type=float)
    a.add_argument("--full", action="store_true")
    a.add_argument("--steel", action="store_true")
    o = a.parse_args()
    mm = o.mm or {"jumbo": 30.0, "plane": 2.5, "car": 2.5, "dragonfly": None}[o.what]
    t = time.time()
    r = fly(o.what, mm, o.web, o.full, o.steel, o.holes)
    print(say(r))
    if o.after:  # the same flight again, watched for longer
        r = fly(o.what, mm, o.web, o.full, o.steel, o.holes, o.after)
        print(
            f"after {o.after:.0f} s: " + ("the web still holds it" if r["there"] else "it is out of the web")
        )
    print(f"({time.time() - t:.0f} s to work out)")
    Path("out").mkdir(exist_ok=True)
    name = [
        o.what,
        f"{r['mm']:.3g}mm",
        "steel" * o.steel,
        "full" * o.full,
        f"holes{o.holes}" * (o.holes > 1),
        f"web{o.web}",
    ]
    name.append(f"after{o.after:.0f}s" if o.after else "")
    draw(r, "out/" + "_".join(n for n in name if n) + ".png")
