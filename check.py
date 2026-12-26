"""Is our web like a real one? Two checks.

    python check.py thread     one thread, pulled until it snaps: it takes about nine tenths of the energy the published measurements say
    python check.py ball       39 ping-pong balls dropped into webs, against 39 dropped into real ones (about 10 minutes on 4 cores)

Sensenig, Kelly, Lorentz, Lesher and Blackledge (2013, J. Exp. Biol. 216:3388) dropped a ping-pong ball (2.6 g) into flat webs of the spider
Larinioides cornutus on 20 cm frames, halfway between the middle and the edge, and worked out how much energy each web took from it. We read their
dots off the chart in their Fig. 3 (data/balls.csv; 39 of the 42 can be told apart). Each drop here has the same speed and the same weight of spider.
"""

import csv
import math
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import web

BALL_MASS, BALL_R = 2.609e-3, math.sqrt(11.33e-4 / math.pi)
# that spider's silk and web: Agnarsson et al. 2010, Table S1 and Table 2; Sensenig et al. 2010, Figs 7 and 9
SPOKES = web.dragline(7.7e9, 1760e6, 0.27, 197e6)


def lab_web(seed, spider_mg, wide=0.16):
    """A web like theirs. Threads get thicker with the spider as weight^(1/3); the thickness we have is for one of 158 mg."""
    import spider_table

    t = spider_table.LARINIOIDES
    k = (spider_mg / 158) ** (1 / 3)
    sticky = web.capture(t["sticky_strength"], t["sticky_strain"], t["sticky_tough"])
    return web.orb(
        wide,
        wide,
        18,
        0.56e-2,
        t["d_spoke"] * k,
        t["d_sticky"] * k,
        SPOKES,
        sticky,
        up=0.5,
        doubled=False,
        corners=8,
        step=0.003,
        fine=0.0015,
        hub=0.003,
        seed=seed,
    )


def drop(job):
    k, again, speed, mg = job
    rng = np.random.default_rng(1000 * again + k)
    q = rng.uniform(0, 2 * math.pi)  # where round the web it lands isn't printed: any direction
    h = web.hit(
        lab_web(100 * again + k, mg),
        web.Body.ball(BALL_MASS, BALL_R),
        max(speed, 0.02),
        at=(0.04 * math.cos(q), 0.04 * math.sin(q)),
        g=(9.81, 0, 0),
        heavy=100,
    )
    return k, h["took"] * 1e6, h["through"]


def ball():
    rows = list(csv.DictReader(open("data/balls.csv")))
    real = np.array([float(r["real_uJ"]) for r in rows])
    jobs = [(k, a, float(r["speed_m_s"]), float(r["spider_mg"])) for a in (0, 1) for k, r in enumerate(rows)]
    with Pool(4) as pool:
        R = pool.map(drop, jobs, chunksize=3)
    ours = np.array([r[1] for r in R])
    Path("out").mkdir(exist_ok=True)
    with open("out/balls.csv", "w", newline="") as f:  # every drop, beside the real one
        w = csv.writer(f)
        w.writerow(["spider_mg", "speed_m_s", "real_uJ", "ours_uJ_1", "ours_uJ_2"])
        for k, r in enumerate(rows):
            w.writerow([r["spider_mg"], r["speed_m_s"], r["real_uJ"], *(f"{x[1]:.1f}" for x in R if x[0] == k)])
    q = ours / real[[r[0] for r in R]]
    half = lambda x: f"{np.median(x):5.0f}, half of them {np.percentile(x, 25):.0f} to {np.percentile(x, 75):.0f}"
    print("energy taken from the ball, millionths of a joule")
    print("  real webs:", half(real))
    print("  ours:     ", half(ours))
    print(
        f"  drop by drop, ours / real: {np.median(q):.2f} in the middle; the ball broke through {sum(r[2] for r in R)} of {len(R)} times"
    )


def thread():
    d = 7.9e-6
    area = math.pi / 4 * d * d
    want = area * 0.4 * 271e6  # its volume times the published toughness
    for n in (40, 80, 160):
        P = np.zeros((n + 1, 3))
        P[:, 1] = np.linspace(-0.2, 0.2, n + 1)
        fix = np.zeros(n + 1, bool)
        fix[[0, -1]] = True
        W = dict(
            P=P,
            I=np.array([(i, i + 1) for i in range(n)]),
            kind=np.zeros(n, int),
            area=np.full(n, area),
            L0=np.full(n, 0.4 / n),
            fix=fix,
            mid=n // 2,
            mats=np.array([web.SILK] * 5),
            info=dict(width=0.4, height=0.4),
        )
        r = web.hit(W, web.Body.ball(0.1, 0.004), 2.0, g=0.0, air=0.0, T=0.3, mu=0.0, fast=0.0)
        print(f"{n:4d} pieces: took {r['took'] * 1e3:.2f} mJ to snap; the measurements say {want * 1e3:.2f} mJ")


if __name__ == "__main__":
    {"ball": ball, "thread": thread}[sys.argv[1] if len(sys.argv) > 1 else "thread"]()
