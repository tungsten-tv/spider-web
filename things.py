"""What flies into the web: how heavy each thing is, how its weight is spread, its shape (balls, rods, slabs, boxes) and how it flies.
Lengths in metres from its centre of gravity: x ahead, y to its left, z up."""

import numpy as np

import web

SLUG = 1.35582  # slug ft2 -> kg m2
KMH = 3.6
THREAD = 8.0e-6  # a real spoke, as one thread (m)
PENCIL = 7e-3 / THREAD  # the web whose threads are as thick as a pencil: 875 times a real one, 709 m wide
LAND, FULL = (
    153 * 0.514444,
    0.85 * 296.5,
)  # a 747-400: Boeing's approach speed, 153 knots; Mach 0.85 at 35,000 ft (m/s)
NOSE = (0.0, 0.42 - 0.5)  # the jumbo's nose tip is 8 cm below its centre of gravity
# high-tensile steel, for the other web: 200 GPa, 1,500 MPa, snaps at 1% (Agnarsson et al. 2010, Table S1)
STEEL = np.array([2.0, 200e9, 1450e6 / 200e9, 1450e6, 0.0101, 1500e6, 1.0])


def dragonfly():
    """A globe skimmer: 300 mg, 5 cm long, 8 cm across the wings (Hedlund et al. 2021). Its wings are held flat."""
    k = 1e-3
    S = [
        (web.BALL, (14.1 * k, 0, 1.0 * k, 3.1 * k)),
        (web.ROD, (4.4 * k, 0, 0, 9.8 * k, 0, 0.6 * k, 3.7 * k)),
        (web.ROD, (2.0 * k, 0, 0.2 * k, -31.4 * k, 0, -0.3 * k, 1.6 * k)),
    ]
    for q in (1, -1):
        S += [
            (
                web.WING,
                (6.9 * k, 2.6 * q * k, 3.3 * k, 10.6 * k, 40.0 * q * k, 3.6 * k, 5.6 * k, 7.6 * k, 0.15 * k),
            ),
            (
                web.WING,
                (
                    -0.3 * k,
                    2.6 * q * k,
                    3.1 * k,
                    -2.6 * k,
                    38.4 * q * k,
                    3.4 * k,
                    11.6 * k,
                    7.8 * k,
                    0.15 * k,
                ),
            ),
        ]
    return web.Body(3.0e-4, [3.9e-9, 4.4e-8, 4.7e-8], S, area_drag=1.2e-4)


def car():
    """A 1986 BMW 3 Series: 4.32 m long, wheels 61 cm across and 2.57 m apart, 1,100 kg, a little more of it in front."""
    S = []
    at = lambda X, y, Z: (X - 0.10, y, Z - 0.52)

    def box(x0, x1, y, z0, z1, e):
        S.append((web.BOX, (*at((x0 + x1) / 2, 0, (z0 + z1) / 2), (x1 - x0) / 2, y, (z1 - z0) / 2, e)))

    def rod(a, b, r):
        S.append((web.ROD, (*at(*a), *at(*b), r)))

    box(0.80, 2.03, 0.80, 0.24, 0.86, 0.10)
    box(0.75, 1.60, 0.70, 0.70, 0.94, 0.06)  # nose and bonnet
    box(-1.50, 0.90, 0.80, 0.25, 0.92, 0.10)
    box(-2.26, -1.30, 0.79, 0.26, 0.91, 0.10)  # floor to windows; boot
    box(-1.10, 0.25, 0.64, 0.90, 1.375, 0.14)  # cabin
    for y in (-0.58, -0.3, 0.0, 0.3, 0.58):
        rod((0.85, y, 0.93), (0.20, y * 0.97, 1.31), 0.05)
        rod((-1.06, y * 0.97, 1.30), (-1.68, y, 0.90), 0.05)  # windscreen, rear window
    rod((2.0, -0.74, 0.48), (2.0, 0.74, 0.48), 0.05)
    rod((-2.22, -0.74, 0.48), (-2.22, 0.74, 0.48), 0.05)  # bumpers
    for y in (1, -1):
        S.append((web.BOX, (*at(0.45, 0.86 * y, 0.99), 0.05, 0.07, 0.055, 0.03)))
        [S.append((web.WHEEL, (*at(X, 0.70 * y, 0.305), 0.305, 0.095, 0.03))) for X in (1.285, -1.285)]
    return web.Body(1100, [360, 1450, 1600], S, area_drag=0.7)


def plane():
    """A Cessna 172: 1,157 kg, 11.0 m of wing on top, 8.3 m long, wheels always down (Textron Aviation). d: metres behind the spinner's tip. Its inertia and how its wing
    and tail pull are textbook values."""
    at = lambda d, y, z: (2.3 - d, y, z - 0.05)
    S = [
        (web.BALL, (*at(0.22, 0, -0.05), 0.18)),
        (web.ROD, (*at(0.98, 0, -0.29), *at(1.4, 0, -0.26), 0.47)),
        (web.ROD, (*at(1.95, 0, -0.27), *at(3.3, 0, -0.24), 0.56)),
        (web.ROD, (*at(2.2, 0, 0.10), *at(3.4, 0, 0.06), 0.42)),
        (web.ROD, (*at(3.7, 0, -0.22), *at(5.2, 0, -0.27), 0.36)),
        (web.ROD, (*at(5.2, 0, -0.29), *at(7.1, 0, -0.35), 0.20)),
        (web.ROD, (*at(6.9, 0, -0.2), *at(7.75, 0, 1.0), 0.06)),
        (web.ROD, (*at(7.45, 0, -0.5), *at(8.15, 0, 1.0), 0.05)),
        (web.ROD, (*at(1.12, 0, -0.7), *at(1.05, 0, -1.1), 0.05)),
        (web.ROD, (*at(0.9, 0, -1.14), *at(1.35, 0, -1.14), 0.14)),
        (web.WHEEL, (*at(1.02, 0, -1.19), 0.18, 0.05, 0.02)),
    ]
    for s in (1, -1):
        S += [
            (web.WING, (*at(2.80, 0.05 * s, 0.43), *at(2.80, 2.62 * s, 0.46), 1.64, 1.64, 0.09)),
            (web.WING, (*at(2.80, 2.62 * s, 0.46), *at(2.70, 5.6 * s, 0.52), 1.64, 1.21, 0.08)),
            (web.WING, (*at(6.98, 0.05 * s, -0.42), *at(7.0, 1.75 * s, -0.42), 1.28, 1.0, 0.04)),
            (web.ROD, (*at(2.55, 0.5 * s, -0.62), *at(2.65, 2.3 * s, 0.33), 0.05)),
            (web.ROD, (*at(2.75, 0.35 * s, -0.75), *at(2.72, 1.06 * s, -1.12), 0.05)),
            (web.ROD, (*at(2.52, 1.12 * s, -1.08), *at(3.0, 1.12 * s, -1.08), 0.16)),
            (web.WHEEL, (*at(2.67, 1.11 * s, -1.15), 0.18, 0.07, 0.02)),
        ]
    return web.Body(1157, [1285, 1825, 2667], S, wing=(16.2, 4.6, 1.6, 22.0, 125.0), area_drag=0.6)


def jumbo(mass=285763.0, landing=True):
    """A Boeing 747-400 (Boeing's own dimensions and weights). How its weight is spread: NASA CR-2144, a 747 at 564,000 lb ready to land, scaled to this weight.
    How it flies: wing 525 m2; lift grows 5.5 a radian and stalls at 2.49 with landing flaps (a landing jumbo flies at 1.3 times its stall speed) or 1.4 without; the tail turns it
    into the wind. Its engines are off."""
    k = mass / (564000 * 0.45359237)
    S = []
    at = lambda d, y, z: (31.0 - d, y, z - 0.5)
    for d, r, z in ((1.30, 1.25, 0.42), (2.5, 1.75, 0.5), (4.2, 2.2, 0.55), (6.5, 2.65, 0.6)):
        S.append((web.BALL, (*at(d, 0, z), r)))
    for a, b, r in (
        (at(9, 0, 0.35), at(54, 0, 0.35), 3.25),
        (at(7.5, 0, 2.75), at(24, 0, 2.75), 2.3),
        (at(54, 0, 2.0), at(66, 0, 3.0), 1.5),
        (at(56, 0, 4.6), at(69, 0, 14.0), 0.4),
        (at(66, 0, 4.6), at(70.5, 0, 14.0), 0.3),
    ):
        S.append((web.ROD, (*a, *b, r)))
    for s in (1, -1):  # wings, winglets, tail; engines and the arms that hold them
        S += [
            (web.WING, (*at(28.2, 3 * s, -1.6), *at(34.0, 13 * s, -0.70), 17.0, 10.2, 0.6)),
            (web.WING, (*at(34.0, 13 * s, -0.70), *at(48.9, 32 * s, 1.2), 10.2, 4.4, 0.35)),
            (web.ROD, (*at(48.8, 32.3 * s, 1.35), *at(50.8, 32.6 * s, 3.05), 0.15)),
            (web.WING, (*at(63.5, 1 * s, 1.9), *at(68.3, 11 * s, 3.8), 8.5, 2.6, 0.3)),
            (web.ROD, (*at(27.65, 13.46 * s, -2.6), *at(31.75, 13.46 * s, -2.6), 1.36)),
            (web.ROD, (*at(35.15, 21.23 * s, -1.99), *at(39.25, 21.23 * s, -1.99), 1.36)),
            (web.ROD, (*at(28.5, 13.5 * s, -1.35), *at(35.5, 13.5 * s, -0.6), 0.28)),
            (web.ROD, (*at(36.0, 21.3 * s, -0.75), *at(42.5, 21.3 * s, -0.05), 0.25)),
        ]
    return web.Body(
        mass,
        [13.7e6 * SLUG * k, 30.5e6 * SLUG * k, 43.1e6 * SLUG * k],
        S,
        wing=(525.0, 5.5, 2.49 if landing else 1.4, 5300.0, 186000.0),
        area_drag=52.0 if landing else 12.0,
    )


# name: (what makes it, km/h)
THINGS = {
    "dragonfly": (dragonfly, 3.57 * KMH),
    "car": (car, 110.0),
    "plane": (plane, 230.0),
    "jumbo": (jumbo, LAND * KMH),
}
