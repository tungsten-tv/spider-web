"""The counts in the video: many webs, many aims.

python many.py                 every count, from data/flights.csv (nothing is flown)
python many.py broom           fly the sixteen jumbos into the broom-handle web again (a few minutes on 4 cores)
python many.py pencil | arm | plane | steel | car | small_holes"""

import csv
import sys
from multiprocessing import Pool

SETS = {
    "pencil": ("jumbo, landing speed, pencil-thick threads", 8, dict(what="jumbo", mm=7)),
    "broom": ("jumbo, landing speed, threads as thick as a broom handle", 16, dict(what="jumbo", mm=30)),
    "arm": ("jumbo, full speed, threads as thick as an arm", 8, dict(what="jumbo", mm=75, full=True)),
    "plane": ("small plane, threads as thick as spaghetti", 8, dict(what="plane", mm=2.5)),
    "steel": ("the same plane, the same web in steel", 6, dict(what="plane", mm=2.5, steel=True)),
    "car": ("car, threads as thick as spaghetti", 8, dict(what="car", mm=2.5)),
    "small_holes": ("the same car, holes four times smaller", 6, dict(what="car", mm=2.5, holes=4)),
}


def one_flight(job):
    import one

    k, kw = job
    return one.fly(k=k, **kw)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        rows = list(csv.DictReader(open("data/flights.csv")))
        for name, (words, n, _) in SETS.items():
            R = [r for r in rows if r["set"] == name]
            line = f"{words}: stopped {sum(r['stopped'] == 'yes' for r in R)} of {len(R)}"
            kept = [r["still_there"] for r in R if r["still_there"]]
            if kept:
                line += f"; still in the web after {R[0]['watched_s']} s: {kept.count('yes')}"
            print(line)
    else:
        words, n, kw = SETS[sys.argv[1]]
        with Pool(4) as pool:
            R = []
            for r in pool.imap(one_flight, [(k, kw) for k in range(n)]):
                R.append(r)
                print(
                    f"  web {r['web']}: "
                    + (f"stopped in {r['seconds']:.1f} s, {r['metres']:.0f} m" if r["stopped"] else "not stopped"),
                    flush=True,
                )
        print(f"{words}: stopped {sum(r['stopped'] for r in R)} of {n}")
