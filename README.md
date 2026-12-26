# Could a spider web stop a plane?

The simulation behind our spider web video on the channel [Tungsten](https://www.youtube.com/@tungsten-tv).

![A jumbo jet hanging nose down in a giant orange spider web, in a valley at dusk](images/catch.jpg)

People say spider silk could stop a jumbo jet: one strand, as thick as a pencil. We didn't test the single strand. We took
a real spider's whole web, thread by thread, made it bigger until its threads were as thick as a pencil, and flew a jumbo
into it. It went straight through, eight times out of eight. With threads as thick as a broom handle, the web stopped it
sixteen times out of sixteen.

This code builds the web, flies things into it and tells you what happened.

## Try it

You need Python 3.11 or newer.

```
pip install -r requirements.txt

python one.py                      # a jumbo at landing speed, threads as thick as a broom handle (draws it in out/)
python one.py jumbo 7              # the same with pencil-thick threads
python one.py jumbo 75 --full      # a fully loaded jumbo at full speed, threads as thick as an arm
python one.py plane 2.5            # a small plane, threads as thick as spaghetti
python one.py plane 2.5 --steel    # the same web, made of steel
python one.py car 2.5              # a car
python one.py car 2.5 --holes 4    # the car, and holes four times smaller
python one.py dragonfly            # the real thing: a dragonfly and a real-sized web
python one.py jumbo 30 --after 90  # does the web still hold it a minute and a half later?

python many.py                     # all our counts
python many.py broom               # fly the sixteen jumbos again
python check.py thread             # the checks against real silk and real webs
python check.py ball
```

One flight takes about a minute to work out. The small holes take about ten, watching for 90 seconds about five, and
`many.py broom` and `check.py ball` ten or more.

![Four moments of the jumbo's flight, from the side: the web stretches out behind it into a long cone](images/stop.png)

*The first command's drawing. The brighter a thread, the closer it is to snapping.*

## How it works

Every thread is a chain of small weights joined by silk that only pulls ([`web.py`](web.py)). The silk follows its
measured curve: stiff at first, then it gives, then it stiffens again until it snaps. When it relaxes it gives back only
part of the energy, as real silk does.

The web is a Darwin's bark spider's. Its size, its shape, its number of threads and the thickness of its spokes come from
published measurements. This spider hangs its webs over rivers, and its silk is the toughest known. To get a giant web we
make every length bigger by the same amount, the threads' thickness included. For the jumbo the web is always 709 metres
wide, the size at which its spokes are as thick as a pencil; the thicker threads go into that same web.

The jumbo, the small plane and the car ([`things.py`](things.py)) have their real sizes and weights. They are rigid, they
turn freely, and the planes keep flying: their wings lift, stall and turn them into the wind.

## What we found

Each row is the same thing flown into a freshly made web, aimed near the middle
([`data/flights.csv`](data/flights.csv)).

| | Threads | Stopped | Still in the web later |
|---|---|---|---|
| Jumbo, landing speed (283 km/h, 286 tonnes) | pencil, 7 mm | 0 of 8 | |
| Jumbo, landing speed | broom handle, 30 mm | 16 of 16 | 8 of 16, after 90 seconds |
| Jumbo, full speed (907 km/h, 397 tonnes) | arm, 75 mm | 8 of 8 | |
| Small plane (230 km/h, 1.2 tonnes) | spaghetti, 2.5 mm | 8 of 8 | 1 of 8, after 40 seconds |
| The same plane, the web in steel | spaghetti, 2.5 mm | 0 of 6 | |
| Car (110 km/h, 1.1 tonnes) | spaghetti, 2.5 mm | 0 of 8 | |
| The same car, holes four times smaller | spaghetti, 2.5 mm | 0 of 6 | |

- **What "stopped" means.** Its forward speed is gone while the web still pulls on it with at least a quarter of its
  weight. It isn't standing still: the jumbo is still sinking at about 95 km/h then, and next the web throws it back.
- **A soft stop.** At landing speed the broom-handle web takes 18 seconds and about 750 metres. The hardest pull is 0.7 to
  0.8 g. At full speed it is about 10 g, which a real jumbo couldn't take.
- **Which jumbos the web keeps is close to a coin toss.** The last decimals of the sums can change which ones fall out.
  Read 8 of 16 as "about half". Your own count may differ.
- **The car slips out.** It opens a gap between two spokes and drops through, mostly without breaking a spoke. Smaller
  holes don't help, because the threads that make them are the thin ones.

## Does it match real webs?

Scientists dropped a ping-pong ball into webs of another spider, *Larinioides cornutus*, 42 times, and worked out how much
energy each web took out of it. We built webs like that spider's and did the same 39 drops we could read off their chart
(`check.py ball`):

| Energy taken from the ball, in millionths of a joule | Middle drop | Half of them |
|---|---|---|
| Real webs | 1,469 | 994 to 2,004 |
| Ours | 1,340 | 1,132 to 2,232 |

Drop by drop, our webs took about as much as the real ones (0.99 times, in the middle), and the ball broke through 77 times
out of 78. Fine details of the model move that by up to a tenth. The real webs vary more than ours do. One thread on its own
(`check.py thread`) takes about 9% less energy before it snaps than the measurements say it should.

## What it gets wrong

- **Nothing that hits the web can bend, break or be cut.** A real jumbo would.
- **Every flight is aimed near the middle,** the web's best spot.
- **The outer frame's thickness is our estimate.** With half and double that thickness, broom-handle threads still stopped
  the jumbo 6 times out of 6.
- **How slippery the silk is, is a guess too.** With half and double our friction, broom-handle threads still stopped the
  jumbo 6 times out of 6, and pencil-thick ones never did (0 of 6).
- **No glue.** Going by measurements of real webs, at this size it couldn't hold up a brick.
- **Threads never come unstuck from each other.**

## What isn't here

The video's pictures were made from these flights in Blender. Our rendering tools and the 3D models aren't part of this
repository.

## Sources

- I. Agnarsson, M. Kuntner and T. Blackledge, "Bioprospecting finds the toughest biological material: extraordinary silk
  from a giant riverine orb spider", *PLoS ONE* 5, e11234 (2010):
  [doi.org/10.1371/journal.pone.0011234](https://doi.org/10.1371/journal.pone.0011234)
- M. Gregorič and colleagues, "Darwin's bark spider: giant prey in giant orb webs", *Journal of Arachnology* 39 (2011),
  and "How did the spider cross the river?", *PLoS ONE* 6, e26847 (2011):
  [doi.org/10.1371/journal.pone.0026847](https://doi.org/10.1371/journal.pone.0026847)
- A. Sensenig and colleagues, *Journal of Evolutionary Biology* 23, 1839 (2010), on webs and their threads; and *Journal of
  Experimental Biology* 216, 3388 (2013), the ping-pong ball test. `data/balls.csv` holds the dots we read off its Fig. 3.
- J. Hedlund and colleagues, *Frontiers in Ecology and Evolution* 9, 698128 (2021), and R. Bomphrey and colleagues,
  *Philosophical Transactions of the Royal Society B* 371, 20150389 (2016), on dragonflies
- The planes: Boeing's 747-400 data (D6-58326-1), NASA CR-2144, and Textron Aviation's Cessna Skyhawk page

## Licence

The code is under the [MIT licence](LICENSE). The picture at the top is from the video, © Tungsten; the 747 in it is a
FlightGear model (GNU GPL v2), repainted. Boeing, Cessna and BMW are trademarks of their owners, who have nothing to do
with this.
