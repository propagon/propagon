# A channel model of your own

You can add a channel model without changing Propagon. It gets a name, and that name works wherever the name of a
standard scenario such as `"UMa"` works. There are two kinds:

| You have | Write | Use it as |
|---|---|---|
| formulas or measured statistics | a class with `@models.channel_model` | a scenario, by its name |
| a program that computes paths (a ray tracer, a trained network, measured paths) | a function with `@models.path_model` | `models.tracer(name)`, in the place of the ray tracer |

Start from a file that works:

```
propagon model new "My town"          # writes my_town.py with a complete model to change
propagon model check my_town.py       # tries it and says what is wrong
```

## Formulas and statistics

```python
import numpy as np
from propagon import models

@models.channel_model("Harbour", like="UMa", source="Measured in 2026", frequency_ghz=(3.3, 3.8))
class Harbour:
    def line_of_sight(self, link):
        return np.exp(-link.distance_2d / 400)

    def path_loss(self, link):
        n = np.where(link.los, 21.0, 33.0)
        loss = 32.4 + n * np.log10(link.distance_3d) + 20 * np.log10(link.frequency_ghz)
        return loss, np.where(link.los, 3.0, 7.0)

    def parameters(self, link):
        return dict(DS=(-7.2, 0.4), n_clusters=9) if link.state == "LOS" else {}
```

Every method is optional, and `like` names the scenario that answers for the rest. A model with only `path_loss` is a
complete model.

| Method | Returns |
|---|---|
| `line_of_sight(link)` | the probability of line of sight, 0 to 1 |
| `path_loss(link)` | the loss in dB, or a tuple `(loss, shadowing)` with the standard deviation in dB. For users inside a building this is the loss outside: Propagon adds the walls |
| `parameters(link)` | a dict with what differs from `like` in the state `link.state` (`"LOS"`, `"NLOS"` or `"O2I"`) |

`link` has `distance_2d`, `distance_3d`, `station_height` and `user_height` in metres and `frequency_ghz`. `path_loss`
also gets `link.los`, and `parameters` gets `link.state`. The first two methods are asked about many links at once, with
arrays. Compute with NumPy, and write `np.where(link.los, a, b)` instead of `if`.

What `parameters` can hold:

| Entry | Meaning |
|---|---|
| `DS`, `ASD`, `ASA`, `ZSD`, `ZSA` | `(mean, standard deviation)` of the base-10 logarithm of the delay spread in seconds and the angle spreads in degrees, as in TR 38.901 Table 7.5-6. A delay spread of 100 ns is `-7` |
| `K`, `XPR` | `(mean, standard deviation)` in dB of the K factor and the cross-polarization ratio |
| `n_clusters`, `n_rays`, `r_tau`, `zeta`, `c_ds`, `c_asd`, `c_asa`, `c_zsa`, `zod_offset` | numbers, as in `propagon.LinkParams` |
| `correlations` | such as `{"DS_ASA": 0.6, "SF_K": 0.2}` |
| `correlation_distances` | metres, such as `{"DS": 30}` |

Options of `channel_model`: `station_height` (m), `indoor` and `los_correlation_m` replace those of `like`. Outside
`frequency_ghz` Propagon warns that the model is extrapolated. `source` is shown in reports.

Then use the name:

```python
pg.Simulation("Harbour", fc=3.5e9)                                   # links and tracks
Network.hexagonal(isd=300, scenario="Harbour", fc=3.5e9)             # the network simulator
pg.coverage_map(sites, x, y, method="3gpp", scenario="Harbour")      # coverage maps
studies.run("spacing", channel_model="Harbour")                      # ready-made studies
```

## A program that computes paths

```python
@models.path_model("Two rays")
def two_rays(tx, rx, fc, rng):
    ...
    return models.rays(gain_db, delay_s, departure, arrival, los=[True, False])
```

The function gets one link: two positions in metres, the carrier in Hz and a random generator. It returns its paths:

- `gain_db`: the power gain of each path between antennas without gain. Antennas, and the phase that comes from the
  length of the path, are added by Propagon.
- `delay_s`: the whole time from antenna to antenna, not only what is more than the first path.
- `departure`, `arrival`: vectors, or azimuth and elevation in degrees. The arrival points from the receiver back to
  where the path comes from.
- `los`: which path is the line of sight. `xpr_db`, `phase_deg` and `matrix` describe polarization and phase, if you know them.

Take random numbers only from `rng`: it gives the same numbers whenever the same link is asked for with the same seed.

```python
t = models.tracer("Two rays", seed=1)
paths = t.trace([0, 0, 20], [[80, 0, 1.5]], 3.5e9)                   # Paths, as from the ray tracer
pg.coverage_map(sites, x, y, fc=3.5e9, tracer=t)
rt_link_budget(net, users, tracer=t)                                 # then SystemSimulation, as with traced channels
```

## In files

Keep the model in a Python file and load it with `models.use("harbour.py")`. Programs that Propagon starts for
simulations side by side load the file too. On the command line, name the file with `--models`:

```
propagon run setup.toml --models harbour.py
propagon study run spacing --models harbour.py --set channel_model=Harbour
```

In a setup file, a channel model goes where a scenario goes. A path model is `model = "paths"`, or `method = "paths"` of
a coverage map:

```toml
[simulation]
model = "paths"
scenario = "Two rays"
```

A setup file can only name a model. It never loads a program by itself, so a setup from somebody else is safe to open.
A model file is a program: only use one that you trust.

A Python package can offer models to everybody who installs it, with an entry point of the group `propagon.models` that
names the module:

```toml
[project.entry-points."propagon.models"]
harbour = "my_package.harbour"
```

## What the check does, and what it cannot do

`models.check(name)` and `propagon model check` ask the model for distances from 10 m to 5 km (150 m indoors), three
frequencies and two user heights, and then run a link and a small network. They find wrong shapes and units, a formula
that fails for links with mixed states, delays faster than light, directions the wrong way round, and random numbers
that do not repeat. They also point out what is possible but odd, such as a loss far below that of free space.

The check cannot tell whether the model is true. Compare it with measurements for that: see
`propagon.measurement`.

## What stays the same

The names on this page are a fixed interface. New fields and options may be added, and what is here keeps working.
Two limits: the sensing model (`propagon.isac`) and the satellite tools use their own standard scenarios, and the
graphics-card version of the network simulator takes your model through the link budget like any other scenario.
