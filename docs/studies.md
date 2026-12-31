# Ready-made studies

A study answers one common question with a complete simulation. You get a setup file in which every setting is
explained, and a report with the answer, the charts, what the study assumes and what it does not tell you.
Every study runs as it is, so you can look at a finished result first and then change the setup to your case.

| Study | Question | Built on | Time |
|---|---|---|---|
| `sites` | Where should I put base stations, and how many do I need? | ray tracing on a map, `propagon.coverage` | 5 s |
| `band` | Which frequency band should I use? | `propagon.system`, down and up | 2 min |
| `spacing` | How far apart can base stations be? | `propagon.system`, down and up | 4 min |
| `users` | How many users can one cell serve? | `propagon.system` with streams (TR 38.838) | 3 min |
| `antennas` | How many antennas does a base station need? | `propagon.system.MUMIMOSimulation` | 1 min |
| `indoor` | Is a network outside enough for the people inside? | `propagon.system`, outside and indoor cells | 1 min |
| `night` | How much energy can the network save when few people use it? | `propagon.system.energy` (TR 38.864) | 3 min |
| `satellite` | Can a satellite reach an ordinary phone? | TR 38.811 and TR 38.821 | 3 s |

The times are for the setups as they come, on four cores.

## Run one

```
propagon study list                       # the studies and their questions
propagon study run band                   # as it is
propagon study new band                   # writes band.toml, to change
propagon study run band.toml              # your version
propagon study run band.toml --quick      # fewer users and repeats, for a first look
propagon study run band --set target_down_mbps=100 --set spacing_m=300
```

`--out FOLDER` names the folder of the results (`study-band` without it) and `--processes N` the number of simulations
at the same time. A setting that does not exist or lies outside its range stops the study before it starts, with the
name of the setting and what is allowed.

The folder holds:

- `report.html`: one file without links to other files, which you can send to somebody or print. It has a light and a
  dark version, and every chart has its numbers in a table.
- `result.json`: everything in the report as data, and the settings
- a `.csv` file for every chart and table
- the setup file of this run. The same file with the same version of Propagon gives the same numbers.

In Python:

```python
from propagon import studies

r = studies.run("band", target_down_mbps=100, processes=4)
print(r.answer)
r.kpis, r.tables, r.charts, r.data        # the numbers
r.save("band-study")
```

In a script, put the call under `if __name__ == "__main__":` when `processes` is more than 1. This is a rule of Python
for programs that start other processes.

## What comes out of the setups as they are

| Study | Answer of the setup as it comes (seed 1, version 9.3.1) |
|---|---|
| `sites` | 5 base stations cover 95 % of the streets of a made-up city of 30 blocks. With places picked at random it takes about 9. |
| `band` | 7 GHz on sites 500 m apart: 92.6 % of the users (89.3 to 96) get 10 Mbit/s down and 1 Mbit/s up. 3.5 GHz reaches 94 %, with half the rate down. |
| `spacing` | Up to about 650 m for the same rates, limited by the uplink. Repeated with other users, between 510 and 760 m. |
| `users` | About 5 users in a cell can have a stream of 25 Mbit/s with at most 15 ms of delay. |
| `antennas` | 64 transceivers: a cell carries 1.2 Gbit/s, 3.6 times as much as with 4. |
| `indoor` | In older buildings the network outside is enough (98.6 % of the users), behind coated glass it is not (80.2 %). |
| `night` | 21 % of the energy over a day, and 58 % in the six quietest hours. |
| `satellite` | Voice calls work for 97 % of the users in open country, 83 % in city streets and 6 % behind coated glass. |

These are answers for made-up networks. They show what kind of answer you get, and are no advice for a real one.

## With your own channel model

`band`, `spacing`, `users`, `antennas` and `indoor` have a setting `channel_model`. It takes the name of any scenario or of
[a model of your own](own-models.md), whose file you name with `--models`:

```
propagon study run spacing --models harbour.py --set channel_model=Harbour
```

## How sure the numbers are

A study repeats whole simulations with other users, shadows and fading. Where Propagon has `propagon.uncertainty`, the
interval behind a number is the 95 % interval over these repeats. More repeats (`repeats` in the setup) make it smaller.
It says nothing about the distance between the models and the real world, which is often several dB. For that reason
`sites` also gives the answer for a signal that is weaker than computed, and every report lists what the study leaves out.

## What was checked

- `sites`: the covered share is computed again from a new trace with only the chosen base stations. Every smaller set of
  places is tried, so "no smaller number is enough" is a proof for these places and not a guess.
- `band`, `spacing`, `indoor`: the rates are those of `SystemSimulation`, which is calibrated against 3GPP
  ([system.md](system.md)). A study adds no radio model of its own.
- `satellite`: the median loss in open country is that of calibration case 10 of TR 38.821, within 1 dB.
- `night`: the power of a cell follows the base station model of TR 38.864 in `propagon.system.energy`.

## Make your own

A study is a function with its question and settings above it:

```python
from propagon import studies
from propagon.studies import Setting, bars, mean, study

@study("mine", "How does my question read?", "What the study does, in one sentence.",
       [Setting("distance_m", 100.0, "Distance between the antennas", "m", 1, 5000)])
def mine(p, ctx):
    runs = ctx.map(simulate, [(p, seed) for seed in ctx.seeds])       # your function, once per repeat
    rate = mean(runs)
    return dict(answer=f"The rate is {rate.text('Mbit/s')}.",
                kpis=[("Rate", rate.text("Mbit/s"))],
                charts=[bars("Rate", "Mbit/s", ["Mine"], [("Rate", [rate.value])])],
                assumptions=["..."], limits=["..."])

studies.run("mine", distance_m=250).save("mine")
```

`p` holds the checked settings and `ctx.seeds` one seed per repeat. Use the same seeds for all options that you compare:
the options then see the same users, and their difference is much more certain than each number alone. `ctx.map` runs
the simulations side by side, and `simulate` must then be a function at the top of a file. The setup file, the command
line options and the report come for free. A complete example is `examples/91_ready_made_studies.py`.
