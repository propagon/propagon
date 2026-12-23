# The network stack: O-RAN

v4.4 of the [network stack](stack.md) opens the simulated base stations. Through the E2 interface of the
O-RAN ALLIANCE a controller subscribes to measurements and gives orders: it hands phones over, divides a
cell between network slices, and switches cells off. The control programs on it, called xApps, are yours to
write and to test, against a network with real protocols, radio channels and applications.

Everything between a base station and the controller travels as encoded E2 messages, and takes time. An
xApp learns no more, and no sooner, than it would in a real network.

| Part | Document | What it does here |
|---|---|---|
| Messages of E2 (`e2ap_encode`, `e2ap_decode`) | E2AP v04.00, ETSI TS 104 039 V4.0.0 | all types of the protocol, in aligned PER |
| The base station's end (`E2Node`) | ETSI TS 104 038 V4.1.0, 104 039 | set-up, subscriptions with report, insert and policy actions, control, query, reset, configuration update, errors |
| Measurements (`KpmModel`) | E2SM-KPM v06.00, ETSI TS 104 300 V6.0.0 | all six report styles, for cells, phones, slices and 5QI |
| What is measured (`Meter`) | TS 28.552 V19.9.0, TS 38.314 V19.0.0, TS 104 300 | 106 counters: load, throughput, delay, losses, connections, handovers, power |
| Control (`ControlModel`) | Propagon's own model | phones and what they hear, handovers, slice shares, cells that sleep, cell offsets |
| Network slices (`Slice`, `RrmPolicyRatio`) | TS 23.003 Clause 28.4.2, TS 28.541 V19.8.0 Clause 4.3.36 | minimum, maximum and reserved share of the resource blocks |
| The controller (`Ric`, `XApp`) | near-RT RIC, ETSI TS 104 301 V7.0.0 | merges subscriptions, keeps what is known, sorts out direct conflicts (Annex A) |
| Policies of the operator (`Policy`) | A1 type definitions, ETSI TS 103 988 V9.0.0 | nine policy types, checked against the JSON schemas of the standard |

## Quick start

A first xApp. Two people wear video glasses that need more than their fair part of the cell, because four
phones next to them download files. The xApp gives their slice more resources while its packets wait too
long, and slowly less when they do not.

```python
from propagon.oran import Label, Ric, XApp, write_e2_pcap
from propagon.stack import Download, ProtocolBench, RrmPolicyRatio, Slice
from propagon.system import XRTraffic

GLASSES, PUBLIC = Slice(2, 1), Slice(1, 1)

class KeepDelay(XApp):
    def on_node(self, node):                       # a base station has connected
        self.share = 0
        self.measure({"DRB.RlcSduDelayDl": [Label(slice=GLASSES)]}, every=0.1, cell=node.cells[0].pci)

    def on_report(self, report):                   # its measurements, every 100 ms
        delay = report.get("DRB.RlcSduDelayDl", slice=GLASSES)            # in units of 0.1 ms
        if delay is not None:
            self.share = min(self.share + 10, 100) if delay > 100 else max(self.share - 1, 0)
            self.set_shares(report.cell, {GLASSES: RrmPolicyRatio(minimum=self.share)})

video = XRTraffic("VR", rate_mbps=20).arrivals(2, 6.0, seed=1).named("video")
files = [Download(user=u, qos=(9, PUBLIC)) for u in range(2, 6)]
ric = Ric([KeepDelay()])
r = ProtocolBench(video, dict(video=(2, GLASSES)), n_users=6, duration=6.0, dl_bits=3000.0, apps=files, ric=ric).run()

r.flows(warmup=1.0)["video"]         # delivered 1.0, half of the pictures within 8.5 ms; without the xApp 0.003
ric.actions                          # what the xApp has asked for, when, and the outcome
ric.traffic()                        # messages and bytes on the E2 interface
write_e2_pcap("e2.pcap", ric)        # for Wireshark
```

`qos=(9, PUBLIC)` is a 5QI and a slice. A `Ric` works with `ProtocolBench` (one cell, scripted radio) and
`DriveTest` (many cells, moving phones). Each site is one base station with one E2 connection.

## Writing an xApp

Override what you need. Cells are named by their physical cell identity, phones by the number of the user.

| Called when | Method |
|---|---|
| the simulation begins | `start()` |
| a base station has connected, or is lost | `on_node(node)`, `on_lost(node)` |
| measurements have arrived | `on_report(report)` |
| there is news about phones | `on_phones(node)` |
| a base station asks where to send a phone | `on_handover(phone, cell, candidates)`, returns a cell, `False` (stay) or `None` |
| the operator's policies change | `on_policy(policies)` |
| one of your orders has an outcome | `on_outcome(action)` |

| You can ask for | Method |
|---|---|
| measurements of a cell, a base station, phones, slices | `measure(names, every, cell=...)`, `collect(report)` waits for all cells |
| the phones and the levels that they report | `watch_phones(node)`, then `self.phones` |
| questions before handovers | `ask_handovers(node)` |
| standing rules for the targets of handovers | `prefer(node, Preference("avoid", [cell], phones=[3]))` |
| a handover | `hand_over(phone, cell)` |
| slice shares in a cell | `set_shares(cell, {slice: RrmPolicyRatio(30, 80)})` |
| a cell that sleeps or wakes up | `switch(cell, on)` |
| an earlier or later handover between two cells | `set_offset(cell, neighbour, dB)` |
| the state of the cells | `ask_cells(node, done)` |
| your own timers | `after(seconds, action)`, `every(seconds, action)` |

`Ric(xapps, policies, delay=0.002, processing=0.001)` sets the delay of the transport network and the time
that the controller takes for a message. O-RAN gives this controller the loops of 10 ms to 1 s (ETSI TS 103 982);
[below](#how-quickly-does-a-controller-have-to-react) is what the difference means.

`Ric.log` has every message with its times and bytes, `E2Record.message` decodes one. `ric.disconnect()` and
`ric.reconnect()` in the `actions` of a simulation show what an xApp does when it loses a base station.

## Measurements

`propagon.stack.measurements()` lists the 106 names with units and clauses. `Label` picks a part: a slice, a 5QI,
bins of a distribution. Reports can be about a whole cell, about phones by number, or about those that meet a
`Condition` (level, 5QI, slice, guaranteed rate), and can be left out unless a value passes a test:

```python
self.measure("DRB.UEThpDl", every=0.5, cell=1, where=[Condition("rsrp", "<", -100)])      # phones with a weak signal
self.measure("RRU.PrbDl", every=1.0, cell=1, only={"RRU.PrbDl": [(">", 80)]})             # only when the cell is full
self.measure(["PEE.AvgPower"], node=node.id)                                              # a whole base station
```

A `Meter` counts, with or without a controller: `ProtocolBench(..., meter=Meter())`, then
`meter.value("RRU.PrbDl", start, end, cell)`. It takes about a fifth of the computing time and does not
change what happens. Worth knowing:

- `DRB.UEThpDl` is measured over bursts, as the standard wants, and is 0 while every burst fits in one slot.
  For the traffic of a slice use `DRB.MacSduTransmittedVolumeDL` (kbit).
- `RRU.PrbDl` is a percentage, rounded down; `RRU.PrbUsedDl` is a number of blocks, rounded to the nearest.
- `DRB.RlcSduDelayDl` and other delays come in units of 0.1 ms, `DRB.MeanActiveUeDl` in units of 0.1 phones.
- `PEE.AvgPower` needs `Meter(watts=...)`, the power of one unit of the model of TR 38.864.

## Control

The O-RAN ALLIANCE has its own models for control (E2SM-RC, E2SM-CCC). They are not among the documents that
ETSI publishes, so Propagon has one of its own, with its messages in
[`propagon_control.asn`](../propagon/oran/data/propagon_control.asn). It uses the services of E2AP as they
are meant: REPORT for phones and the levels that they hear, INSERT for the question where to send a phone,
POLICY for standing rules, CONTROL for orders, QUERY for the state of the cells. An xApp that uses the
methods above does not see the difference; an xApp for a real base station needs the model of that station.

You can add a service model: a subclass of `ServiceModel` with an object identifier, given to
`Ric(models=[KpmModel, ControlModel, YourModel])`.

## Ready-made xApps

They are simple rules with their thresholds as arguments, meant to compare your own with.

| xApp | What it does | A1 policy type |
|---|---|---|
| `Monitor(measurements, every)` | collects measurements, `series(name, cell, phone, slice=...)` | |
| `SliceAssurance({slice: bit/s}, rule)` | measures what a block carries for each slice and sets their shares; `"soft"` keeps the missing throughput small, `"strict"` keeps as many promises as possible | `ORAN_SliceSLATarget_3.0.0` |
| `TrafficSteering()` | follows wishes for the cells of phones and slices | `ORAN_TrafficSteeringPreference_4.0.1` |
| `LoadBalancer(high, low, patience)` | sends phones from full cells to neighbours with room, and stops handovers back | `ORAN_LoadBalancing_1.0.2` |
| `EnergySaver(coverage, sleep_below, wake_above)` | switches cells off while others can carry their load | `ORAN_EnergySaving_2.0.0` |

## Policies of the operator

An A1 policy is a JSON object with a scope and statements. `slice_policy`, `steering_policy`, `load_policy`
and `energy_policy` write the four types that the xApps follow; `Policy(type, body)` takes any of the nine
types of the standard and checks it.

```python
from propagon.oran import slice_policy, steering_policy

p = slice_policy(Slice(1, 7), guaranteed_dl=15e6)
p.body                               # {'scope': {'sliceId': ...}, 'sliceSlaObjectives': {'guaDlThptPerSlice': 15000.0}}
ric = Ric([SliceAssurance()], policies=[p])                               # from the start, or later: ric.put_policy(p)
p.status, p.history                  # ENFORCED or NOT_ENFORCED, and since when
```

## When xApps want different things

An order that touches the same phone, cell or share as a fresh order of another xApp is refused before it
leaves the controller, for `hold` seconds (2 s), unless the later xApp has a higher `priority`. The refused
`Action` says who was first. A cell that one xApp has switched on is there for all of them at once, but it
cannot be switched off again for that time. This is direct conflict mitigation (TS 104 301 Annex A). Conflicts
that only show in their effect, for example a balancer that fills a cell which an energy saver would like to
empty, are yours to find; that is a good reason to simulate.

## Slices, carriers, sleep and interference

These came with v4.4 and work without a controller, too:

- `slices={slice: RrmPolicyRatio(minimum, maximum, dedicated)}` in `ProtocolBench` and `DriveTest`: a slice
  gets its `minimum` when it needs it, others may use what it leaves, except the `dedicated` part, and it
  never gets more than its `maximum`. The scheduler divides what is left.
- `DriveTest([network_a, network_b])` has a network on every carrier. Phones measure the others, and event A5
  hands them over when their carrier gets weak (`ControlConfig(a5_dbm=...)`).
- `DriveTest.sleep(cell)`, for example in `actions`, switches a cell off and `sleep(cell, False)` on again. Phones
  that it still serves lose their connection; the order of an xApp hands them over first.
- `DriveTest(mutual=True)` lets cells disturb each other as much as they send.

## Checks

- **Other ASN.1 programs.** `tools/check_e2_codec.py` compiles the modules of the standards with pycrate and
  asn1tools and compares 17,000 random values of all 425 types: E2AP, E2SM with KPM, and Propagon's own model.
  Every value has the same bytes as in at least one of them, or is read back by pycrate as the same value.
- **Wireshark.** `tools/check_e2_wireshark.py` captures two base stations with four phones and all ready-made
  xApps, one of which asks for everything and for wrong things: 1,089 messages of 18 kinds. Wireshark 4.6 finds
  every checksum right and reads 60,279 values, none of them different ([stack-e2-checks.json](stack-e2-checks.json)).
- **Policies.** `tools/check_a1_policies.py`: the 26 examples of the standard, and 4,404 copies of them with one
  mistake each, get the same verdict as from the validator `jsonschema`.
- **Measurements.** 16 tests compare the meter with values worked out by hand: one packet, a repeated block, a
  handover that fails, a cell that sleeps.

## Published experiments

`tools/check_oran_experiments.py` (about 80 s on four cores) repeats two experiments on test beds with
OpenAirInterface. The published numbers were read from the vector graphics of the papers.

**Promises to three phones** ([arXiv 2309.07508](https://arxiv.org/abs/2309.07508), Colosseum channel emulator).
Three phones with promises of 15, 10 and 5 Mbit/s download in a cell with 65 resource blocks that cannot
carry them all. Every 100 ms an xApp divides the blocks. Missing throughput in Mbit/s, test bed / Propagon:

| xApp | Phone 1 (15) | Phone 2 (10) | Phone 3 (5) | Together |
|---|---|---|---|---|
| soft: miss as little as possible | 0.21 / 0.06 | 1.77 / 1.89 | 1.59 / 2.83 | 3.57 / 4.79 |
| strict: keep as many promises as possible | 6.49 / 8.95 | 0.31 / 0.03 | 0.38 / 0.02 | 7.18 / 8.99 |
| none, proportionally fair | 7.41 / 7.18 | 3.15 / 2.60 | 0.16 / 0.00 | 10.72 / 9.78 |

The order of the three and the phones that lose are the same. The rates without an xApp set the channel of
each phone here; the other two rows are predictions. The test bed is softer than its rules: with "soft" phone
3 still gets 1.8 Mbit/s, for which the rule has no blocks left, with "strict" phone 1 gets 8.3 Mbit/s where
the simulation leaves it 6.0.

**Two slices that take turns** ([ORANSlice, arXiv 2410.12978](https://arxiv.org/abs/2410.12978)). Every 10 s an
xApp allows the slice with the lower throughput 90 % of the blocks and the other one 10 %. Resource blocks in
use, test bed / Propagon:

| Cell | Slice with 90 % | Slice with 10 % |
|---|---|---|
| 106 blocks (Arena) | 91.5, 92.8 / 95.0 | 9.6, 9.5 / 11.0 |
| 273 blocks (X5G) | 234.0, 225.8 / 245.9 | 26.9, 26.5 / 27.0 |

The simulation uses the limits fully, in whole resource block groups; the test beds stay 1 to 10 % below them.

## What it shows

From `examples/66_oran_xapps.py` (about 3 minutes), saved in [stack-oran.json](stack-oran.json).

**What travels over E2.** The first message of the base station is the longest: 17 kB with the names of all
measurements. After that the xApp of the quick start costs 200 bytes every 100 ms: a report of 105 bytes, an
order of 59 and an acknowledgement of 36. The report leaves at 105 ms, the order arrives at 110 ms.

**Three promises, too little room.** 15, 10 and 5 Mbit/s in a cell that carries 22:

| xApp | Customer 1 | Customer 2 | Customer 3 | Missing | Promises kept |
|---|---|---|---|---|---|
| none | 7.4 | 7.0 | 6.6 | 10.7 Mbit/s | 1 |
| soft | 15.7 | 6.1 | 0.0 | 8.9 Mbit/s | 1 |
| strict | 5.3 | 10.5 | 5.2 | 9.7 Mbit/s | 2 |

### How quickly does a controller have to react?

Two people with video glasses (5 Mbit/s each, a slice for each) walk behind a wall in turn: for one second out
of three their signal is 25 dB weaker. Then the video needs 78 % of the cell instead of 23 %, next to a download.

| Shares of the slices | Pictures later than 50 ms | Pictures lost (150 ms) | Download |
|---|---|---|---|
| none | 32.5 % | 22.0 % | 10.8 Mbit/s |
| half of the cell for each, fixed | 31.1 % | 19.0 % | 9.6 Mbit/s |
| xApp, every 1 s | 31.7 % | 21.9 % | 10.7 Mbit/s |
| xApp, every 0.5 s | 31.3 % | 12.7 % | 8.3 Mbit/s |
| xApp, every 0.2 s | 29.0 % | 1.0 % | 7.0 Mbit/s |
| xApp, every 0.1 s | 5.6 % | 0.8 % | 6.5 Mbit/s |
| xApp, every 0.05 s | 0.7 % | 0.7 % | 6.6 Mbit/s |

A loop of a second is as good as none. The same xApp with 50 ms loses almost nothing.

### A full cell next to an empty one

Eight phones watch a video at 4.5 Mbit/s, and all of them hear cell 1 best. It is full, and no picture arrives
within 100 ms. `LoadBalancer(patience=2)` sends three phones to cell 2 between 4 and 6 s, although they hear it
3 dB weaker. Then 88 % and 54 % of the blocks are in use, and all pictures arrive in time.

### A day of a base station

Three carriers, with the loads and hours that ETSI ES 202 706-1 V1.9.1 uses for the daily energy of a base
station. Power in the units of TR 38.864; `EnergySaver(sleep_below=0.3)`; the delay is that of the slowest 5 %
of the pictures.

| Load | Hours | Always on | With the xApp | Cells asleep | Delay |
|---|---|---|---|---|---|
| low (no data) | 6 | 93.9 | 35.3 | 2 of 3 | |
| medium (30 %) | 10 | 318.5 | 271.9 | 1 of 3 | 3.9 to 5.0 ms |
| busy hour (50 %) | 8 | 422.3 | 423.3 | none | 5.4 ms |

That is 11.4 % less energy in a day, nearly all of it outside of the busy hours.

### Wishes that arrive while the network runs

A customer's phone shares a cell with two others, 8.6 Mbit/s for each. After 3 s the operator promises the
customer 15 Mbit/s: it gets 16.2, and the policy is reported as enforced 0.2 s later. After 6 s the operator
wants the customer in cell 2: the phone is there within a second.

### Two xApps, one cell

A `LoadBalancer` wants to send a phone to cell 2, and in the same moment an `EnergySaver` wants to switch cell 2
off. The first one wins, and the other reads "LoadBalancer has decided about cell 2". In the other order the
cell sleeps, and the balancer no longer counts on it.

## Limits

- `Ric` is part of the simulation. A controller in a program of its own connects over TCP or SCTP with `RemoteRic`, in
  real time: [stack-emulation.md](stack-emulation.md).
- E2 works with `ProtocolBench` and `DriveTest`, not with `StackSimulation`.
- Not implemented in E2AP: changing a subscription, start and end times, updates of the functions, several
  transport links, removal of the interface. Such a request gets an error indication. In KPM: labels for
  minimum, maximum and average, ranges of labels, conditions on RSRQ, CQI, the uplink level and the aggregate
  bit rate.
- The controller has no security, no interfaces for management and no check whether an order has done good.
- Phones without a connection choose the strongest cell; there are no priorities between carriers. Measuring
  another carrier costs a phone nothing (no measurement gaps).
- Uplink interference does not follow the traffic. Uplink shares of slices steer grants, not what a phone
  sends in them.
- An offset between two cells needs its opposite in the other direction, otherwise phones go back and forth.
- Wireshark knows KPM up to version 3. Versions before 4.6 call reports with the real numbers 0 or 1
  malformed. All versions call the set-up malformed, because the NG set-up messages inside it are empty here.
- The power model gives relative values. How many watts a unit has depends on the base station.

## Sources

ETSI TS 103 982 V14.0.0, TS 103 983 V4.0.0, TS 103 987 V4.3.0, TS 103 988 V9.0.0, TS 104 038 V4.1.0, TS 104 039
V4.0.0, TS 104 040 V4.0.0, TS 104 041 V11.0.0, TS 104 300 V6.0.0, TS 104 301 V7.0.0 (specifications of the O-RAN
ALLIANCE, published by ETSI); ETSI ES 202 706-1 V1.9.1; TS 28.541 V19.8.0, TS 28.552 V19.9.0, TS 38.314 V19.0.0,
TS 23.003, TS 38.331 V19.5.0, TR 38.864; ITU-T X.690, X.691 (encoding rules); E. Moro, M. Polese, A. Capone,
T. Melodia, "An Open RAN Framework for the Dynamic Control of 5G Service Level Agreements", arXiv 2309.07508, 2023;
H. Cheng et al., "ORANSlice: An Open-Source 5G Network Slicing Platform for O-RAN", arXiv 2410.12978, 2024.
`tools/extract_e2_asn1.py` and `tools/extract_a1_schemas.py` build the tables in `propagon/oran/data` from the
documents.
