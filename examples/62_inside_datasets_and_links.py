"""Look inside a dataset and compare links block by block (4.0).

New ways to inspect ray-traced datasets, and the idea behind Propagon's comparison with
Sionna, NeoRadium and the MATLAB 5G Toolbox: the same data and noise for every receiver.
Writes to the folder ``dataset_files``.
"""
import hashlib
from pathlib import Path

import numpy as np

import propagon as pg
import propagon.link as L
from propagon import atlas, interop, objects
from propagon.link.sch import mcs, sch_decode, sch_encode

out = Path("dataset_files")
out.mkdir(exist_ok=True)
fc = 3.5e9

# 1. A small city with a bus, one base station and users on a grid and along a road
scene = pg.city_grid(3, 3, seed=2)
scene.add_object(objects.bus(position=(0, -36, 0), velocity=(10, 0, 0)))
road = np.c_[np.linspace(-90, 90, 61), np.full(61, -44.0), np.full(61, 1.5)]
sc = atlas.trace_scenario("city", scene, {"bs": [[-42.0, -42.0, 10.0]]},
                          {"grid": atlas.user_grid(scene, half_size=100, spacing=8, height=1.5), "road": road},
                          fc, max_depth=2, max_paths=32)
ds = atlas.generate(sc, dict(scenario=dict(rx_set="grid"), ofdm=dict(subcarriers=32)))
print(ds)

# 2. The paths of one user, strongest first, and what each of them meets
user = int(np.argmax(ds.n_paths[0]))
for p in ds.link_paths(user)[:5]:
    print(f"{p['kind']:11s} {p['gain_db']:7.1f} dB {p['delay_ns']:7.1f} ns   {' > '.join(sc.objects_at(p['points'])) or 'direct'}")

# 3. Point the base station's array at a user to its side
side = int(np.argmax(np.where(np.abs(ds.aod[0]) > 60, ds.gain_db[0], -np.inf)))
P = dict(scenario=dict(rx_set="grid"), ofdm=dict(subcarriers=32), tx_array=dict(rows=4, cols=8, element="3gpp"))
ahead = atlas.generate(sc, P)
aimed = ahead.look_at(ds.rx_positions[side])
gain = [10 * np.log10(np.mean(np.sum(np.abs(d.H[0, side]) ** 2, axis=(0, 1)))) for d in (ahead, aimed)]
print(f"array facing east {gain[0]:.1f} dB, facing the user {gain[1]:.1f} dB")

# 4. How long each path lives along the road
drive = atlas.generate(sc, dict(scenario=dict(rx_set="road"), ofdm=dict(subcarriers=32)))
tracks = drive.path_tracks()
print(f"{len(tracks['length_m'])} path tracks, median {np.median(tracks['length_m']):.0f} m, longest {tracks['length_m'].max():.0f} m")
print("links with more than 1 % of their power later than 30 ns:", int(np.sum(drive.late_power(30e-9) > 0.01)), "of", drive.n_rx)

# 5. A new speed for the bus, without a new trace
before = np.abs(sc.link_arrays("bs", "road", fc)["doppler"]).max()
sc.set_object_velocities({"bus": (20, 0, 0)})
print(f"largest Doppler shift {before:.0f} Hz at 36 km/h, {np.abs(sc.link_arrays('bs', 'road', fc)['doppler']).max():.0f} Hz at 72 km/h")

# 6. Files of any supported ray tracer, without saying which one made them
interop.save_insite(sc, out / "insite")
print("these files come from:", interop.detect(out / "insite"))
print(interop.load(out / "insite", fc=fc))
print("table for a spreadsheet or a map tool:", ds.to_csv(out / "users.csv"))

# 7. The same data and the same noise for three decoders: they are only a few tenths of a dB apart,
# but this close to the limit that decides many blocks
carrier = L.Carrier(n_rb=24, scs_khz=30)
channel = L.SharedChannel(ports=(0,), rnti=17, n_id=42, dmrs=L.DMRSConfig(additional_position=1, cdm_groups_without_data=2))
grid = L.slot_grid(carrier, channel, cell_id=42)
qm, rate = mcs(4)                                              # QPSK, code rate 0.30
size, n_bits = grid.tbs(qm, rate), grid.n_data_re * qm
rng = np.random.default_rng(4)
rx = np.c_[rng.uniform(-110, 110, (400, 2)), np.full(400, 1.5)]     # the comparison draws its users first
rng.uniform(0, 2 * np.pi, int((pg.city_grid(3, 3, seed=2).inside(rx) < 0).sum()))
data = rng.integers(0, 2, (240, size), dtype=np.int8)
coded = sch_encode(data, rate, n_bits, qm, 1)
n0 = 10 ** (4.9 / 10)
llr = 4 / n0 * (1 - 2.0 * coded + np.sqrt(n0 / 2) * rng.standard_normal(coded.shape))     # BPSK over noise
decoders = dict(layered=dict(algorithm="bp"),                      # Propagon's default
                flooding=dict(algorithm="bp", schedule="flooding"),     # as in Sionna and MATLAB
                min_sum=dict(algorithm="nms", alpha=0.75))              # as in NeoRadium
ok = {name: sch_decode(llr, size, rate, qm, 1, max_iter=20, **kw).tb_ok for name, kw in decoders.items()}
print("block error rates:", {name: round(float(1 - v.mean()), 3) for name, v in ok.items()})
print("blocks that only the layered decoder receives:", int(np.sum(ok["layered"] & ~ok["flooding"] & ~ok["min_sum"])), "of", len(data))

# 8. The fingerprint of the coded bits: Sionna and MATLAB give the same one
print(hashlib.sha256(np.packbits(coded[:4].astype(np.uint8))).hexdigest())
