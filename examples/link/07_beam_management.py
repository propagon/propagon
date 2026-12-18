"""Propagon Link 1.2 (Link 2.0 module 2): beam management.

1. SS/PBCH block positions of TS 38.213 4.1 and how long one sweep of every block takes.
2. Cell search on one received SS/PBCH block, then detection rates against SNR (AWGN with one
   antenna, TDL-C 300 ns with two antennas and a frequency offset up to 0.3 subcarriers).
3. Beam management at 28 GHz: an 8 x 8 gNB panel and a 1 x 4 UE over CDL-C (angles moved
   into the sector per drop). P1 sweeps 16 wide SSB beams (4 x 4 sub-array) with every UE beam,
   P2 refines with 8 narrow CSI-RS beams, P3 refines the UE beam; against an exhaustive search
   of 256 narrow beams x 8 UE beams and the digital optimum. The L1-RSRP report of one drop.
4. Hybrid beamforming: spectral efficiency of fully digital SVD, OMP with 4 RF chains, beams
   picked by a sweep, a sub-connected array, and 2-bit phase shifters (2 streams, 2 x 4 UE).
5. Near-field focusing with a 256-element array at 28 GHz (Rayleigh distance 348 m):
   far-field beam, focused beam and the polar-domain codebook against distance.

Run: python examples/link/07_beam_management.py   (about 30 s)
"""
import numpy as np

import propagon.link as L
from propagon import AntennaArray, xlmimo
from propagon.cdl import CDL, TDL
from propagon.link import beams as B

rng = np.random.default_rng(1)

# 1. candidate positions
print("Candidate SS/PBCH blocks per half frame (TS 38.213 4.1):")
for case, fc in (("A", 2.0), ("A", 3.5), ("B", 3.5), ("C", 3.5), ("D", 28.0), ("E", 28.0), ("F", 60.0), ("G", 66.0)):
    t = L.ssb_times(case, fc)
    scs = L.ssb.ssb_cases()[case]["scs_khz"]
    print(f"  Case {case} ({scs:3d} kHz) at {fc:4.1f} GHz: L_max = {t.size:2d}, blocks start "
          f"{t[0] * 1e3:.3f} to {t[-1] * 1e3:.3f} ms")
t64 = L.ssb_times("D", 28.0)
print(f"  Case D, 16 SSB beams x 8 UE beams at the 20 ms SSB period: {7 * 20 + t64[15] * 1e3:.1f} ms")

# 2. cell search
mib = L.mib_encode(sfn=517, k_ssb=6, coreset_zero=4, search_space_zero=2)
bits = L.pbch_encode(mib, 901, 517, 1, l_max=8, i_ssb=5)
x, car, k0 = L.ssb_waveform(901, scs_khz=30, i_ssb=5, pbch_bits=bits)
ch = TDL.from_3gpp("C", 300e-9).channel(3.5e9, n_rx=2, n_tx=1, rng=2)
y = L.apply_channel_time(x[None], ch, car.sample_rate)
y = np.concatenate([np.zeros((2, 150)), y], axis=1) * np.exp(2j * np.pi * 7e3 * np.arange(y.shape[1] + 150) / car.sample_rate)
y = L.awgn(y, 0.0, rng=3)
res = L.cell_search(y, car, k0)
print(f"\nCell search at 0 dB (TDL-C, 2 rx, 7 kHz offset): cell {res.n_id_cell}, block {res.ssb_index}, "
      f"offset {res.cfo_hz / 1e3:.1f} kHz, CRC {bool(res.pbch.crc_ok)}, MIB {res.pbch.mib()}")
snr = (-12, -9, -6, -3, 0, 3)
a = L.run_cell_search(snr, trials=100, rng=4)
b = L.run_cell_search(snr, trials=100, channel=TDL.from_3gpp("C", 300e-9), n_rx=2, cfo=0.3, rng=5)
print("SNR (dB)              " + " ".join(f"{s:6d}" for s in snr))
for name, st in (("AWGN, 1 rx", a), ("TDL-C 300 ns, 2 rx", b)):
    print(f"{name:20s}  cell ID " + " ".join(f"{v:6.2f}" for v in st.cell_id))
    print(f"{'':20s}  all     " + " ".join(f"{v:6.2f}" for v in st.success))

# 3. beam management
fc = 28e9
gnb = AntennaArray(rows=8, cols=8, polarization="V", element="3gpp")
ue = AntennaArray(rows=1, cols=4, polarization="V")
ssb = L.grid_beams(gnb, fc, 8, 2, (-60, 60), (90, 120), active=(4, 4), name="SSB")
narrow = L.grid_beams(gnb, fc, 32, 8, (-60, 60), (80, 130), name="CSI-RS")
ueb = L.grid_beams(ue, fc, 8, 1, (-90, 90), name="UE")
g = []
for d in range(50):
    m = CDL.from_3gpp("C", 100e-9).scale_angles(mean_aod=float(rng.uniform(-50, 50)), mean_zod=float(rng.uniform(95, 110)),
                                                 mean_aoa=float(rng.uniform(-60, 60)), mean_zoa=90.0)
    r = L.beam_management(m.channel(fc, tx_array=gnb, rx_array=ue, rng=rng), ssb, narrow, ueb, snr_db=-10.0, rng=rng)
    g.append([r.gain_db[k] for k in ("p1", "p2", "p3", "exhaustive", "optimum")])
g = np.array(g)
print("\nBeam management, CDL-C 100 ns at 28 GHz, -10 dB per antenna pair, 50 drops (mean gain, dB):")
for i, k in enumerate(("P1 (16 SSB beams x 8 UE beams)", "P1 + P2 (8 CSI-RS beams)", "P1 + P2 + P3 (8 UE beams)",
                       "exhaustive (256 x 8 beams)", "digital optimum")):
    print(f"  {k:34s} {g[:, i].mean():5.1f}   loss to exhaustive {np.mean(g[:, 3] - g[:, i]):4.1f}")
print(f"  resources: P1 {r.resources['p1']}, P2 {r.resources['p2']}, P3 {r.resources['p3']}, "
      f"exhaustive {r.resources['exhaustive']}")
rep = r.report
print(f"  last drop CRI report: resources {rep.indices.tolist()}, RSRP_{rep.rsrp_code}, "
      f"DIFFRSRP {rep.diff_codes.tolist()} -> {np.round(rep.rsrp_dbm, 1).tolist()} dBm, {rep.bits} bits")

# 4. hybrid beamforming
ue2 = AntennaArray(rows=2, cols=4, polarization="V")
dt = L.grid_beams(gnb, fc, 32, 8, (-60, 60), (80, 130))
dr = L.grid_beams(ue2, fc, 16, 4, (-90, 90), (45, 135))
snr = np.array([-30, -20, -10, 0])
acc = {}
for d in range(10):
    m = CDL.from_3gpp("C", 100e-9).scale_angles(mean_aod=float(rng.uniform(-50, 50)), mean_zod=100.0,
                                                 mean_aoa=float(rng.uniform(-60, 60)), mean_zoa=90.0)
    H = B.channel_freq(m.channel(fc, tx_array=gnb, rx_array=ue2, rng=rng), (np.arange(64) - 32) * 360e3)[0]
    H = H / np.sqrt(np.mean(np.abs(H) ** 2))
    F, W = L.svd_beamforming(H, 2)
    acc.setdefault("fully digital (64 x 8 RF chains)", []).append(L.spectral_efficiency(H, F, W, snr))
    for name, kw in (("OMP, 4 RF chains", {"method": "omp"}), ("OMP, 4 RF, 2-bit phases", {"method": "omp", "phase_bits": 2}),
                     ("best beams, 2 RF chains", {"method": "beams"}), ("sub-connected, 4 RF", {"method": "subarray"})):
        h = L.hybrid_precoding(H, 2, 2 if kw["method"] == "beams" else 4, dt, dr, **kw)
        acc.setdefault(name, []).append(L.spectral_efficiency(H, h.F, h.W, snr))
print("\nHybrid beamforming, 2 streams, bit/s/Hz at SNR " + " ".join(f"{s:5d}" for s in snr) + " dB")
for k, v in acc.items():
    print(f"  {k:34s} " + " ".join(f"{x:5.1f}" for x in np.mean(v, axis=0)))

# 5. near field
N = 256
pos = B.ula_positions(N, fc)
dR = xlmimo.rayleigh_distance(AntennaArray(rows=1, cols=N, fc=fc))
st, rr = L.polar_codebook(N, fc, rho_min=2.0, oversample=2)
A = np.conj(L.spherical_response(pos, fc, B.polar_points(st, rr))) / np.sqrt(N)
far = A[np.isinf(rr)]
print(f"\nNear field: {N}-element array at 28 GHz, aperture {pos[-1, 1] - pos[0, 1]:.2f} m, Rayleigh distance "
      f"{dR:.0f} m; polar codebook {st.size} beams ({far.shape[0]} far-field)")
print("  distance (m)   far-field beam   best DFT beam   best polar beam   (dB vs perfect focus, 20 deg)")
for dist in (4, 12, 40, 150, 500, 2000):
    xpt = dist * np.array([np.cos(np.deg2rad(20)), np.sin(np.deg2rad(20)), 0.0])
    a = L.spherical_response(pos, fc, xpt)
    ff = np.abs(np.conj(L.spherical_response(pos, fc, xpt / dist * 1e9)) @ a) ** 2 / N ** 2
    print(f"  {dist:12d}   {10 * np.log10(ff):14.1f}   {10 * np.log10(np.max(np.abs(far @ a) ** 2) / N):13.1f}"
          f"   {10 * np.log10(np.max(np.abs(A @ a) ** 2) / N):15.1f}")
