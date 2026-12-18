"""Propagon Link 1.3 (Link 2.0 module 3): link adaptation and HARQ.

1. The CQI table 1 of TS 38.214 with the AWGN SNR at which each entry reaches 10 % block
   errors on the CSI reference resource (shipped curves made with this package), against the
   BICM limit.
2. One AWGN curve simulated again, against the normal approximation.
3. A CSI report on CDL-C: rank, PMI bits, wideband CQI and the sub-band differential CQIs.
4. The closed loop on CDL-C with a 4-port gNB and a 2-antenna UE at 3, 30 and 60 km/h: CSI
   every 5 ms used 5 ms after the measurement, MCS from the CQI without the outer loop and
   with it at 10 % and 30 % first-transmission error targets, HARQ with incremental
   redundancy, against perfect CSI of every slot.
5. HARQ on TDL-C: block errors left after each transmission, chase combining against
   incremental redundancy, for a 64QAM rate-0.85 block.

Run: python examples/link/08_link_adaptation.py   (about 2 minutes)
"""
import numpy as np

import propagon.link as L
from propagon import AntennaArray
from propagon.cdl import CDL
from propagon.link import adaptation as A
from propagon.link import conformance as V

# 1. CQI table 1 and its AWGN thresholds
thr = A.cqi_thresholds("table1")
print("CQI table 1 (TS 38.214 Table 5.2.2.1-2), SNR for 10 % BLER on 52 PRBs:")
print("  CQI  Qm  rate x1024  efficiency  SNR (dB)  BICM limit (dB)")
for i, qm, R, eff in A.cqi_table("table1")[1:]:
    print(f"  {i:3d}  {qm:2d}  {float(R * 1024):9.1f}  {eff:10.4f}  {thr[i]:8.2f}  {float(A.bicm_mi_inverse(float(R), qm)):8.2f}")

# 2. one curve again, against the normal approximation
qm, R = L.mcs(15, "qam64")
t0 = A.awgn_threshold(qm, R)
snr = np.round(t0 + np.arange(-0.3, 0.31, 0.1), 2)
r = A.awgn_bler(qm, R, snr, n_tb=200, target_errors=100, rng=1)
na = A.normal_threshold(qm, R)
print(f"\nMCS 15 of qam64 (16QAM, rate {float(R * 1024):.0f}/1024), TBS {r['tbs']}, {r['C']} code blocks:")
for s, b in zip(snr, r["bler"]):
    print(f"  {s:6.2f} dB  simulated BLER {b:6.3f}")
print(f"  10 % at {A.crossing(r['snr_db'], r['bler']):.2f} dB (shipped curve {t0:.2f} dB); the normal approximation "
      f"reaches it at {na:.2f} dB and 1e-5 {A.normal_threshold(qm, R, 1e-5) - na:.2f} dB later")

# 3. a CSI report
car = L.Carrier(scs_khz=30, n_rb=24)
tx = AntennaArray(rows=1, cols=2, polarization="X", element="3gpp")       # 4 ports
rx = AntennaArray(rows=1, cols=1, polarization="X")                       # 2 antennas
perm = tuple(int(x) for x in L.port_order(tx))
csi = L.CSIConfig(codebook="type1", port_order=perm)
model = CDL.from_3gpp("C", delay_spread=300e-9)
ch = model.channel(3.5e9, tx_array=tx, rx_array=rx, rng=2)
H = A._prb_channel(ch, car, 0.0, np.arange(car.n_rb))[:, :, list(perm)]
H = H / np.sqrt(np.mean(np.abs(H) ** 2))
fb = A.csi_feedback(H, 10 ** (-15 / 10), csi, subband_size=4)
print(f"\nCSI report at 15 dB: rank {fb.rank}, PMI {fb.pmi.bits} bits, wideband CQI {fb.cqi} "
      f"(effective SINR {fb.effective_sinr_db:.1f} dB), sub-band CQI {fb.subband_cqi}, "
      f"2-bit offsets {fb.subband_codes}")

# 4. closed loop
n_slots, lead = 200, 10
times = np.arange(lead + n_slots + 1) * 1e-3 / 2 ** car.mu                 # one snapshot per slot
print("\nClosed loop, CDL-C 300 ns, 4 x 2, 24 PRBs, 15 dB, 200 slots:")
print("  speed     outer loop    Mbit/s  first-tx BLER  residual  mean MCS  rank")
for kmh in (3, 30, 60):
    ch = model.channel(3.5e9, tx_array=tx, rx_array=rx, rng=4, speed=kmh / 3.6, times=times)
    for name, olla in (("off", False), ("10 % target", A.OuterLoop(target=0.1)), ("30 % target", A.OuterLoop(target=0.3))):
        res = A.run_adaptive(car, ch, 15.0, n_slots, csi=csi, olla=olla, genie=olla is False, rng=5)
        print(f"  {kmh:3d} km/h  {name:12s}  {res.throughput_mbps:6.2f}  {res.bler_first:13.3f}  {res.residual_bler:8.3f}  "
              f"{res.mean_mcs:8.1f}  {res.mean_rank:4.2f}" + (f"   (perfect CSI of every slot: {res.genie_mbps:.2f})"
                                                               if res.genie_mbps else ""))

# 5. HARQ combining
pd = L.SharedChannel(link="downlink", start_symbol=2, n_symbols=12)
print("\nHARQ, 64QAM rate 0.85, TDL-C 300 ns 100 Hz, 1 x 2: block errors left after each transmission")
for name, rvs in (("chase", (0, 0, 0, 0)), ("incremental redundancy", (0, 2, 3, 1))):
    h = V.run_harq(L.Carrier(scs_khz=30, n_rb=12), pd, 6, 0.85, [10.0, 14.0], channel="TDLC300-100", n_rx=2,
                   n_tb=60, rv_sequence=rvs, estimator="perfect", rng=6)
    for s, b in zip(h.snr_db, h.bler_after):
        print(f"  {name:22s} {s:4.0f} dB: " + "  ".join(f"{x:5.2f}" for x in b))
