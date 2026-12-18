"""Propagon Link 1.1 (Link 2.0 module 1): MIMO precoding with the TS 38.214 CSI codebooks.

A 16-port gNB panel (4 x 2 cross-polarised columns and rows, N1 = 4, N2 = 2) serves a UE with
two cross-polarised antennas over CDL-C (300 ns) at 3.5 GHz, 30 kHz SCS, 24 PRBs.

1. Codebook sizes: Type I single panel for every port layout of Table 5.2.2.2.1-2.
2. Spectral efficiency of each CSI scheme at its best rank, averaged over drops, and the PMI
   payload it costs: no precoding, Type I (wideband and per subband), Type II, enhanced
   Type II and the unquantised SVD precoder.
3. CSI ageing: the rate a PMI measured d slots before the data still gives at 60 km/h.
4. The coded link: 2 layers of 64QAM, BLER with each codebook (LMMSE estimation per PRG).
5. Eight layers on two codewords.

Run: python examples/link/06_precoding.py   (about 40 s)
"""
import numpy as np

import propagon.link as L
from propagon import AntennaArray
from propagon.cdl import CDL

car = L.Carrier(scs_khz=30, n_rb=24)
tx = AntennaArray(rows=2, cols=4, polarization="X", element="3gpp")
rx = AntennaArray(rows=1, cols=2, polarization="X")
cdl = CDL.from_3gpp("C", delay_spread=300e-9)
perm = tuple(L.port_order(tx).tolist())


def drop(rng, slots=1, speed_kmh=3.0, ue=rx):
    return cdl.channel(3.5e9, tx_array=tx, rx_array=ue, rng=rng, speed=speed_kmh / 3.6,
                       times=L.channel_times(car, slots))


def csi_samples(ch, start_time=0.0):
    H = L.frequency_channel(ch, car, 1, start_time=start_time)[0][6::12][:, :, list(perm)]
    return H


# 1. Type I codebook sizes
print("Type I single-panel codebook (precoders per rank, codebookMode 1):")
for P in (4, 8, 16, 32):
    for q in L.precoding.panels(P):
        sizes = [L.type1_codebook(q, v).size for v in range(1, min(8, P) + 1)]
        print(f"  {P:2d} ports (N1, N2) = ({q.n1}, {q.n2}): {sizes}")

# 2. spectral efficiency at the best rank and PMI payload, 20 dB
schemes = {
    "no precoding": L.CSIConfig(codebook="identity"),
    "Type I wideband": L.CSIConfig(codebook="type1"),
    "Type I subband": L.CSIConfig(codebook="type1", subband_size=4),
    "Type II": L.CSIConfig(codebook="type2", subband_size=4),
    "enhanced Type II": L.CSIConfig(codebook="etype2", subband_size=4),
    "SVD (per PRG)": L.CSIConfig(codebook="svd"),
}
rng = np.random.default_rng(1)
drops = [drop(rng) for _ in range(6)]
n0 = 10 ** (-20 / 10)
print("\nCDL-C 300 ns, 16 ports, 2 UE antennas, SNR 20 dB (bit/s/Hz, rank, PMI bits):")
svd = None
for name, cfg in schemes.items():
    se, rk, bits = [], [], []
    for ch in drops:
        H = csi_samples(ch)
        H = H / np.sqrt(np.mean(np.abs(H) ** 2))
        rr = L.select_rank(H, n0, cfg)
        se.append(rr.report.rate / H.shape[0])
        rk.append(rr.rank)
        bits.append(rr.report.bits)
    if name.startswith("SVD"):
        svd = np.mean(se)
    print(f"  {name:17s} {np.mean(se):5.2f}  rank {np.mean(rk):.1f}  {np.mean(bits):6.1f} bits")
print(f"  (SVD = {svd:.2f} bit/s/Hz is the unquantised reference)")

# 3. CSI ageing at 60 km/h
print("\nCSI ageing at 60 km/h, 2 layers, 20 dB (bit/s/Hz with a PMI measured d slots earlier):")
for name in ("Type I subband", "enhanced Type II", "SVD (per PRG)"):
    row = []
    for d in (0, 2, 4, 8, 16):
        x = []
        for k in range(4):
            ch = drop(np.random.default_rng(100 + k), slots=d + 1, speed_kmh=60)
            cfg = schemes[name]
            H0, Hd = csi_samples(ch), csi_samples(ch, d * 0.5e-3)
            g = np.sqrt(np.mean(np.abs(Hd) ** 2))
            rep = L.csi_report(H0 / g, n0, 2, cfg)
            x.append(L.rate(Hd / g, rep.per_prb(), n0).mean())
        row.append(np.mean(x))
    print(f"  {name:17s}", "  ".join(f"d={d}: {v:5.2f}" for d, v in zip((0, 2, 4, 8, 16), row)))

# 4. coded link, 2 layers 64QAM (MCS 24), LMMSE estimation (per PRG when the precoder changes)
pdsch = L.SharedChannel(ports=(0, 1), start_symbol=2)
snr = [4, 6, 8, 10]
print("\nCoded link, 2 layers, MCS 24 (64QAM, R 0.84), LMMSE estimation; BLER at", snr, "dB:")
for name in ("Type I wideband", "Type I subband", "Type II", "enhanced Type II", "SVD (per PRG)"):
    cfg = L.CSIConfig(**{**schemes[name].__dict__, "port_order": perm})
    r = L.run_coded(car, 24, "qam64", snr, channel_factory=drop, n_blocks=40, pdsch=pdsch, rng=3,
                    estimator="lmmse", csi=cfg)
    print(f"  {name:17s} BLER {np.round(r.bler, 2).tolist()}  PMI {r.pmi_bits:.0f} bits, "
          f"PRG {cfg.bundling() or 'wideband'}, channel-estimate NMSE {10 * np.log10(r.nmse[1]):.1f} dB at {snr[1]} dB")

# 5. eight layers, two codewords, UE with 8 antennas
ue8 = AntennaArray(rows=2, cols=2, polarization="X")
pdsch8 = L.SharedChannel(ports=tuple(range(8)), start_symbol=2, dmrs=L.DMRSConfig(length=2))
r = L.run_coded(car, 9, "qam64", [24, 28, 32], channel_factory=lambda g: drop(g, ue=ue8), n_blocks=10, pdsch=pdsch8,
                rng=4, estimator="lmmse", csi=L.CSIConfig(codebook="svd", port_order=perm))
print(f"\n8 layers (codewords of {L.slot_grid(car, pdsch8).codeword_layers} layers, TBS {r.tbs_codewords}), SVD "
      f"precoding: BLER per codeword {[np.round(b, 2).tolist() for b in r.bler_codewords]} at {r.snr_db.tolist()} dB, "
      f"{r.throughput_mbps.max():.0f} Mbit/s at best")
