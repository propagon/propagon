"""Propagon Link, module 3: reference signals and scrambling (TS 38.211 Clauses 5.2, 6.4.1, 7.4.1).

1. A PDSCH slot with two layers: DM-RS, PT-RS and a 4-port CSI-RS the data is rate-matched
   around, drawn as a map of one PRB, with the overhead and the TBS it leaves.
2. DM-RS ports of every configuration are orthogonal (CDM in frequency and time).
3. SRS frequency hopping over 10 slots, and the PAPR of low-PAPR (Zadoff-Chu) sequences next to
   Gold QPSK sequences on the same comb.
4. The coded link with reference-signal overhead and scrambling.

Powered by JuliaSpace LLC.
"""
import numpy as np

from propagon import link as L

c = L.Carrier(bandwidth_mhz=20, scs_khz=30)                       # 51 RB

# 1. a PDSCH slot
pdsch = L.SharedChannel(start_symbol=2, n_symbols=12, ports=(0, 1),
                        dmrs=L.DMRSConfig(config_type=1, additional_position=1),
                        ptrs=L.PTRSConfig(time_density=2, frequency_density=2), rnti=0x4601)
csi = L.csi_rs(c, L.CSIRSConfig(row=4, bitmap="001", l0=13, scrambling_id=1))
g = L.slot_grid(c, pdsch, slot=3, cell_id=1, reserved=csi.re)
kinds = g.kinds()
kinds[csi.re] = 6
mark = {0: ".", 1: "d", 2: "0", 3: "1", 4: "2", 5: "P", 6: "C"}
print("PRB 0 (rows: subcarrier 11..0, columns: symbol 0..13; d data, 0/1 DM-RS CDM group, P PT-RS, C CSI-RS)")
for k in range(11, -1, -1):
    print(f"  {k:2d} " + "".join(mark[int(x)] for x in kinds[k]))
alloc = c.n_rb * 12 * 12
print(f"DM-RS symbols {g.dmrs_symbols}, PT-RS symbols {g.ptrs_symbols}, N_DMRS^PRB = {g.n_dmrs_prb}, "
      f"beta_DMRS = {g.beta_dmrs:.3f}, beta_PTRS = {g.beta_ptrs:.3f}")
print(f"data REs {g.n_data_re} of {alloc} ({100 * (1 - g.n_data_re / alloc):.1f} % reference-signal overhead)")
qm, R = L.mcs(20)
print(f"TBS at MCS 20, 2 layers: {g.tbs(qm, R)} bits (no DM-RS overhead would give "
      f"{L.transport_block_size(qm, R, c.n_rb, n_symb=12, n_dmrs_prb=0, n_layers=2)})")

# 2. port orthogonality
for cfg, ports in ((L.DMRSConfig(length=2), range(8)), (L.DMRSConfig(config_type=2, length=2), range(12)),
                   (L.DMRSConfig(config_type=2, length=2, enhanced=True), range(24))):
    d = L.slot_grid(c, L.SharedChannel(ports=tuple(ports), dmrs=cfg)).dmrs.reshape(len(ports), -1)
    gram = np.abs(d @ d.conj().T)
    print(f"type {cfg.config_type}{' enhanced' if cfg.enhanced else ''}, {len(ports)} ports: largest cross-correlation "
          f"{np.max(gram - np.diag(np.diag(gram))) / gram[0, 0]:.1e}")

# 3. SRS hopping and PAPR
cfg = L.SRSConfig(c_srs=11, b_srs=2, b_hop=0, periodicity=1, hopping="groupHopping", sequence_id=7)
print("SRS start RB per slot:", [L.srs(c, cfg, slot=n).k0[0][0] // 12 for n in range(10)])
rng = np.random.default_rng(1)
papr = {"low-PAPR": [], "Gold QPSK": []}
for t in range(200):
    for name, values in papr.items():
        grid = np.zeros((1, c.n_sc, 14), complex)
        if name == "low-PAPR":
            grid[0, 0:480:2, 0] = L.low_papr_sequence(int(rng.integers(30)), 0, 240, 2 * np.pi * rng.integers(8) / 8)
        else:
            grid[0, 0:480:2, 0] = L.qpsk_sequence(int(rng.integers(2 ** 31)), 240)
        x = L.ofdm_modulate(grid, c)[0, c.cp_lengths(1)[0]:c.cp_lengths(1)[0] + c.nfft]
        values.append(10 * np.log10(np.max(np.abs(x) ** 2) / np.mean(np.abs(x) ** 2)))
for name, v in papr.items():
    print(f"  PAPR of a 240-subcarrier comb, {name}: median {np.median(v):.1f} dB, 99 % {np.percentile(v, 99):.1f} dB")

# 4. coded link with reference signals
for ch in (None, L.SharedChannel(start_symbol=2, ptrs=L.PTRSConfig())):
    r = L.run_coded(c, 15, "qam64", [8.0], pdsch=ch, n_blocks=20, rng=2)
    print(f"{'no reference signals' if ch is None else 'DM-RS + PT-RS, symbols 2-13'}: TBS {r.tbs}, "
          f"G {r.G}, BLER {r.bler[0]:.2f}, {r.throughput_mbps[0]:.1f} Mbit/s")
