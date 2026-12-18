# Propagon Link

A link-level simulator for NR and 6G on Propagon channels. Powered by JuliaSpace LLC.

```python
import numpy as np
import propagon as pg
from propagon import link as L

c = L.Carrier(bandwidth_mhz=100, scs_khz=30)        # 273 RB, nfft 4096, 122.88 MHz
bits = L.random_bits(c.n_sc * 14 * 8, rng=1)
grid = L.modulate(bits, "256qam").reshape(1, c.n_sc, 14, order="F")   # (ports, subcarriers, symbols)
x = L.ofdm_modulate(grid, c, window=64)             # TS 38.211 5.3.1 + WOLA

ch = pg.cdl.TDL.from_3gpp("C", delay_spread=100e-9).channel(
    fc=3.5e9, speed=30, times=L.channel_times(c, 1, per_sample=2), rng=2)
y = L.apply_channel_time(x, ch, c.sample_rate, n0=L.snr_to_n0(30))
Y = L.ofdm_demodulate(y, c, 1)
H = L.frequency_channel(ch, c, 1)                   # perfect CSI per resource element
x_hat, var = L.equalize(Y, H, L.snr_to_n0(30), "mmse")
llr = L.demodulate(x_hat[0].ravel(order="F"), "256qam", var[0].ravel(order="F"))
print(L.ber(bits, llr < 0), L.ber_rayleigh("256qam", 30))

r = L.run_uncoded(c, "64qam", [10, 15, 20, 25])     # the same chain in one call
```

## Channel coding (module 2, Link 0.2)

```python
from propagon import link as L

qm, R = L.mcs(15, "qam64")                          # TS 38.214 Table 5.1.3.1-1: 16QAM, 616/1024
A = L.transport_block_size(qm, R, n_prb=51, n_symb=12, n_dmrs_prb=12)   # TS 38.214 5.1.3.2
G = 51 * 132 * qm                                   # coded bits that fit the allocation
tb = L.random_bits(A, rng=1)
f = L.sch_encode(tb, R, G, qm, rv=0)                # CRC, segmentation, LDPC, rate matching
n0 = L.snr_to_n0(9.0)
llr = L.demodulate(L.awgn(L.modulate(f, "16qam"), n0=n0, rng=2), "16qam", n0)
res = L.sch_decode(llr, A, R, qm, rv=0)             # res.tb_ok, res.bits, res.iterations
# a retransmission with rv=2 is combined by passing buffer=res.buffer

d = L.dci_encode(L.random_bits(40, rng=3), E=216, rnti=0x4601)        # polar, CRC24C + RNTI
llr = L.demodulate(L.awgn(L.modulate(d, "qpsk"), n0=n0, rng=4), "qpsk", n0)
bits, ok = L.dci_decode(llr, A=40, rnti=0x4601, list_size=8)          # CA-SCL
u = L.uci_encode(L.random_bits(100, rng=5), E=400)  # 1-11 bits: block codes; 12+: polar
r = L.run_coded(L.Carrier(bandwidth_mhz=20, scs_khz=30), 15, "qam64", [6, 8, 10],
                target_errors=10, n_blocks=100)      # BLER, Mbit/s; an SNR stops after 10 errors
```

- CRC: `crc_attach`, `crc_check`, `crc_parity` for CRC24A/B/C, CRC16, CRC11, CRC6.
- LDPC: `ldpc_segmentation`, `ldpc_encode` (both base graphs, all 51 lifting sizes),
  `ldpc_decode` (layered; `algorithm="bp"` exact sum-product, `"nms"`, `"oms"`, `"ms"`; early
  stopping per block), `ldpc_rate_match` / `ldpc_rate_recover` (k0 per redundancy version,
  limited buffer `ncb`, filler bits, bit interleaving, LLR combining).
- Polar: `polar_code` (N, information/frozen/PC sets, interleavers, puncturing / shortening /
  repetition), `polar_encode`, `polar_rate_match`, `polar_rate_recover`, `polar_decode`
  (CRC-aided SCL, any list size, min-sum or exact), `select_path`.
- Control: `dci_encode` / `dci_decode` (12-bit padding, 24-ones CRC24C, RNTI scrambling),
  `uci_encode` / `uci_decode` (CRC6/CRC11, two segments for long payloads, PC bits; repetition,
  simplex and (32, K) Reed-Muller codes with their placeholders for 1-11 bits).
- Shared channel: `mcs`, `mcs_table`, `transport_block_size`, `tbs_lbrm`, `base_graph`,
  `sch_layout`, `sch_encode`, `sch_decode`.
- References: `bi_awgn_capacity` and `bler_normal_approx` (finite-length normal approximation
  of Polyanskiy, Poor and Verdu) to judge any coded BLER curve.
- Link: `run_coded` simulates slots in batches and decodes all their code blocks together;
  `target_errors` ends an SNR point once it has that many block errors.
- Checks: CRCs equal long division and the catalogue check values; every lifting size of both
  base graphs gives codewords; the layered decoder equals a per-check reference; LDPC and
  CA-SCL BLER sit within 1.3 to 1.5 dB of the normal approximation and never beat it; SC
  decoding (list size 1) follows density evolution with the Gaussian approximation for
  punctured, shortened and repeated polar codes; the frozen-subtree shortcut of the list
  decoder equals bit-by-bit decoding; all 10,170 transport block sizes segment cleanly.

Decoding is vectorised over code blocks (and list paths); filler bits are known zeros. A code
block whose systematic bits were never observed (redundancy version 1 or 2 alone) counts as an
error even when its all-zero guess passes the zero-initialised CRC.

## Conventions
- Grids are `(ports, subcarriers, symbols)`; subcarrier k sits at `(k - N_sc/2) * scs`.
- FFTs are unitary: unit-energy resource elements and noise `n0` per time sample give
  Es/N0 = 1/n0 per resource element, whatever the oversampling.
- LLR = ln P(b=0)/P(b=1): positive means 0.
- A channel is any `propagon.Channel`. Take its snapshots at `channel_times(carrier, n_slots)`
  (one per symbol) or with `per_sample=k` for fast fading in the time domain.

## Sources
- 3GPP TS 38.211 V19.5.0 Clauses 4.2-4.4 (numerologies, frame structure), 5.1 (modulation
  mapper), 5.3.1 (OFDM baseband signal).
- 3GPP TS 38.104 V20.1.0 Tables 5.3.2-1..3 (transmission bandwidth configuration).
- 3GPP TS 38.212 V19.4.0 Clauses 5.1-5.5 (CRC, segmentation, polar, LDPC and small block
  codes, rate matching), 6.2-6.3.1 (UL-SCH, UCI on PUCCH), 7.2-7.3 (DL-SCH, DCI); tables in
  `propagon/link/data/ts38212_coding.json` (`tools/extract_38212_tables.py`).
- 3GPP TS 38.214 V19.5.0 Tables 5.1.3.1-1..4, 6.1.4.1-1..2 (MCS) and Clause 5.1.3.2 (TBS);
  `propagon/link/data/ts38214_mcs.json` (`tools/extract_38214_tables.py`).
- 3GPP TS 38.211 V19.5.0 Clauses 6.3.2.5.1 and 6.3.2.6.1 (scrambling of UCI placeholders).
- Y. Polyanskiy, H. V. Poor, S. Verdu, "Channel coding rate in the finite blocklength regime",
  IEEE Trans. Inf. Theory 56(5), 2010 (normal approximation).

See [link-changelog.md](link-changelog.md) for what each Link release added.
