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
block with systematic bits that no channel information reaches (redundancy version 1 or 2
alone) counts as an error even when its all-zero guess passes the zero-initialised CRC; which
bits those are comes from erasure decoding (`ldpc_observable`), not from an exact zero in the
decoder's output, which saturated messages can also produce at high SNR (fixed in Link 1.4).

## Reference signals and scrambling (module 3, Link 0.3)

```python
import numpy as np
from propagon import link as L

c = L.Carrier(bandwidth_mhz=20, scs_khz=30)         # 51 RB
pdsch = L.SharedChannel(start_symbol=2, n_symbols=12, ports=(0, 1),
                        dmrs=L.DMRSConfig(config_type=1, additional_position=1),
                        ptrs=L.PTRSConfig(time_density=1, frequency_density=2), rnti=0x4601)
csi = L.csi_rs(c, L.CSIRSConfig(row=4, bitmap="001", l0=13))        # 4 ports, fd-CDM2
g = L.slot_grid(c, pdsch, slot=3, cell_id=1, reserved=csi.re)      # PDSCH avoids the CSI-RS
print(g.dmrs_symbols, g.ptrs_symbols, g.n_dmrs_prb, g.n_data_re)   # [2, 11] [3, ..., 13] 24 ...
tbs = g.tbs(*L.mcs(15))                             # TS 38.214 5.1.3.2 with N_DMRS^PRB = 24
bits = L.scramble(L.random_bits(2 * g.n_data_re * 4), g.scrambling_cinit)
grid = g.map(L.modulate(bits, "16qam").reshape(2, -1))   # (layers, subcarriers, symbols)
data = g.extract(grid)                              # back to (layers, data REs), k first then l

s = L.srs(c, L.SRSConfig(n_ports=2, comb=4, c_srs=12, b_srs=1, b_hop=0, periodicity=5),
          slot=5)                                   # low-PAPR sequences, cyclic shifts, hopping
r = L.run_coded(c, 15, "qam64", [8, 10], pdsch=L.SharedChannel(start_symbol=2), n_blocks=20)
```

- Sequences: `gold_sequence` (TS 38.211 5.2.1, any number of c_init at once; blocks of
  28 x 2^k bits per step from the squared characteristic polynomial), `qpsk_sequence`,
  `low_papr_base` / `low_papr_sequence` (5.2.2: Zadoff-Chu for 36 and more subcarriers, the
  length-30 formula, Tables 5.2.2.2-1..4 below).
- Scrambling: `scrambling_cinit` (n_RNTI 2^15 + q 2^14 + n_ID; the msgA PUSCH form),
  `scramble` for bits, `descramble` for LLRs.
- DM-RS: `DMRSConfig` (types 1 and 2, basic or enhanced multiplexing, single or double
  symbol, dmrs-AdditionalPosition, dmrs-TypeA-Position, scramblingID0/1, n_SCID, per-CDM-group
  scrambling), `dmrs_positions` (Tables 7.4.1.1.2-3/-4 and 6.4.1.1.3-3/-4 with their rules),
  `dmrs_cinit`, `dmrs_parameters`, `supported_ports`. PDSCH ports are 1000 + p, PUSCH ports p;
  the uplink keeps the first symbol's c_init over a double-symbol pair, as 6.4.1.1.1.1 says.
- PT-RS (PDSCH): `PTRSConfig`, `ptrs_symbols` (the five-step time algorithm of 7.4.1.2.2),
  `ptrs_density` (TS 38.214 Tables 5.1.6.3-1/-2 and the defaults without thresholds); the
  frequency offsets come from Table 7.4.1.2.2-1 and k_ref^RB from the RNTI.
- Slot: `SharedChannel` + `slot_grid` give DM-RS and PT-RS values with their power ratios
  (TS 38.214 Tables 4.1-1, 4.1-2, 4.1-2A, 6.2.2-1), the data REs, N_DMRS^PRB (CDM groups
  without data included; DCI 1_0 / 0_0 default), `tbs()`, `map()` / `extract()` in the order
  of 7.3.1.5, the scrambling c_init and `kinds()` for plots. A PDSCH carries up to 8 layers
  and a PUSCH up to 4; from 5 layers the PDSCH has two codewords (`codeword_layers`, Table
  7.3.1.3-1: 2 + 3, 3 + 3, 3 + 4, 4 + 4 layers), each with its own TBS: `tbs(Qm, R, codeword=q)`.
- CSI-RS: `CSIRSConfig` / `csi_rs` for rows 1 to 18 of Table 7.4.1.5.3-1 (densities 3, 1,
  0.5 even or odd PRBs; noCDM, FD-CDM2, CDM4, CDM8; NZP and ZP; ports 3000 + p').
- SRS: `SRSConfig` / `srs` with 1, 2, 4 or 8 ports, combs 2, 4 and 8, cyclic shifts,
  Table 6.4.1.4.3-1 bandwidths, frequency hopping (n_b, F_b), group or sequence hopping,
  repetition, periodic or aperiodic.
- Link: `run_coded(pdsch=SharedChannel(...))` puts the DM-RS and PT-RS in every slot, takes
  the TBS from N_DMRS^PRB and scrambles the codeword (the receivers of module 4 estimate the
  channel from these pilots).
- Checks: the Gold sequence equals the bit-by-bit recursion; ports of every DM-RS
  configuration are orthogonal over each pair of RBs; values follow c_init for both n_SCID
  scrambling rules; position tables, N_DMRS^PRB and power ratios match the specification
  examples; PT-RS time indices follow the five steps; every CSI-RS row puts N x density REs in
  each PRB with orthogonal ports; SRS ports on one comb are orthogonal through their cyclic
  shifts and frequency hopping visits every sub-band once per period.

## Receivers (module 4, Link 0.4)

```python
import numpy as np
from propagon import cdl
from propagon import link as L
from propagon.link import channel as C

c = L.Carrier(bandwidth_mhz=20, scs_khz=30)
pdsch = L.SharedChannel(ports=(0, 1), start_symbol=2)      # 2 layers on DM-RS ports 1000, 1001
g = L.slot_grid(c, pdsch)
tdl = cdl.TDL.from_3gpp("C", delay_spread=300e-9)
ch = tdl.channel(fc=3.5e9, speed=30 / 3.6, times=C.channel_times(c), n_rx=4, n_tx=2, rng=1)
H = C.frequency_channel(ch, c) / np.sqrt(2)                # layer j on antenna j, power split
bits = L.random_bits(2 * g.n_data_re * 4)
y = C.apply_channel_freq(g.map(L.layer_map(L.modulate(bits, "16qam"), 2)), H, n0=0.05, rng=2)

est = L.estimate_channel(y, g, method="lmmse")             # noise variance estimated too
print(est.n0, est.nmse(H))                                 # about 0.049 and -18 dB
llr = L.detect(g.extract(y).T, g.extract_channel(est.H), est.n0, "16qam", "kbest", k=8)
ber = np.mean((llr.reshape(-1) < 0) != bits)               # layer order of TS 38.211 7.3.1.3

r = L.run_coded(c, 11, "qam64", [6, 8], channel_factory=lambda rng: tdl.channel(
        fc=3.5e9, speed=30 / 3.6, times=C.channel_times(c), n_rx=2, n_tx=2, rng=rng),
    pdsch=pdsch, estimator="lmmse", detector="mmse", n_blocks=20)
e = L.run_estimation(c, pdsch, [0, 10, 20], channel=ch, n_drops=2)   # NMSE of LS and LMMSE
```

- Channel estimation (`estimate_channel`): least squares on each CDM block, the REs one
  cover code spans (k' pairs or quadruples, and both l' of a double-symbol DM-RS), which
  separates the ports of a CDM group exactly when the channel is constant over the block;
  then over frequency either linear interpolation (`"ls"`) or an LMMSE (Wiener) filter
  (`"lmmse"`) windowed per resource block, whose frequency correlation comes from the delay
  profile measured in the same slot (`delay_profile`: Hann-windowed IDFT of the block
  estimates, minus the noise per tap) or from a given exponential or uniform profile; then
  linear interpolation or averaging between DM-RS occasions. `ChannelEstimate` holds the
  estimate, the noise variance, the expected error variance per layer and the block estimates.
- Noise (`estimate_noise`): DM-RS REs of CDM groups without data that carry no layer
  (empty in a single-user simulation); else the delay-domain taps of the block estimates
  beyond the cyclic prefix; else block residuals or second differences.
- Detection (`detect`): ZF and MMSE with the post-equalisation variance, K-best sphere
  decoding (QR with columns sorted by norm, `k` survivors per layer and every extension at
  the last one) and exhaustive max-log ML, all returning LLRs per layer and bit. K-best with
  `k >= M^(layers-1)` equals ML. `layer_map` / `layer_demap` follow TS 38.211 Table 7.3.1.3-1.
- Link: `run_coded(pdsch=..., estimator="perfect" | "ls" | "lmmse", detector="zf" | "mmse" |
  "kbest" | "ml")` carries one codeword on up to 4 layers (layer j on transmit antenna j, or a
  given precoder; DM-RS precoded with the data) and reports the NMSE of the estimates and the
  estimated / true noise ratio per SNR. The detector adds the estimate's expected error variance
  to the noise. Each slot draws its transport block, channel and noise from its own random
  stream (the noise scaled to each SNR), so runs with the same `rng` compare estimators and
  detectors on the same slots. `run_estimation` measures LS and LMMSE accuracy without decoding.
- Checks: block LS separates the ports of every DM-RS configuration exactly (types 1 and 2,
  basic and enhanced, single and double symbol); LS error equals n0 / (beta^2 N_block) after
  interpolation; LMMSE gains over 2.5 dB on TDL-A and TDL-C; the noise estimate is within 15 %
  with and without empty CDM groups; the measured delay profile finds two known paths; ML
  equals brute-force max-log and the single-layer demapper; K-best without pruning equals ML;
  BER ranks ML <= K-best < MMSE < ZF; coded BLER ranks perfect < LMMSE < LS.
- Known limit: ports that share a CDM group leak into each other when the channel changes
  across the cover code (an NMSE floor near -22 dB for two layers on TDL-C 300 ns at 30 kHz).

## Validation (module 5, Link 1.0)

```python
from propagon import link as L
from propagon.link import conformance as V

reqs = L.pusch_requirements("8.2.1.2-1", n_tx=1, n_rx=2)   # rows of TS 38.104 Table 8.2.1.2-1
r = reqs[0]
print(r.label, r.snr_db)          # 1Tx 2Rx TDLB100-400, QPSK 193/1024, type A, 5 MHz 15 kHz  -2.3
print(V.check_frc(r.frc))         # (spec, Propagon) for the TBS, CRCs, code blocks, bits per slot
v = L.validate(r, n_tb=150, rng=1)                          # HARQ throughput around the requirement
print(v.simulated_snr_db, v.margin_db, v.passed)            # SNR at 70 %, requirement minus it

car, pusch = V.pusch_slot(r)                                # the slot of Table 8.2.1.1-1
t = L.run_harq(car, pusch, r.frc.qm, r.frc.rate, [-8, -7, -6], channel="TDLB100-400", n_rx=2,
               estimator="perfect", n_tb=100, rng=1)        # any receiver, any SNR grid
print(t.throughput, t.bler_first, t.snr_at(0.7))
```

Link 1.0 is checked against the published PUSCH performance requirements of TS 38.104
(clause 8.2.1): for each fixed reference channel (FRC) of Annex A on a fading channel of
Annex G, a base station must reach 70 % (in Tables 8.2.1.2-15 to -18, 30 %) of the maximum
throughput at the SNR the table gives. 3GPP agreed these SNRs from many companies' link-level
simulations with an implementation margin on top, so a complete, good receiver chain must
reach the throughput at a lower SNR; a missing piece or an error anywhere in the chain
(TBS, CRC, segmentation, LDPC, rate matching and HARQ, scrambling, DM-RS, layer mapping,
OFDM, estimation, detection) shows up as a missed requirement.

- Tables: `pusch_requirements` reads all 348 rows of Tables 8.2.1.2-1 to -20 and `frc` the
  101 FR1 PUSCH FRCs with transform precoding disabled of Annex A (24 tables, A.3-2 to
  A.14-1), extracted from the 3GPP Word file by
  `tools/extract_38104_pusch_tables.py` into `propagon/link/data/ts38104_pusch.json`.
  `check_frc` recomputes each FRC with Propagon Link (TBS of TS 38.214 6.1.4.2, TB CRC, code
  blocks, K', coded bits and REs per slot): all 101 match. The only difference is the bits per
  slot of G-FR1-A4-15, whose Note 4 mutes half of one symbol, which `pusch_slot` does not model.
- Test setup (Table 8.2.1.1-1, `pusch_slot`): transform precoding off, 14 symbols from
  symbol 0 (2 symbols for the type B FRCs of Table A.3B-1), DM-RS type 1, single symbol, the
  FRC's additional position (l0 = 2 and l = 11 for mapping type A, l0 = 0 and l = 10 for
  type B), two CDM groups without data (PUSCH to DM-RS EPRE -3 dB), ports 0 to layers - 1
  with TPMI 0 (one transmit antenna per layer), N_ID^0 = 0, n_SCID = 0, the whole bandwidth.
- HARQ (`run_harq`): incremental redundancy with RV 0, 2, 3, 1 and at most 4 transmissions;
  the soft buffer keeps the LLRs of all transmissions of a TB. Throughput is the TBs decoded
  per transmission sent, as a fraction of one TB per slot. TS 38.104 does not fix the HARQ
  round trip; Propagon sends transmission k at k x 8 slots (`rtt_slots`), so a retransmission
  sees the channel as far as its Doppler has moved it.
- Channels (Annex G, `conformance_channel`): TDLA30-10, TDLB100-400 and TDLC300-100, the
  12-tap delay profiles of Tables G.2.1.1-2 to -4 with a classical Doppler spectrum and the
  maximum Doppler of Table G.2.2-1; "Low" correlation means independent antennas. Each TB has
  its own channel realisation. The SNR is per receive antenna, Es/N0 per resource element with
  unit average channel gain.
- Receiver: LMMSE channel estimation from the DM-RS with the delay profile measured in the
  slot; the noise variance from the empty DM-RS CDM group (one or two layers) or from the
  delay taps beyond the cyclic prefix (three or four layers, both groups in use); MMSE
  detection with the estimation error added to the noise; layered sum-product LDPC decoding
  (at most 20 iterations).
- Search (`validate`): a coarse pass with a quarter of the TBs (at least 20) at 1 dB steps
  from 7 dB below the requirement, then all TBs at 0.5 dB steps around the crossing and at the
  required SNR, every pass on the same TBs, channels and noise (common random numbers). The
  crossing is interpolated linearly; `passed` means the throughput at the required SNR reaches
  the fraction.
- Report (`examples/link/05_validation.py --full`, `docs/link-validation.json`): every row of
  Tables 8.2.1.2-1, -4, -8 and -15 to -18, 94 requirements (1 to 4 layers, 2, 4 and 8 receive
  antennas, the three channels, QPSK to 256QAM, 15 and 30 kHz, mapping types A and B) with
  150 TBs per SNR: **all 94 met, with 1.7 to 4.2 dB margin (median 3.3 dB)**. The smallest
  margins are on TDLA30-10 with 64QAM and 256QAM (1.7 to 3.4 dB), the largest on TDLB100-400
  with QPSK (3.2 to 4.2 dB). The other tables repeat these cases at larger bandwidths (run them
  with `--tables`). The report takes about 35 minutes with 4 processes.
- Spec quirks the extractor records: Table 8.2.1.2-20 (15 kHz) names 30 kHz FRCs in 6 rows
  (`frc_mismatch`, refused by `validate`); G-FR1-A4-22 to A4-24 and G-FR1-A5-17 and A5-18 are
  defined twice with different layers (`frc(name, table=)`); Table A.9-1 writes its code rate
  as 682/1024 and its title 682.5/1024 (both give the same TBS, and the rate only picks the
  base graph); footnotes inside cells such as "12 (Note 4)" are kept in `FRC.notes`.
- Checks: 6 tests (table sizes and known rows, all 101 FRCs, delay spreads within 1 % and the
  Doppler autocorrelation against J0, HARQ throughput monotone and reproducible, one
  requirement met in a short run).

## MIMO precoding (Link 2.0 module 1, Link 1.1)

```python
import numpy as np
from propagon import AntennaArray
from propagon import link as L
from propagon.cdl import CDL

car = L.Carrier(scs_khz=30, n_rb=24)
tx = AntennaArray(rows=2, cols=4, polarization="X", element="3gpp")   # N1 = 4, N2 = 2: 16 ports
rx = AntennaArray(rows=1, cols=2, polarization="X")                   # 4 UE antennas
perm = L.port_order(tx)                     # channel antenna of CSI-RS port 3000 + n
ch = CDL.from_3gpp("C", delay_spread=300e-9).channel(3.5e9, tx_array=tx, rx_array=rx, rng=1)
H = L.frequency_channel(ch, car, 1)[0][6::12][:, :, perm]               # one sample per PRB

cb = L.type1_codebook(16, 2)                # 1024 Type I precoders, W (1024, 16, 2), i1, i2
rep = L.select_type1(H, 0.01, 2, units=L.subbands(24, 4))    # wideband i1, i2 per subband
print(rep.i1, rep.i2, rep.bits, rep.rate)
cfg = L.CSIConfig(codebook="etype2", subband_size=4, param_combination=6)
rr = L.select_rank(H, 0.01, cfg)             # PMI for every rank, keep the best
print(rr.rank, rr.rates, rr.report.bits)
W = rr.report.per_prb()                     # (24, 16, rank) precoder of each PRB

pdsch = L.SharedChannel(ports=(0, 1), start_symbol=2)
res = L.run_coded(car, 24, "qam64", [4, 6, 8], pdsch=pdsch, estimator="lmmse", rng=3,
                  channel_factory=lambda g: CDL.from_3gpp("C", delay_spread=300e-9).channel(
                      3.5e9, tx_array=tx, rx_array=rx, rng=g, times=L.channel_times(car, 1)),
                  csi=L.CSIConfig(codebook="type2", subband_size=4, port_order=tuple(perm)))
print(res.bler, res.pmi_bits)
```

Link 1.1 adds the CSI codebooks of TS 38.214 5.2.2.2 and a link in which the gNB precodes
with the PMI the UE reports.

- Ports and layouts: CSI-RS port 3000 + n is index n; the first P/2 ports are one
  polarisation and port n1 N2 + n2 of a polarisation sits at column n1 and row n2.
  `port_order(array)` maps them onto a cross-polarised `AntennaArray` (N1 = columns, N2 =
  rows). The (N1, N2) / (O1, O2) layouts of Table 5.2.2.2.1-2, the subband sizes of Table
  5.2.1.4-2 and the enhanced Type II tables 5.2.2.2.5-1 to -3 are extracted from the 3GPP
  Word file by `tools/extract_38214_csi_tables.py` (the amplitudes are evaluated from the
  equations in the cells and checked against their closed forms; the combinatorial tables
  5.2.2.2.3-1 and 5.2.2.2.5-4 are checked against binomial coefficients). `csi_report` warns
  when a subband size is not one Table 5.2.1.4-2 allows for the band, and still computes it.
- Type I single panel (5.2.2.2.1): `type1_precoder` builds any entry of Tables 5.2.2.2.1-1
  and -5 to -12 (2 to 32 ports, 1 to 8 layers, codebookMode 1 and 2, the (k1, k2) offsets of
  Tables 5.2.2.2.1-3 and -4, the half-array beams with theta_p co-phasing for 3 and 4 layers
  on 16 or more ports); `type1_codebook` lists all of them (78,892 precoders over all
  layouts and ranks, each of unit power with orthogonal layers). These tables are equation
  pictures in the Word file: they were rendered and read, and are written out in
  `precoding.py` with their table numbers.
- PMI search (`select_type1`): the rate of every precoder on one channel sample per PRB;
  i1 = (i11, i12, i13) is wideband, the one whose best i2 per subband gives the largest
  summed rate, then each subband takes its best i2. The rate is the mutual information
  log2 det(I + (HW)^H HW / n0) or, with `metric="mmse"`, the sum of the per-layer post-MMSE
  capacities.
- Type II (5.2.2.2.3) and enhanced Type II (5.2.2.2.5): how a UE gets from its channel to the
  indices is up to the UE. Propagon takes the L strongest beams of the orthogonal DFT group of
  the wideband covariance (every rotation is tried when L = N1 N2, as each group then spans
  all ports), projects the dominant eigenvectors of each subband (enhanced Type II: each
  precoding unit, eigenvectors scaled by their singular values) onto them, and quantises as
  the clauses say: Type II wideband amplitudes (Table 5.2.2.2.3-2), subband amplitudes and
  8-PSK phases on the K^(2) strongest coefficients and QPSK on the rest; enhanced Type II
  phase-aligns the units on the strongest beam, keeps the M_v strongest DFT bases across the
  N3 units (the strongest coefficient at basis 0, the window of 2 M_v bases when N3 > 19),
  the K0 strongest coefficients in the bitmap (at most 2 K0 over the layers), reference
  amplitudes, 3-bit differential amplitudes and 16-PSK phases. The precoder is then rebuilt
  from the quantised indices with the formulas of Tables 5.2.2.2.3-5 and 5.2.2.2.5-5, so the
  gNB applies exactly what the report says. `PMIReport.bits` counts the payload from the
  index ranges.
- Without a codebook: `svd_precoder` (dominant eigenvectors per PRG, equal power, the
  unquantised reference), `zf_precoder` and `rzf_precoder` for several users' streams.
- Rank: `select_rank` computes the PMI of every rank the codebook, the ports and the receive
  antennas allow and keeps the one with the largest rate (Type II stops at 2 layers,
  enhanced Type II at 4, or 2 with paramCombination 7 and 8, Type I at 8).
- The link (`run_coded(..., csi=CSIConfig(...))`): the UE measures the channel at the first
  symbol of slot 0 (with CSI-RS estimation noise if `measurement_noise`), the gNB transmits
  `delay` slots later (the channel clock covers the gap, so Doppler ages the CSI), precoding
  data and DM-RS of each PRB with the reported precoder. The receiver's channel estimate
  stays inside each PRB bundle (`prg`, TS 38.214 5.1.2.3: 2, 4 or wideband; by default the
  largest the precoder allows), and its LMMSE filter averages the delay profiles measured in
  each PRG. Five to eight layers carry two codewords (TS 38.211 Table 7.3.1.3-1), each its own
  transport block, scrambling q and rate matching over its layers.
- Example (`examples/link/06_precoding.py`, 16 ports, CDL-C 300 ns, 4 UE antennas, 24 PRBs
  at 30 kHz): at 20 dB with the best rank, no precoding gives 15.2 bit/s/Hz, Type I 29.1
  (9 to 14 PMI bits), enhanced Type II 30.0 (255 bits), Type II 20.2 (it stops at 2 layers)
  and SVD 31.3. With 2 layers of 64QAM (MCS 24) the 10 % BLER point is about 8 dB with
  Type I wideband and 6 to 7 dB with Type II, enhanced Type II or SVD. Type I per subband
  gains nothing at 2 and 4 layers: there i2 only co-phases the two polarisations of the same
  beams, which rotates the layers inside one subspace and leaves the mutual information
  unchanged (it helps a little at 1 and 3 layers), and it loses a little to the bundled
  channel estimate (NMSE -21 dB against -25 dB wideband). At 60 km/h a PMI 16 slots old (8 ms) costs enhanced Type II about 1
  bit/s/Hz of 20.
- Checks: 22 tests (the panel and enhanced Type II tables, subband and precoding-unit
  edges, the 2-port table, unit power and orthogonal layers of every Type I precoder, entries
  of five tables against the formulas written out, the PMI search against brute force, a
  codebook beam found exactly, Type II and enhanced Type II rebuilding a channel on their
  grids exactly, codebook ranking against SVD on CDL-C, rank selection, zero forcing, the
  precoded link, two codewords, CSI ageing, PRB bundling in the estimator).

## Beam management (Link 2.0 module 2, Link 1.2)

```python
import numpy as np
from propagon import AntennaArray
from propagon import link as L
from propagon.cdl import CDL, TDL

# SS/PBCH block, BCH and cell search
mib = L.mib_encode(sfn=517, k_ssb=6, coreset_zero=4, search_space_zero=2)
bits = L.pbch_encode(mib, 901, 517, half_frame=1, l_max=8, i_ssb=5)    # 864 coded bits
x, car, k0 = L.ssb_waveform(901, scs_khz=30, i_ssb=5, pbch_bits=bits)   # one slot, 20 RB
res = L.cell_search(L.awgn(x, 0.0, rng=1), car, k0)
print(res.n_id_cell, res.ssb_index, res.cfo_hz, res.pbch.mib())
st = L.run_cell_search((-9, -6, -3, 0), trials=100, channel=TDL.from_3gpp("C", 300e-9), n_rx=2)
print(L.ssb_candidates("D", 28.0), L.ssb_times("D", 28.0))          # 64 blocks, Case D

# P1 / P2 / P3 at 28 GHz
fc = 28e9
gnb = AntennaArray(rows=8, cols=8, element="3gpp")
ue = AntennaArray(rows=1, cols=4)
ssb = L.grid_beams(gnb, fc, 8, 2, (-60, 60), (90, 120), active=(4, 4))   # 16 wide beams
narrow = L.grid_beams(gnb, fc, 32, 8, (-60, 60), (80, 130))             # 256 narrow beams
ueb = L.grid_beams(ue, fc, 8, 1, (-90, 90))
ch = CDL.from_3gpp("C", 100e-9).scale_angles(mean_aod=20.0, mean_zod=100.0, mean_aoa=-30.0,
                                             mean_zoa=90.0).channel(fc, tx_array=gnb, rx_array=ue, rng=2)
r = L.beam_management(ch, ssb, narrow, ueb, snr_db=-10.0, rng=3)
print(r.gain_db, r.resources, r.report.indices, r.report.rsrp_dbm)

# hybrid precoding and near-field focusing
H = L.beams.channel_freq(ch, np.arange(-16, 16) * 360e3)[0]
h = L.hybrid_precoding(H, n_streams=1, n_rf=2, tx=narrow, rx=ueb, method="omp", phase_bits=2)
print(L.spectral_efficiency(H, h.F, h.W, [-20, 0]))
pos = L.beams.ula_positions(256, fc)
sin_t, dist = L.polar_codebook(256, fc, rho_min=2.0)
```

Link 1.2 adds the SS/PBCH block, cell search and the beam-management procedures, with hybrid
and near-field beamforming on top.

- SS/PBCH block (TS 38.211 V19.5.0): PSS and SSS (7.4.2, N_ID^cell = 3 N_ID^(1) + N_ID^(2)),
  the PBCH DM-RS (7.4.1.4.1, whose sequence carries i-bar_SSB: 2 LSBs of the block index plus
  the half frame for L_max = 4, 3 LSBs otherwise), PBCH scrambling (7.3.3.1) and the resource
  grid of Table 7.4.3.1-1 (`ssb_resources`, `ssb_grid`; PSS-to-SSS EPRE ratio 0 or 3 dB, TS
  38.213 4.1). The resource table is extracted from the Word file; its DM-RS rows are equation
  pictures and are written out in `ssb.py`.
- BCH (TS 38.212 V19.4.0 7.1): `mib_encode` writes the BCCH-BCH-Message of TS 38.331 V19.4.0
  (1-bit CHOICE, then the MIB fields in unaligned PER, 24 bits; the widths are read from the
  ASN.1 in the Word file); `pbch_encode` adds the 8 timing bits (SFN LSBs, half frame, block
  index MSBs for L_max = 10, 20, 64 or the k_SSB MSB), interleaves them with G(j) of Table
  7.1.1-1, scrambles all but the 2nd and 3rd SFN LSBs, the half frame and the block-index bits
  (M = A - 3 to A - 6), attaches CRC24C and polar-encodes with K = 56, E = 864, n_max = 9,
  input interleaving on. `pbch_decode` runs CA-SCL, reads the scrambling offset from the
  unscrambled SFN bits and undoes the rest.
- Candidate positions (TS 38.213 V19.5.0 4.1): `ssb_candidates(case, fc_ghz, shared_spectrum,
  paired)` gives the first symbols of Cases A to G with the n of each carrier-frequency,
  duplex and shared-spectrum rule (extracted from the clause text), `ssb_times` their start
  times. L_max is 4 or 8 below 7.125 GHz (10 or 20 with shared spectrum) and 64 in FR2.
- Cell search (`cell_search`): PSS correlation in the time domain in two halves (robust to a
  frequency offset) summed over antennas gives the timing, N_ID^(2) and a coarse fractional
  offset; the SSS candidates are correlated with the PSS channel estimate (largest magnitude,
  as a leftover offset turns the phase between the symbols), and the winner's angle refines
  the offset; the 8 DM-RS sequences are correlated per resource block; the PBCH is equalised
  with a DM-RS estimate smoothed over three DM-RS and averaged over the three symbols. Fractional
  offsets only (up to half a subcarrier); a UE searches integer offsets on a raster first.
  `run_cell_search` gives detection rates over random cell IDs, block indices, timing and
  offsets: with one antenna in AWGN all steps succeed 98 % of the time at -3 dB per resource
  element; on TDL-C 300 ns with two antennas and offsets up to 0.3 subcarriers, 93 % at -3 dB
  and 99 % at 0 dB (example 7). One block per attempt: accumulating several SSB bursts, as UEs
  do, would move these curves left.
- Beams (`grid_beams`): weights conj(a(d)) / sqrt(N) for a grid uniform in sin(azimuth) and
  cos(zenith) of the panel; `active=(rows, cols)` uses a centred sub-array for wide SSB beams,
  `phase_bits` quantises the phase shifters, `pol` picks one polarisation. `beam_gain` gives
  the pattern in dBi with the element pattern (8 dBi for the 3GPP element). `beam_channel`
  turns a Propagon channel into w_rx^T H(f) w_tx for every beam pair.
- L1-RSRP (TS 38.215 V19.4.0 5.1.1, 5.1.2): `measure_rsrp` averages least-squares estimates
  coherently per resource block, averages their power and removes the noise bias (unbiased
  when the channel is flat within a block; `group=1` is unbiased for any channel). Reports:
  `rsrp_code` / `diff_rsrp_code` map to the 7-bit (-140 to -44 dBm, 1 dB) and 4-bit (2 dB)
  values of TS 38.133 V20.1.0 Tables 10.1.6.1-1 and -2 (extracted, and checked against the
  1 dB and 2 dB rules since the tables skip rows); `l1_rsrp_report` reports up to four
  resources as TS 38.214 5.2.1.4.3 says, the strongest absolute and the rest differential,
  with ceil(log2 K) bits per CRI / SSBRI (TS 38.212 Table 6.3.1.1.2-6).
- `beam_management` runs the procedures of TR 38.802 V14.2.0 6.1.6.1 on one snapshot. P1:
  every SSB beam measured on its SSS with every UE beam (one UE beam per SSB burst) or one UE
  antenna. P2: the `refine` narrow beams nearest the best SSB beam, on a 1-port density-3
  CSI-RS, measured with the P1 UE beam, and the CRI report. P3: the chosen CSI-RS beam
  repeated once per UE beam. It returns the wideband gain after each stage, of the exhaustive
  search over all narrow pairs and of the digital optimum (dominant eigenvector of the
  transmit covariance with maximum-ratio combining per subcarrier), the resources each stage
  uses and the RSRP maps. Example 7 (8 x 8 gNB, 1 x 4 UE, CDL-C 100 ns at 28 GHz, -10 dB per
  antenna pair, 50 drops): P1 13.9 dB, P2 19.4 dB, P3 19.5 dB, exhaustive 19.8 dB with 2048
  instead of 144 resources, optimum 21.5 dB. A sweep of 16 SSB beams with 8 UE beams takes
  8 SSB bursts, 141 ms at the 20 ms period.
- Hybrid beamforming (`hybrid_precoding`, one analog matrix for all subcarriers): `"omp"`
  picks analog beams from a dictionary by simultaneous orthogonal matching pursuit to fit the
  SVD precoders of all subcarriers (El Ayach et al., wideband form); `"beams"` takes the
  strongest beam pairs of a sweep that do not overlap (the NR way); `"subarray"` gives each RF
  chain a block of elements with phase-only weights by alternating minimisation (the phase
  step has a closed form for that structure). The digital part is the SVD of the effective
  channel, whitened for the analog combiner's noise and the precoder's power
  (`digital_part`); `spectral_efficiency` evaluates any precoder and combiner. In example 7
  (2 streams, 2 x 4 UE, 0 dB per antenna pair): fully digital 13.1 bit/s/Hz, OMP with 4 RF
  chains 12.4, with 2-bit phase shifters 11.6, sub-connected 12.2, two swept beam pairs 10.8.
- Near field: `spherical_response` uses exact element distances, `focus_beam` conjugates it,
  `polar_codebook` samples sin(theta) uniformly and distance as Z (1 - sin^2 theta) / s (Cui
  and Dai; `oversample` refines the angle grid, whose own straddle loss reaches 3.9 dB like a
  DFT codebook). For a 256-element array at 28 GHz (1.37 m, Rayleigh distance 348 m) a
  far-field beam toward a user at 20 degrees loses 15.7 dB at 4 m, 10.8 dB at 12 m and 3.8 dB
  at 40 m against perfect focusing; the best beam of a 2x-oversampled polar codebook (6108
  beams) loses at most 1.5 dB.
- Checks: 19 tests in `tests/test_link_beams.py` (PSS and SSS against the formulas written out
  again, the resource grid, MIB fields, the payload interleaver, BCH round trips for L_max 4,
  8 and 64, candidate positions of every case, cell search with timing, offset, block index
  and MIB, detection rates, beam directions and widths, RSRP bias and report codes, P1-P3
  against the exhaustive search, hybrid precoding against SVD, near-field focusing and the
  polar codebook).

## Link adaptation and HARQ (Link 2.0 module 3, Link 1.3)

```python
import numpy as np
from propagon import AntennaArray
from propagon import link as L
from propagon.cdl import CDL
from propagon.link import adaptation as A

# CQI tables, AWGN thresholds, MCS selection
A.cqi_table("table1")[15]                     # (15, 6, Fraction(237, 256), 5.5547): rate 948/1024
A.cqi_thresholds("table1")                    # SNR (dB) for 10 % BLER of each CQI
A.mcs_thresholds("qam256")                    # {MCS: SNR (dB)}
A.select_cqi(sinr_db, "table1")               # MIESM over all REs and layers
A.select_mcs(11, "table1", offset_db=1.0)     # CQI 11, outer-loop back-off 1 dB

# a CSI report (RI, PMI, wideband and sub-band CQI) from H (n_prb, n_rx, ports)
fb = A.csi_feedback(H, n0, L.CSIConfig(codebook="type1"), "table1", subband_size=4)
print(fb.rank, fb.cqi, fb.subband_codes, fb.pmi.bits)

# the closed loop: CSI every 10 slots, MCS from the CQI with OLLA, 16 HARQ processes (IR)
car = L.Carrier(scs_khz=30, n_rb=24)
tx = AntennaArray(rows=1, cols=2, polarization="X", element="3gpp")       # 4 ports
rx = AntennaArray(rows=1, cols=1, polarization="X")
ch = CDL.from_3gpp("C", 300e-9).channel(3.5e9, tx_array=tx, rx_array=rx, speed=60 / 3.6,
                                        times=np.arange(211) * 0.5e-3, rng=1)
csi = L.CSIConfig(codebook="type1", port_order=tuple(int(x) for x in L.port_order(tx)))
r = A.run_adaptive(car, ch, snr_db=15.0, n_slots=200, csi=csi, genie=True,
                   harq=A.HARQConfig(combining="ir"), olla=A.OuterLoop(step_db=0.5))
print(r.throughput_mbps, r.bler_first, r.residual_bler, r.genie_mbps, r.trace["mcs"])
```

Link 1.3 closes the loop between the UE's channel state reports and the gNB's choice of rank,
precoder and modulation and coding, with HARQ retransmissions.

- Tables (`tools/extract_adaptation_tables.py` -> `data/link_adaptation.json`): the four CQI
  tables of TS 38.214 V19.5.0 (Tables 5.2.2.1-2 to -5) with the block error target each one
  guarantees (0.1, or 0.00001 for table 3), the sub-band differential CQI of Table 5.2.2.1-1,
  the CSI reference resource of 5.2.2.5 (2 control symbols, 12 PDSCH and DM-RS symbols with
  no PDSCH on the DM-RS symbols, rv 0, PRB bundling 2; n_CSI_ref = 4 x 2^mu slots for periodic
  reports), the redundancy versions of Table 5.1.2.1-2, the PDSCH processing time N1 of Tables
  5.3-1 and 5.3-2, the DCI 1_1 field widths of TS 38.212 V19.4.0 7.3.1.2.2 (MCS 5 bits, HARQ
  process 4 bits), the K1 values of DCI 1_0 (TS 38.213 V19.5.0 9.2.3), and the report
  periodicities and dl-DataToUL-ACK range of TS 38.331 V19.4.0.
- AWGN reference curves (`data/link_awgn.json`, `tools/calibrate_awgn.py`): the block error
  rate of every (modulation, code rate) of the four PDSCH MCS tables and the four CQI tables
  (47 entries) on the CSI reference resource with 52 PRBs (5616 REs per layer), simulated with
  this package (DL-SCH of TS 38.212, max-log demapping, layered BP with 20 iterations; at
  least 100 errors or 400 blocks per point, 0.1 dB steps) and the SNR where each crosses 10 %.
  The thresholds sit 0.5 to 1.9 dB above the BICM limit (where the mutual information per coded
  bit equals the code rate); low-rate QPSK is furthest, as rate matching repeats the mother
  code there. A rate between the simulated ones takes the gap to the BICM limit interpolated
  over the rate; other error targets add the offset of the normal approximation
  (`bler_normal`: per code block Q((E I - K' + log2(E)/2) / sqrt(E V)) with the BICM mutual
  information I and information-density variance V per bit), which runs 0.5 to 1.2 dB left
  of the simulated curves.
- BICM and MIESM: `bicm_mi(snr_db, qm)` is the mutual information per coded bit of the NR
  constellations with Gray labelling and exact LLRs (Gauss-Hermite quadrature per axis);
  `effective_sinr` maps a set of SINRs (all REs and layers of a codeword) to the AWGN SNR with
  the same mean mutual information per bit, with the CQI's or MCS's own modulation.
- CQI (`select_cqi`): the highest index whose effective SINR reaches its AWGN threshold at the
  table's target. `csi_feedback` tries every rank up to the codebook's, ports', antennas' and
  one codeword's limit (4), takes the PMI of the `CSIConfig` for it (Link 1.1), the post-MMSE
  SINR of each layer and PRB, and keeps the rank with the most bits per RE (CQI efficiency x
  rank; or the PMI's capacity with `rank_metric="capacity"`); sub-band CQIs come with their
  2-bit offsets. `cqi_tbs` gives the TBS a CQI stands for on the reference resource (the TBS
  with the effective code rate closest to the CQI's, the smaller on a tie).
- MCS (`select_mcs`): the gNB reads the middle of the CQI's SNR interval, subtracts the
  outer-loop offset and takes the highest MCS whose threshold fits. `OuterLoop` (OLLA, after
  Nakamura et al.) raises the offset by `step_db` on a NACK of a first transmission and lowers
  it by step x target / (1 - target) on an ACK, so the first-transmission BLER settles at the
  target.
- HARQ (`HARQConfig`): up to 16 processes (32 with the extended DCI field), 4 transmissions,
  incremental redundancy (rv 0, 2, 3, 1) or chase combining (rv 0, soft bits added). K1 is the
  smallest offset that meets N1 for the UE capability (`min_k1`: 2 slots at 30 kHz with the
  PUCCH at symbol 12); the gNB acts on a HARQ-ACK or CSI report `gnb_delay` slots later (2 by
  default, a Propagon assumption: the specifications leave it to the implementation), so the
  round trip is 4 slots and a report is used 4 x 2^mu + 2 slots after its measurement.
- Closed loop (`run_adaptive`): slot by slot over one channel realisation (normalised once over
  the run): periodic CSI (`csi_period`, a CSI-ReportPeriodicityAndOffset value), delayed
  reports, retransmissions first, new blocks with the latest RI, PMI and MCS, the full PDSCH
  chain of `run_coded` (default allocation = the CSI reference resource), the soft buffer of
  each process, and the outer loop. The trace has the MCS, rank, CQI in use, its age, the
  outer-loop offset, ACK/NACK, redundancy version and the true effective SINR of every slot;
  `genie=True` adds the MCS perfect CSI of that slot would pick. Random numbers are drawn per
  slot, so settings can be compared on the same channel and noise.
- What it shows (example 8; CDL-C 300 ns, 4 x 2, 24 PRBs, 15 dB, 200 slots, CSI 5 ms old): at
  3 km/h the loop with the outer loop at 10 % gets 37.7 Mbit/s, 97 % of the 38.7 Mbit/s that
  perfect CSI of every slot would allow (estimated from the MCS each slot's own channel
  supports, at 10 % errors). At 30 and 60 km/h the old CQI misses the fading and 44 to 46 %
  of first transmissions fail without the outer loop. At 30 km/h the outer loop at 10 % gains
  6 % throughput; at 60 km/h it costs 7 % and a 30 % target does best, because incremental
  redundancy recovers almost every failed block with one retransmission: the throughput-best
  error target rises with the Doppler, while a low target keeps latency down. On AWGN the
  outer loop holds 10 % but loses a little against the static MCS, as it keeps probing the
  next MCS. On TDL-C at 10 dB a 64QAM rate-0.85 block is decoded after two transmissions 98 %
  of the time with incremental redundancy; with chase combining 43 % are still wrong after
  three (`conformance.run_harq(rv_sequence=(0, 0, 0, 0))` gives the errors left after each
  transmission).

## Hardware impairments (Link 2.0 module 4, Link 1.4)

```python
import numpy as np
from propagon import link as L
from propagon.link import impairments as I

# phase noise: the 3GPP models, a sequence with that PSD, and what it does to OFDM
pn = L.PhaseNoise.from_3gpp("38.803-ex2", fc=28e9, side="ue")   # or 38.803-ex1, 38.808-set1/-set2/-bs
pn.psd_db([1e4, 1e6])                         # L(f) in dBc/Hz
phi = pn.generate(n, sample_rate, rng=1)      # radians
I.phase_noise_evm([pn, I.PhaseNoise.from_3gpp("38.803-ex2", 28e9, "bs")], scs_hz=120e3)

# a power amplifier (TR 38.803 model, with memory, 8 dB back-off, predistortion), ACLR and EVM
pa = L.PowerAmplifier("28GHz-GaN", memory=True, backoff_db=8, dpd=True)
car = L.Carrier(n_rb=66, scs_khz=120, nfft=4096)              # 4 x oversampled
y = pa(x, car.sample_rate)
L.aclr(y, car, fc=28e9)                        # {"aclr_db": {...}, "worst_db", "limit_db": 28.0}
L.measure_evm(y, car, slot_grid, ideal_grid).evm              # TS 38.104 Annex C
L.evm_limit("256QAM", fc=28e9)                 # 3.5 (%)

# the front end in a coded link, with PT-RS phase tracking
imp = L.Impairments(fc=28e9, tx_phase_noise="38.803-ex2", rx_phase_noise="38.803-ex2",
                    pa=L.PowerAmplifier("28GHz-CMOS", backoff_db=12, dpd=True),
                    rx_iq=(0.5, 3.0), iq_compensation=True, adc_bits=8, frequency_error_ppm=0.1)
pdsch = L.SharedChannel(ptrs=L.PTRSConfig(time_density=1, frequency_density=2))
r = L.run_coded(L.Carrier(n_rb=66, scs_khz=120), 27, "qam64", [20, 24, 28], pdsch=pdsch,
                estimator="ls", impairments=imp, phase_tracking="cfo+ptrs")
```

Link 1.4 puts a radio front end around the baseband: oscillators, power amplifier, IQ mixers,
converters and clocks, the 3GPP models of each and the limits the specifications hold them to.

- Tables (`tools/extract_impairment_tables.py` -> `data/impairments.json`): the phase noise
  models of TR 38.803 V14.5.0 (Example 1, the multi-pole/zero model with its 29.55, 45 and 70
  GHz parameter sets, Tables 6.1.10-1 and 6.1.10.1-2/-3; Example 2, the PLL model with
  reference, PLL and VCO parts and the loop bandwidths of Table 6.1.11.2-1) and TR 38.808
  V17.0.0 (set 1 with its 5 dB UE degradation, set 2 for a 70 GHz UE, the BS fit; Tables
  4.2.3.1-1 to 4.2.3.3-1, the frequency scaling read from the equations); the four power
  amplifier models of TR 38.803 Annex A.1 (2.1 GHz GaAs and GaN, 28 GHz CMOS and GaN, each as
  a memoryless polynomial and a generalized memory polynomial with its sample rate); and the
  limits of TS 38.104 V20.1.0 (frequency error, EVM per modulation in FR1 and FR2, ACLR, time
  alignment error, the EVM window lengths W of Annexes B and C) and TS 38.101-1 V20.1.0 (UE
  frequency error, EVM, carrier leakage, IQ image, ACLR per power class).
- Phase noise (`PhaseNoise`): `psd(f)` is the single-sideband L(f); Example 1 scales the nearest
  parameter set by 20 log10(fc / f_set). `generate` shapes white Gaussian noise in frequency so
  that the phase's two-sided PSD is L(|f|) from 1 Hz up: the block's own FFT grid covers the
  fast part, a coarse grid with 1 Hz resolution the drift within the block (models such as
  TR 38.808 set 2 put most of their power there). `phase_noise_evm` splits the effect on an
  OFDM symbol into the common phase error against the DM-RS symbol (variance 2 integral L(f)
  sinc^2(fT) 2 (1 - cos 2 pi f D) df) and the inter-carrier interference (2 integral L(f) (1 -
  sinc^2(fT)) df, which tracking cannot remove); it matches simulated OFDM within 10 %.
  With TR 38.803 Example 2 at both ends at 28 GHz the ICI is -24.6 dB at 30 kHz, -25.3 dB at
  120 kHz and -27.7 dB at 480 kHz: wider subcarriers leave less of the noise inside a
  subcarrier, while the CPE grows (1.9, 2.5 and 3.7 degrees rms).
- Power amplifiers (`PowerAmplifier`): the TR 38.803 models (input normalised so that |x| = 1
  is the top of the valid range; `backoff_db` sets the mean input power below it; a model with
  memory runs at its own sample rate, the signal resampled to it and back), Rapp, Saleh,
  Ghorbani or any polynomial. Where a fitted polynomial turns down before |x| = 1 (2.1 GHz GaN
  from 0.95, 28 GHz CMOS from 0.94 to 0.97) Propagon holds the output at its peak, so the PA
  saturates instead of folding back. The output is scaled back to the input power and its mean
  phase rotation removed, so the SNR still means what it says. `dpd=True` adds a
  memory-polynomial predistorter (odd orders to 7, 3 taps) fitted on the signal by indirect
  learning towards the PA's mean gain, limited to the PA's input range, keeping the best of
  three rounds. `aclr` measures ACLR as TS 38.104 6.6.3 and, over the air in FR2, 9.7.3
  (BS: BW_Config filters at +-BW_Channel and +-2 BW_Channel, 45 dB in FR1, 28 / 26 / 24 dB in
  FR2) or TS 38.101-1 6.5.2.4.1 (UE).
- What it shows (example 9, 256QAM, EVM and ACLR as the specifications measure them): the
  2.1 GHz GaN PA on a 20 MHz carrier misses the 45 dB ACLR limit at every back-off up to
  14 dB without predistortion (43.4 dB at 14 dB) and meets it from 12 dB with it (56 dB, EVM
  0.4 %); the GaAs one from 10 dB with it. The 28 GHz PAs on 100 MHz at 120 kHz meet the 28 dB
  FR2 limit and the 8 % 64QAM EVM from 8 dB (GaN) or 10 dB (CMOS) back-off without
  predistortion and from 8 dB with it; 256QAM's 3.5 % needs 12 dB (GaN) or 14 dB (CMOS)
  without it and 10 or 12 dB with it.
- IQ imbalance and LO leakage: `iq_imbalance(x, amplitude_db, phase_deg)` gives mu x + nu x*,
  an image |nu / mu|^2 below each subcarrier on its mirror (0.5 dB and 3 degrees make
  -28.2 dB, the TS 38.101-1 limit above 10 dBm); `lo_leakage` adds a carrier at a level in dBc.
  `iq_compensate` removes the image blindly from the signal's circularity (to 40 dB or more
  below the signal from one slot); NR carries data on the DC subcarrier, so removing a DC
  offset (`remove_dc`) costs its REs.
- Converters: `quantize(x, bits)` is a uniform mid-rise ADC / DAC per I and Q with an automatic
  gain control and the clipping level that minimises the mean squared error for a Gaussian
  input (`optimal_clip`; it reproduces Max's uniform quantizers: step 0.586 for 3 bits, MSE
  0.0374); `quantizer_sndr` gives the Bussgang SNDR (2.43 dB for 1 bit, 19.3 dB for 4). An
  oversampled OFDM signal gains the share of out-of-band bins (2.2 dB with 612 of 1024).
- Frequency and timing: `frequency_offset`, `resample(x, ppm, delay)` (a sampling clock ppm
  slow, or a transmitter clock ppm fast, and a fractional delay; Hann-windowed sinc
  interpolation). The specifications allow +-0.05 ppm for a wide area BS and +-0.1 ppm for a
  UE: 2.8 kHz, 2.3 % of a 120 kHz subcarrier, at 28 GHz.
- The chain (`Impairments`): transmitter DAC, IQ modulator, LO leakage, phase noise, PA;
  receiver phase noise, carrier and clock frequency error (one reference unless
  `clock_error_ppm` is given), timing offset, IQ demodulator, ADC, IQ compensation. Phase noise
  names resolve to the BS model at the transmitter and the UE model at the receiver (swapped
  with `uplink=True`); `lo="independent"` gives each antenna its own oscillator. In
  `run_coded(impairments=...)` the transmitter chain runs on every antenna's OFDM signal and the
  receiver chain on the noisy received signal, with the same draws at every SNR.
- Receiver: `phase_tracking="ptrs"` measures the common phase of every PT-RS and DM-RS symbol
  against the channel estimate (`ptrs_phase`), interpolates it over the slot and removes it
  before detection; `"cfo"` first removes the frequency offset each slot's cyclic prefixes show
  (`correct_cfo`); `"cfo+ptrs"` does both.
- EVM (`measure_evm`) as TS 38.104 Annexes B and C define it: per slot the frequency offset
  (cyclic prefix, then a line through the symbols' common phases against the ideal signal,
  which also takes out the slot's common phase, Propagon's phase reference), the FFT at both
  ends of the window W centred on each symbol's own cyclic prefix (W from the tables, scaled to
  the FFT size), a zero-forcing equalizer from the DM-RS averaged over all slots and smoothed
  over 19 DM-RS subcarriers, linear interpolation, and the larger of the two EVMs. It reads
  3.16 % at 30 dB SNR, the exact frequency offset, and stays at zero with WOLA ramps that end
  before the window (they are what the room between W and the cyclic prefix is for).
- Coded link (example 9; 28 GHz downlink, 66 RB at 120 kHz, MCS 27 = 64QAM rate 910/1024, LS
  estimation, one DM-RS and PT-RS in every symbol; TR 38.803 Example 2 oscillators, the
  28 GHz CMOS PA at 12 dB with predistortion, 0.5 dB / 3 degree receiver IQ with compensation,
  8-bit ADC, 0.1 ppm): without impairments the blocks get through from 22 dB; with them and no
  tracking none does up to 28 dB; the PT-RS alone brings the error rate to 30 % at 28 dB, and
  removing the frequency offset first to 15 % at 24 dB and none at 28 dB.

## Link-to-system abstraction (Link 2.0 module 5, Link 2.0.0)

```python
from fractions import Fraction
from propagon import link as L

m = L.L2SModel()                                  # MIESM, beta calibrated on fading drops
R = Fraction(434, 1024)                           # MCS 12 of the 64QAM table: 16QAM
m.threshold(4, R)                                 # AWGN SNR (dB) for 10 % BLER on 52 PRBs: 4.99
m.threshold(4, R, n_re=216)                       # on 2 PRBs (the TS 38.214 TBS for 216 REs)
m.effective_sinr(sinr_db, 4, R)                   # one AWGN-equivalent SINR (dB) for many
m.bler(5.0, 4, R, n_re=2808, layers=2)            # BLER at an effective SINR, any allocation

# the SINR of every RE of a transmission -> each code block and the transport block
b = m.transmit(sinr_db, 6, Fraction(666, 1024))   # (n_re,) or (n_re, layers), frequency first
b.cb_sinr_db, b.cb_bler, b.bler, b.tbs
b2 = m.transmit(sinr2_db, 6, previous=b, rv=2)    # retransmission: IR (rv 2) or chase (rv 0)
b2.bler, b2.conditional_bler                      # after combining; given that b failed

L.esm(sinr_db, "eesm", qm=6, beta=24.9)           # the mappings on their own
la = L.system_abstraction(table=2)                # Propagon System's LinkAbstraction
```

A system-level simulation cannot run the LDPC decoder for every transport block of every user.
Link 2.0.0 gives it a model of the decoder instead: from the SINR of every resource element of
a transmission, the error probability of each code block and of the transport block, with
HARQ. The model is fitted to Propagon Link's own receiver (max-log demapper, layered belief
propagation with 20 iterations) and checked against it.

- Mappings (`esm`, `ESM_METHODS`): MIESM, beta I^-1(mean I(SINR / beta)) with the BICM mutual
  information of the NR constellation (`bicm_mi`, Link 1.3); EESM, -beta ln mean
  exp(-SINR / beta); capacity, 2^(mean log2(1 + SINR)) - 1; and the linear mean.
- Code blocks (`L2SModel.transmit`): segmentation, base graph, lifting size, filler bits and
  rate matching of TS 38.212 (5.2.2, 5.3.2, 5.4.2) trace every rate-matched bit of every code
  block to its position in the circular buffer, its symbol and its bit level; layers follow
  TS 38.211 7.3.1.3 (symbol s on layer s mod v) and the REs fill frequency first. Each code
  block gets the effective SINR of its own REs: a fade over a third of the band can fail one
  code block of three and leave the others.
- Error probability: the normal approximation of a code with n received coded bits and K'
  information bits on the BICM bit channel, P_cb = Q((n I(s - delta) - K' + log2(n) / 2) /
  (kappa sqrt(n V(s - delta)))) with I and V the mutual information and information-density
  variance per bit at the effective SINR s. The decoder loss delta (dB) and slope factor kappa
  of each (modulation, code rate) are fitted by maximum likelihood to every simulated point of
  the 47 AWGN curves of Link 1.3 (`data/link_awgn.json`): delta 0.43 to 0.83 dB, kappa 0.91 to
  1.64, and the curves' 10 % points come back within 0.06 dB. Code rates in between
  interpolate; pi/2-BPSK takes QPSK's values at the same rate. The transport block fails when
  any code block fails; a code block whose information bits erasure decoding cannot reach from
  the positions received (rv 3 alone at a high rate, for example) fails for certain.
- Fading calibration (`data/link_l2s.json`, made by `tools/calibrate_l2s.py`): 70,500 static
  drops of TR 38.901 TDL-A, B, C and D (30, 100, 300 and 1000 ns; one or two receive antennas
  with maximum-ratio combining and perfect channel knowledge; 52 PRBs at 30 kHz), 1,500 for each
  of the 47 (modulation, code rate), each at an SNR that puts its MIESM effective SINR within
  1.5 dB of the AWGN threshold, decoded with code-block outcomes. Beta of MIESM and EESM by
  maximum likelihood: a line of log(beta) over the code rate per modulation (the default,
  `beta="calibrated"`) or one value per modulation (`beta="per_qm"`): MIESM 0.97, 1.00, 0.95,
  0.94 and 0.91 for QPSK to 1024QAM, EESM 1.46, 4.90, 24.9, 98.2 and 418. How far each
  mapping is from the decoder, as the shift of its effective SINR that best explains the
  outcomes (negative: the mapping is optimistic) and the random error in dB that best explains
  them, median (largest) over the 47 entries:

  | Mapping | Shift (dB) | Random error (dB) |
  |---|---|---|
  | MIESM, beta per code rate | +0.01 (0.05) | 0.00 (0.12) |
  | MIESM, beta per modulation | 0.00 (0.11) | 0.00 (0.12) |
  | MIESM, beta 1 | -0.02 (0.08) | 0.00 (0.12) |
  | EESM, beta per code rate | +0.02 (0.13) | 0.00 (0.11) |
  | EESM, beta per modulation | -0.04 (0.55) | 0.07 (0.33) |
  | Capacity | -0.17 (0.95) | 0.16 (1.55) |
  | Linear average | -0.73 (1.21) | 0.80 (1.55) |

  MIESM hardly needs calibrating; EESM needs its beta per code rate; the capacity mapping and
  the linear average are optimistic and scatter by up to 1.5 dB.
- Allocation size: 60 decoder checks (12 MCS on 2, 6, 24, 106 and 273 PRBs, AWGN, 830 to
  3,360 blocks around each 10 % point): the model is within 0.18 dB of the decoder for
  transport blocks of 1,000 bits or more (44 checks) and within 0.15 dB from 300 bits; below
  300 bits (7 checks on 2 and 6 PRBs) it is 0.2 to 0.7 dB optimistic, most for QPSK at the
  lowest code rates, where belief propagation on the shortest codes loses more than the
  normal approximation accounts for. The 52-PRB curve used for every size instead is off by
  0.92 dB rms and up to 5.8 dB.
- HARQ, chase combining (the same redundancy version, modulation and REs): the soft buffer adds
  the max-log LLRs of each symbol received again, which carries less than adding the SINRs
  (maximum ratio) wherever the LLRs of 16QAM and higher are not linear in the received value:
  up to 0.65 dB at equal SINRs in the waterfall region of each modulation, nothing for QPSK.
  `chase_sinr` gives the SINR one reception needs for the same mutual information as the two
  LLRs added (tabulated by Gauss-Hermite quadrature in `data["chase"]`).
- HARQ, incremental redundancy (another redundancy version; also a change of modulation or
  allocation): the new bits sit on other circular-buffer positions, mostly parity bits of the
  extension part of the base graph, which belief propagation can only use through their parity
  checks: while the rest of the code block is unreliable they are worth less than their mutual
  information, and at the low SNRs where retransmissions decode, max-log LLRs of 16QAM and up
  carry up to 9 % (16QAM) to 16 % (1024QAM) less than exact ones. Averaging the information over
  the positions is therefore up to 1.9 dB optimistic (0.61 dB of effective SINR) in the checks
  below. Link 2.0.0 runs a protograph EXIT analysis of the LDPC base graph instead (Liva and
  Chiani 2007): every position enters with the mutual information of its max-log soft bits
  (positions received more than once add as independent Gaussian LLRs through the J function),
  the Z bits of a base-graph column as a mixture of 8 quantile groups, 40 flooding iterations
  (about as many as the decoder's 20 layered ones). The analysis finds the common SINR shift
  that brings the code block to its decoding threshold; the code block's effective SINR is the
  SINR at which its first transmission alone would need the same shift, and its error
  probability is the first transmission's at that SINR. `conditional_bler` (bler divided by the
  earlier transmissions' bler) is the probability that the combined decoding fails given that
  the earlier ones did, what a system simulation draws.
- HARQ checks against the decoder, 52 PRBs, 7 MCS from QPSK 308/1024 to 1024QAM 853/1024,
  chase (rv 0 twice) and incremental redundancy (rv 0, then 2), 300 transport blocks per
  point: with the first transmission 1 or 3 dB below its 10 % point and the retransmission at
  the SNR where 10 % fail after combining (28 checks), chase is within 0.18 dB of the decoder
  (0.05 dB of effective SINR) and incremental redundancy within 0.39 dB (0.14 dB of effective
  SINR; a retransmission 15 to 30 dB weaker than the first moves the effective SINR little, so
  a small error there is a larger one in its SNR); with both transmissions at the same SNR
  (14 checks), within 0.03 dB (chase) and 0.12 dB (incremental redundancy, on the pessimistic
  side). On fading (each transmission on its own drop of the fading calibration's channels at
  the same mean SNR, set so that the first nearly always fails and about 40 % of the blocks
  fail both; 300 blocks for each of the 14 checks), the model predicts 881 blocks failing both
  transmissions with chase combining where the decoder failed 879, and 949 against 963 with
  incremental redundancy; the common SINR shift that would make the model match each check is
  within 0.09 dB (chase) and 0.06 dB (incremental redundancy).
- MIMO: pass the SINR of every RE and layer after detection, shape `(n_re, layers)` (for
  linear MMSE detection `adaptation.post_mmse_sinr`). Example 10 checks it on 200 drops of a
  2 x 2 TDL-B 100 ns channel with two layers, MMSE detection and 16QAM 616/1024 around the
  10 % point: the decoder failed 49.5 % of the transport blocks and the model predicted 48.8 %;
  the 95 drops it put below 10 % failed 1.1 % of the time and the 90 it put above 90 % all
  failed.
- Propagon System: `system_abstraction(table, esm="miesm")` returns Propagon System's
  `LinkAbstraction` (`propagon.system.abstraction`) backed by this model: `effective_sinr`
  (linear in and out) with beta per modulation, as that interface passes only the
  modulation; `bler` for any TBS and number of REs; `thresholds_db` per MCS from the model,
  so its MCS selection and every scheduler use the calibrated model unchanged.
- Speed: the error rate at an effective SINR takes about 0.1 ms once the code-block geometry
  of an allocation is cached (5 to 8 ms the first time); a transmission with the SINR of every
  RE 0.4 ms on 52 PRBs (2 ms on 273 PRBs with two layers), chase combining the same;
  incremental redundancy runs the protograph analysis, about 20 ms on AWGN (code blocks with
  identical receptions share one) and 30 ms per code block on fading; the AWGN thresholds of
  the 28 MCS of a table for Propagon System 0.8 s. In the browser (Pyodide) 2 to 3 times
  longer.

## 6G waveforms (Link 3.0 module 1, Link 2.1)

```python
import numpy as np
from propagon import link as L
from propagon.link import waveforms as W

# frames on one 32 x 8 grid of 15 kHz subcarriers (480 kHz, 256 symbols)
ofdm = L.OFDM(32, 8, 15e3, n_cp=4)                      # a CP per symbol
dfts = L.DFTsOFDM(32, 8, 15e3, n_cp=4)                  # n_cp=0, tail=4: zero-tail DFT-s-OFDM
otfs = L.OTFS(32, 8, 15e3, n_cp=4)                      # delay-Doppler grid, one CP (rcp=False: CP-OTFS)
afdm = L.AFDM(32, 8, 15e3, n_cp=4, alpha_max=1, xi=1)   # 256 chirps, c1 = 5 / (2N)
ocdm = L.AFDM.ocdm(32, 8, 15e3, n_cp=4)
s = afdm.modulate(x)                                    # x (256,) -> (260,) samples with the prefix
x2 = afdm.demodulate(s)                                 # and back

# y = H x + w for a frame on any Propagon channel (or delay-Doppler paths), exactly
train = W.tdl_channel("C", 300e-9, fc=4e9, speed=500 / 3.6)   # one TDL drop per call
ch = train(np.arange(afdm.n_samples) / afdm.sample_rate, 1)
H = L.effective_channel(afdm, ch)                      # (n_rx, 256, 256)
x_hat, sinr = L.LMMSE(H)(y, n0)                        # y (n_rx, 256); also L.one_tap, L.fde

lay = L.pilot_layout(afdm, max_delay=2, max_doppler=1853)    # pilot + Q guards each side
paths = L.estimate_paths(afdm, y, lay, n0, 2, 1853)          # delay-Doppler paths (L.DDPaths)
lv, ccdf = W.papr_ccdf(dfts, "qpsk")

res = L.run_waveforms([ofdm, dfts, otfs, afdm], train, [10, 15, 20, 25], mcs=(4, 0.75),
                      estimation="pilots", n_frames=40)
res["AFDM"].bler, res["AFDM"].throughput, res["AFDM"].pilot_overhead
```

Link 3.0 is the 6G physical layer; its modules ship as Link 2.x. The first one puts the
waveforms proposed for 6G next to NR's on the same channels, with the same code, the same
detectors where they apply, and honest overheads.

- Frames: every waveform carries ``n`` symbols on ``n_core`` samples through a transform ``V``
  with orthonormal columns, and prefixes copy core samples. CP-OFDM (a CP per symbol);
  DFT-s-OFDM (an ``n_alloc``-point DFT per symbol onto contiguous subcarriers; the full band
  gives single-carrier blocks) and zero-tail DFT-s-OFDM (no CP, ``head`` and ``tail`` zeros in
  the DFT input take the delay spread; Berardinelli et al. 2013); OTFS with rectangular pulses
  (the delay-Doppler grid goes to time by an inverse DFT along Doppler, i.e. the ISFFT and OFDM
  in one step; one CP for the frame, or one per symbol for CP-OTFS; Raviteja et al. 2018);
  AFDM (the DAFT ``A = L_c2 F L_c1``, the chirp-periodic prefix, ``c1 = (2 (alpha_max + xi) + 1)
  / (2N)`` and ``c2 = 1 / (2 pi N^2)``; Bemani et al. 2023) and OCDM (``c1 = c2 = 1 / (2N)``).
  All are critically sampled: the sample rate is the bandwidth.
- The effective channel (`effective_channel`): ``H = V^H S G C V`` with ``G`` the channel's
  band-limited taps at every sample (snapshots interpolated as in `apply_channel_time`, or
  exact for `DDPaths`), ``C`` the prefixes and ``S`` their removal; built from the sparse core
  channel by fast transforms. Doppler, inter-carrier and inter-symbol interference and a
  prefix shorter than the channel are all in it, and it matches a sample-by-sample simulation
  to 1e-14 for every waveform. The noise stays white (``V^H S S^H V = I``). For AFDM a path
  with delay ``l`` samples and Doppler ``alpha`` chirp spacings lands at ``-alpha + 2 N c1 l``
  (eq. 30 of the paper, whose Doppler has the other sign), one entry per row.
- Detection with exact post-detection SINRs: `LMMSE` (the Gram matrix is diagonalised once per
  channel, then every noise level costs O(n^2); ``SINR = mu / (1 - mu)``), `one_tap` (OFDM's
  per-subcarrier equaliser, maximum-ratio over the antennas, the rest of the row as noise) and
  `fde` (DFT-s-OFDM: per-subcarrier MMSE, then the inverse DFT; residual interference counted
  from the channel). Each SINR formula agrees with a Monte Carlo of the detector. The demapper
  uses each symbol's SINR, raised by the error the receiver's model misses (measured
  decision-directed on the frame against the same statistic of the model's own errors), so
  unknown impairments and estimation errors do not make the LLRs overconfident.
- Pilots (`pilot_layout`): OTFS, one pilot with a guard over the whole Doppler axis (the
  fractional-Doppler scheme of Raviteja, Phan and Hong 2019); AFDM and OCDM, one pilot with
  ``Q`` zeros each side (Bemani et al., Sec. VI); OFDM, scattered pilots every 4 subcarriers and
  as often in time as the Doppler needs; DFT-s-OFDM, whole pilot symbols like NR's DM-RS, again
  as often as the Doppler needs but in at most half the symbols. By default the frame's energy
  is kept: the delay-Doppler pilot takes its guards' energy (about +17 dB). Windows include
  ``extra_delay`` samples for the sinc tails of fractional delays. OCDM's chirp rate (``c1 = 1 /
  (2N)``) puts a path of delay ``l`` samples and Doppler ``alpha`` chirp spacings on the same
  pilot chirp as every path with the same ``l - alpha``, so its pilot cannot tell delay from
  Doppler: with Doppler its estimate is unusable (about 0 dB error on the AFDM paper's channel,
  against -23 dB for AFDM, whose ``c1`` keeps such paths apart). Compare OCDM with the channel
  known.
- Estimation (`estimate_paths`): orthogonal matching pursuit over a grid of delays (1/8 sample)
  and Dopplers (1/16 of the frame's Doppler resolution) whose responses to the pilots go
  through the waveform itself (`PathDictionary`, built once per pilot pattern), with joint
  least-squares gains per antenna and cyclic refinement of every path after each addition (a
  greedy pick on a fine grid is biased). The same code serves every waveform; on-grid paths
  come back within -30 dB and off-grid ones within about -24 dB at 30 dB SNR.
- `run_waveforms`: several waveforms on the same channel drops (a new one each frame, the same
  for all waveforms; each SNR reuses the frame's noise), LDPC-coded transport blocks of the
  TS 38.214 size for the data symbols (or uncoded bits), perfect channel knowledge or pilots,
  any `Impairments`; block and bit error rates, mean SINR, estimation error and throughput that
  counts pilots, guards and prefixes. `tdl_channel` and `jakes_channel` are channel sources.
- PAPR (`papr`, `papr_ccdf`): of the frame, 4 times oversampled by band-limited interpolation.

What the comparison shows (`examples/link/11_waveforms.py`, 32 x 8 grids of 15 kHz unless
stated):

- The AFDM paper's check (Fig. 9a: 256 symbols, QPSK, three paths at 0, 1, 2 samples with Jakes
  Doppler up to two chirp spacings, LMMSE, 300 frames): uncoded bit error rate at 20 dB OTFS
  3.6e-4, AFDM 4.6e-4, OCDM 9.1e-4, OFDM 5.1e-3; at 25 dB OTFS and AFDM 0, OCDM 1.5e-4, OFDM
  1.7e-3. As in the paper, OTFS and AFDM reach the channel's diversity and OFDM does not.
- 500 km/h at 4 GHz (TDL-C 300 ns, Doppler 0.12 of a subcarrier), 16QAM rate 3/4, perfect
  channel knowledge, 60 frames: with each waveform's usual receiver the one-tap OFDM receiver
  floors (block error rate 0.10 at 30 dB) and DFT-s-OFDM with MMSE-FDE at 0.05, while OTFS and
  AFDM with LMMSE reach 0 from 26 dB. With LMMSE for all, OFDM and DFT-s-OFDM do as well as
  OTFS and AFDM (0.017 to 0.033 at 22 dB): with a code over the frame, the gain at this rate
  comes from a receiver that handles the Doppler, which OTFS and AFDM need anyway.
- The same with pilots, QPSK rate 1/2, 40 frames: pilots and guards take 12.5 % (OFDM), 50 %
  (DFT-s-OFDM: a pilot symbol every second symbol at this Doppler), 28 % (OTFS) and 19 % (AFDM)
  of the symbols. Estimation error at 26 dB: -11.6, -16.4, -21.7 and -19.9 dB; OFDM and
  DFT-s-OFDM keep a block error floor (0.2) while OTFS and AFDM reach 0 from 18 dB.
  Throughput at 22 dB: AFDM 0.80, OTFS 0.71, OFDM 0.64, DFT-s-OFDM 0.36 bit/s/Hz.
- PAPR exceeded by 1 % of frames, QPSK: DFT-s-OFDM 7.3 dB, zero-tail 7.7 dB, OTFS 9.8 dB
  (8 Doppler bins), OFDM and AFDM 10.4 dB; 64QAM: 8.4, 8.8, 10.1, 10.4, 10.4 dB.
- Sub-THz, 140 GHz, 960 kHz subcarriers (30.7 MHz), TDL-D 10 ns at 3 km/h, channel from the
  pilots, 16QAM rate 1/2, 40 frames: without phase noise all four reach 0 from 15 dB; with the
  TR 38.808 phase noise models (BS transmitter, UE receiver) AFDM and OTFS stay at or near 0
  from 15 to 20 dB (one failed frame of 40 at most), DFT-s-OFDM floors at 0.025 and one-tap
  OFDM at 0.10 to 0.15 (its scattered pilots and the inter-carrier interference). The embedded
  pilots see the phase noise's drift as Doppler.
- Limits: one transmit stream (one or more receive antennas); frames are isolated (nothing
  before or after them); critical sampling, so fractional delays leak over many samples (no
  guard bands to smooth them), which bounds the embedded-pilot estimate near -15 dB on TDL-C at
  500 km/h with data around the pilot; the estimator takes the noise variance as known; no
  message-passing or turbo detectors yet. ``Impairments(phase_noise_f_lo=1e3)`` makes phase
  noise 30 times faster to draw for frames this short (slower drift is a common phase over the
  frame).
- Speed (native): a 256-symbol frame's effective channel 9 ms, LMMSE 18 ms (then 0.1 ms per
  SNR), path estimation 3 ms; 512 symbols 0.12 s, 1024 symbols 0.6 s. In the browser 2 to 4
  times longer: the demo keeps frames at 256 symbols.

## Sensing waveforms (Link 3.0 module 2, Link 2.2)

```python
import numpy as np
from propagon import link as L
from propagon.link import sensing as S

w = L.OFDM(256, 32, 120e3)                                   # 30.72 MHz, 0.29 ms at 28 GHz
s = w.modulate(S.random_symbols("16qam", w.n, rng=1))         # the data frame is the radar signal
targets = [L.RadarTarget(42.0, -15.0, 20.0, snr_db=-8.0),    # range m, range rate m/s, angle deg
           L.RadarTarget(70.0, 8.0, -10.0, snr_db=-14.0)]
y = L.radar_echo(w, s, L.radar_paths(targets, 28e9, n_rx=4), n0=1.0, rng=2)
y, h = L.remove_static(w, s, y)                               # static clutter, data sidelobes included
rd = L.range_doppler(w, s, y, "matched", fc=28e9)             # or "cyclic", "reciprocal"
cells = L.detect_targets(rd, p_fa=1e-6)                       # ordered-statistic CFAR
est = L.estimate_targets(w, s, y, rd, cells, 28e9, p_fa=1e-6)  # ML range, velocity, angle
bound = L.sensing_crb(w, s, targets, 28e9, n_rx=4)            # (P, 3) standard deviations

lev = L.ranging_sidelobes_theory(w, "16qam")                  # exact E|r_k|^2 / n^2 per lag
res = L.run_sensing([L.OFDM(64, 32, 120e3), L.AFDM(64, 32, 120e3)], targets, [-25, -15, -5],
                    28e9, "16qam", n_frames=40)                # Pd, RMSE and the bound vs SNR
paths, comp = L.isac_paths(isac_channel, tx_power_dbm=40.0,   # a TR 38.901 ISAC channel
                           noise_dbm=S.thermal_noise_dbm(w.sample_rate, 7.0))
```

The second Link 3.0 module makes every waveform of the first one a radar signal as well:
joint communication and sensing with the frame that carries the data. The transmitter listens
to its own echoes (monostatic) and knows the frame it sent.

- Echoes: a point target at range ``R``, range rate ``v`` and angle ``theta`` returns ``a
  exp(2j pi nu t) s(t - tau)`` with ``tau = 2R / c`` and ``nu = -2 v fc / c`` (approaching
  targets have a positive Doppler, as in `propagon.isac`), times ``exp(j pi r sin(theta))`` on
  receive antenna ``r`` of a half-wavelength array. Delays are the band-limited shifts of the
  Link channels (`DDPaths.taps`; the echo matches them to 1e-15) and the receive window lasts
  until the last echo, so echoes later than the prefix are kept. ``|a|^2`` is the SNR per
  sample and antenna (`radar_snr_db` from the radar equation). `isac_paths` takes a
  TR 38.901 ISAC channel (Clause 7.9: target and background channels) as delay-Doppler paths
  in SNR units for a transmit power and noise power.
- Range-Doppler processing (`range_doppler`): ``"matched"`` cuts the frame into chunks of one
  OFDM symbol, correlates each with the received samples and resolves Doppler across chunks
  (any waveform, any range); ``"cyclic"`` multiplies each block's subcarriers by the conjugate
  of the sent ones (the periodic matched filter) and ``"reciprocal"`` divides by them (Sturm and
  Wiesbeck's OFDM radar: no data sidelobes, but ``E[1/|X|^2]`` of noise enhancement, 2.76 dB
  for 16QAM). The last two need a prefix per block (OFDM, DFT-s-OFDM, CP-OTFS) and lose a
  growing part of an echo beyond the prefix (0.5 dB at 160 m for a prefix of 88 m). Hann
  windows in range and Doppler; every map carries the noise level of a cell, so it reads as
  SNR. Static clutter: `remove_static` fits a filter on the known frame to the received samples
  and subtracts it, which removes static echoes with their data sidelobes for any waveform;
  ``mti=True`` is the classic notch at zero Doppler, which only works where static echoes
  repeat exactly from block to block (the reciprocal filter, or constant-modulus spectra).
- Detection (`cfar`, `detect_targets`): two-dimensional ordered-statistic CFAR (Rohling 1983;
  the 75 % quantile of a ring of training cells, so another target among them does not hide
  this one) or cell-averaging CFAR (Finn and Johnson 1968), with thresholds for one antenna
  (closed forms) or the non-coherent sum of several (gamma cells: closed form for the cell
  average, numerical integration over the order statistic); false-alarm rates on noise maps
  are within 30 % of the design value (window-correlated cells).
- Estimation (`estimate_targets`): from each detection (parabolic interpolation, a beam scan
  over the antennas), Gauss-Newton on the echo model against the received samples with the
  amplitude projected out (variable projection), targets in turn with the others subtracted,
  then all amplitudes jointly. With ``p_fa`` every estimate must pass a likelihood-ratio test:
  given the others, its echo must remove more than ``-ln(p_fa)`` noise units of energy
  (``|a_p|^2 / [G^-1]_pp``, ``G`` the Gram matrix of the fitted echoes), which drops detections
  of the map's sidelobes and second detections of one target; on the example's three-target
  scene the false alarms fall from 0.2 to 0 to 0.1 per frame, with every target still found.
  The estimates do not depend on the processing chain, which only finds the cells. `sensing_crb` is the joint Cramer-Rao bound of all targets' delays, Dopplers,
  angles and complex amplitudes, conditional on the frame that was sent (the radar knows its
  data; Gaudio et al. 2020 for OTFS frames): ``(2 / n0) Re(D^H D)`` of the model's derivatives.
  Over 1000 frames the estimates' RMSE is 0.97 to 0.98 of the bound at any fractional delay.
- Ranging sidelobes of random data (`ranging_sidelobes`, `ranging_sidelobes_theory`). For a
  frame ``x = V s`` of i.i.d. proper symbols with kurtosis ``mu4 = E|s|^4`` the periodic
  autocorrelation summed over blocks, ``r_k = s^H A_k s`` with ``A_k = V^H (I (x) J_k) V``, has
  ``E|r_k|^2 = |tr A_k|^2 + ||A_k||_F^2 + (mu4 - 2) sum_i |(A_k)_ii|^2`` (from the fourth
  moments of the symbols; for one block this is Proposition 1 of Liu et al.). Every sidelobe of
  OFDM is ``(mu4 - 1) N`` (none for PSK), of single carrier (DFT-s-OFDM over the full band),
  CP-OTFS, AFDM (``2 N c1`` odd, ``N`` a power of two) and OCDM ``N``; OTFS has OFDM's level at
  lags that are multiples of ``n_sub`` and ``N`` elsewhere. So OFDM has the lowest sidelobes at
  every lag for QAM and PSK (``mu4 < 2``: QPSK 1, 16QAM 1.32, 64QAM 1.381, 256QAM 1.395) and
  single carrier for sparse, super-Gaussian symbols (``mu4 > 2``), Gaussian symbols tie: Liu et
  al.'s Theorems 1 and 2 and Corollary 3. The tests check the formula against Proposition 2
  (``N (N - 1) + (mu4 - 2) N (||F U||_4^4 - 1)``) and Monte Carlo.

What it shows (`examples/link/12_sensing.py`, 28 GHz, 120 kHz subcarriers):

- A 256 x 32 frame (30.72 MHz, 0.29 ms) resolves 4.9 m and 18.8 m/s, sees 88 m inside the
  prefix, 1249 m in one block and +-300 m/s. Three targets of -8 to -16 dB per sample with four
  antennas come back with errors of the order of their bounds (centimetres, tenths of a metre
  per second, tenths of a degree); over 60 frames the RMSE of each is 0.93 to 1.09 of its
  bound.
- Accuracy: once detected, OFDM, DFT-s-OFDM, OTFS and AFDM all reach their bounds, and the
  bounds of all four are within 3 % of each other (same bandwidth, same duration): with
  maximum-likelihood processing the waveform does not change the accuracy.
- Sidelobes decide what can be seen next to a strong echo. A target 29 dB below its
  neighbour (55 m and 30 m; 20 dB above the noise after integrating the frame, 17 dB on the
  windowed map) is detected every time with OFDM and QPSK, by any processing (no periodic
  sidelobes, and inside the prefix the matched filter is periodic too); never with DFT-s-OFDM
  or AFDM, whose data sidelobes cover it; with OFDM and 16QAM once in the example's ten frames
  (its ``(mu4 - 1)`` sidelobes, 5 dB lower than single carrier's) and eight times in ten with
  the reciprocal filter. This is the sensing side of the communication trade-off: denser
  constellations carry more bits and raise the sidelobes.
- A TR 38.901 ISAC channel (UMi, TRP 10 m high, 40 dBm, a car 43 m away at 20 m/s, omni
  antenna): the static background is 18 to 36 dB per sample, 20 to 40 dB above the car when the
  car is in line of sight; after `remove_static` the car is found within 2 m and 1 m/s of its
  strongest path in every line-of-sight drop (5 of 8); in the others its links are NLOS and it
  is 54 dB or more below the noise.
- Limits: monostatic only (a bistatic receiver would need the frame's timing and data); one
  transmit beam (fold its gain into the SNR); point targets without range migration (``v T``
  is centimetres per frame) or micro-Doppler beyond what an ISAC channel's paths carry; one
  target per range-Doppler cell (the angle is estimated per detection, not resolved within a
  cell); angles for a uniform linear half-wavelength array; known noise variance. Bounds and
  estimates use the simulator's band-limited delay (a Hann-tapered sinc of 16 samples each
  side): at the edge of a critically sampled band it is not ideal, so a range bound is up to
  7 % above the flat-spectrum closed form near whole-sample delays and an echo keeps 95 % of
  its energy at half-sample delays; with a guard band both effects vanish.
- Speed (native): a 256 x 32 frame's matched map 5 ms, detection 2 ms, refinement 2 ms per
  target; a thousand-path ISAC echo 0.05 s; `run_sensing` 2 ms per waveform, frame and SNR on
  64 x 32 frames.

## Neural receivers (Link 3.0 module 3, Link 2.3)

```python
from propagon import link as L
from propagon.link import neural as N

rx = N.load_receiver("16qam")                    # trained by tools/train_neural_receiver.py
llr = rx.llr(y, sg)                              # (n_data_re, 1, Qm), the order of L.detect
res = L.run_coded(c, 13, "qam64", [8, 10, 12], pdsch=pdsch, channel_factory=drop,
                  receiver=rx, rng=4)            # the coded link, same slots as estimator=...
r = N.evaluate_receivers(rx, pdsch=pdsch, model="A", speed=120 / 3.6, snr_db=15)
r["neural"]["bmd_rate"], r["lmmse"]["per_symbol"]   # BMD rate overall and per OFDM symbol

new = N.NeuralReceiver(n_rx=2, scheme="64qam", channels=32, stages=2)
hist = N.train_receiver(new, steps=4000, batch=32, workers=4)   # NumPy, four threads
new.save("my_receiver.json", precision="float16")
```

The third Link 3.0 module learns the receiver. A neural receiver takes the received slot of one
layer and returns the LLRs of its coded bits, replacing channel estimation, equalisation and
demapping with one network that sees the whole slot at once, so it can learn the statistics of
the channel and follow it between the DM-RS symbols.

- The network (`NeuralReceiver`) is fully convolutional over (subcarrier, symbol), in the line
  of Aït Aoudia and Hoydis and of DeepRx: a 3 x 3 input convolution to 32 feature maps, four
  pre-activation residual blocks (layer norm over the grid, ReLU, a dilated 3 x 3 convolution,
  ReLU, the same again; dilations (1, 1), (2, 2), (4, 2) and (8, 1) reach 31 subcarriers and
  13 symbols on either side, the whole slot) and a 1 x 1 output convolution to Qm LLRs. Being
  fully convolutional, a receiver trained on 6 PRBs runs on any allocation.
- Inputs per resource element, scaled so that the channel estimate has unit power: the
  received samples of each antenna, the classical channel estimate from the DM-RS (LMMSE with
  the measured delay profile, as `estimate_channel`; or LS), the matched-filter outputs
  ``conj(h) y``, ``|h|^2``, the MMSE estimate of the symbol, log10 of the noise variance
  (estimated from the DM-RS) and of ``|h|^2 / n0``, where the DM-RS and the data are, and the
  DM-RS values. The classical estimate is a starting point the network can correct, not a
  constraint: where it holds (slow channels) the network matches the classical receiver, where
  it does not (fast channels, sparse DM-RS) the network learns what is missing.
- Two stages (``stages=2``): a second network of the same shape gets, besides the inputs of the
  first, what the first one decided: the soft data symbol ``E[x]`` of every data resource element
  from its LLRs (the DM-RS value on DM-RS REs), its variance, the soft bits and the data-aided
  channel observations ``conj(E[x]) y`` per antenna. The data symbols then work as extra pilots,
  which a fast channel with one DM-RS symbol needs. Each stage is trained on its own
  cross-entropy (no gradient flows from the second stage into the first).
- Training (`train_receiver`): Adam on the binary cross-entropy of the coded bits, whose
  complement is the BMD rate (`bmd_rate`, the rate of bit-interleaved coded modulation with these
  LLRs, Aït Aoudia and Hoydis's objective). Every slot is a new TR 38.901 TDL drop (`tdl_grid`,
  the library's TDL model evaluated on the grid, 0.5 ms a slot) with a random model, delay
  spread, speed and SNR, random bits and noise; the learning rate warms up and follows a cosine.
  The networks are NumPy (`propagon.link.nn`: convolutions with dilation, layer norm, residual
  blocks, Adam, every backward pass checked against finite differences); ``workers`` threads
  process shares of every batch (with ``OPENBLAS_NUM_THREADS=1`` four threads train 3.7 times
  faster on four cores). Weights are stored as JSON (base64 float16 or float32), so the same
  receiver runs in the browser.
- Evaluation: `evaluate_receivers` scores the neural receiver and the classical ones (perfect
  CSI, LMMSE or LS with MMSE detection and the exact demapper) on the same slots, overall and per
  OFDM symbol, every receiver at its best LLR scaling (the generalised mutual information of
  mismatched decoding); ``run_coded(..., receiver=rx)`` runs the LDPC-coded link
  with common random numbers, so its BLER compares directly with ``estimator="lmmse"``.

What it shows (`examples/link/13_neural_receiver.py`; one layer, two receive antennas, 30 kHz
subcarriers at 4 GHz; the comparisons on TDL-A, a model the receiver never saw):

- The 16QAM receiver (two stages, 164,200 weights, 444 kB as float16 JSON) trained in 35 minutes
  on four cores: 4000 steps of 32 slots (128,000 TDL-B and TDL-C drops, 30 to 300 ns, 0 to
  500 km/h, -2 to 22 dB, one or two DM-RS symbols), 6 PRBs.
- BMD rate at 15 dB with one DM-RS symbol (perfect CSI 0.99): 30 km/h 0.972 against LMMSE's
  0.957, 120 km/h 0.890 against 0.682, 250 km/h 0.678 against 0.302, 500 km/h 0.475 against
  0.068. With two DM-RS symbols the two are equal up to 120 km/h (0.985 and 0.984); at 250 km/h
  0.951 against 0.917, at 500 km/h 0.708 against 0.506. On a static channel at 5 dB the neural
  receiver stays 0.009 below LMMSE (0.636 against 0.645, perfect CSI 0.662). The second stage adds
  up to 0.02 (most at 250 to 500 km/h): most of the gain is the first stage's, which learns how
  the channel moves away from its DM-RS estimate.
- The QPSK and 64QAM receivers, trained the same way (37 and 36 minutes), in the validation tables
  stored with them (`rx.info["validation"]`, TDL-A 100 ns, 32 slots per point), with one DM-RS
  symbol: QPSK at 8 dB 0.976 against LMMSE's 0.977 at 30 km/h, 0.897 against 0.827 at 120 km/h,
  0.551 against 0.089 at 500 km/h; 64QAM at 20 dB 0.936 against 0.899, 0.764 against 0.461 and
  0.359 against 0.004. With two DM-RS symbols on a slow channel the 64QAM receiver stays 0.010
  below LMMSE (0.980 against 0.990 at 30 km/h, 20 dB): the densest constellation needs the most
  precise estimate, and 4000 steps do not quite reach LMMSE's there.
- Coded link on 24 PRBs (four times the training allocation), MCS 13 (16QAM, rate 0.48), 100
  slots per point (`--full` for all but the first two): at 30 km/h with one DM-RS symbol LMMSE
  reaches 10 % BLER at 3.9 dB and the neural receiver at 4.0 dB (perfect CSI 3.4 dB). At 120 km/h
  with one DM-RS symbol LMMSE stalls at a BLER of 0.33 at 9 dB, the neural receiver reaches 10 %
  at 7.2 dB (perfect CSI below 4 dB); with two DM-RS symbols both reach it at 3.7 dB, and at
  250 km/h LMMSE at 4.5 dB and the neural receiver at 4.3 dB. At 500 km/h with two DM-RS symbols
  LMMSE never gets below a BLER of 0.56 (MCS 13) or 0.27 (MCS 10), the neural receiver reaches
  10 % at 11.2 and 7.3 dB.
- LMMSE gets worse at high SNR on fast channels (MCS 13 at 500 km/h: BLER 0.56 at 15 dB, 0.82 at
  21 dB): its error variance covers the noise, not how far the channel has moved since the DM-RS,
  so its LLRs grow over-confident. At 15 dB with one DM-RS symbol its best scaling is 0.46 at
  30 km/h, 0.12 at 120 km/h and 0.02 at 500 km/h. The neural receiver's LLRs are calibrated by
  its training: best scaling 0.93 to 1.32 (0.97 to 1.52 with two DM-RS symbols, slightly
  cautious).
- Limits: one layer (multi-user MIMO needs another structure, such as the graph network of
  Cammerer et al.); one modulation per receiver; trained at 30 kHz on TDL channels with
  uncorrelated antennas, the channel per resource element (no inter-carrier interference in
  training), 14-symbol slots with DM-RS type A on symbol 2 and two CDM groups without data;
  three DM-RS symbols or another numerology run, but outside what it learned. Training is on
  the CPU (35 to 37 minutes per receiver on four cores).

## Satellite links (Link 3.0 module 4, Link 3.0.0)

```python
from propagon import link as L
from propagon.link import ntn

reqs = ntn.pusch_requirements(kind="bundling", n_rx=2)    # TS 38.108 V20.0.0 clause 8.2, 32 rows
v = ntn.validate(reqs[0], n_tb=200)                       # simulated SNR, margin, passed
link = ntn.service_link(600e3, fc=2e9)                    # a 600 km pass, every second above 10 deg
link.doppler_hz, link.doppler_rate_hz_s, link.rtt_s
pc = ntn.precompensate(link, update_interval_s=0.1, frequency_error_ppm=0.1)
pc.summary()                                              # what the UE leaves: frequency, timing
ntn.harq_round_trip(600e3, elevation_deg=30, payload="transparent")   # HARQ processes needed

q = reqs[0]                                               # G-FR1-NTN-A3-7, a bundle of 4 slots
car, ch = L.conformance.pusch_slot(q.frc)
res = L.run_harq(car, ch, q.frc.qm, q.frc.rate, [-10, -9], channel=ntn.ntn_channel("NTN-TDLC5-200"),
                 aggregation=q.aggregation, bundling=True, cfo_hz=200, frequency_offset="estimate")
```

The fourth Link 3.0 module takes the link to a satellite. NR's non-terrestrial networks keep
the terrestrial physical layer and move the differences to where they can be handled: the user
equipment pre-compensates the Doppler shift and the delay of its service link from its GNSS
position and the satellite's ephemeris (TS 38.300 16.14.2.2), long round trips change HARQ
(16.14.2.1), and the tight link budget repeats transport blocks over slots and bundles their
DM-RS (16.14.9). The satellite access node then sees a residual frequency offset and the
channel's own fading.

- Requirements: the conducted PUSCH requirements of a satellite access node in FR1-NTN, TS
  38.108 V20.0.0 clause 8.2, all 32 rows (`pusch_requirements`; extracted from the 3GPP docx
  by `tools/extract_38108_pusch_tables.py`, with the 8 FRCs of Annex A, every one recomputed by
  `check_frc`, and the NTN-TDLA100 and NTN-TDLC5 delay profiles and channels of Annex D):
  PUSCH with HARQ (8.2.1, 70 % of the maximum throughput, 16 rows), PUSCH repetition type A
  over two slots (8.2.4, 1 % residual BLER, 8 rows) and DM-RS bundling over four slots at
  15 kHz or eight at 30 kHz (8.2.5, 70 %, 8 rows). They run on `run_harq` with the
  requirement's FRC, channel, aggregation factor and redundancy versions; the test parameters
  give the RV sequence per transmission occasion ("0,3,0,3" for repetition, "0,0,0,0" for
  bundling), whose effective sequence 0, 2, 3, 1 runs across the occasions of a transmission.
  NTN-TDLC5 has a line-of-sight tap; TS 38.108 does not give its Doppler, Propagon takes TR
  38.901's 0.7 f_D.
- Slot aggregation (`run_harq(aggregation=K)`): every HARQ transmission is K consecutive slots
  that the receiver combines in its soft buffer (`sch_combine`) and decodes once; the next
  transmission starts max(RTT, K) slots later.
- DM-RS bundling (`bundling=True`, `estimate_bundle`): the channel of every slot is estimated
  from the DM-RS of all K slots of the bundle, a Wiener filter over frequency and time with the
  delay profile measured from the DM-RS and the classical Doppler correlation J0(2 pi f_D dt)
  (the UE keeps phase continuity over the bundle, TS 38.214 6.1.7). A residual frequency offset
  f_o turns the time correlation into J0(2 pi f_D dt) e^{j 2 pi f_o dt}: the filter takes it
  as known, as a value, or estimated from the DM-RS (`estimate_frequency_offset`: a coarse
  value from the phase advance between the DM-RS symbols of a slot, unambiguous to about
  780 Hz with DM-RS symbols 2 and 11 at 15 kHz, then refined by the advance from one slot to
  the next, which needs the coarse value within half the slot rate, 500 Hz at 15 kHz).
- The service link (`service_link`): position, velocity and acceleration of the satellite on
  the circular orbit of `propagon.ntn.satellite_pass` over a user (who may move), and from them
  the distance, its rate and acceleration exactly: the delay, the round trip, the Doppler
  shift -f_c (dr/dt)/c of the uplink carrier and its rate.
- Pre-compensation (`precompensate`): the UE recomputes Doppler and timing advance every
  `update_interval_s` and holds them (or extrapolates them with the computed rates) in
  between; its GNSS position, the ephemeris and the satellite's velocity carry errors; its own
  carrier is off by up to 0.1 ppm against the ideally pre-compensated carrier (TS 38.101-5
  6.4.1); its own motion may be left out. The result is the residual frequency offset and
  timing error at the satellite, worst case of every update interval.
- HARQ over a long round trip (`harq_round_trip`): the round trip of the service link (and of
  the feeder link for a transparent payload, gateway at 10 degrees, a Propagon assumption)
  from TR 38.811's slant range, the processes a continuous transmission needs (round trip in
  slots plus 8 slots of terrestrial processing) and the share of slots one user fills with 16
  or 32 processes (TS 38.214 6.1: 16 uplink processes, up to 32 with the UE capability).

What it shows (`examples/link/14_ntn.py`; `--full` for the report
`docs/link-ntn-validation.json`; LMMSE estimation, MMSE detection, 20 LDPC iterations, the
same blocks at every SNR):

- All 32 requirements are met, and every FRC is recomputed exactly. PUSCH with HARQ (8.2.1,
  200 blocks per SNR): margins of 2.4 to 3.5 dB on the 16 rows (median 2.8 dB), close to the 1.7
  to 4.2 dB of the terrestrial requirements (Validation above), the implementation margin 3GPP
  usually leaves.
- Repetition type A (8.2.4, 1000 blocks): margins of 5.0 to 5.5 dB on all 8 rows (median
  5.3 dB). The residual BLER counts after up to four transmissions of two slots each, eight
  slots in all, and near the required SNR the first transmission already succeeds most of the
  time, so 1 % residual BLER comes about 5 dB lower. The terrestrial counterpart in TS 38.104
  (Table 8.2.7.2-1, repetition type A over two slots, TDLB100-400, required -8.4 dB) comes out
  the same way: Propagon Link needs -14.24 dB there (1000 blocks), a margin of 5.84 dB.
- DM-RS bundling (8.2.5, 200 blocks): margins of 4.7 to 5.7 dB on all 8 rows (median 5.2 dB).
  The terrestrial counterpart (TS 38.104 Table 8.2.13.2-1, eight slots on TDLA30-10, required
  -9.9 dB) leaves 1.6 dB (-11.47 dB simulated, 200 blocks): the NTN requirement leaves 3 to
  4 dB more room, although its test applies no frequency offset or other satellite impairment.
- What bundling gains (150 blocks): on the 8.2.5.2-1 row with one receive antenna (QPSK
  308/1024, 6 PRBs, four slots, NTN-TDLA100 at 200 Hz), 70 % throughput at -6.2 dB with the
  bundled estimator against -5.95 dB slot by slot (perfect CSI -7.05 dB); with two antennas -9.3
  against -8.9 dB (perfect -10.5 dB). On the terrestrial row with eight slots, -11.3 against
  -10.9 dB.
- A residual frequency offset against bundling (the same row on NTN-TDLC5 with f_D = 10 Hz, 150
  blocks): slot by slot, 200 Hz changes nothing (-5.52 against -5.53 dB); the bundle gains
  0.6 dB without offset (-6.14 dB), loses that gain at 50 Hz (-5.58 dB) and never reaches 70 %
  at 200 Hz (34 % at -2 dB), because a filter that assumes no offset averages slots whose
  phases turn by up to 260 degrees over the bundle. Estimating the offset from the DM-RS
  restores the gain (-6.15 dB; known offset -6.20 dB), and estimating it when there is none
  costs 0.08 dB.
  The UE's own 0.1 ppm is 200 Hz at 2 GHz: a bundling receiver has to track the offset.
- The pass (600 km, closest approach overhead, 2 GHz, above 10 degrees for 508 s): Doppler up to
  45.4 kHz (22.7 ppm; TR 38.811's formula gives 45.40 kHz at 10 degrees), Doppler rate up to
  581 Hz/s overhead, round trip 4.0 to 12.9 ms. Pre-compensation held for 10 ms leaves 5.8 Hz
  and 0.45 us at worst, held for 100 ms 58 Hz and 4.5 us (the cyclic prefix at 15 kHz is
  4.7 us), held for 1 s 581 Hz and 45 us; extrapolated with the rates for 1 s, 3.0 Hz and
  0.29 us. GNSS and ephemeris errors of 10 m and 0.1 m/s leave 0.7 Hz and 0.06 us; the UE's
  0.1 ppm 200 Hz; a UE at 120 km/h that leaves its own motion out 219 Hz.
- HARQ (user at 30 degrees, 15 kHz): a regenerative satellite at 600 km has a 7.2 ms round trip
  and needs 16 processes, which NR has; a transparent one (feeder link at 10 degrees) 20.1 ms
  and 29 processes: 16 processes fill 55 % of the slots, 32 all. At 1200 km 34.2 ms and 43
  processes (37 % and 74 %), at GEO 528 ms and 537 processes (3 % and 6 %): disabling HARQ
  feedback, or HARQ mode B, is the only way to fill the slots there.
- Limits: the service link only (the feeder link's Doppler and the transponder are the
  network's, as in NR); a spherical Earth without rotation; the frequency offset as a common
  phase (no inter-carrier interference, below -20 dB for offsets under 5 % of the subcarrier
  spacing) and no timing drift within a bundle; one PUSCH layer, no PUCCH or PRACH
  requirements (TS 38.108 8.3, 8.4) and no radiated requirements.

## RIS-assisted links (Link 3.0 module 4, Link 3.0.0)

```python
import numpy as np
from propagon import link as L
from propagon.link import ris as R
from propagon.link.numerology import Carrier
from propagon.ris import RIS

car = Carrier(n_rb=24, scs_khz=120)
surface = RIS(position=[0, 0, 3.0], rows=32, cols=32, fc=28e9)
rc = R.ris_channel(surface, [30, -20, 10], [5, 4, 1.5], car, direct_loss_db=30, n_rx=2)
v = R.configure(rc, bits=2)                     # most power over the band, 2-bit phases
rc.gain_db(v)                                   # dB against the best continuous configuration
est = R.estimate_cascaded(rc, snr_db=10, kind="dft", group=(4, 4))   # 65 pilot symbols
v_hat = est.configure(bits=2)
res = L.run_coded(car, 10, "qam64", [0, 2, 4], channel=rc.channel(v_hat), normalize=False)

t = np.arange(0, 2, 0.01)                       # a UE walking at 1.5 m/s, in steps of 10 ms
ue_track = np.stack([np.full_like(t, 5.0), 2 + 1.5 * t, np.full_like(t, 1.5)], 1)
track = R.ris_channel(surface, [30, -20, 10], ue_track, car, times=t, direct_loss_db=30, n_rx=2)
R.run_loop(track, 10, period=5, method="estimate", group=(4, 4),
           symbols_per_step=14 * 80).summary()   # retrained every 50 ms; 80 slots per step
```

A reconfigurable intelligent surface adds one path per unit cell to a link, so the channel is
linear in the cells' reflection coefficients: H(f) = h_d(f) + sum_m c_m(f) v_m with
c_m(f) = g_m e^{-j 2 pi f tau_m}. `propagon.ris` gives every cell's cascaded gain g_m (the path
loss model of Tang et al., exact spherical distances, the cells' pattern); this module adds the
delays across the band and everything a link does with the surface.

- The channel (`ris_channel`, `RISChannel`): the direct path (free space, weakened by a
  blockage, or removed) or any Propagon channel as the direct part, plus every cell, on the
  subcarriers of a carrier, for a receiver with several antennas or along a track. `response`
  gives the frequency response of any configuration, `channel` a `propagon.Channel` (one tap
  per cell) for the coded link of `run_coded`; responses are scaled so that the best
  configuration has unit gain, so an SNR is the SNR of the configured link.
- Configuration (`configure`): the configuration with the most received power over the band
  and the receive antennas. It starts from co-phasing every cell with the direct path, then
  updates cells in parallel rounds and finally one at a time, each update exact (the best
  phase of one cell with the others fixed has a closed form for continuous phases and is a
  search over 2^b values for b-bit phases). `quantise` and `quantisation_loss_db` give b-bit
  phases and Wu and Zhang's large-surface loss ((2^b / pi) sin(pi / 2^b))^2.
- Training (`training_patterns`, `estimate_cascaded`): the transmitter sends one pilot OFDM
  symbol per surface configuration and the receiver solves for the direct channel and every
  cell's (or cell group's) cascaded channel by least squares on every subcarrier and antenna,
  then keeps the delays the cyclic prefix covers. DFT patterns (or Hadamard ones, which 1-bit
  surfaces can set) reach the error variance n0 / T for every unknown with T symbols, against
  n0 for the direct path and 2 n0 for the cells when the cells are switched on one at a time
  (Jensen and De Carvalho); cells grouped into tiles share a reflection (Zheng and Zhang), so a
  32 x 32 surface in tiles of 4 x 4 needs 65 symbols instead of 1025.
- Beam sweeps (`steering_codebook`, `sweep`): far-field beams from the transmitter towards a
  grid of directions, one pilot symbol each; the receiver keeps the strongest. No channel
  estimate is needed, and the codebook's resolution limits the gain.
- The surface in the loop (`run_loop`): the receiver moves along its track while the surface
  is reconfigured every few slots from fresh training, a sweep or ideal knowledge; it reports
  the SNR and rate of every slot against the best configuration of that instant, and the rate
  after the training overhead.

What it shows (`examples/link/15_ris.py`, three minutes; a 32 x 32 surface of half-wavelength
cells at 28 GHz, the base station 37 m away, a two-antenna UE 6.6 m away, 24 PRBs of 120 kHz,
the direct path blocked by 30 dB):

- The surface's gain matches Tang et al.'s far-field formula to 0.01 dB for 16 x 16, 32 x 32 and
  64 x 64 surfaces in the far field (-135.69, -123.65 and -111.61 dB) and grows with the square
  of the number of cells (12 dB per doubling of the side). On the link: blocked direct path
  -122.4 dB, configured surface -102.2 dB (20 dB better; the unblocked direct path would be
  -92.4 dB), a random configuration -122.2 dB, no better than without the surface.
- b-bit phases: 3.87, 0.91 and 0.22 dB of loss for 1, 2 and 3 bits, against Wu and Zhang's
  3.92, 0.91 and 0.22 dB for a large surface. A small surface loses less with 1 bit (1.25 dB at
  8 x 8 cells on this link): the phases it needs spread over less of the circle, so one common
  rotation lines them up with the two levels.
- Training, as the loss of the configuration it gives against the ideal one: at 10 dB pilot
  SNR, DFT over 4 x 4 tiles (65 symbols) 0.33 dB, 8 x 8 tiles (17 symbols) 1.25 dB, every cell
  (1025 symbols) 0.52 dB, Hadamard over 4 x 4 tiles (128 symbols) 0.31 dB, switching tiles on
  one at a time 18.9 dB (each tile alone is buried in the noise: 21 dB more error variance than
  DFT training, as the theory says). At 0 dB, 0.75, 1.36, 7.24 and 0.41 dB; at -10 dB everything
  loses (8 x 8 DFT 6.5 dB, Hadamard over 4 x 4 tiles 3.9 dB, every cell 17.7 dB). Tiles trade
  the configuration's resolution against the training's noise: at low SNR fewer, larger
  unknowns win. A beam sweep over 512 far-field beams (32 x 16 directions) finds the best of
  them at 10 dB, 3.5 dB below the ideal configuration because the grid is coarser than the
  beams (2048 beams lose 0.3 dB; a beam steered exactly at the UE 0.1 dB, so focusing gains
  little over steering 6.6 m away), and a wrong one at -10 dB (20 dB).
- Coded link (MCS 10, 16QAM rate 0.33, DM-RS and LMMSE, 40 slots): 10 % BLER at 1.0 dB with the
  ideal configuration, 2.0 dB with 2 bits, 5.0 dB with 1 bit, 1.0 dB trained over 4 x 4 tiles
  at 10 dB, 2.0 dB over 8 x 8 tiles at 0 dB, 4.0 dB after a beam sweep, 21 dB with the surface
  off.
- In the loop (the UE walks at 1.5 m/s for 2 s, 10 dB with the ideal configuration): configured
  once, the link loses 17.2 dB (0.61 bit/s/Hz); reconfigured ideally every 10 ms it keeps
  3.98 bit/s/Hz, every 50 ms 3.94, every 200 ms 3.50 (1.6 dB lost: the focus of a 17 cm surface
  6.6 m away moves off a walking user within a few tenths of a second). Trained over 4 x 4 tiles
  every 50 ms 3.68 bit/s/Hz after 1.2 % overhead (0.8 dB loss), over 8 x 8 tiles 3.06 (0.3 %
  overhead, 3.1 dB loss), beam sweeps every 50 ms 2.03 (9.1 % overhead, 6.5 dB loss).
- Limits: no mutual coupling between cells and no angle-dependent reflection; every cell
  reflects the whole band with the same coefficient (no frequency response of the surface);
  no control delay; one transmit antenna (no joint beamforming at the base station); the
  surface's own channel to the direct part's scatterers is not modelled.

## The PyTorch engine (Link 3.1)

Link 3.1 is the first of four releases that bring Propagon Link to parity with Sionna PHY. It
puts the link blocks on PyTorch tensors: batched over any leading axes, on any device PyTorch
supports and differentiable, with the names, arguments and conventions of the NumPy blocks. A
function takes NumPy arrays or tensors and returns tensors; in double precision its results
equal the NumPy block's (the tests check every one). Install PyTorch with
`pip install propagon[torch]`; `import propagon.link` does not import it.

```python
import torch
import propagon.link as L
from propagon.link import engine as E

dev = "cuda" if torch.cuda.is_available() else "cpu"
bits = torch.randint(0, 2, (64, 4 * 1000), device=dev)        # 64 frames of 1000 16QAM symbols
x = E.modulate(bits, "16qam")
y = E.awgn(x, snr_db=8.0)
llr = E.demodulate(y, "16qam", noise_var=10 ** -0.8)           # (64, 4000), ln P(0)/P(1)

# the DL-SCH chain for a batch of transport blocks, decoded on the device
A = L.transport_block_size(4, 0.5, n_re=4000)
tb = torch.randint(0, 2, (64, A), device=dev)
cw = E.sch_encode(tb, 0.5, 16000, 4)                           # same bits as L.sch_encode
y = E.awgn(E.modulate(cw, "16qam"), snr_db=7.0)
res = E.sch_decode(E.demodulate(y, "16qam", 10 ** -0.7), A, 0.5, 4, schedule="flooding")
print(res.tb_ok.float().mean())                                # res.bits, res.llr (differentiable)
```

What the engine has:

| Block | Functions and modules | Differentiable in |
|---|---|---|
| Mapping | `modulate`, `demodulate` (exact, max-log), `Mapper`, `Demapper` | symbols, noise variance |
| OFDM | `ofdm_modulate`, `ofdm_demodulate` (NR CPs, WOLA, FFT window) | grid / signal |
| Channels | `awgn`, `apply_channel_freq`, `apply_channel_time`, `frequency_channel`, `TDLChannel` | signal, channel |
| Detection | `equalize` (ZF, MMSE), `detect` (ZF, MMSE, ML, K-best) | y, H, n0 |
| Estimation | `PilotPattern`, `ls_estimate`, `interpolate` (linear, LMMSE), `LSEstimator` | received grid |
| Coding | CRCs, `scramble` / `descramble`, `ldpc_encode`, `ldpc_decode` (layered, flooding), rate matching, `sch_encode` / `sch_decode`, polar encoding and SCL | LLRs, min-sum `alpha` / `beta` |
| Simulation | `run_coded`, `CodedLink` | everything above |

Blocks that are not ported yet (DM-RS estimation with CDM despreading, precoding codebooks,
the 6G waveforms, impairments) run on tensors through `E.numpy_block(fn)`, on the CPU and
without gradients.

### LDPC decoding schedules

`ldpc_decode(..., schedule="layered")` is the NumPy decoder on tensors: same LLRs, iterations
and early stopping. `schedule="flooding"` updates every check at once (one check update per
distinct row degree, no padding), which suits a GPU best and is what Sionna's decoder does;
it needs more iterations for the same BLER. Both are differentiable in the LLRs and in
`alpha` / `beta` of the min-sum variants. Under autograd the extrinsic tanh product is formed
from prefix and suffix products instead of a division, so punctured bits (LLR exactly 0) keep
finite gradients; without gradients the decoder divides, as NumPy does.

### Batched simulation and training

`E.run_coded` is `L.run_coded` for the data-only slot (one layer, perfect channel knowledge,
ZF/MMSE, LDPC) with all slots and SNRs of a batch in one pass. Given a `channel_factory` it
uses the NumPy simulator's random streams and returns the same result for the same `rng`;
given `fading=E.TDLChannel(...)` it draws bits, channels and noise on the device.

```python
drop = lambda r: TDL.from_3gpp("C", 300e-9).channel(n_rx=2, max_doppler=50,
                                                     times=L.channel_times(car, 1), rng=r)
a = L.run_coded(car, 16, "qam64", [4, 6, 8], n_blocks=40, channel_factory=drop, rng=1)
b = E.run_coded(car, 16, "qam64", [4, 6, 8], n_blocks=40, channel_factory=drop, rng=1)
assert (a.bler == b.bler).all()

fad = E.TDLChannel("C", 300e-9, max_doppler=50, n_rx=2).to(dev)
c = E.run_coded(car, 16, "qam64", [4, 6, 8], n_blocks=2000, fading=fad, device=dev, batch=200)
```

`E.CodedLink` is the same chain as a module. Its forward pass draws a batch on the module's
device and returns the decoder's a-posteriori LLRs and their binary cross-entropy against the
code block bits, so its LLR scale, the min-sum factors or a neural detector passed as
`detector=` train with any PyTorch optimiser:

```python
model = E.CodedLink(L.Carrier(n_rb=6, scs_khz=30), 14, fading=E.TDLChannel("C", 300e-9, 100, n_rx=2),
                    max_iter=6, algorithm="nms", alpha=1.0, schedule="flooding").to(dev)
opt = torch.optim.Adam([model.alpha, model.llr_scale], lr=0.02)
for step in range(150):
    loss = model(32, torch.tensor([6.0, 8.0]))["loss"]
    opt.zero_grad(); loss.backward(); opt.step()
```

In `examples/link/16_pytorch_engine.py` this takes the factor from 1.0 to 0.78 in 150 steps
(23 s on a laptop CPU) and the BLER at 6 / 7 / 8 dB from 0.47 / 0.083 / 0.022 to
0.39 / 0.055 / 0.017.

### Against Sionna PHY

`tools/compare_sionna_link.py` runs both libraries on the same inputs (Sionna 2.2.1, PyTorch
on the CPU; results in `docs/link-sionna-compare.json`):

* QPSK to 1024QAM: identical constellation points; exact and max-log LLRs equal to 4e-16
  (relative), with Sionna's LLR sign flipped.
* LDPC encoding with rate matching and bit interleaving: bit-exact for six codes (k = 100 to
  8448, both base graphs, 2 to 6 bits per symbol), with the same lifting sizes.
* Decoding the same channel LLRs (BPSK, AWGN, 2000 blocks per point, 20 iterations): the
  flooding decoder gives Sionna's BLER (11 of 12 points equal, one differs by one block); the
  layered decoder needs 0.25 dB or more less.

| k = 500, n = 1000 | 1.0 dB | 1.5 dB | 2.0 dB | 2.5 dB |
|---|---|---|---|---|
| Sionna (flooding) | 0.456 | 0.073 | 0.004 | 0.0005 |
| Propagon (flooding) | 0.456 | 0.0725 | 0.004 | 0.0005 |
| Propagon (layered) | 0.234 | 0.024 | 0.001 | 0 |

* Speed, 256 blocks of k = 8448, n = 12672, 20 iterations, float32 on four CPU threads:
  Sionna 16.2 s, Propagon flooding 1.1 s, layered 0.84 s (the NumPy decoder: 2.7 s). The
  test machine has no GPU, so GPU timings are not measured here.

## More codes (Link 3.2)

Link 3.2 is the second of the four releases that bring Propagon Link to parity with Sionna
PHY. It adds the classic codes beside NR's LDPC and polar codes, decoders that work on any
code, and the tools to study iterative decoding. Everything runs in NumPy (and so in the
browser demos); the decoders that are worth training or running on a GPU are also in the
PyTorch engine, with the same results.

```python
import numpy as np
import propagon.link as L
from propagon.link import conv, turbo, linear, bp, exitchart

# convolutional codes: any rate 1/n polynomials (octal), RSC codes, the LTE tail-biting code
k7 = conv.conv_code(0.5, 7)                          # (171, 133)
c = conv.conv_encode(bits, k7, "zero")              # "none", "zero" or "tail-biting"
u = conv.viterbi_decode(llr, k7, "zero")            # soft (or soft=False: hard) Viterbi
app = conv.bcjr_decode(llr, k7, "zero", algorithm="map")   # or "maxlog"; prior= for a-priori LLRs

# the LTE turbo code (TS 36.212: QPP interleaver, 12 tail bits) and its rate matching
tc = turbo.turbo_code(1024)                          # constraint_length 3..6, rate 1/3 or 1/2
c = turbo.turbo_encode(bits, tc)
e = turbo.turbo_rate_match(turbo.turbo_streams(c, tc), E=1500, rv=0)
y = turbo.turbo_codeword(turbo.turbo_rate_recover(llr_e, tc.k + 4, rv=0))
u, it = turbo.turbo_decode(y, tc, num_iter=8, crc="24A", return_iterations=True)

# linear block codes, OSD and BP on any parity-check matrix
bch = linear.bch_code(6, 3)                          # BCH (63, 45); also Hamming, Golay, RM, LDPC, alist
c = linear.linear_encode(bits, bch)
u = linear.osd_decode(llr, bch, order=2)
r = bp.bp_decode(llr, bch.H, max_iter=20, rule="bp")        # "bp-phi", "ms", "nms", "oms"

# polar BP and EXIT charts
u = L.polar_bp_decode(L.polar_rate_recover(llr_e, pc), pc, n_iter=50)
ia, ie_vn, ie_cn = exitchart.ldpc_exit_curves(H, ebno_db=1.2)
```

| Module | What it has |
|---|---|
| `conv` | Rate 1/n encoders from octal polynomials, maximum free-distance codes for K = 3 to 9, RSC codes, the LTE K = 7 code; no termination, zero termination, tail biting; Viterbi (soft, hard; wrap-around for tail biting) and BCJR (log-MAP, max-log-MAP, a-priori input) |
| `turbo` | The LTE turbo code of TS 36.212 V19.3.0 (QPP interleaver of Table 5.1.3-3 for all 188 sizes, trellis termination), constraint lengths 3 to 6 with a random interleaver for any size, rate 1/3 or punctured 1/2; iterative decoding with extrinsic scaling and CRC early stopping; LTE circular-buffer rate matching (sub-block interleavers, redundancy versions, limited buffer) and its soft inverse |
| `linear` | GF(2) tools, Hamming, Golay, BCH (any primitive narrow-sense code of length 2^m - 1, also extended), Reed-Muller, repetition, single parity check, Gallager regular LDPC, alist files; order-t OSD and exhaustive ML decoding |
| `bp` | Flooding belief propagation for any H: tanh and phi rules, min-sum, normalised and offset min-sum, weights per edge (or per edge and iteration) on the variable-to-check messages, EXIT tracking |
| `exitchart` | J-function and its inverse, mutual information of LLRs, Gaussian priors, analytic EXIT curves of LDPC codes, simulated BCJR curves, turbo and LDPC trajectories |
| `interleaving` | Random (one fixed or one per block), row-column and LTE QPP interleavers |
| `polar` | `polar_bp_decode` on the n-stage factor graph (tanh rule or min-sum, early stop), `polar_frozen`, `rm_frozen` |

In the engine: `E.conv_encode`, `E.viterbi_decode`, `E.bcjr_decode`, `E.turbo_encode`,
`E.turbo_decode` and `E.TurboDecoder` (trainable extrinsic scale), `E.bp_decode` and
`E.BPDecoder` (trainable weights), `E.bp_multiloss`, `E.polar_bp_decode`, `E.linear_encode`,
`E.osd_decode`. BCJR, turbo, BP and polar BP are differentiable in their input LLRs; their
results equal the NumPy decoders' (the tests check each one).

### Weighted belief propagation

BP is not optimal on codes with many short cycles, such as BCH codes. Weighted BP
(Nachmani et al. 2016) gives each edge a weight and learns the weights from data:

```python
import torch
from propagon.link import engine as E

dec = E.BPDecoder(bch.H, max_iter=10, trainable=True, per_iteration=True)
opt = torch.optim.Adam(dec.parameters(), lr=0.01)
for step in range(600):
    llr = ...                                        # all-zero codewords at 1 to 6 dB
    loss = E.bp_multiloss(dec(llr, keep_history=True).history, torch.zeros_like(llr))
    opt.zero_grad(); loss.backward(); opt.step()

r = bp.bp_decode(llr_np, bch.H, 10, weights=dec.weights.detach().numpy())   # trained weights in NumPy
```

On BCH (63, 45) with 10 iterations, 600 training steps (32 s on a laptop CPU) lower the block
error rate at 5 dB from 0.051 to 0.040 and at 6 dB from 0.013 to 0.0067 (about 0.5 dB), as in
the paper; at low SNR it hardly helps. OSD of order 2 is still far
better on this short code (BLER 0.02 at 3 dB against 0.38 for BP), at a much higher cost per
block.

### Against Sionna PHY

`tools/compare_sionna_codes.py` runs both libraries on the same channel LLRs (Sionna 2.2.1,
PyTorch on the CPU; results in `docs/link-codes-compare.json`):

* Convolutional codes (five codes, non-recursive and RSC, terminated or not): bit-exact
  codewords; identical Viterbi decisions; BCJR LLRs equal to 1e-14 (log-MAP) and 2e-12
  (max-log).
* LTE turbo code: bit-exact codewords for k = 40, 512, 1024 and 6144; decoding k = 1024 with 6
  iterations gives identical decisions at every Eb/N0 (log-MAP, and max-log-MAP but one bit),
  hence identical BER and BLER. Output LLRs differ only where Sionna clips extrinsic values to
  +-20.
* OSD of order 1, 2 and 3 on BCH (63, 45) and the extended Golay code: identical codewords in
  every block; on the Golay code order 2 and 3 reach the ML result.
* BP on a (3, 6)-regular LDPC code and on BCH (63, 45), four check rules: identical decisions
  (6 bits in 108,000 differ once, for the tanh rule), identical BLER. Sionna clips its output
  LLRs to +-20.
* Polar BP: the same BLER within the statistical error (the two decoders schedule the graph
  differently, so single decisions can differ near the decision boundary).
* Analytic EXIT curves of LDPC codes: equal within 3e-6.
* Speed on four CPU threads: turbo decoding of 32 blocks of k = 6144 with 6 iterations takes
  8.3 s in Sionna, 4.1 s in NumPy and 4.6 s in the engine; BP on 256 blocks of a n = 1008
  LDPC code with 20 iterations takes 0.16 s in Sionna and 0.13 s in the engine (NumPy: 2.0 s).
  No GPU timings are measured here.

## Iterative receivers (Link 3.3)

Link 3.3 is the third of the four releases that bring Propagon Link to parity with Sionna PHY.
It adds the receivers that exchange soft information: MIMO detectors that take priors and
iterate, iterative detection and decoding with a decoder that keeps its state, channel
interpolation from any pilot grid, and superimposed pilots. Everything runs in NumPy (and so
in the browser demos) and in the PyTorch engine with the same results.

```python
import numpy as np
import propagon.link as L
from propagon.link import iterative, pilots

# MIMO detection: y (n, n_rx), H (n, n_rx, n_streams); LLRs (n, n_streams, q), ln P0/P1
llr = L.ep_detect(y, H, n0, "16qam", n_iter=10, beta=0.9)            # expectation propagation
llr = L.mmse_pic_detect(y, H, n0, "16qam", prior=prior_llr, n_iter=1)  # extrinsic LLRs
llr = L.ml_detect(y, H, n0, "16qam", prior=prior_llr, method="exact")  # ML with bit priors
lg = iterative.symbol_logits(prior_llr, "16qam")                       # bits -> symbols
mean, var = iterative.soft_symbols(lg, "16qam")

# IDD: one rate-matched 5G LDPC code block per stream, MMSE-PIC with decoder feedback
code = L.ldpc_block(k=1152, e=2304, qm=4)                              # base graph 2, Z = 120
bits, info_llr = L.idd_receive(y, H, n0, "16qam", code, n_idd=3, n_bp=12)
llr_e, info, state = code.decode(llr_channel, n_iter=12, state=None)   # soft-in soft-out

# pilots for any grid: LS, then nearest / linear / time-averaged / LMMSE interpolation
pp = L.PilotPattern.block(48, 14, n_streams=1, k_step=2, symbols=(2, 11))
h_ls, err = pilots.ls_estimate(y_grid, pp, n0)                          # y_grid (..., n_rx, n_sc, n_sym)
Rf = L.tdl_frequency_covariance("C", 300e-9, 30e3, 48)
Rt = L.time_covariance(max_doppler=100.0, symbol_duration=35.7e-6, n_symbols=14)
Rs = pilots.spatial_covariance(4, spread_deg=10.0)
H_hat = pilots.interpolate(h_ls, pp, "lmmse", err, freq_cov=Rf, time_cov=Rt, space_cov=Rs)

# superimposed pilots
x = L.superimpose(data_grid, pilot_grid, alpha=0.15)                  # alpha: scalar or a map
llr, h_hat = L.superimposed_receive(y_grid, pilot_grid, 0.15, n0, "qpsk", Rf, Rt, n_iter=3)
```

| Function | What it does |
|---|---|
| `ep_detect` | Expectation propagation on the real-valued model (Cespedes et al. 2014): a Gaussian approximation per real symbol matched to its posterior on the PAM levels, damped updates, LLRs from the final cavity Gaussians; QAM; `prior_var` sets the starting variance |
| `mmse_pic_detect` | Soft-input soft-output MMSE with parallel interference cancellation (Studer et al. 2011): soft symbols from the prior, every other stream cancelled, MMSE filters from one inverse per resource element (Sherman-Morrison), demapping with the prior inside the max-log, extrinsic output; self-iterations with `n_iter`; without a prior it is soft-output LMMSE |
| `ml_detect` | ML with bit priors, max-log or exact, extrinsic output |
| `symbol_logits`, `soft_symbols`, `logits_to_llr` | Bit priors to symbol logits, symbol mean and variance, symbol logits to bit LLRs |
| `LDPCBlock`, `ldpc_block` | One 5G LDPC code block (TS 38.212 base graph chosen as for the DL-SCH, filler bits, rate matching with bit interleaving, no CRC); `decode` is a layered soft-in soft-out decoder returning a-posteriori LLRs of the transmitted bits and its check messages, so that the next call carries on from them |
| `idd_receive` | IDD: LMMSE (or EP) detection, decoding, then MMSE-PIC with the decoder's a-posteriori (or extrinsic) LLRs as prior, `n_idd` passes; non-resetting decoder unless `reset=True` |
| `PilotPattern` | Pilot positions and symbols per stream on any grid (`block` builds comb patterns) |
| `pilots.ls_estimate` | LS at the pilots with error variances `n0 / abs(p)^2` |
| `pilots.interpolate` | `"nearest"`, `"linear"` (edges held or extrapolated), either with `time_avg`, or `"lmmse"`: frequency Wiener filter per pilot symbol (joint space-frequency with `space_cov`), rescaled to an unbiased estimate, then a time Wiener filter per subcarrier; returns the error variances with `return_error` |
| `tdl_frequency_covariance`, `time_covariance`, `exponential_covariance`, `spatial_covariance` | Covariances of a TR 38.901 TDL profile, Jakes with an optional Ricean part, an exponential profile, a ULA in a Laplacian angular spread |
| `superimpose`, `superimposed_receive` | Superimposed pilots and a classical receiver: LS on every resource element, LMMSE smoothing with the data as extra noise, pilot cancellation, MRC, soft demapping, then data-aided rounds |

In the engine: `E.ep_detect`, `E.mmse_pic_detect`, `E.ml_detect`, `E.idd_receive`,
`E.ldpc_siso`, the blocks `E.EPDetector`, `E.MMSEPICDetector` and `E.IDDReceiver` (with
trainable scales of the feedback LLRs and of the forwarded decoder state per pass, as in
deep-unfolded IDD), `E.interpolate` with `frequency` `"nearest"`, `"linear"` or `"lmmse"` and
`time` `"nearest"`, `"linear"`, `"average"` or `"lmmse"`, and `propagon.link.engine.superimposed`:
a superimposed-pilot transmitter with a trainable power map, a residual CNN receiver over the
slot, the bit-metric decoding rate and a training loop. All are differentiable; the detectors,
interpolators and IDD equal the NumPy ones (LLRs saturated in the hundreds by the decoder can
differ in the last digits).

### Findings

From `examples/link/18_iterative.py` and `tools/train_superimposed.py`:

* Uncoded 4 x 8 MIMO, 16-QAM, Rayleigh: at 10 dB SNR the bit error rate is 3.6e-3 with LMMSE,
  6.6e-4 with EP, 5.7e-4 with K-best (32 paths) and 5e-4 with ML; at 14 dB EP and K-best reach
  3e-6, LMMSE 2e-4. EP gets within 0.3 dB of ML at a fraction of the cost.
* IDD, 4 users and 16 receive antennas, 16-QAM, rate 1/2 5G LDPC (k = 1152): at Eb/N0 -7 dB
  the block error rate is 0.18 with LMMSE, 0.16 with EP, 0.053 after 2 IDD passes and 0.036
  after 3; at -6 dB 0.051, 0.047, 0.010 and 0.009. In the browser demo with 4 x 4 (fully
  loaded), IDD gains about 5 dB at 10 % BLER over LMMSE.
* Pilot interpolation (TDL-C 300 ns, 30 km/h, 2 pilot symbols, 10 dB): NMSE -9.7 dB nearest,
  -11.3 dB linear, -13.4 dB linear with time averaging, -18.9 dB LMMSE and -20.0 dB LMMSE across
  the 4 antennas as well.
* Superimposed pilots (6 PRB, QPSK, 2 receive antennas, TDL-C 300 ns, 2 pilot symbols replaced
  by pilots added to every resource element, 14/12 the data): from about 5 dB SNR they carry
  more information than pilot symbols at 30 and 120 km/h (bit-metric decoding rate 1.95 against
  1.71 bits per resource element at 15 dB; the ceiling is 2 against 1.71). Below 5 dB the pilot
  symbols win. The learned version (a power map and a 375,810-weight CNN receiver trained for
  3,000 steps, 19 minutes on four CPU threads) is better than the classical superimposed
  receiver from 0 to 5 dB (0.98 against 0.91 at 0 dB, 30 km/h) and 0.02 to 0.05 below it above
  10 dB, where the classical receiver's data-aided rounds already estimate the channel well.
  The learned power map puts 3 to 34 % of the power into pilots (mean 17 %).
* Bug fixed: K-best set a bit's LLR to zero when every surviving path agreed on it, so its hard
  decision was random; that gave K-best with 16 paths an error floor near 5e-3. A missing
  counter-hypothesis now gets at least 20 n0 of metric (LLR magnitude 20).

### Against Sionna PHY

`tools/compare_sionna_iterative.py` runs Sionna 2.2.1 and Propagon on identical inputs and
writes `docs/link-iterative-compare.json` (Sionna LLRs flipped to ln P0/P1):

* EP detector (QPSK, 16-QAM, 64-QAM, 10 iterations, damping 0.9): LLRs within 2e-6 relative,
  identical decisions, when Propagon starts from Sionna's sample variance of the PAM levels
  (`prior_var`); the default starts from their true energy, which changes the LLRs slightly but
  not the decisions.
* MMSE-PIC (1 and 3 self-iterations, max-log and exact, with priors): within 5e-12. ML with bit
  priors: within 3e-14.
* LS with nearest, linear and time-averaged linear interpolation (edges extrapolated, as Sionna
  does): within 2e-15. TDL-C frequency covariance and Jakes time covariance: within 4e-16. LMMSE
  channel estimation on TDL-C: NMSE -11.67 / -18.85 / -27.55 dB at 0 / 10 / 20 dB in both.
* IDD (4 x 16, 16-QAM, rate 1/2, 2,560 code blocks per point on the same channels and noise,
  12 decoder iterations per pass): every receiver ranks the same and each IDD pass gains the
  same in both. Propagon's block error rates are lower because its decoder is layered, which
  converges in about half the iterations of Sionna's flooding decoder: at -7 dB with
  sum-product, LMMSE 0.315 (Sionna) against 0.193, IDD with 3 passes 0.063 against 0.044; with
  min-sum 0.474 against 0.358 and 0.227 against 0.192.
* Run time on four CPU threads, 20,000 vectors of 16 x 4 with 16-QAM: EP 0.55 s in Sionna,
  0.54 s in NumPy, 0.37 s in the engine; MMSE-PIC 0.34 s, 0.36 s and 0.21 s. No GPU timings are
  measured here.

## End-to-end learning and other channels (Link 3.4)

Link 3.4 is the last of the four releases that bring Propagon Link to parity with Sionna PHY:
pulse shaping, the binary channels of coding theory, the optical fibre, and constellations of
any shape, trainable end to end. Everything runs in NumPy (and so in the browser demos) and in
the PyTorch engine with the same results.

```python
import numpy as np
from propagon.link import pulse, discrete, optical as O
from propagon.link.constellations import Constellation, awgn_information, awgn_bmd_rate

rrc = pulse.Filter.rrc(span=16, sps=4, beta=0.22, window="hann")    # .rc, .sinc, Filter(taps, sps)
tx = rrc(pulse.upsample(symbols, 4), "full")                         # pulse shaping
rx = pulse.downsample(rrc(tx, "full", conjugate=True), 4, offset=rrc.length - 1, n_symbols=n)
f, p = pulse.empirical_psd(tx, oversampling=4)
print(pulse.empirical_aclr(tx, 4), rrc.aclr(), rrc.isi())

llr = discrete.bsc(bits, 0.05, rng, llr=True)                        # z_channel, bec, bmc(x, p0, p1)
print(discrete.bsc_capacity(0.05), discrete.bmc_capacity(0.0, 0.2))  # (capacity, P(x = 1))

span = O.SSFM(alpha=0.046, beta_2=-21.67, gamma=1.27, length=80, n_ssfm=40, sample_duration=15.625)
amp = O.EDFA(g=np.exp(0.046 * 80), f=10 ** 0.5, dt=15.625e-12)
y = O.link(x, [span], [amp], n_spans=10, rng=rng)                    # x in sqrt(W), 1 ps time unit
z = O.dbp(y, span, n_spans=10, steps_per_span=4)                     # or O.cd_compensate(y, beta_2, 800, dt)

c = Constellation.qam(4)                                              # .pam, .psk, .apsk, Constellation(points)
llr = c.demap(c.map(bits) + noise, n0, "exact", prior=None, probs=None)
print(awgn_information(c, 10.0), awgn_bmd_rate(c, 10.0))

from propagon.link.engine import e2e, optical as EO, pulse as EP     # PyTorch
t = e2e.Constellation("16qam", center=True)                           # trainable points
e2e.train_geometric(t, snr_db=10.0, steps=800)                        # max BMD rate on AWGN
s = e2e.Constellation("64qam", probabilistic=True)
e2e.train_probabilistic(s, snr_db=12.0, steps=500)                    # learned symbol probabilities
e2e.train_rl(t, e2e.NeuralDemapper(4), channel, n0)                   # no channel gradient needed
net = EO.LearnedDBP(-21.67, 1.27, 0.046, 80, n_spans=10, steps=1, sample_duration=15.625)
flt = EP.Filter.rrc(4, 8, 0.22, trainable=True)                       # learn taps: flt.aclr(), flt.isi()
```

| Module | What it has |
|---|---|
| `pulse` | `rc_pulse`, `rrc_pulse`, `sinc_pulse`; `Filter` (taps, oversampling, window, unit energy; `coefficients`, `__call__(x, padding, conjugate)`, `response`, `aclr(f_min, f_max)`, `isi`); `window` (Hann, Hamming, Blackman, Kaiser, custom); `convolve` (full, same, valid); `upsample`, `downsample`; unitary `fft` / `ifft`; `empirical_psd`, `empirical_aclr` |
| `discrete` | `bmc(x, p0, p1)`, `bsc`, `z_channel`, `bec` (binary or bipolar inputs, per-position probabilities, LLR outputs clipped to `llr_max`); `bmc_information`, `bmc_capacity`, `bsc_capacity`, `bec_capacity`, `z_capacity` |
| `optical` | `SSFM` (symmetric split-step Fourier: attenuation, dispersion, Kerr nonlinearity, Manakov for two polarisations, distributed Raman amplification with noise, fixed or adaptive steps, Hamming edge window); `EDFA` (gain, noise figure, ASE per polarisation); `link`; `cd_compensate`; `dbp`; `alpha_from_db`, `beta2_from_dispersion`, `time_frequency` |
| `constellations` | `Constellation` (point `i` carries the bits of `i`, MSB first; `qam`, `pam`, `psk`, `apsk`, `from_scheme`; `normalize`, `center`; `map`, `logits`, `demap` with priors and symbol probabilities, `hard`); `awgn_information`, `awgn_bmd_rate` (Gauss-Hermite quadrature, with shaping); `random_symbols` |

In the engine: `engine.pulse` (the same functions on tensors and a `Filter` module with
trainable taps or window; `aclr` and `isi` are differentiable), `engine.discrete` (the channels
with a straight-through relaxed Bernoulli, so a loss after the channel has gradients with respect
to the input bits and the flip probabilities), `engine.optical` (`SSFM` with optionally trainable
alpha, beta_2 and gamma, `EDFA`, `cd_compensate`, and `LearnedDBP`: back-propagation with a few
steps per span whose step lengths, nonlinear coefficients and per-step phase corrections are
trained), and `engine.e2e` (`Constellation` with trainable points and, for probabilistic
shaping, trainable symbol probabilities; `map_bits`, `symbol_logits`, `demap`; `NeuralDemapper`;
`train_geometric`, `train_probabilistic`, `train_rl`; `bmd_rate`).

### Findings

From `examples/link/19_e2e.py` and `tools/train_e2e.py` (`docs/link-e2e.json`):

* Root raised cosine, roll-off 0.22, 8 samples per symbol: with its matched filter the residual
  ISI is -17 dB for a 4-symbol span, -34 dB for 8, -43 dB for 16 and -53 dB for 32. A Hann window
  cuts the power beyond 1/T from -31 to -52 dB at a 4-symbol span (from -54 to -101 dB at 16)
  but raises the ISI (to -16 and -30 dB), because it bends the pulse away from Nyquist. The ACLR
  in [-1/2T, 1/2T] stays near -13.8 dB: most of it is the roll-off itself. In the engine, a
  4-symbol RRC trained on the far leakage plus the ISI halves the leakage beyond 0.7/T and cuts
  the ISI from -17 to -25 dB.
* A rate-1/2 5G LDPC code (k = 576) reaches 10 % BLER at p = 0.09 on the binary symmetric channel
  (capacity limit 0.11), 0.23 on the Z-channel (limit 0.30) and 0.43 on the erasure channel
  (limit 0.50).
* 16-QAM, 32 GBd, single channel, 10 x 80 km of standard fibre, EDFA noise figure 5 dB: the best
  effective SNR is 19.4 dB with dispersion compensation (at -2 dBm launch power), 20.2 dB with
  back-propagation at one step per span, 21.9 dB at two steps, 21.5 dB with learned
  back-propagation at one step per span and 22.6 dB at two; back-propagation with 40 steps per
  span keeps rising to 28.5 dB at 8 dBm, since a single channel with little amplifier noise has
  no nonlinear noise floor in this range. At 6 dBm the learned versions gain 5.1 dB (one step)
  and 2.5 dB (two steps) over ordinary back-propagation with the same steps: learning one step
  per span is worth as much as doubling the steps.
* Geometric shaping, started from the standard constellation, raises the BMD rate on AWGN: 8
  points against 8-PSK by 0.03, 0.12 and 0.07 bits at 4, 8 and 12 dB; 16 points against 16-QAM
  by 0.04, 0.013 and 0.007 bits at 6, 10 and 14 dB; 64 points against 64-QAM by 0.12 and 0.09
  bits at 12 and 16 dB. Started from random points (3,000 steps) the optimiser finds points with
  more mutual information than 16-QAM (3.168 against 3.164 bits at 10 dB) but a worse labelling
  for bit-wise decoding (BMD rate 3.03): start from a good constellation.
* Probabilistic shaping of 64-QAM (500 steps, Gumbel-softmax) raises the BMD rate by 0.05, 0.14,
  0.18, 0.16 and 0.07 bits at 6, 9, 12, 15 and 18 dB, closing about half of the gap to capacity
  in the middle of the range (3.96 against 4.07 bits at 12 dB).
* Training without a channel model (policy gradient for the transmitter, gradient for a neural
  demapper, 3,000 steps from random points at 10 dB) reaches a BMD rate of 3.045 bits with an
  exact demapper, against 3.072 for the same set-up trained with the channel gradient and 3.164
  for 16-QAM.

### Against Sionna PHY

`tools/compare_sionna_e2e.py` runs Sionna 2.2.1 and Propagon on identical inputs and writes
`docs/link-e2e-compare.json`:

* Raised-cosine and root-raised-cosine taps (5 roll-offs, 3 spans, 4 windows): within 2e-8
  (Sionna samples the tap times in single precision); filter ACLR within 1.3e-7 relative; sinc
  taps within 3e-8. Convolution (full, same, valid) within 1e-14; upsampling and downsampling
  identical; empirical PSD and ACLR within 5e-16 relative. Sionna counts frequency bins on an
  edge of the band in neither part of the ACLR; Propagon does the same.
* Binary symmetric, Z and memoryless channels: identical LLR values (for example +-2.5867 at
  p = 0.07; Sionna saturates the Z channel's certain 1 at -35.8 like Propagon), flip and erasure
  rates within the statistical error.
* Fibre: with fixed steps the outputs agree within 5e-15 relative (also with an edge window, for
  Manakov and without nonlinearity); with adaptive steps within 1.7 %: the step widths follow
  the peak sample, which rounding moves after some 50 steps, so the two runs take 245 and 247
  steps. EDFA and Raman noise powers equal the formula in both. Run time for 64 x 8192 samples
  and 200 steps on four CPU threads: Sionna 2.4 s, NumPy 5.1 s, engine 1.6 s.
* QAM (4 to 256 points) and PAM (2 to 8) points and labels identical; mapping of custom points
  identical; exact and max-log demapping of custom points within 2e-14, also with priors (both
  return a-posteriori LLRs then).
* Sionna has trainable points but no training routines; Propagon adds geometric and
  probabilistic shaping, channel-free training and learned back-propagation.

## Every waveform and multiple access (Link 3.5)

Five modules: `multicarrier` (filtered and windowed waveforms), `noma`, `scma`, `ratesplitting`
and `widecarrier`. They complete the waveforms of Link 2.1 (DFT-s-OFDM, OTFS, AFDM, OCDM) and the
multiple-access schemes studied for 5G and 6G.

```python
import numpy as np
from propagon import link as L
from propagon.link import multicarrier as M, noma, ratesplitting as R, waveforms as W

# Waveforms: the same 24 subcarriers, shaped seven ways
a = M.multicarrier("cp-ofdm", n_sc=24, n_sym=14, scs=15e3, nfft=128)     # also wola, ufmc, f-ofdm, gfdm
b = M.multicarrier("fbmc-phydyas", 24, 14, 15e3, 128)                    # or fbmc-hermite
print(M.leakage(a, 1), M.leakage(b, 1), M.guard_band(b, -45))            # dB, dB, Hz
f, psd = M.spectrum(b)
ch = W.tdl_channel("C", 300e-9, 4e9, 500 / 3.6)
r = L.run_multicarrier([a, b], ch, snr_db=[10, 20], mcs=(4, 0.5), n_frames=20)
other = M.multicarrier("cp-ofdm", 12, 14, 30e3, 64, first=7)             # another numerology next door
print(10 * np.log10(M.neighbour_interference(a, other, offset=37).mean()))

# NOMA
near, far = noma.noma_rates(20, 0, far_power=0.8)
d = L.run_downlink_noma(20, 3, 0.8, near=("16qam", 0.6), far=("qpsk", 0.4))
u = L.run_uplink_noma(n_users=6, tbs=160, snr_db=[-6, -5, -4], spreading="chirp", sf=2)
print(u.bler, noma.company_results(case=2, n_users=6)["median"])         # TR 38.812 companies

# SCMA, rate splitting
s = L.run_scma("huang-c", ebno_db=[6, 8, 10], channel="awgn")            # also "uplink", "downlink"
H = np.exp(-1j * np.outer([0, np.pi / 9], np.arange(4)))                 # 2 users, 4 antennas
p = L.optimize_precoders(H, power=100, scheme="rsma")                    # sdma, noma, oma; samples= for errors
print(p.sum_rate, p.common_power, R.dpc_sum_rate(H, 100))
link = R.run_precoded_downlink(H, p.precoders)                           # LDPC-coded, with cancellation

# Beyond NR
c = L.WideCarrier(bandwidth_mhz=400, scs_khz=30)                         # 1055 RB, 16384-point FFT
r = L.run_coded(L.WideCarrier(300, 1920), 4, "qam64", [8])               # works wherever a Carrier does
t = L.numerology_tradeoff([120e3 * 2 ** k for k in range(7)], bandwidth=2e9, max_doppler=3.9e3,
                          delays=[0, 20e-9, 60e-9], powers=[1, .1, .01],
                          phase_noise=L.PhaseNoise.from_3gpp("38.803-ex2", 140e9, "ue"))
```

### Models

* **Waveforms.** Every waveform is a linear modulator `T` and a linear receiver `W`, so
  `link_matrices` gives the exact gain, interference and noise of every symbol through any
  Propagon channel, and `neighbour_interference` the exact interference from another signal of any
  waveform, spacing and time offset. Transmit power per subcarrier is the same for all. UFMC
  filters sub-bands of 12 subcarriers with a 40 dB Dolph-Chebyshev filter; filtered OFDM filters
  the band with a half-symbol windowed sinc at both ends; FBMC uses offset QAM with the PHYDYAS or
  the Hermite prototype; GFDM sends blocks of 7 sub-symbols with roll-off 0.3 and a matched,
  zero-forcing or MMSE receiver. `run_multicarrier` codes them with the NR LDPC code.
* **Downlink NOMA.** Rates, exact QPSK error rates and a coded link in which the near user decodes,
  re-encodes and removes the far user's block (and removes nothing if decoding fails).
* **Uplink NOMA.** The set-up of TR 38.812 Table A.1-1: blocks of 10 to 75 bytes, spread over 1 to
  12 subcarriers (Welch-bound, chirp or MUSA-type sequences), separate TDL channels, a joint MMSE
  receiver over sequence and antennas with hard interference cancellation. The TR's spreadsheet of
  company curves ships as `data/ts38812_noma.json` (`tools/extract_38812_noma.py`).
* **SCMA.** Two published 6-user, 4-resource codebooks, exact or max-log message passing, joint
  maximum likelihood as the reference, union bounds, uncoded and coded links.
* **Rate splitting.** `optimize_precoders` climbs the exact gradient of the weighted sum rate from
  several starting points, for perfect channel knowledge or on average over channel errors. The
  problem is not convex, so it returns a good local optimum; RSMA never returns less than the SDMA
  or NOMA solution it starts from.
* **Wide carriers.** `WideCarrier` lifts the 275-block, 4096-point and 15 to 960 kHz limits.
  `numerology_tradeoff` gives phase noise, delay-spread and Doppler interference per spacing.

### Findings

From `examples/link/20_waveforms_multiaccess.py`, 24 subcarriers of 15 kHz unless noted:

| Waveform | Efficiency | Leakage 1 subcarrier away | Guard for -45 dB | 30 kHz neighbour, 15 kHz guard |
|---|---|---|---|---|
| CP-OFDM | 0.934 | -20.6 dB | not reached | -18.4 dB |
| WOLA | 0.934 | -21.3 dB | 616 kHz | -19.3 dB |
| UFMC | 0.934 | -24.1 dB | 197 kHz | -20.4 dB |
| Filtered OFDM | 0.934 | -27.4 dB | 71 kHz | -24.6 dB |
| GFDM | 0.990 | -28.4 dB | not reached | -26.7 dB |
| FBMC, Hermite | 1.000 | -47.3 dB | 32 kHz | -40.0 dB |
| FBMC, PHYDYAS | 1.000 | -75.5 dB | 11 kHz | -67.7 dB |

* Next to an unsynchronised neighbour 15 dB stronger with a 15 kHz guard, 64QAM rate 1/2 fails on
  CP-OFDM, WOLA and UFMC at any SNR, and decodes on filtered OFDM, GFDM and FBMC (20 frames per
  point). Synchronised and alone, the waveforms perform alike: there FBMC's gain is the prefix it
  saves (7 %), and an isolated 14-symbol frame loses more than that to filter tails (burst
  efficiency 0.80).
* At 500 km/h (4 GHz, TDL-C 300 ns, 30 dB) the mean SINR is 20 to 23 dB for all but GFDM (9 dB):
  its 7-symbol blocks are equalised with one coefficient per frequency bin while the channel
  changes within the block.
* Peak power is the same for all of them: with 24 subcarriers the signal is close to Gaussian.
* Downlink NOMA, near user at 20 dB and far user at 0 dB: for a far rate of 0.5 bit/s/Hz the near
  user gets 5.41 bit/s/Hz against 3.33 when the band is split.
* SCMA at 150 % load: bit error rate 2.0e-3 at Eb/N0 = 8 dB and 6.9e-5 at 10 dB, against union
  bounds of 2.5e-3 and 7.1e-5; message passing takes the same decisions as maximum likelihood on
  99.9 % of the bits. These are for codebook C. On codebook B at 10 dB the loops of the factor graph
  cost message passing a factor of two: 3.1e-4 against 1.3e-4 for maximum likelihood (bound 1.5e-4).
* Rate splitting with four antennas at 20 dB: users 20 degrees of phase step apart get 11.69
  bit/s/Hz against 9.87 with SDMA and 8.65 with NOMA (capacity 12.59); at 60 degrees the common
  stream is switched off and RSMA equals SDMA. With two antennas, 30 dB and a channel error of
  -12 dB: 12.65 against 11.14.
* At 140 GHz over 2 GHz of bandwidth with the TR 38.803 oscillators and paths up to 60 ns, the best
  spacing is 3840 kHz: below it phase noise dominates, above it the delay spread.

### Uplink NOMA against the 3GPP companies

`tools/compare_38812_noma.py` runs cases 1 to 5 of the TR (700 MHz, two receive antennas, six resource
blocks, ideal channel estimation, 300 slots per point) with chirp sequences at spreading factors 1, 2
and 4. SNR in dB at 10 % block errors, best spreading factor, against the companies' curves:

| Case | Block | Users | Spreading | Propagon | Companies, lowest | Median | Highest |
|---|---|---|---|---|---|---|---|
| 1 | 10 bytes | 12 | 4 | -7.04 | -7.04 | -6.63 | -6.35 |
| 1 | 10 bytes | 24 | 2 | -6.70 | -6.86 | -6.35 | -5.20 |
| 2 | 20 bytes | 6 | 2 | -5.32 | -5.15 | -4.86 | -3.98 |
| 2 | 20 bytes | 12 | 1 | -4.79 | -4.88 | -4.52 | -3.66 |
| 3 | 40 bytes | 6 | 1 | -1.15 | -1.42 | -0.79 | 1.14 |
| 3 | 40 bytes | 10 | 2 | 0.30 | -0.72 | 0.62 | 1.38 |
| 4 | 60 bytes | 6 | 1 | 1.73 | 0.78 | 1.62 | 2.69 |
| 4 | 60 bytes | 8 | 2 | 3.98 | 1.89 | 3.84 | 6.17 |
| 5 | 75 bytes | 4 | 1 | 2.56 | 2.22 | 3.14 | 6.21 |
| 5 | 75 bytes | 6 | 2 | 4.96 | 2.98 | 4.99 | 6.59 |

In all ten cases Propagon needs no more SNR than the highest company, and in eight no more than the
median; case 4 is, with both 6 and 8 users, 0.1 dB above it. Spreading factor 4 is competitive only for the
smallest blocks, because it leaves fewer coded bits. At spreading factor 1 with 8 users of 60 bytes the
receiver does not reach 10 % in the range tested (up to 7.8 dB): the antennas alone cannot separate that many.

### Limits

Single antenna and perfect channel knowledge for `run_multicarrier`, which also gives the
receiver the exact interference level of each symbol; ideal channel estimation, known users and
synchronous arrival for uplink NOMA (no activity detection); no trained SCMA codebooks; one-layer
rate splitting for single-antenna users.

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
- 3GPP TS 38.211 V19.5.0 Clauses 5.2.1-5.2.2 (sequences), 6.3.1.1 / 7.3.1.1 (scrambling),
  6.4.1.1 (PUSCH DM-RS), 6.4.1.4 (SRS), 7.4.1.1 (PDSCH DM-RS), 7.4.1.2 (PT-RS), 7.4.1.5
  (CSI-RS); TS 38.214 V19.5.0 Tables 4.1-1, 4.1-2, 4.1-2A, 6.2.2-1 (power ratios) and
  Clauses 5.1.6.2-5.1.6.3 (CDM groups without data, PT-RS density). Tables in
  `propagon/link/data/ts38211_rs.json` (`tools/extract_38211_rs_tables.py`; table cells that
  are equation pictures in the docx were rendered and read, and the tool stops on any other).
- 3GPP TS 38.104 V20.1.0 Clause 8.2.1 (PUSCH performance requirements, Tables 8.2.1.1-1 and
  8.2.1.2-1 to -20), Annex A (Tables A.3-2 to A.14-1, FR1 PUSCH FRCs) and Annex G (Tables
  G.2.1.1-2 to -4, G.2.2-1, G.2.3.1.2-4: delay profiles, Doppler, correlation);
  `propagon/link/data/ts38104_pusch.json` (`tools/extract_38104_pusch_tables.py`).
- 3GPP TS 38.214 V19.5.0 Clauses 5.2.1.4 (subbands, Table 5.2.1.4-2), 5.2.2.2.1 (Type I
  single panel, Tables 5.2.2.2.1-1 to -12), 5.2.2.2.3 (Type II, Tables 5.2.2.2.3-1 to -5),
  5.2.2.2.5 (enhanced Type II, Tables 5.2.2.2.5-1 to -5) and 5.1.2.3 (PRB bundling);
  `propagon/link/data/ts38214_csi.json` (`tools/extract_38214_csi_tables.py`). TS 38.211
  V19.5.0 Table 7.3.1.3-1 (two codewords).
- 3GPP TS 38.211 V19.5.0 Clauses 7.3.3 (PBCH), 7.4.1.4 (PBCH DM-RS), 7.4.2 (PSS, SSS), 7.4.3
  (SS/PBCH block, Table 7.4.3.1-1); TS 38.212 V19.4.0 Clause 7.1 (BCH, Table 7.1.1-1) and
  Table 6.3.1.1.2-6; TS 38.213 V19.5.0 Clause 4.1 (candidate SS/PBCH blocks); TS 38.214
  V19.5.0 Clause 5.2.1.4.3 (L1-RSRP reporting); TS 38.215 V19.4.0 Clauses 5.1.1, 5.1.2
  (SS-RSRP, CSI-RSRP); TS 38.133 V20.1.0 Tables 10.1.6.1-1, -2 (report mapping); TS 38.331
  V19.4.0 Clause 6.2.2 (MIB); TS 38.104 V20.1.0 Table 5.1-1 (frequency ranges); TR 38.802
  V14.2.0 Clause 6.1.6.1 (P-1, P-2, P-3). Tables in `propagon/link/data/beam_management.json`
  (`tools/extract_beam_tables.py`).
- O. El Ayach, S. Rajagopal, S. Abu-Surra, Z. Pi, R. W. Heath Jr., "Spatially sparse
  precoding in millimeter wave MIMO systems", IEEE Trans. Wireless Commun. 13(3), 2014,
  arXiv:1305.2460 (OMP hybrid precoding).
- M. Cui, L. Dai, "Channel estimation for extremely large-scale MIMO: far-field or
  near-field?", IEEE Trans. Commun. 70(4), 2022, arXiv:2108.07581 (polar-domain codebook).
- Y. Li, L. J. Cimini, N. R. Sollenberger, "Robust channel estimation for OFDM systems with
  rapid dispersive fading channels", IEEE Trans. Commun. 46(7), 1998 (frequency Wiener filter,
  uniform delay profile as the robust model).
- K.-W. Wong, C.-Y. Tsui, R. S.-K. Cheng, W.-H. Mow, "A VLSI architecture of a K-best lattice
  decoding algorithm for MIMO channels", IEEE ISCAS 2002; B. M. Hochwald, S. ten Brink,
  "Achieving near-capacity on a multiple-antenna channel", IEEE Trans. Commun. 51(3), 2003
  (max-log LLRs from a candidate list).
- Y. Polyanskiy, H. V. Poor, S. Verdu, "Channel coding rate in the finite blocklength regime",
  IEEE Trans. Inf. Theory 56(5), 2010 (normal approximation).

- 3GPP TS 38.214 V19.5.0 Tables 5.2.2.1-1 to -5 (CQI), 5.1.2.1-2 (redundancy version), 5.3-1,
  5.3-2 (N1) and Clauses 5.2.2.1, 5.2.2.5 (CSI reference resource), 5.3 (processing time);
  TS 38.212 V19.4.0 Clause 7.3.1.2.2 (DCI format 1_1); TS 38.213 V19.5.0 Clause 9.2.3 (K1);
  TS 38.331 V19.4.0 CSI-ReportPeriodicityAndOffset and dl-DataToUL-ACK. Tables in
  `propagon/link/data/link_adaptation.json` (`tools/extract_adaptation_tables.py`); AWGN
  curves in `propagon/link/data/link_awgn.json` (`tools/calibrate_awgn.py`).
- G. Caire, G. Taricco, E. Biglieri, "Bit-interleaved coded modulation", IEEE Trans. Inf.
  Theory 44(3), 1998 (BICM mutual information).
- K. Brueninghaus, D. Astely, T. Salzer, S. Visuri, A. Alexiou, S. Karger, G.-A. Seraji, "Link
  performance models for system level simulations of broadband radio access systems", IEEE
  PIMRC 2005 (MIESM).
- M. Nakamura, Y. Awad, S. Vadgama, "Adaptive control of link adaptation for high speed
  downlink packet access (HSDPA) in W-CDMA", WPMC 2002 (outer-loop link adaptation).

- 3GPP TR 38.803 V14.5.0 Clauses 6.1.10 and 6.1.11 (phase noise models, Tables 6.1.10-1,
  6.1.10.1-2, 6.1.10.1-3, 6.1.11.2-1) and Annex A.1 (PA models); TR 38.808 V17.0.0 Clause 4.2.3
  (phase noise sets 1 and 2, BS fit); TS 38.104 V20.1.0 Clauses 6.5 (frequency error, EVM, time
  alignment error), 6.6.3 and 9.7.3 (ACLR), 9.6 (FR2 EVM) and Annexes B and C (EVM
  measurement); TS 38.101-1 V20.1.0 Clauses 6.4.1, 6.4.2 (frequency error, EVM, carrier
  leakage, IQ image) and 6.5.2.4.1 (ACLR). `propagon/link/data/impairments.json`
  (`tools/extract_impairment_tables.py`).
- J. Max, "Quantizing for minimum distortion", IRE Trans. Inform. Theory, 1960 (uniform
  quantizer step sizes the tests compare with).

- Ericsson, "System-level evaluation of OFDM - further considerations", 3GPP TSG-RAN WG1 #35,
  R1-031303, November 2003 (EESM).
- S. ten Brink, "Convergence behavior of iteratively decoded parallel concatenated codes",
  IEEE Trans. Commun. 49(10), 2001 (mutual information of Gaussian LLRs, the J function).
- G. Liva, M. Chiani, "Protograph LDPC codes design based on EXIT analysis", IEEE Globecom
  2007, pp. 3250-3254, doi:10.1109/GLOCOM.2007.616 (protograph EXIT analysis, used for
  incremental redundancy).
- The MIESM of Brueninghaus et al. (2005) and the normal approximation of Polyanskiy, Poor and
  Verdu (2010) above.

- R. Hadani, S. Rakib, M. Tsatsanis, A. Monk, A. J. Goldsmith, A. F. Molisch, R. Calderbank,
  "Orthogonal time frequency space modulation", IEEE WCNC 2017, doi:10.1109/WCNC.2017.7925924.
- P. Raviteja, K. T. Phan, Y. Hong, E. Viterbo, "Interference cancellation and iterative
  detection for orthogonal time frequency space modulation", IEEE Trans. Wireless Commun.
  17(10), 2018, pp. 6501-6515, arXiv:1802.05242 (OTFS with rectangular pulses).
- P. Raviteja, K. T. Phan, Y. Hong, "Embedded pilot-aided channel estimation for OTFS in
  delay-Doppler channels", IEEE Trans. Veh. Technol. 68(5), 2019, pp. 4906-4917,
  arXiv:1808.08360.
- A. Bemani, N. Ksairi, M. Kountouris, "Affine frequency division multiplexing for next
  generation wireless communications", IEEE Trans. Wireless Commun. 22(11), 2023,
  arXiv:2204.12798 (AFDM, its prefix, parameters and embedded pilot; Fig. 9a is the check).
- X. Ouyang, J. Zhao, "Orthogonal chirp division multiplexing", IEEE Trans. Commun. 64(9), 2016,
  pp. 3946-3957, arXiv:1601.06576.
- G. Berardinelli, F. M. L. Tavares, T. B. Sorensen, P. Mogensen, K. Pajukoski, "Zero-tail
  DFT-spread-OFDM signals", IEEE Globecom Workshops 2013, pp. 229-234,
  doi:10.1109/GLOCOMW.2013.6824991.

- C. Sturm, W. Wiesbeck, "Waveform design and signal processing aspects for fusion of wireless
  communications and radar sensing", Proc. IEEE 99(7), 2011, pp. 1236-1259,
  doi:10.1109/JPROC.2011.2131110 (OFDM radar by spectral division, resolution, prefix range).
- F. Liu, Y. Zhang, Y. Xiong, S. Li, W. Yuan, F. Gao, S. Jin, G. Caire, "CP-OFDM achieves the
  lowest average ranging sidelobe under QAM/PSK constellations", arXiv:2407.06691 (v3, 2025;
  Propositions 1 and 2, Theorems 1 and 2, Corollary 3, the kurtosis values of Table II).
- L. Gaudio, M. Kobayashi, G. Caire, G. Colavolpe, "On the effectiveness of OTFS for joint
  radar parameter estimation and communication", IEEE Trans. Wireless Commun. 19(9), 2020,
  pp. 5951-5965, doi:10.1109/TWC.2020.2998583, arXiv:1910.01896 (maximum-likelihood range and
  velocity on data frames, the Cramer-Rao bound).
- H. M. Finn, R. S. Johnson, "Adaptive detection mode with threshold control as a function of
  spatially sampled clutter-level estimates", RCA Review 29(3), 1968, pp. 414-464; H. Rohling,
  "Radar CFAR thresholding in clutter and multiple target situations", IEEE Trans. Aerosp.
  Electron. Syst. 19(4), 1983, pp. 608-621.
- 3GPP TR 38.901 V19.5.0 Clause 7.9 (ISAC channels), through `propagon.isac`.

- F. Ait Aoudia, J. Hoydis, "End-to-end learning for OFDM: from neural receivers to pilotless
  communication", IEEE Trans. Wireless Commun. 21(2), 2022, pp. 1049-1063, arXiv:2009.05261
  (the fully convolutional neural receiver, BMD-rate training, TDL-B/C training and TDL-A tests).
- M. Honkala, D. Korpi, J. M. J. Huttunen, "DeepRx: fully convolutional deep learning receiver",
  IEEE Trans. Wireless Commun. 20(6), 2021, pp. 3925-3940, arXiv:2005.01494.
- S. Cammerer, F. Ait Aoudia, J. Hoydis, A. Oeldemann, A. Roessler, T. Mayer, A. Keller, "A
  neural receiver for 5G NR multi-user MIMO", IEEE Globecom Workshops 2023, arXiv:2312.02601.
- K. He, X. Zhang, S. Ren, J. Sun, "Identity mappings in deep residual networks", ECCV 2016,
  arXiv:1603.05027 (pre-activation residual blocks); J. L. Ba, J. R. Kiros, G. E. Hinton, "Layer
  normalization", arXiv:1607.06450; D. P. Kingma, J. Ba, "Adam: a method for stochastic
  optimization", ICLR 2015, arXiv:1412.6980.

- 3GPP TS 38.108 V20.0.0 Table 5.3.2-1, Clause 8.2 (Tables 8.2.1.1-1, 8.2.1.2-1 to -4,
  8.2.4.1-1, 8.2.4.2-1 to -4, 8.2.5.1-1, 8.2.5.2-1 to -4: PUSCH, repetition type A and DM-RS
  bundling requirements of the satellite access node), Annex A (Tables A.3-1, A.3-3, A.3A-1:
  FR1-NTN PUSCH FRCs) and Annex D (Tables D.2.1.1-1 to -3 and D.2.2-1: NTN-TDLA100,
  NTN-TDLC5); `propagon/link/data/ts38108_pusch.json` (`tools/extract_38108_pusch_tables.py`).
- 3GPP TS 38.300 V19.5.0 Clauses 16.14.2.1 (HARQ in NTN: feedback disabled, HARQ modes A and B),
  16.14.2.2 (UE pre-compensation of timing and frequency from GNSS and ephemeris) and 16.14.9
  (DM-RS bundling); TS 38.214 V19.5.0 Clauses 6.1 (number of uplink HARQ processes) and 6.1.7
  (time domain windows for DM-RS bundling, phase continuity); TS 38.101-5 V20.1.0 Clause 6.4.1
  (NTN UE frequency error); TS 38.104 V20.1.0 Tables 8.2.7.2-1 and 8.2.13.2-1 (terrestrial
  repetition type A and DM-RS bundling requirements, the cross-check); TR 38.811 V15.4.0
  (slant range, Doppler of a LEO satellite); TR 38.901 V19.5.0 Clause 7.7.2 (Doppler of the
  line-of-sight tap).
- W. Tang, M. Z. Chen, X. Chen, J. Y. Dai, Y. Han, M. Di Renzo, Y. Zeng, S. Jin, Q. Cheng,
  T. J. Cui, "Wireless communications with reconfigurable intelligent surface: path loss
  modeling and experimental measurement", IEEE Trans. Wireless Commun. 20(1), 2021, pp. 421-439
  (the cascaded gain, through `propagon.ris`).
- Q. Wu, R. Zhang, "Beamforming optimization for wireless network aided by intelligent
  reflecting surface with discrete phase shifts", IEEE Trans. Commun. 68(3), 2020,
  pp. 1838-1851, arXiv:1906.03165 (Proposition 1: the loss of b-bit phases).
- Q. Wu, R. Zhang, "Intelligent reflecting surface enhanced wireless network via joint active
  and passive beamforming", IEEE Trans. Wireless Commun. 18(11), 2019, pp. 5394-5409,
  arXiv:1810.03961.
- T. L. Jensen, E. De Carvalho, "An optimal channel estimation scheme for intelligent
  reflecting surfaces based on a minimum variance unbiased estimator", IEEE ICASSP 2020,
  pp. 5000-5004, arXiv:1909.09440 (DFT training, its variance against on/off training).
- B. Zheng, R. Zhang, "Intelligent reflecting surface-enhanced OFDM: channel estimation and
  reflection optimization", IEEE Wireless Commun. Lett. 9(4), 2020, pp. 518-522,
  arXiv:1909.03272 (OFDM training, cell grouping).
- E. Bjornson, O. Ozdogan, E. G. Larsson, "Intelligent reflecting surface versus
  decode-and-forward: how large surfaces are needed to beat relaying?", IEEE Wireless Commun.
  Lett. 9(2), 2020, pp. 244-248, arXiv:1906.03949 (N^2 growth of the surface's gain).
- 3GPP TR 38.812 V16.0.0 (NOMA: receivers in clause 6, link-level cases in Table A.1-1, sequences in
  the annexes, company curves in the enclosed spreadsheet).
- M. Bellanger et al., "FBMC physical layer: a primer", PHYDYAS, 2010; R. Haas, J.-C. Belfiore,
  "A time-frequency well-localized pulse for multiple carrier transmission", Wireless Personal
  Commun. 5, 1997; V. Vakilian et al., "Universal-filtered multi-carrier technique for wireless
  systems beyond LTE", IEEE Globecom Workshops 2013; J. Abdoli, M. Jia, J. Ma, "Filtered OFDM: a new
  waveform for future wireless systems", IEEE SPAWC 2015; N. Michailow et al., "Generalized
  frequency division multiplexing for 5th generation cellular networks", IEEE Trans. Commun. 62(9), 2014.
- Y. Saito et al., "Non-orthogonal multiple access (NOMA) for cellular future radio access", IEEE
  VTC Spring 2013; H. Nikopour, H. Baligh, "Sparse code multiple access", IEEE PIMRC 2013;
  C.-H. Huang, B.-Y. Su, C.-P. Su, "Downlink SCMA codebook design with low error rate by maximizing
  minimum Euclidean distance of superimposed codewords", IEEE Trans. Veh. Technol. 71(5), 2022,
  arXiv:2101.03355 (codebooks and error rates).
- Y. Mao, B. Clerckx, V. O. K. Li, "Rate-splitting multiple access for downlink communication systems:
  bridging, generalizing, and outperforming SDMA and NOMA", EURASIP J. Wireless Commun. Netw.
  2018:133, arXiv:1710.11018 (rate regions); H. Joudeh, B. Clerckx, IEEE Trans. Commun. 64(11), 2016
  (channel errors); N. Jindal et al., IEEE Trans. Inf. Theory 51(4), 2005 (capacity).

See [link-changelog.md](link-changelog.md) for what each Link release added.
