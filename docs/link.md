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
- Y. Li, L. J. Cimini, N. R. Sollenberger, "Robust channel estimation for OFDM systems with
  rapid dispersive fading channels", IEEE Trans. Commun. 46(7), 1998 (frequency Wiener filter,
  uniform delay profile as the robust model).
- K.-W. Wong, C.-Y. Tsui, R. S.-K. Cheng, W.-H. Mow, "A VLSI architecture of a K-best lattice
  decoding algorithm for MIMO channels", IEEE ISCAS 2002; B. M. Hochwald, S. ten Brink,
  "Achieving near-capacity on a multiple-antenna channel", IEEE Trans. Commun. 51(3), 2003
  (max-log LLRs from a candidate list).
- Y. Polyanskiy, H. V. Poor, S. Verdu, "Channel coding rate in the finite blocklength regime",
  IEEE Trans. Inf. Theory 56(5), 2010 (normal approximation).

See [link-changelog.md](link-changelog.md) for what each Link release added.
