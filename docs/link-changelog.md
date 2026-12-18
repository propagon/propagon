# Propagon Link changelog

Propagon Link is the link-level simulator built on Propagon channels. It ships inside the
`propagon` package as `propagon.link` with its own version line (`propagon.link.__version__`),
so its releases do not change the channel model's version. Link 1.0 is the NR physical layer in
five modules (modulation and OFDM, coding, reference signals, receivers, validation), then
Link 2.0 (MIMO and adaptation) and Link 3.0 (6G physical layer).

## Link 0.2.0 - Channel coding (Link 1.0, module 2)
- `crc_parity` / `crc_attach` / `crc_check`: the six CRCs of TS 38.212 Clause 5.1, computed as
  block matrix products (any length, any batch). Equal to long division and to the catalogue
  check values (CRC-16/XMODEM, CRC-24/LTE-A, CRC-24/LTE-B).
- LDPC (Clauses 5.2.2, 5.3.2, 5.4.2): `ldpc_segmentation` (C, K', Z, filler bits, K_b rules),
  `ldpc_encode` for base graphs 1 and 2 with every lifting size (core parity bits from the sum
  of the core rows, then row-by-row; every codeword satisfies H x = 0), `ldpc_decode` (layered
  belief propagation with the tanh rule, normalised / offset / plain min-sum, early stopping,
  rows of untransmitted parity skipped), `ldpc_rate_match` / `ldpc_rate_recover` (circular
  buffer, k0 of Table 5.4.2.1-2, limited buffer N_cb, filler skipping, bit interleaving, LLR
  combining), `parity_check_matrix`, `lifting_sizes`.
- Polar (Clauses 5.3.1, 5.4.1): `polar_code` (N from n1/n2/n_max, polar sequence, input
  interleaver, PC bits including the minimum-row-weight one, sub-block interleaver,
  puncturing / shortening / repetition, triangular interleaver), `polar_encode` (5-bit cyclic
  register for PC bits), `polar_rate_match`, `polar_rate_recover`, `polar_decode` (CRC-aided
  successive-cancellation list decoding, vectorised over blocks and paths; frozen subtrees in
  one step, shown equal to bit-by-bit decoding), `select_path`.
- Control (Clauses 5.3.3, 6.3.1, 7.3): `dci_encode` / `dci_decode` (padding to 12 bits, CRC24C
  over 24 ones and the payload, RNTI scrambling, I_IL = 1, n_max = 9; blind detection by RNTI),
  `uci_encode` / `uci_decode` (CRC6 / CRC11, two segments when A >= 1013 or A >= 360 and
  E >= 1088, PC bits for 18 <= K <= 25, I_BIL = 1, zero padding of the odd bit; repetition,
  simplex and (32, K) Reed-Muller codes for 1-11 bits with x / y placeholders and maximum
  likelihood decoding), `small_block_pattern`, `resolve_placeholders`.
- Shared channel (TS 38.212 6.2 / 7.2, TS 38.214 5.1.3): `mcs` and `mcs_table` (four PDSCH
  tables, two PUSCH transform-precoding tables, extracted by `tools/extract_38214_tables.py`),
  `transport_block_size` (exact arithmetic; 1 277 992 bits at the NR maximum),
  `tbs_lbrm`, `lbrm_prb`, `base_graph`, `sch_layout`, `sch_encode`, `sch_decode` (TB CRC
  CRC24A / CRC16, CB CRC24B, E_r split, HARQ soft buffer).
- `run_coded`: LDPC-coded link over any Propagon channel (MCS, TBS, DL-SCH chain, OFDM,
  equaliser, demapper): BLER, decoded BER, raw BER, throughput, LDPC iterations versus SNR.
  Slots run in batches whose code blocks are decoded together; `target_errors` ends an SNR
  point early. `ldpc_decode` splits very large batches (`MAX_BATCH_MESSAGES`) to bound memory.
- `bler`, `bi_awgn_capacity`, `bler_normal_approx` (finite-length normal approximation).
- Checks (`tests/test_link_coding.py`): CRCs; base graph sizes (316 and 197 entries) and 51
  lifting sizes; encoder output is a codeword for every lifting size of both graphs and for the
  dense H; segmentation rules and every TBS of the four MCS tables segments exactly; k0 values
  and rate recovery; BP / NMS / OMS decoding; the vectorised layered decoder equals a per-check
  reference; LDPC BLER within 1.3 dB of the normal approximation and never better; polar
  construction (information set, PC bits, N rule), shortened bits are zero, SCL shortcut equals
  bit-by-bit SCL (min-sum and exact), DCI and UCI round trips, wrong RNTI rejected, DCI CA-SCL
  BLER within 1.5 dB of the normal approximation; small block patterns of Tables 5.3.3.1-1 and
  5.3.3.2-1, RM(1,5) minimum distance 16; MCS values, TBS; multi-block DL-SCH with LBRM, HARQ
  combining; SC decoding of punctured, shortened and repeated polar codes follows density
  evolution with the Gaussian approximation; split decoder batches equal one batch; coded AWGN
  link with early-stopped SNR points.
- Example `examples/link/02_coding.py`.

## Link 0.1.0 - Modulation and OFDM (Link 1.0, module 1)
- `Carrier`: NR numerologies mu = 0..6 with normal and extended cyclic prefix (TS 38.211 Table
  4.2-1, Tables 4.3.2-1/-2), CP lengths of Clause 5.3.1 in T_c units (144 kappa 2^-mu, plus
  16 kappa for symbols 0 and 7 2^mu of each subframe; 512 kappa 2^-mu extended), sampled at any
  FFT size from 128 up; symbol start times, subcarrier frequencies, FFT bins.
- `n_rb` / `bandwidth_table`: transmission bandwidth configurations of TS 38.104 V20.1.0 Tables
  5.3.2-1 (FR1), 5.3.2-2 (FR2-1) and 5.3.2-3 (FR2-2), extracted from the 3GPP Word file by
  `tools/extract_38104_nrb.py` into `propagon/link/data/nr_bandwidths.json`.
- `modulate` / `demodulate`: pi/2-BPSK, BPSK, QPSK, 16QAM, 64QAM, 256QAM and 1024QAM mapping of
  TS 38.211 Clause 5.1 and exact (log-sum-exp) or max-log LLRs with per-symbol noise variance;
  `constellation`, `hard_decision`.
- `ofdm_modulate` / `ofdm_demodulate`: Clause 5.3.1 baseband signal with unitary FFTs, optional
  WOLA windowing (raised-cosine ramps, cyclic suffix overlapping the next CP), receiver FFT
  window anywhere inside the CP with the phase ramp removed; `psd`, `papr_ccdf`.
- `frequency_channel` / `apply_channel_freq` (one gain per resource element) and
  `apply_channel_time` (sample-by-sample band-limited channel: Doppler ICI and ISI beyond the
  CP) for any `propagon.Channel` (3GPP drops, CDL/TDL, ray-traced paths); `channel_times`,
  `awgn`, `snr_to_n0`, `ebno_to_snr`.
- `equalize`: ZF and unbiased MMSE per resource element for any number of receive antennas and
  layers, with the post-equalisation noise variance for the demapper.
- `ber_awgn` (exact Gray-QAM BER from the decision regions), `ser_awgn`, `ber_rayleigh`, `ber`,
  `evm`; `run_uncoded` runs the whole chain and returns BER and EVM versus Es/N0.
- Checks (`tests/test_link_ofdm.py`): bandwidth tables, every numerology fills 1 ms and 0.5 ms
  exactly, mappings equal the written-out Clause 5.1 formulas, unit energy and Gray labelling,
  LLR calibration, simulated AWGN BER equals the exact curve through OFDM, WOLA lowers the
  out-of-band PSD, time and frequency channels agree for a static channel within the CP,
  inter-carrier interference equal to (pi eps)^2/3 for a frequency offset and (pi f_D/scs)^2/6
  for the classical Doppler spectrum, MRC on a 3GPP UMa channel, ZF/MMSE MIMO.
- Example `examples/link/01_modulation_ofdm.py`.
