# Propagon Link changelog

Propagon Link is the link-level simulator built on Propagon channels. It ships inside the
`propagon` package as `propagon.link` with its own version line (`propagon.link.__version__`),
so its releases do not change the channel model's version. Link 1.0 is the NR physical layer in
five modules (modulation and OFDM, coding, reference signals, receivers, validation), then
Link 2.0 (MIMO and adaptation) and Link 3.0 (6G physical layer).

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
