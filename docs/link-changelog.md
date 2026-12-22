# Propagon Link changelog

Propagon Link is the link-level simulator built on Propagon channels. It ships inside the
`propagon` package as `propagon.link` with its own version line (`propagon.link.__version__`),
so its releases do not change the channel model's version. Link 1.0 is the NR physical layer in
five modules (modulation and OFDM, coding, reference signals, receivers, validation), then
Link 2.0 (MIMO and adaptation; its modules shipped as Link 1.1 to 1.4, and Link 2.0.0 completes
it) and Link 3.0 (the 6G physical layer; its modules shipped as Link 2.1 to 2.3, and Link 3.0.0
completes it). Link 3.1 to 3.4 bring Propagon Link to parity with Sionna PHY: the PyTorch
engine, more codes, iterative receivers, end-to-end learning and other channels. Link 3.5 adds
every other waveform and multiple-access scheme.

## Link 3.5.1 - Flooding schedule in the NumPy LDPC decoder
- `ldpc_decode` and `sch_decode` take `schedule="flooding"`: every iteration updates all parity
  checks at once, as Sionna and the MATLAB 5G Toolbox do. The default stays `"layered"`, which
  needs 0.3 to 0.4 dB less SNR at 10 % block errors and 20 iterations.
- The cross-tool validation of Propagon 4.0.0 compares Propagon Link block by block with Sionna,
  the MATLAB 5G Toolbox and NeoRadium (`docs/cross-tool.json`).

## Link 3.5.0 - Every waveform and multiple access
- `multicarrier`: CP-OFDM, WOLA, UFMC, filtered OFDM, FBMC with offset QAM (PHYDYAS and Hermite
  prototypes) and GFDM (matched, zero-forcing or MMSE receiver) as exact linear modulators:
  `spectrum`, `leakage`, `guard_band`, `multicarrier_papr`, `link_matrices` (exact gain,
  interference and noise per symbol through any Propagon channel), `neighbour_interference`
  (another waveform, spacing and time offset), `doppler_sir`, and `run_multicarrier`, coded
  comparisons on the same channel drops with unsynchronised neighbours.
- `noma`: downlink power-domain NOMA (`noma_rates`, `oma_rates`, `superposition_ber`,
  `run_downlink_noma` with successive cancellation) and uplink NOMA of TR 38.812
  (`spreading_sequences`, `run_uplink_noma` with an MMSE receiver and hard interference
  cancellation), with the companies' curves of the TR (`company_results`).
- `scma`: two published codebooks, message passing (exact and max-log), maximum likelihood, minimum
  distance, union bound, `run_scma` uncoded and coded on AWGN, uplink and downlink fading.
- `ratesplitting`: `optimize_precoders` for rate splitting, SDMA, NOMA and a single user, with
  perfect channel knowledge or on average over channel errors, `rate_region`, the dirty-paper
  capacity `dpc_sum_rate`, and the coded link `run_precoded_downlink`.
- `widecarrier`: `WideCarrier` (any number of resource blocks, spacing, FFT size and prefix; usable
  wherever a `Carrier` is) and `numerology_tradeoff`.
- Checked: neighbour and Doppler interference against simulation and closed forms, SCMA minimum
  distances and error rates against the source paper, the rate-splitting region against its paper,
  and uplink NOMA against the 3GPP companies (`tools/compare_38812_noma.py`,
  `docs/link-noma-compare.json`).
- Example `examples/link/20_waveforms_multiaccess.py`; tests `tests/test_link_multiaccess.py`.

## Link 3.4.0 - End-to-end learning and other channels (last Link release matching Sionna PHY)
- `pulse`: raised-cosine, root-raised-cosine and sinc pulses, `Filter` (windows, unit energy,
  matched filtering, frequency response, ACLR, residual ISI), windows, convolution, upsampling,
  downsampling, unitary FFTs, empirical PSD and ACLR.
- `discrete`: binary memoryless, symmetric, Z and erasure channels (binary or bipolar inputs,
  LLR outputs) and their capacities.
- `optical`: split-step Fourier fibre (attenuation, dispersion, Kerr, Manakov, Raman with noise,
  fixed or adaptive steps, edge window), EDFA, multi-span links, dispersion compensation,
  digital back-propagation, unit helpers.
- `constellations`: `Constellation` for QAM, PAM, PSK, APSK and custom points, mapping,
  demapping with priors and symbol probabilities, AWGN mutual information and BMD rate.
- Engine: `engine.pulse` (trainable filters), `engine.discrete` (differentiable channels),
  `engine.optical` (`SSFM`, `EDFA`, `LearnedDBP`), `engine.e2e` (trainable constellations,
  geometric and probabilistic shaping, channel-free training, neural demapper). Equal to NumPy.
- Checked against Sionna 2.2.1 (`tools/compare_sionna_e2e.py`, `docs/link-e2e-compare.json`):
  filter taps within 2e-8, convolution, resampling, PSD and ACLR within 1e-14, identical binary
  channel LLRs, fibre within 5e-15 (fixed steps), identical QAM/PAM points, custom-point demapping
  within 2e-14. Results of training in `docs/link-e2e.json` (`tools/train_e2e.py`).
- Example `examples/link/19_e2e.py`; tests `tests/test_link_e2e.py`, `tests/test_link_e2e_engine.py`.

## Link 3.3.0 - Iterative receivers (third Link release matching Sionna PHY)
- `iterative`: `ep_detect` (expectation propagation on the real-valued model, damped, QAM,
  `prior_var`), `mmse_pic_detect` (soft-input soft-output MMSE with parallel interference
  cancellation, Sherman-Morrison filters, extrinsic output, self-iterations), `ml_detect` with
  bit priors, `symbol_logits`, `soft_symbols`, `logits_to_llr`; `LDPCBlock` / `ldpc_block` (one
  rate-matched 5G LDPC code block with a layered soft-in soft-out decoder that returns its check
  messages) and `idd_receive` (LMMSE or EP first, then MMSE-PIC with a-posteriori or extrinsic
  feedback, non-resetting decoder by default).
- `pilots`: `PilotPattern` for any grid (moved from the engine), `ls_estimate`, `interpolate`
  (nearest, linear with held or extrapolated edges, time averaging, LMMSE: frequency, joint
  space-frequency and time Wiener filters with the unbias rescale between passes), TDL, Jakes,
  exponential and spatial covariances, `superimpose` and the classical `superimposed_receive`.
- Engine: `ep_detect`, `mmse_pic_detect`, `ml_detect`, `ldpc_siso`, `idd_receive`,
  `EPDetector`, `MMSEPICDetector`, `IDDReceiver` (trainable feedback and state scales);
  `interpolate` / `LSEstimator` gain LMMSE frequency and time interpolation;
  `engine.superimposed` (trainable superimposed-pilot power map, CNN receiver, training loop,
  `tools/train_superimposed.py` -> `docs/link-superimposed.json`). Equal to NumPy.
- Checked against Sionna 2.2.1 (`tools/compare_sionna_iterative.py`,
  `docs/link-iterative-compare.json`): EP LLRs within 2e-6 (relative), MMSE-PIC within 5e-12,
  ML with priors within 3e-14, nearest/linear/time-averaged interpolation within 2e-15, TDL and
  time covariances within 4e-16, LMMSE channel estimation error identical; IDD with the same gain per pass (lower
  error rates with Propagon's layered decoder); EP and MMSE-PIC 1.5x faster in the engine.
- Fix: K-best detection (NumPy and engine) gave a zero LLR to bits that every surviving path
  agreed on, so their hard decisions were random (error floor about 5e-3 with 16 paths); a
  missing counter-hypothesis now gets an LLR of at least 20.
- Example `examples/link/18_iterative.py`; tests `tests/test_link_iterative.py`,
  `tests/test_link_iterative_engine.py`.

## Link 3.2.0 - More codes (second Link release matching Sionna PHY)
- `conv`: rate 1/n convolutional codes from octal polynomials, maximum free-distance codes
  (rate 1/2 and 1/3, K = 3 to 9), recursive systematic codes, the LTE tail-biting K = 7 code
  (TS 36.212 V19.3.0 5.1.3.1); `conv_encode` with no termination, zero termination or tail
  biting; `viterbi_decode` (soft or hard, wrap-around for tail biting); `bcjr_decode` (log-MAP
  or max-log-MAP, a-priori LLRs).
- `turbo`: the LTE turbo code (TS 36.212 5.1.3.2: two 8-state RSC codes, QPP interleaver of
  Table 5.1.3-3 for all 188 block sizes, 12 tail bits), constraint lengths 3 to 6 and random
  interleavers for any size, rate 1/3 or 1/2; `turbo_decode` with log-MAP or max-log-MAP,
  extrinsic scaling and CRC early stopping; LTE rate matching (`turbo_streams`,
  `turbo_rate_match`, `turbo_rate_recover`, `turbo_codeword`: sub-block interleavers of
  Table 5.1.4-1, circular buffer, redundancy versions, limited buffer). Tables extracted by
  `tools/extract_36212_tables.py` into `data/ts36212_coding.json`.
- `linear`: GF(2) tools (`make_systematic`, `gm_to_pcm`, `pcm_to_gm`, `verify_gm_pcm`),
  Hamming, Golay, BCH, Reed-Muller, repetition and single parity-check codes, Gallager regular
  LDPC, alist files; `osd_decode` (order t) and `ml_decode`.
- `bp`: flooding BP for any parity-check matrix with the tanh, phi, min-sum, normalised and
  offset min-sum rules, per-edge (or per-edge-and-iteration) weights and EXIT tracking.
- `exitchart`: J-function, mutual information of LLRs, Gaussian priors, analytic LDPC EXIT
  curves, simulated BCJR curves, turbo and LDPC trajectories.
- `interleaving`: random, per-block random, row-column and QPP interleavers.
- `polar_bp_decode`, `polar_frozen`, `rm_frozen`.
- Engine: `conv_encode`, `viterbi_decode`, `bcjr_decode`, `BCJRDecoder`, `turbo_encode`,
  `turbo_decode`, `TurboDecoder` (trainable extrinsic scale), `bp_decode`, `BPDecoder`
  (weighted BP), `bp_multiloss`, `polar_bp_decode`, `PolarBPDecoder`, `linear_encode`,
  `osd_decode`, `ml_decode`; the decoders equal the NumPy ones and are differentiable.
- Checked against Sionna 2.2.1 (`tools/compare_sionna_codes.py`,
  `docs/link-codes-compare.json`): bit-exact convolutional and turbo codewords, identical
  Viterbi, BCJR, turbo, OSD and BP decisions, EXIT curves within 3e-6, polar BP with the same
  BLER; turbo decoding about twice as fast as Sionna's on the CPU.
- `examples/link/17_codes.py`; tests `tests/test_link_codes.py`, `tests/test_link_codes_engine.py`.

## Link 3.1.0 - The PyTorch engine (first Link release matching Sionna PHY)
- `engine` subpackage (`propagon.link.engine`, needs PyTorch: `pip install propagon[torch]`; not
  imported by `import propagon.link`): the link blocks on tensors, batched over any leading
  axes, on any PyTorch device (CUDA, Apple MPS, CPU) and differentiable, with the NumPy
  blocks' names, arguments and conventions (bit order, LLR sign `ln P(0)/P(1)`, grid layouts).
  Functions take NumPy arrays or tensors and return tensors; `torch.nn.Module` forms wrap them
  with trainable parameters.
- Mapping: `modulate`, `demodulate` (exact log-sum-exp or max-log, one masked reduction over
  the levels of each axis), `constellation`, `hard_decision`, `Mapper`, `Demapper` (optional
  trainable LLR scale). OFDM: `ofdm_modulate` / `ofdm_demodulate` with the NR cyclic prefixes,
  WOLA and any FFT window position, as one gather (or scatter-add with windowing) over
  precomputed sample indices; `OFDMModulator`, `OFDMDemodulator`.
- Channels: `awgn` (per-entry noise variance, common random numbers through `noise=`),
  `apply_channel_freq`, `apply_channel_time` (static or interpolated taps), `frequency_channel`
  and `time_taps` for any Propagon channel, `rayleigh`, and `TDLChannel`: TR 38.901 TDL fading
  drawn on the device for a whole batch with the model of `propagon.cdl.TDL.channel` (sum of
  sinusoids per tap and antenna pair, Ricean specular part at 0.7 f_D, Kronecker antenna
  correlation).
- Receivers: `equalize` (ZF, unbiased MMSE), `detect` (ZF, MMSE, max-log ML, K-best),
  `layer_map`; pilot least-squares estimation with linear or LMMSE frequency and linear time
  interpolation (`PilotPattern`, `ls_estimate`, `interpolate`, `LSEstimator`).
- Coding: `crc_parity` / `crc_attach` / `crc_check`, `scramble` / `descramble`; LDPC
  `ldpc_encode` (all extension parities from one gather and one segmented sum), `syndrome`,
  `ldpc_decode` with the NumPy decoder's layered schedule (same LLRs, iterations and early
  stopping; min-sum variants in single precision as in NumPy) or a flooding schedule (one
  check update per distinct row degree), both differentiable in the LLRs and in the min-sum
  `alpha` / `beta` (under autograd the extrinsic tanh product uses prefix and suffix products,
  so punctured bits keep finite gradients); `ldpc_rate_match`, `ldpc_rate_recover`,
  `ldpc_observable`, `LDPCEncoder`, `LDPCDecoder(trainable=True)`; the DL-SCH chain
  `sch_encode` / `sch_combine` / `sch_decode` (HARQ buffers, the erasure rule, decoder LLRs
  returned for training); polar `polar_encode`, `polar_rate_match`, `polar_rate_recover`,
  `polar_decode` (SCL with the frozen-subtree shortcut, batched over blocks and paths),
  `select_path`.
- `run_coded`: the coded-link simulator of `propagon.link.run_coded` for the data-only slot
  (perfect CSI, ZF/MMSE, LDPC) with every slot and SNR of a batch in one pass. With a
  `channel` or `channel_factory` it draws transport blocks, channels and noise from the NumPy
  simulator's streams and returns the same result; with `fading=` (a `TDLChannel`) everything
  is drawn on the device. `CodedLink`: the chain as a module whose forward pass returns the
  decoder's LLRs and a binary cross-entropy loss, with a trainable LLR scale, min-sum factors
  and an optional neural detector. `numpy_block` runs any other NumPy block on tensors (CPU,
  no gradient).
- Against Sionna PHY 2.2.1 (`tools/compare_sionna_link.py`, results in
  `docs/link-sionna-compare.json`; PyTorch CPU, no GPU in the test machine): constellation
  points of QPSK to 1024QAM identical, exact and max-log LLRs equal to 4e-16 (relative); LDPC
  codewords after rate matching and bit interleaving bit-exact for six codes (k = 100 to 8448,
  both base graphs, Qm 2 to 6); with the same channel LLRs the flooding BP decoder gives
  Sionna's BLER (three codes, 2000 blocks per point, 11 of 12 points equal, one differs by one
  block), and the layered decoder needs 0.25 dB or more less at the same 20 iterations.
  Decoding 256 blocks of k = 8448 (20 iterations, float32, 4 CPU threads): Sionna 16.2 s,
  Propagon flooding 1.1 s, layered 0.84 s, the NumPy decoder 2.7 s (16 and 64 blocks: 6 to 9
  times faster than Sionna).
- Checks (`tests/test_link_engine.py`, 23 tests): every ported block against its NumPy block
  (mapping for all schemes, OFDM with windowing and early FFT windows, ZF/MMSE/ML/K-best,
  CRCs, scrambling, LDPC encoding, syndromes, all four decoders with iterations and
  convergence, rate matching for every rv, erasure decoding, DL-SCH with HARQ buffers, polar
  SC/SCL with PC bits), `run_coded` equal to NumPy on TDL-C drops, gradient checks of the
  demapper, the OFDM round trip and both LDPC schedules (and a non-zero min-sum gradient),
  TDL power, frequency and time correlation (J0) and antenna correlation, the LS estimator,
  a device run and a training step, single precision and `numpy_block`.
- Example `examples/link/16_pytorch_engine.py`.

## Link 3.0.0 - RIS and NTN links (Link 3.0 module 4, completing Link 3.0)
- `ntn` module (`propagon.link.ntn`): the conducted PUSCH requirements of a satellite access
  node in FR1-NTN, TS 38.108 V20.0.0 clause 8.2 (32 rows of Tables 8.2.1.2-1 to -4, 8.2.4.2-1
  to -4 and 8.2.5.2-1 to -4: PUSCH with HARQ, repetition type A, DM-RS bundling), the 8 FRCs of
  Annex A and the NTN-TDLA100 and NTN-TDLC5 channels of Annex D, extracted from the 3GPP docx
  by `tools/extract_38108_pusch_tables.py` into `data/ts38108_pusch.json`;
  `pusch_requirements`, `frc`, `ntn_profile`, `ntn_channel`, `run`, `validate` (residual BLER
  for the repetition rows). The service link along a pass (`service_link`, `ServiceLink`:
  delay, round trip, Doppler shift and rate from the exact range rate and acceleration of
  `propagon.ntn.satellite_pass`'s orbit, a moving user, `visible_time`); the UE's
  pre-compensation (`precompensate`, `Precompensation`: update interval, held or extrapolated,
  GNSS and ephemeris errors, the UE's carrier error, unknown own motion); HARQ over the long
  round trip (`harq_round_trip`: transparent or regenerative payload, processes needed, the
  share of slots 16 or 32 processes fill).
- HARQ simulator (`run_harq`): `aggregation=K` (every transmission K slots, combined in the
  soft buffer and decoded once, redundancy versions per occasion), `bundling=True` (joint
  estimation over the K slots), `cfo_hz` (a residual carrier frequency offset per block) and
  `frequency_offset` (what the bundled estimator assumes: none, known, a value or estimated).
- Estimation: `estimate_bundle` (an LMMSE filter over the DM-RS of several slots with the
  measured delay profile, the Doppler correlation J0 and a frequency offset),
  `estimate_frequency_offset` (coarse from the DM-RS symbols of a slot, refined from slot to
  slot), `estimate_channel(occasions=True)` keeps the per-occasion estimates,
  `ChannelEstimate.frequency_offset`. `sch_combine` adds a slot's soft bits to the HARQ buffer
  without decoding.
- `ris` module (`propagon.link.ris`): the wideband channel of a link through a reconfigurable
  intelligent surface (`ris_channel`, `RISChannel`: per-cell gains of `propagon.ris` and path
  delays over the band, a free-space, blocked or any Propagon direct part, several receive
  antennas, receiver tracks; `response`, `gain_db`, `channel` for `run_coded`); `configure`
  (most power over the band, continuous or b-bit phases, exact element-wise updates),
  `quantise`, `quantisation_loss_db`; `training_patterns` (DFT, Hadamard, on/off),
  `cell_groups`, `estimate_cascaded` (least squares per subcarrier in closed form, by FFT for
  DFT training; delay-domain denoising; `CascadedEstimate.configure`); `steering_codebook` and
  `sweep` (beam training);
  `run_loop` and `LoopResult` (the surface reconfigured while the receiver moves, with the
  training overhead).
- Checks (23 tests): the 32 requirements parsed and all 8 FRCs recomputed; the NTN-TDLC5 K
  factor and delay spreads; the pass against `propagon.ntn.satellite_pass` and its rates
  against finite differences, the Doppler at 10 degrees against TR 38.811's formula;
  pre-compensation residuals against their closed forms; the round trips; the frequency offset
  estimate (within 6 Hz from four slots); the bundled filter with a known offset equal to the
  offset-free filter on de-rotated slots (to 1e-10), and a 200 Hz offset left out making the
  bundled estimate more than 3 dB worse than per-slot estimation; aggregation and the offset in
  `run_harq`; one TS 38.108 row validated; the RIS response against `RIS.cascade` at the carrier,
  the gain against Tang et al.'s far-field formula and its N^2 growth, the b-bit loss against
  Wu and Zhang, the training patterns' orthogonality and the estimate's variance against
  Jensen and De Carvalho (n0/T, n0, 2 n0 within 10 %), the closed-form least squares against
  the general solution, the exported channel against the response, the sweep and the loop.
- Results (`examples/link/14_ntn.py --full`, `docs/link-ntn-validation.json`): all 32 TS
  38.108 requirements met; PUSCH with HARQ 2.4 to 3.5 dB margin, repetition 5.0 to 5.5 dB,
  bundling 4.7 to 5.7 dB; the terrestrial TS 38.104 repetition and bundling rows 5.8 and 1.6 dB.
  A 200 Hz residual offset breaks DM-RS bundling unless the receiver estimates it. Examples
  `examples/link/14_ntn.py` and `examples/link/15_ris.py`.

## Link 2.3.0 - Neural receivers (Link 3.0 module 3)
- `nn` module (`propagon.link.nn`): a small neural-network toolkit in NumPy for networks over
  the resource grid, channels last: `Conv2D` (any odd kernel and dilation, "same" padding),
  `DepthwiseConv2D`, `SeparableConv2D`, `LayerNorm` (over the channels of each element or the
  whole grid), `ReLU`, `Residual`, `Sequential` with explicit backward passes, `Adam` with
  gradient clipping, `bce_with_logits` (Propagon's LLR sign), `replica` (weight-sharing copies
  for training threads), `grad_check`, and JSON storage with base64 float32 or float16 weights.
- `neural` module (`propagon.link.neural`): `NeuralReceiver`, a fully convolutional residual
  receiver for one layer on any number of antennas and one modulation, with one stage or two
  (the second takes soft data symbols and data-aided channel observations from the first);
  inputs from the received grid, the classical LMMSE or LS estimate, matched-filter outputs, the
  estimated noise variance and the DM-RS; `llr` in the order of `detect`. `train_receiver`
  (Adam, warm-up and cosine schedule, threads), `training_batch` and `tdl_grid` (the TDL model
  of `propagon.cdl` on the grid, 0.5 ms a slot), `bmd_rate` (with the best LLR scaling on
  request), `classical_llr`, `evaluate_receivers` (all receivers on the same slots, overall and
  per OFDM symbol), `load_receiver` and the trained receivers `neural_rx_qpsk.json`,
  `neural_rx_16qam.json`, `neural_rx_64qam.json` (`tools/train_neural_receiver.py`).
- `run_coded(..., receiver=rx)`: the coded link with a learned receiver in place of estimation
  and detection, with the same slots as the classical receivers.
- Checks (17 tests): every layer's backward pass against finite differences; a convolution
  against the direct sum; float32 and float16 storage round trips; Adam fitting a small rule;
  the BMD rate of exact BPSK LLRs at the binary-input AWGN capacity and of over-confident LLRs
  restored by the best scaling; `tdl_grid` equal to `propagon.cdl`'s TDL channel on the grid;
  training lowering the loss, the features of `training_batch` equal to those of a received
  slot, the coded link with a receiver; each trained receiver beats LMMSE on TDL-A (never seen
  in training) at 120 km/h with one DM-RS symbol and matches it within 0.02 at 30 km/h.
- Example `examples/link/13_neural_receiver.py`.

## Link 2.2.0 - Sensing waveforms (Link 3.0 module 2)
- `sensing` module (`propagon.link.sensing`): monostatic radar on the frames of every waveform
  of `waveforms` (the transmitter knows its data). `RadarTarget` (range, range rate, angle,
  SNR per sample) and `radar_paths`; `radar_snr_db` (the radar equation) and
  `thermal_noise_dbm`; `isac_paths` turns a TR 38.901 Clause 7.9 ISAC channel
  (`propagon.isac`) into delay-Doppler paths in SNR units, with transmit and receive weights;
  `radar_echo` (band-limited delays as in `DDPaths.taps`, echoes later than the prefix kept;
  paths with one Doppler share one filter, so a static background of a thousand paths is
  cheap).
- `range_doppler` with three processing chains: `"matched"` (fast-time / slow-time matched
  filter, any waveform), `"cyclic"` (the periodic matched filter on the subcarriers of every
  block) and `"reciprocal"` (spectral division, the OFDM radar of Sturm and Wiesbeck), Hann
  windows, interpolation, the noise level of every cell, and an optional zero-Doppler notch
  (`mti`). `remove_static` subtracts static echoes, data sidelobes included, with a
  least-squares filter on the known frame. `sensing_resolution`.
- Detection: `cfar` (two-dimensional ordered-statistic or cell-averaging CFAR, thresholds for
  one or several receive antennas; `cfar_factor`, `os_cfar_factor`) and `detect_targets`
  (local maxima, strongest first). `estimate_targets`: Gauss-Newton maximum likelihood on the
  received samples (delay, Doppler and, with a uniform linear array, angle), targets refined
  in turn with the others subtracted, amplitudes fitted jointly; with `p_fa` a likelihood-ratio
  test drops estimates whose echo explains no more than the noise would (detections of map
  sidelobes). `sensing_crb`: the joint Cramer-Rao bound of all targets for the frame that was
  sent.
- Ranging sidelobes of random data: `ranging_sidelobes` (Monte Carlo) and
  `ranging_sidelobes_theory`, the exact mean periodic sidelobe of any waveform and proper
  constellation (`symbol_kurtosis`, `random_symbols` with Gaussian and sparse symbols): OFDM
  ``(mu4 - 1) N``, single carrier, CP-OTFS, AFDM and OCDM ``N``, OTFS a mix, i.e. Liu et al.'s
  result that OFDM has the lowest sidelobes for QAM and PSK and single carrier for
  super-Gaussian symbols.
- `run_sensing`: detection probability, false alarms, RMSE of range, velocity and angle and the
  Cramer-Rao bound versus SNR for several waveforms on the same targets, data and noise.
- Checks (13 tests): the echo against the waveform module's channel to 1e-15; the sidelobe
  closed forms of every waveform, Liu et al.'s Proposition 2 (``N (N - 1) + (mu4 - 2) N
  (||F U||_4^4 - 1)``), Theorems 1 and 2 and Corollary 3, and Monte Carlo within 3 %; CFAR
  thresholds against Monte Carlo and false-alarm rates on noise maps; Cramer-Rao bounds against
  the closed forms of range, velocity and angle; maximum-likelihood estimates within the bound
  (RMSE / bound 0.75 to 1.3 over 80 frames; 0.97 to 0.98 over 1000); the 2.76 dB noise
  enhancement of the reciprocal filter for 16QAM; static clutter removal; a car in a
  TR 38.901 ISAC channel detected at its range and Doppler; the likelihood-ratio test keeps one
  of two detections of one target and removes the sidelobe detections of a three-target scene.
- Example `examples/link/12_sensing.py`.

## Link 2.1.0 - 6G waveforms (Link 3.0 module 1)
- `waveforms` module (`propagon.link.waveforms`): frames of CP-OFDM (`OFDM`), DFT-s-OFDM and
  zero-tail DFT-s-OFDM (`DFTsOFDM`), OTFS with one CP per frame or per symbol (`OTFS`), AFDM
  with its chirp-periodic prefix and OCDM (`AFDM`, `AFDM.ocdm`), by name with `waveform` and
  `KINDS`; each with `modulate`, `demodulate`, `transform` / `inverse`, its prefix layout and
  overhead.
- The exact effective channel of a frame (`effective_channel`, `frame_taps`, `core_channel`,
  `effective_from_core`, `apply_taps`) for any Propagon channel or delay-Doppler paths
  (`DDPaths`, `DDPaths.jakes`): Doppler, inter-carrier and inter-symbol interference and
  oscillator phases included.
- Detection with exact post-detection SINRs: `LMMSE` (one eigendecomposition per channel for
  any number of noise levels), `one_tap` (OFDM) and `fde` (DFT-s-OFDM MMSE-FDE).
- Pilots and estimation: `pilot_layout` (OTFS embedded pilot with a full-Doppler guard, AFDM
  pilot with Q guards each side, OFDM scattered pilots and DFT-s-OFDM pilot symbols as dense in
  time as the Doppler needs, DFT-s-OFDM in at most half the symbols; energy-neutral boost),
  `PathDictionary` and `estimate_paths` (orthogonal matching pursuit on a fine delay-Doppler
  grid with cyclic refinement). OCDM's embedded pilot cannot tell delay from Doppler (paths with
  the same delay minus Doppler share a chirp), so use OCDM with a known channel.
- `papr`, `papr_ccdf`, `oversample`; `run_waveforms` (coded or uncoded comparisons on the same
  channel drops with pilots or perfect channel knowledge and any impairments; throughput with
  every overhead), `tdl_channel`, `jakes_channel`, `WaveformResult`.
- Checks: the AFDM paper's Fig. 9a ordering (OTFS and AFDM reach the channel's diversity, OCDM
  less, OFDM none), the AFDM path positions of its eq. (30), CP-OTFS against an explicit ISFFT,
  detector SINRs against Monte Carlo, pilot guards that keep data and pilot apart, and on-grid
  paths estimated within -22 dB (21 tests).
- `Impairments(phase_noise_f_lo=...)`: the lowest phase-noise frequency drawn (default 1 Hz as
  before); short frames can raise it to draw phase noise much faster.
- Example `examples/link/11_waveforms.py`.

## Link 2.0.0 - Link-to-system abstraction (Link 2.0 module 5; Link 2.0 complete)
- `abstraction` module (`propagon.link.abstraction`): `esm` with `ESM_METHODS` (MIESM with the
  BICM mutual information of the NR constellations, EESM, capacity, linear average);
  `L2SModel` (`bler`, `threshold`, `effective_sinr`, `decoder_params`, `beta`, `chase_sinr`,
  `transmit` returning an `L2SBlock` with the effective SINR and error probability of every
  code block, the transport block error rate and, for retransmissions, the conditional error
  rate); `l2s_data`; `system_abstraction` (Propagon System's `LinkAbstraction` backed by the
  model).
- The model: TS 38.212 segmentation and rate matching trace every coded bit of every code block
  to its RE, layer and bit level; per code block an effective SINR and a normal approximation
  with a decoder loss and slope per modulation and code rate, fitted to the 47 shipped AWGN
  curves (10 % points within 0.06 dB); HARQ chase combining as the soft buffer adds max-log
  LLRs (tabulated loss against maximum-ratio combining); incremental redundancy and changes of
  modulation or allocation by a protograph EXIT analysis of the LDPC base graph with the
  max-log information of every circular-buffer position (the effective SINR is the first
  transmission's with the same decoding margin).
- Calibration and checks in `data/link_l2s.json` (`tools/calibrate_l2s.py`): beta of MIESM and
  EESM from 70,500 decoded TDL-A/B/C/D drops (MIESM within 0.05 dB of the decoder for every
  MCS, EESM within 0.13 dB with its beta per code rate, linear averaging 0.73 dB optimistic);
  60 checks on 2 to 273 PRBs (within 0.18 dB from 1,000-bit blocks up, 0.2 to 0.7 dB
  optimistic below 300 bits); HARQ against the decoder: a retransmission at another SNR after
  a failed first one (28 checks: chase within 0.18 dB, incremental redundancy within 0.39 dB),
  both transmissions at one SNR (14: within 0.03 and 0.12 dB) and both on fading drops (14:
  within 0.09 and 0.06 dB of SINR); averaging the information over the circular-buffer
  positions instead of the protograph analysis was up to 1.9 dB optimistic for incremental
  redundancy.
- `examples/link/10_abstraction.py`: one TDL drop through the four mappings against the
  decoder, block length, the fading calibration, a 2 x 2 MMSE check, HARQ, and Propagon
  System's interface.
- `bicm_mi` machinery: `adaptation._mi_curve(per_bit=True)` gives the mutual information of
  each bit level.

## Link 1.4.0 - Hardware impairments (Link 2.0 module 4)
- `impairments` module (`propagon.link.impairments`): `PhaseNoise` (`from_3gpp` for TR 38.803
  V14.5.0 Examples 1 and 2 and TR 38.808 V17.0.0 sets 1, 2 and the BS fit, `wiener`, `psd`,
  `psd_db`, `variance`, `rms_degrees`, `generate`), `phase_noise_evm` (CPE and ICI of an OFDM
  symbol); `PowerAmplifier` (the four TR 38.803 Annex A.1 models, memoryless or GMP, Rapp,
  Saleh, Ghorbani, polynomial; input back-off, output normalisation, memory-polynomial DPD by
  indirect learning), `pa_models`, `spectrum`, `aclr` (TS 38.104 V20.1.0 6.6.3 / 9.7.3,
  TS 38.101-1 V20.1.0 6.5.2.4.1), `channel_bandwidth`; `iq_coefficients`, `iq_imbalance`,
  `image_rejection_db`, `lo_leakage`, `iq_compensate`; `quantize`, `optimal_clip`,
  `quantizer_sndr`; `frequency_offset`, `resample`, `cfo_estimate`, `correct_cfo`;
  `Impairments` (transmitter and receiver chains); `ptrs_phase`, `correct_phase`;
  `measure_evm` / `EVMResult` (TS 38.104 Annexes B and C), `evm_window`, `evm_limit`,
  `requirements`.
- `run_coded(impairments=..., phase_tracking="none" | "ptrs" | "cfo" | "cfo+ptrs")`: the
  transmitter chain on each antenna's OFDM signal, the receiver chain on the noisy signal (the
  same draws at every SNR), PT-RS phase tracking and CP-based frequency correction.
- Tables extracted from the 3GPP Word files (TR 38.803, TR 38.808, TS 38.104, TS 38.101-1) by
  `tools/extract_impairment_tables.py` into `data/impairments.json`.
- `examples/link/09_impairments.py`: the phase noise models and their CPE / ICI against the
  subcarrier spacing, EVM and ACLR of the four PA models against the back-off with and without
  DPD, IQ image, ADC resolution, the allowed frequency errors, and a coded 28 GHz downlink
  through the whole front end.
- Checks: 13 tests in `tests/test_link_impairments.py` (phase-noise PSDs against the reports'
  values, generated PSDs, OFDM EVM against the CPE / ICI theory, Max's quantizers and the
  Bussgang SNDR, CFO inter-carrier interference, EVM measurement, PT-RS tracking in the coded
  link).
- Fixed: `sch_decode` counted a correctly decoded code block as failed when a bit's decoder
  output was exactly zero, which at very high SNR also happens when two saturated check
  messages cancel on a punctured bit (about 2 % of code blocks with noiseless LLRs; it showed
  as a block error floor far above the operating point, e.g. 1 of 4 blocks at MCS 28 and
  30 dB). The rule for blocks with unobserved bits (redundancy version 1 or 2 alone) now uses
  erasure decoding, `ldpc_observable`. Block error rates near the 10 % points are unchanged
  (checked on seven of the shipped AWGN reference curves, 200 blocks at four SNRs each), so
  the shipped curves and the validation report stand. New test in `tests/test_link_coding.py`.

## Link 1.3.0 - Link adaptation and HARQ (Link 2.0 module 3)
- `adaptation` module (`propagon.link.adaptation`): `cqi_table`, `cqi_bler_target`,
  `subband_cqi_code` / `subband_cqi_offset` (TS 38.214 V19.5.0 Tables 5.2.2.1-1 to -5),
  `ReferenceResource` / `reference_resource` (5.2.2.5), `effective_code_rate`, `cqi_tbs`;
  `bicm_mi` / `bicm_mi_inverse` (BICM mutual information of pi/2-BPSK to 1024QAM),
  `effective_sinr` (MIESM), `post_mmse_sinr`; `awgn_bler`, `calibrate_awgn`, `crossing`,
  `awgn_reference`, `awgn_threshold`, `bler_normal`, `normal_threshold`, `cqi_thresholds`,
  `mcs_thresholds`; `select_cqi`, `csi_feedback` / `CSIFeedback` (RI, PMI, wideband and
  sub-band CQI), `cqi_snr`, `select_mcs`, `sinr_mcs`, `OuterLoop` (OLLA); `rv_sequence`,
  `pdsch_processing_symbols` (N1), `min_k1`, `HARQConfig` (processes, transmissions, chase or
  incremental redundancy, K1, gNB delay); `run_adaptive` / `AdaptiveResult` (closed loop with
  periodic delayed CSI, scheduling, HARQ processes and soft buffers, outer loop, perfect-CSI
  reference).
- AWGN reference curves of all 47 (modulation, code rate) entries of the PDSCH MCS and CQI
  tables on the 52-PRB CSI reference resource (`tools/calibrate_awgn.py` ->
  `data/link_awgn.json`).
- Tables extracted from the 3GPP Word files (TS 38.214, 38.212, 38.213, 38.331) by
  `tools/extract_adaptation_tables.py` into `data/link_adaptation.json`.
- `conformance.run_harq` reports `bler_after` (block errors left after each transmission);
  `rv_sequence=(0, 0, 0, 0)` gives chase combining.
- `frequency_channel` computes each channel snapshot once per call (multi-slot runs are faster;
  results unchanged).
- `examples/link/08_link_adaptation.py`: CQI thresholds, one AWGN curve against the normal
  approximation, a CSI report, the closed loop at 3, 30 and 60 km/h without the outer loop and
  with it at 10 % and 30 % targets, chase against incremental redundancy.
- Checks: 17 tests in `tests/test_link_adaptation.py`.

## Link 1.2.0 - Beam management (Link 2.0 module 2)
- `ssb` module: `pss`, `sss`, `pbch_dmrs` (TS 38.211 V19.5.0 7.4.2, 7.4.1.4), `ssb_resources`
  and `ssb_grid` (Table 7.4.3.1-1, PSS-to-SSS EPRE ratio of TS 38.213 4.1), `pbch_scrambling`
  (7.3.3.1); the BCH of TS 38.212 V19.4.0 7.1: `mib_encode` / `mib_decode` (BCCH-BCH-Message of
  TS 38.331 V19.4.0), `pbch_payload` (timing bits, G(j) interleaver, first scrambling),
  `pbch_encode` / `pbch_decode` / `PBCHResult` (CRC24C, polar K = 56, E = 864, CA-SCL);
  `ssb_candidates` and `ssb_times` (TS 38.213 V19.5.0 4.1, Cases A to G); `ssb_waveform`,
  `cell_search` / `CellSearchResult` (PSS timing and fractional offset, SSS, DM-RS block
  index, PBCH decoding) and `run_cell_search` / `CellSearchStats` (detection rates).
- `beams` module: `grid_beams` / `BeamCodebook` (sub-array and quantised beams), `beam_gain`,
  `array_response`, `channel_freq`, `beam_channel`; `measure_rsrp` (TS 38.215 V19.4.0),
  `rsrp_code` / `rsrp_value` / `diff_rsrp_code` / `diff_rsrp_value` (TS 38.133 V20.1.0 Tables
  10.1.6.1-1, -2), `l1_rsrp_report` / `L1RSRPReport` (TS 38.214 5.2.1.4.3, TS 38.212 Table
  6.3.1.1.2-6); `beam_management` / `BeamManagementResult` (P1, P2, P3 of TR 38.802 6.1.6.1
  against the exhaustive search and the digital optimum); `hybrid_precoding` /
  `HybridResult` (OMP, swept beams, sub-connected, phase bits), `digital_part`,
  `svd_beamforming`, `spectral_efficiency`; `spherical_response`, `focus_beam`,
  `ula_positions`, `polar_codebook` (Cui and Dai), `polar_points`.
- Tables extracted from the 3GPP Word files by `tools/extract_beam_tables.py` into
  `data/beam_management.json`.
- `examples/link/07_beam_management.py`: candidate positions, cell search and its detection
  rates, P1-P3 statistics on CDL-C at 28 GHz, hybrid beamforming, near-field focusing.
- Checks: 19 tests in `tests/test_link_beams.py`.

## Link 1.1.0 - MIMO precoding (Link 2.0 module 1)
- Link 2.0 (MIMO and adaptation) starts; its modules ship as Link 1.x.
- `precoding` module: the CSI codebooks of TS 38.214 V19.5.0 5.2.2.2. `panel` / `Panel` /
  `port_order` (Table 5.2.2.2.1-2 layouts and the port order of a cross-polarised array),
  `dft_beams`; Type I single panel `type1_precoder` / `type1_codebook` / `Codebook`
  (2 to 32 ports, 1 to 8 layers, codebookMode 1 and 2) and `select_type1` (wideband i1, i2
  per subband); Type II `type2_report` (L = 2 to 4 beams, 4- or 8-PSK, subband amplitude);
  enhanced Type II `etype2_report` and `etype2_units` (paramCombination 1 to 8, R = 1 or 2,
  1 to 4 layers); `svd_precoder`, `zf_precoder`, `rzf_precoder`; `rate` (mutual information
  or post-MMSE); `subbands`, `subband_sizes`; `CSIConfig`, `csi_report`, `PMIReport`,
  `select_rank` / `RankReport`. Tables extracted by `tools/extract_38214_csi_tables.py` into
  `data/ts38214_csi.json`. `csi_report` warns about a subband size that Table 5.2.1.4-2
  does not allow for the band.
- `run_coded(csi=...)`: precoding per PRB with the PMI of a `CSIConfig`, measured `delay`
  slots before the data (`csi_precoder`); `pmi_bits` and `csi_rate` in the result. Five to
  eight layers now carry two codewords (`tbs_codewords`, `bler_codewords`), and the rate
  matching of a codeword uses its number of layers.
- `estimate_channel(prg=...)` / `estimate_noise(prg=...)`: PRB bundling; interpolation and
  noise estimation stay inside each PRG, and `delay_profile(groups=...)` averages the
  profiles of the PRGs.
- `examples/link/06_precoding.py`: codebook sizes, spectral efficiency and PMI payload of each
  scheme, CSI ageing, the coded link with each codebook, eight layers.
- Checks: 22 tests in `tests/test_link_precoding.py`.

## Link 1.0.0 - Validation (Link 1.0 complete)
- Link 1.0 is complete: modulation and OFDM, coding, reference signals, receivers and, in this
  release, validation against the PUSCH performance requirements of TS 38.104 V20.1.0.
- `pusch_requirements` / `Requirement`: the 348 rows of Tables 8.2.1.2-1 to 8.2.1.2-20;
  `frc` / `frcs` / `FRC`: the 101 FR1 PUSCH FRCs of Annex A (transform precoding disabled);
  `check_frc` recomputes an FRC's TBS, CRCs, code blocks, K' and bits per slot (all 101
  match). Tables extracted from the 3GPP Word file by `tools/extract_38104_pusch_tables.py`
  into `data/ts38104_pusch.json`, with the spec's footnotes and quirks recorded.
- `conformance_channel`, `conformance.delay_profile`: TDLA30-10, TDLB100-400, TDLC300-100 of
  Annex G (Tables G.2.1.1-2..4, G.2.2-1).
- `pusch_slot`: the test setup of Table 8.2.1.1-1 for a requirement or FRC.
- `run_harq` / `ThroughputResult`: PUSCH throughput with HARQ incremental redundancy (RV 0, 2,
  3, 1, at most 4 transmissions, retransmissions `rtt_slots` apart through the fading), a
  channel realisation per transport block, any estimator and detector, common random numbers
  per transport block; `snr_at(fraction)`.
- `validate` / `ValidationResult`: SNR at the required throughput (coarse and fine passes on
  the same blocks), margin to the requirement, pass or fail.
- `examples/link/05_validation.py` and the report `docs/link-validation.json`: all 94
  requirements of Tables 8.2.1.2-1, -4, -8 and -15 to -18 met with 1.7 to 4.2 dB margin
  (median 3.3 dB), 150 transport blocks per SNR, LMMSE channel estimation and MMSE detection.
- Checks: 6 tests (requirement and FRC tables, all FRCs reproduced, delay spreads and Doppler
  autocorrelation of the Annex G channels, HARQ throughput, one requirement met).

## Link 0.4.0 - Receivers (Link 1.0, module 4)
- Channel estimation from the DM-RS (`estimate_channel`, `ChannelEstimate`): least squares per
  CDM block (despreading of the cover codes of TS 38.211 7.4.1.1.2 / 6.4.1.1.3 for every DM-RS
  configuration), linear or LMMSE interpolation over frequency with the delay profile measured
  from the pilots (`delay_profile`) or a given exponential / uniform one
  (`frequency_correlation`), linear or averaged over DM-RS occasions; `ls_blocks`.
- Noise estimation (`estimate_noise`): empty DM-RS REs, delay-domain taps beyond the cyclic
  prefix, block residuals.
- Soft MIMO detection (`detect`): ZF, MMSE, K-best sphere decoding and max-log ML, LLRs per
  layer and bit; `layer_map` / `layer_demap` (TS 38.211 Table 7.3.1.3-1).
- `run_coded`: one codeword on up to 4 layers (`pdsch` ports), `precoder`, `estimator`
  ("perfect", "ls", "lmmse"), `detector`, `k_best`, `delay_spread`, `time_interpolation`;
  results carry `layers`, `nmse` and `n0_ratio`. `run_estimation` / `EstimationResult` for
  estimation accuracy. `SlotGrid.extract_channel`.
- `run_coded` uses common random numbers: slot n draws its transport block, channel drop and
  noise from its own stream (seeded from `rng` and n), with the same noise draw scaled to each
  SNR, so runs that differ only in estimator, detector, batch size, `target_errors` or the
  other SNR points see the same slots. Results for a given `rng` differ from Link 0.3.
- Checks: 26 tests (exact port separation for 8 DM-RS configurations, LS error theory, LMMSE
  gain, noise estimates, delay profile, ML against brute force, K-best against ML, detector
  ranking, coded BLER with estimated channels and 2 layers, common random numbers).

## Link 0.3.0 - Reference signals and scrambling (Link 1.0, module 3)
- Sequences (TS 38.211 5.2): `gold_sequence` for one or many c_init (whole blocks of bits per
  step; equal to the bit-by-bit recursion), `qpsk_sequence`, `low_papr_base` /
  `low_papr_sequence` (type 1: Zadoff-Chu from 36 subcarriers, the length-30 formula and
  Tables 5.2.2.2-1..4 below).
- Scrambling (6.3.1.1, 7.3.1.1): `scrambling_cinit` (incl. msgA PUSCH), `scramble`,
  `descramble` (LLRs).
- DM-RS (7.4.1.1, 6.4.1.1 without transform precoding): `DMRSConfig` (types 1 and 2, basic or
  enhanced, single or double symbol, additional positions, type A position, scrambling IDs,
  n_SCID, per-CDM-group scrambling), `dmrs_positions`, `dmrs_cinit`, `dmrs_parameters`,
  `supported_ports`.
- PT-RS (7.4.1.2, TS 38.214 5.1.6.3): `PTRSConfig`, `ptrs_symbols`, `ptrs_density`.
- `SharedChannel` and `slot_grid`: a PDSCH or PUSCH slot with its DM-RS, PT-RS and data REs,
  power ratios of TS 38.214 Tables 4.1-1, 4.1-2, 4.1-2A and 6.2.2-1, N_DMRS^PRB and the TBS,
  rate matching around reserved REs, mapping k first then l, scrambling c_init. Up to 8 PDSCH
  layers (two codewords from 5 layers, `codeword_layers` per Table 7.3.1.3-1, one TBS per
  codeword) and 4 PUSCH layers.
- CSI-RS (7.4.1.5): `CSIRSConfig` and `csi_rs` for rows 1 to 18 (NZP and ZP, densities 3, 1
  and 0.5).
- SRS (6.4.1.4): `SRSConfig` and `srs` (1 to 8 ports, combs 2, 4, 8, cyclic shifts, Table
  6.4.1.4.3-1 bandwidths, frequency hopping, group / sequence hopping, repetition,
  periodicity).
- `Carrier(n_start=...)`: N_grid^start, so sequence values follow common resource block 0.
- `run_coded(pdsch=..., cell_id=...)`: DM-RS and PT-RS overhead in every slot, TBS with
  N_DMRS^PRB, scrambled codewords.
- Tables: `tools/extract_38211_rs_tables.py` writes `propagon/link/data/ts38211_rs.json` from
  38211-j50.docx and 38214-j50.docx.
- Integer arithmetic of every c_init stays in Python integers, so the results are the same on
  32-bit NumPy (Pyodide in the browser), where the default integer has 32 bits.
- Checks: 61 tests (Gold recursion, low-PAPR formulas, position tables, port orthogonality for
  every DM-RS configuration, c_init rules, N_DMRS^PRB and power ratios, PT-RS steps, all 18
  CSI-RS rows, SRS combs, cyclic shifts and hopping, coded link with reference signals).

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
