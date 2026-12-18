"""Propagon Link 1.4 (Link 2.0 module 4): hardware impairments.

1. The phase noise models of TR 38.803 and TR 38.808 at 28 GHz, and what a BS + UE pair of
   oscillators does to an OFDM symbol at 30, 120 and 480 kHz subcarrier spacing: common phase
   error (CPE, which the PT-RS can track) and inter-carrier interference (ICI, which stays).
2. The four TR 38.803 power amplifiers (the 2.1 GHz ones on a 20 MHz carrier, the 28 GHz ones
   on 100 MHz): EVM measured as TS 38.104 Annex B / C defines it and ACLR as 6.6.3 / 9.7.3
   define it, against the back-off, without and with digital predistortion, and the smallest
   back-off that meets the limits.
3. The rest of the front end: IQ image against TS 38.101-1's -28 dB, ADC resolution against
   the Bussgang theory, the frequency error the specifications allow in Hz and subcarriers.
4. A coded 28 GHz downlink through all of it: BLER without phase tracking, with the PT-RS, and
   with the frequency offset removed first.

Run: python examples/link/09_impairments.py   (about 1 minute)
"""
import numpy as np

import propagon.link as L
from propagon.link import impairments as I

# 1. phase noise
print("Phase noise at 28 GHz, L(f) in dBc/Hz:")
offsets = [1e3, 1e4, 1e5, 1e6, 1e7, 1e8]
print("  model                                  " + "".join(f"{f:>9.0e}" for f in offsets))
for m, side in [("38.803-ex1", "ue"), ("38.803-ex2", "bs"), ("38.803-ex2", "ue"), ("38.808-set1", "bs"),
                ("38.808-set1", "ue"), ("38.808-set2", "ue")]:
    pn = I.PhaseNoise.from_3gpp(m, 28e9, side)
    print(f"  {pn.name[:38]:38s} " + "".join(f"{v:9.1f}" for v in pn.psd_db(offsets)))
pair = [I.PhaseNoise.from_3gpp("38.803-ex2", 28e9, "bs"), I.PhaseNoise.from_3gpp("38.803-ex2", 28e9, "ue")]
print("\nBS + UE oscillators (TR 38.803 Ex. 2), one slot, DM-RS in symbol 2:")
print("  SCS      CPE (deg rms)  ICI (dB)  EVM no tracking  EVM with CPE removed")
for scs in (30, 120, 480):
    r = I.phase_noise_evm(pair, scs * 1e3)
    print(f"  {scs:3d} kHz  {np.degrees(np.sqrt(r['cpe'])):12.2f}  {10 * np.log10(r['ici']):8.1f}"
          f"  {r['evm_no_tracking']:13.2f} %  {r['evm_cpe_corrected']:17.2f} %")

# 2. power amplifiers: EVM (Annex B / C) and ACLR, 2.1 GHz PAs on 20 MHz at 30 kHz, 28 GHz PAs on
#    100 MHz at 120 kHz, both 4 x oversampled for the adjacent channels
print("\nPA models with 256QAM data (EVM and ACLR as TS 38.104 measures them)")
print("  PA                back-off  EVM (%)  ACLR (dB)  | with DPD: EVM  ACLR")
rng = np.random.default_rng(1)
for name in I.pa_models():
    fc = 2.1e9 if name.startswith("2.1") else 28e9
    car = L.Carrier(n_rb=51, scs_khz=30, nfft=4096) if fc < 6e9 else L.Carrier(n_rb=66, scs_khz=120, nfft=4096)
    sg = L.slot_grid(car, L.SharedChannel())
    ideal = np.concatenate([sg.map(L.modulate(rng.integers(0, 2, sg.n_data_re * 8), "256QAM")[None])[0]
                            for _ in range(2)], axis=1)
    cp, w = int(car.cp_lengths(1)[1]), I.evm_window(car)["w"]
    x = L.ofdm_modulate(ideal, car, window=(cp - w) // 2)       # WOLA ramp outside the EVM window
    meet = None
    for ibo in (6, 8, 10, 12, 14):
        row = []
        for dpd in (False, True):
            y = I.PowerAmplifier(name, memory=True, backoff_db=ibo, dpd=dpd)(x, car.sample_rate)
            e = L.measure_evm(y, car, sg, ideal).evm
            a = I.aclr(y, car, fc=fc)
            row += [e, a["worst_db"]]
            if dpd and meet is None and e <= I.evm_limit("64QAM", fc=fc) and a["worst_db"] >= a["limit_db"]:
                meet = ibo
        print(f"  {name:16s}  {ibo:5d} dB  {row[0]:7.2f}  {row[1]:9.1f}  | {row[2]:12.2f}  {row[3]:5.1f}")
    print(f"    {car.n_rb} RB at {car.scs_khz:g} kHz (ideal ACLR {I.aclr(x, car, fc=fc)['worst_db']:.0f} dB); "
          f"ACLR limit {a['limit_db']:.0f} dB, 64QAM EVM limit {I.evm_limit('64QAM', fc=fc):.0f} %: "
          + (f"met with DPD from {meet} dB back-off" if meet else "not met up to 14 dB"))

# 3. IQ, ADC, frequency error
print("\nIQ imbalance (amplitude dB, phase deg) -> image (dB below the wanted subcarrier); "
      "TS 38.101-1 allows -28 dB above 10 dBm:")
for amp, ph in ((0.1, 1), (0.3, 2), (0.5, 3), (1.0, 5)):
    print(f"  ({amp}, {ph}): {-I.image_rejection_db(amp, ph):6.1f} dB")
car30 = L.Carrier(n_rb=51, scs_khz=30, nfft=1024)
g = L.resource_grid(car30, 2)[0]
g[:] = L.modulate(rng.integers(0, 2, g.size * 6), "64QAM").reshape(g.shape)
x30 = L.ofdm_modulate(g, car30)
print("ADC bits -> SNDR (dB): Gaussian theory / 20 MHz OFDM simulated (in band: 612 of 1024 bins carry signal, "
      "so 2.2 dB better)")
for b in (2, 4, 6, 8):
    Y = L.ofdm_demodulate(I.quantize(x30, b), car30, 2)
    gb = np.vdot(g, Y) / np.vdot(g, g)
    sim = -20 * np.log10(L.evm(g * gb, Y) / 100)
    print(f"  {b} bits: {I.quantizer_sndr(b)['sndr_db']:5.1f} / {sim:5.1f}")
print("Frequency error the specifications allow:")
for fc, scs in ((3.5e9, 30), (28e9, 120)):
    for who, ppm in (("BS wide area", 0.05), ("UE", 0.1)):
        hz = ppm * 1e-6 * fc
        print(f"  {fc / 1e9:4.1f} GHz, {scs} kHz SCS, {who:12s} +-{ppm} ppm = {hz:6.0f} Hz = {hz / (scs * 1e3):.4f} SCS")

# 4. coded 28 GHz downlink through the whole chain
car = L.Carrier(n_rb=66, scs_khz=120)
pdsch = L.SharedChannel(dmrs=L.DMRSConfig(additional_position=0),
                        ptrs=L.PTRSConfig(time_density=1, frequency_density=2))
imp = L.Impairments(fc=28e9, tx_phase_noise="38.803-ex2", rx_phase_noise="38.803-ex2",
                    pa=I.PowerAmplifier("28GHz-CMOS", backoff_db=12, dpd=True), rx_iq=(0.5, 3.0),
                    iq_compensation=True, adc_bits=8, frequency_error_ppm=0.1)
snr = [16, 18, 20, 22, 24, 28]
qm, R = L.mcs(27, "qam64")
print(f"\n28 GHz downlink, 66 RB at 120 kHz, MCS 27 (64QAM, rate {float(R * 1024):.0f}/1024), LS estimation; "
      "BLER per SNR " + str(snr))
print(f"  {'no impairments':34s}", np.round(L.run_coded(car, mcs_index=27, snr_db=snr, n_blocks=20,
                                                         pdsch=pdsch, estimator="ls", rng=1).bler, 2))
for name, tr in (("impairments, no tracking", "none"), ("impairments, PT-RS", "ptrs"),
                 ("impairments, CFO removed + PT-RS", "cfo+ptrs")):
    r = L.run_coded(car, mcs_index=27, snr_db=snr, n_blocks=20, pdsch=pdsch, estimator="ls", rng=1,
                    impairments=imp, phase_tracking=tr)
    print(f"  {name:34s}", np.round(r.bler, 2))
