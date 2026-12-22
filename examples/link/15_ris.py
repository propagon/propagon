"""RIS-assisted links with Propagon Link (Link 3.0 module 4).

A 32 x 32 surface at 28 GHz (half-wavelength cells, 17 cm square) helps a link whose direct path
is blocked by 30 dB: base station 37 m from the surface, a two-antenna UE 6.6 m from it, 24 PRBs
of 120 kHz.  The example shows

1. the cascaded channel's gain against Tang et al.'s far-field formula and its N^2 growth;
2. b-bit phases against Wu & Zhang's loss (2^b / pi sin(pi / 2^b))^2;
3. training: DFT, Hadamard and on/off patterns, cell groups, the configuration they give;
4. the coded link (DM-RS, LMMSE, LDPC) with the surface configured in each of these ways;
5. the surface in the loop: the UE walks at 1.5 m/s and the surface is reconfigured every
   10 to 200 ms, from ideal knowledge, from training or from a beam sweep.

    python examples/link/15_ris.py          # about three minutes
"""
import sys
import time

import numpy as np

from propagon.link import mcs, run_coded
from propagon.link import ris as R
from propagon.link.dmrs import DMRSConfig, SharedChannel
from propagon.link.numerology import Carrier
from propagon.ris import RIS, ris_power_far_field

# 1. The link: 24 resource blocks at 120 kHz, a base station, a user and a surface
CAR = Carrier(n_rb=24, scs_khz=120)
TX = np.array([30.0, -20.0, 10.0])
RX = np.array([5.0, 4.0, 1.5])


def surface(n=32):
    return RIS(position=[0, 0, 3.0], rows=n, cols=n, fc=28e9)


def gains():
    print("1. Gains (dB, absolute path gain):")
    for n in (16, 32, 64):
        rc = R.ris_channel(surface(n), [80.0, 0, 3.0], [40.0, 0.5, 3.0], CAR, direct=None, scale=1.0)
        g = rc.gain_db(R.configure(rc))
        ff = 10 * np.log10(ris_power_far_field(surface(n), 80.0, 40.0))
        print(f"   {n:3d} x {n:<3d} cells, normal incidence, 80 m and 40 m: {g:7.2f} (far-field formula {ff:7.2f})")
    rc = R.ris_channel(surface(32), TX, RX, CAR, direct="los", direct_loss_db=30.0, n_rx=2, scale=1.0)
    print(f"   the example link: direct path blocked {rc.gain_db(np.zeros(rc.n_cells)):7.2f}, with the surface "
          f"configured {rc.gain_db(R.configure(rc)):7.2f}, randomly {rc.gain_db(np.exp(2j * np.pi * np.random.default_rng(0).random(rc.n_cells))):7.2f}"
          f"; unblocked direct path {rc.gain_db(np.zeros(rc.n_cells)) + 30:7.2f}")


def quantisation():
    print("2. b-bit phases, loss against continuous phases (dB):")
    rc = R.ris_channel(surface(32), TX, RX, CAR, direct=None, scale=1.0)
    v = R.configure(rc)
    for b in (1, 2, 3):
        print(f"   {b} bit: rounded {rc.gain_db(v) - rc.gain_db(R.quantise(v, b)):.2f}, optimised "
              f"{rc.gain_db(v) - rc.gain_db(R.configure(rc, bits=b)):.2f}, Wu & Zhang "
              f"{float(R.quantisation_loss_db(b)):.2f}")


def training(rc):
    print("3. Training (pilot symbols, error of the estimate, gain of the configuration it gives, dB):")
    rows = []
    for snr in (-10.0, 0.0, 10.0):
        for kind, group in [("dft", (1, 1)), ("dft", (2, 2)), ("dft", (4, 4)), ("dft", (8, 8)),
                            ("hadamard", (4, 4)), ("onoff", (4, 4))]:
            e = R.estimate_cascaded(rc, snr, kind=kind, group=group, rng=1)
            g = rc.gain_db(e.configure())
            rows.append((snr, kind, group, e.n_symbols, e.nmse_db, g))
            print(f"   at {snr:5.1f} dB {kind:<8} groups of {group[0]}x{group[1]}: {e.n_symbols:5d} symbols, "
                  f"error {e.nmse_db:6.1f}, configured {g:6.2f}")
    cb = R.steering_codebook(rc.ris, TX, 32, 16)
    for snr in (-10.0, 10.0):
        j, _, true = R.sweep(rc, cb, snr, rng=1)
        print(f"   at {snr:5.1f} dB beam sweep over {len(cb)} far-field beams: {10 * np.log10(true[j]):6.2f} "
              f"(best beam {10 * np.log10(true.max()):6.2f})")
    return rows


def coded(rc):
    qm, rate = mcs(10, "qam64")
    print(f"4. Coded link, MCS 10 ({2 ** qm}QAM, rate {rate:.2f}), DM-RS + LMMSE, 40 slots: SNR at 10 % BLER (dB):")
    pd = SharedChannel(link="downlink", mapping="A", start_symbol=0, n_symbols=14, ports=(0,),
                       dmrs=DMRSConfig(additional_position=1), rnti=1, n_id=0)
    cb = R.steering_codebook(rc.ris, TX, 32, 16)
    configs = {"ideal": R.configure(rc),
               "2-bit": R.configure(rc, bits=2),
               "1-bit": R.configure(rc, bits=1),
               "trained, 4x4 groups at 10 dB": R.estimate_cascaded(rc, 10.0, kind="dft", group=(4, 4), rng=2).configure(),
               "trained, 8x8 groups at 0 dB": R.estimate_cascaded(rc, 0.0, kind="dft", group=(8, 8), rng=2).configure(),
               "beam sweep at 10 dB": cb[R.sweep(rc, cb, 10.0, rng=2)[0]],
               "surface off": np.zeros(rc.n_cells)}
    snr = np.arange(-2.0, 24.1, 1.0)
    out = {}
    for name, v in configs.items():
        r = run_coded(CAR, mcs_index=10, table="qam64", snr_db=snr, channel=rc.channel(v, 0), normalize=False,
                      n_blocks=40, pdsch=pd, estimator="lmmse", rng=1, target_errors=40)
        i = np.flatnonzero(r.bler <= 0.1)
        s = float(snr[i[0]]) if i.size else float("nan")
        out[name] = s
        print(f"   {name:<30} gain {rc.gain_db(v):7.2f}  10 % BLER at {s:5.1f}" if np.isfinite(s)
              else f"   {name:<30} gain {rc.gain_db(v):7.2f}  above {snr[-1]:.0f}")
    return out


def loop():
    print("5. In the loop: UE walking 1.5 m/s for 2 s, SNR 10 dB with the ideal configuration:")
    t = np.arange(0, 2.0, 0.01)
    rx = np.stack([np.full_like(t, 5.0), 2.0 + 1.5 * t, np.full_like(t, 1.5)], 1)
    rc = R.ris_channel(surface(32), TX, rx, CAR, times=t, direct="los", direct_loss_db=30.0, n_rx=2)
    cb = R.steering_codebook(rc.ris, TX, 32, 16)
    spb = 14 * 80                                       # symbols per 10 ms step at 120 kHz
    rows = []
    for name, kw in [("configured once", {"method": "fixed"}),
                     ("ideal, every 10 ms", {"method": "ideal", "period": 1}),
                     ("ideal, every 50 ms", {"method": "ideal", "period": 5}),
                     ("ideal, every 200 ms", {"method": "ideal", "period": 20}),
                     ("trained 4x4, every 50 ms", {"method": "estimate", "period": 5, "group": (4, 4)}),
                     ("trained 8x8, every 50 ms", {"method": "estimate", "period": 5, "group": (8, 8)}),
                     ("beam sweep, every 50 ms", {"method": "sweep", "period": 5, "codebook": cb})]:
        r = R.run_loop(rc, 10.0, symbols_per_step=spb, rng=1, **kw)
        s = r.summary()
        rows.append((name, s))
        print(f"   {name:<26} loss {s['mean_loss_db']:5.2f} dB, {s['rate']:.2f} bit/s/Hz, net {s['net_rate']:.2f} "
              f"(overhead {100 * s['overhead']:.2f} %)")
    return rows


def main():
    t0 = time.time()
    gains()
    quantisation()
    rc = R.ris_channel(surface(32), TX, RX, CAR, direct="los", direct_loss_db=30.0, n_rx=2)
    training(rc)
    coded(rc)
    loop()
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    sys.exit(main())
