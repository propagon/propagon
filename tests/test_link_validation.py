"""Propagon Link module 5: the PUSCH performance requirements of TS 38.104 as a validation."""
from collections import Counter

import numpy as np
import pytest

import propagon.link as L
from propagon.link import conformance as C


# --- the extracted tables -----------------------------------------------------------------------
def test_requirement_tables():
    req = C.pusch_requirements()
    assert len(req) == 348
    n = Counter(r.table for r in req)
    assert len(n) == 20 and n["8.2.1.2-1"] == 30 and n["8.2.1.2-15"] == 1
    r = C.pusch_requirements("8.2.1.2-1")[0]           # first row of Table 8.2.1.2-1
    assert (r.n_tx, r.n_rx, r.channel, r.frc.name, r.snr_db, r.fraction) == (1, 2, "TDLB100-400", "G-FR1-A3-8",
                                                                               -2.3, 70)
    r = C.pusch_requirements("8.2.1.2-4", n_tx=4, n_rx=8, channel="TDLA30-10")
    assert len(r) == 1 and r[0].frc.name == "G-FR1-A11-4" and r[0].snr_db == 11.6
    # every row: antennas = layers of its FRC, more receive antennas need less SNR
    for x in req:
        assert x.n_tx == x.frc.layers and x.n_rx in (2, 4, 8) and x.correlation == "low"
        assert x.frc_mismatch or (x.frc.scs_khz == x.scs_khz)
    for t in {x.table for x in req}:
        rows = C.pusch_requirements(t)
        for x in rows:
            for y in rows:
                if (x.frc, x.channel, x.mapping, x.fraction) == (y.frc, y.channel, y.mapping, y.fraction) \
                        and x.n_rx < y.n_rx:
                    assert y.snr_db < x.snr_db
    # Table 8.2.1.2-20 (15 kHz) names 30 kHz FRCs: flagged and refused
    bad = [x for x in req if x.frc_mismatch]
    assert len(bad) == 6 and {x.table for x in bad} == {"8.2.1.2-20"}
    with pytest.raises(ValueError):
        C.validate(bad[0])
    with pytest.raises(KeyError):
        C.frc("G-FR1-A4-22")                            # in Tables A.4-4 and A.4-9
    assert C.frc("G-FR1-A4-22", "A.4-9").layers == 3


def test_every_frc_of_annex_a_is_reproduced():
    # TBS (TS 38.214 6.1.4.2), TB CRC, code blocks and K' (TS 38.212 5.2.2), bits and REs per slot
    frcs = C.frcs()
    assert len(frcs) == 101
    for f in frcs:
        for k, (spec, ours) in C.check_frc(f).items():
            if f.notes and k in ("bits_per_slot", "re_per_slot"):
                continue                                # muted symbol / CSI on PUSCH notes
            assert spec == ours, (f.name, f.table, k, spec, ours)


def test_propagation_conditions():
    for name, ds in (("TDLA30", 30e-9), ("TDLB100", 100e-9), ("TDLC300", 300e-9)):
        d, p, _ = C.delay_profile(name).taps()
        assert d.size == 12 and np.isclose(p.sum(), 1)
        rms = np.sqrt(np.sum(p * d ** 2) - np.sum(p * d) ** 2)
        assert abs(rms / ds - 1) < 0.01                 # Table G.2.1.1-1 delay spreads
    tdl, fd = C.conformance_channel("TDLB100-400")
    assert fd == 400 and tdl.name == "TDLB100"
    # classical Doppler: E[h(t) h*(t + tau)] = J0(2 pi fD tau), unit power per antenna pair
    tau = np.array([0.0, 0.2e-3, 0.5e-3])
    acc = np.zeros(tau.size, complex)
    n = 400
    for i in range(n):
        c = tdl.channel(times=tau, max_doppler=fd, n_rx=2, n_tx=1, rng=i).coeff   # (T, 2, 1, 12)
        acc += np.einsum("trul,rul->t", c, c[0].conj()) / 2
    acc /= n
    assert abs(acc[0].real - 1) < 0.08

    def bessel_j0(x, m=400):                            # J0(x) = (1/pi) int_0^pi cos(x sin t) dt
        t = (np.arange(m) + 0.5) * np.pi / m
        return float(np.mean(np.cos(x * np.sin(t))))
    for k in (1, 2):
        assert abs(acc[k].real - bessel_j0(2 * np.pi * fd * tau[k])) < 0.08


# --- HARQ throughput ----------------------------------------------------------------------------
def _small():
    f = C.frc("G-FR1-A3-8")
    car, ch = C.pusch_slot(f)
    return f, car, ch


def test_harq_throughput_basics():
    f, car, ch = _small()
    r = C.run_harq(car, ch, f.qm, f.rate, [-12.0, -8.0, 4.0], channel="TDLB100-400", n_rx=2, n_tb=16, rng=1)
    assert r.tbs == f.payload and r.G == f.bits_per_slot and r.code_blocks == 1
    assert r.throughput[-1] == 1 and r.bler_first[-1] == 0 and r.transmissions[-1] == 1
    assert np.all(np.diff(r.throughput) >= 0)          # the same blocks and noise at every SNR
    assert np.all(r.transmissions <= C.MAX_TRANSMISSIONS)
    assert np.all(r.residual_bler <= r.bler_first)     # HARQ only helps
    assert r.throughput[0] < 0.5 and r.transmissions[0] > 1.5
    # throughput = successes per transmission
    ok = (1 - r.residual_bler) * r.n_tb
    assert np.allclose(r.throughput, ok / (r.transmissions * r.n_tb))
    # common random numbers: one SNR alone gives the same numbers
    one = C.run_harq(car, ch, f.qm, f.rate, [-8.0], channel="TDLB100-400", n_rx=2, n_tb=16, rng=1, batch=5)
    assert one.throughput[0] == r.throughput[1] and one.bler_first[0] == r.bler_first[1]


def test_snr_at_and_merge():
    r = C.ThroughputResult(snr_db=np.array([0.0, 1.0, 2.0]), throughput=np.array([0.5, 0.6, 0.9]),
                           bler_first=np.zeros(3), residual_bler=np.zeros(3), transmissions=np.ones(3),
                           tbs=1, n_tb=1, layers=1, n_rx=1, G=1, code_blocks=1)
    assert np.isclose(r.snr_at(0.7), 1 + 1 / 3) and r.snr_at(0.5) == -np.inf and np.isnan(r.snr_at(0.95))
    s = C.ThroughputResult(snr_db=np.array([-1.0, 1.0]), throughput=np.array([0.2, 0.6]),
                           bler_first=np.zeros(2), residual_bler=np.zeros(2), transmissions=np.ones(2),
                           tbs=1, n_tb=1, layers=1, n_rx=1, G=1, code_blocks=1)
    m = C._merge(r, s)
    assert m.snr_db.tolist() == [-1.0, 0.0, 1.0, 2.0] and m.throughput.tolist() == [0.2, 0.5, 0.6, 0.9]


def test_a_requirement_is_met():
    # 1Tx 2Rx TDLB100-400, QPSK 193/1024 (Table 8.2.1.2-1): 70 % throughput below -2.3 dB
    r = C.pusch_requirements("8.2.1.2-1")[0]
    v = C.validate(r, n_tb=24, rng=5)
    assert v.passed and v.throughput_at_requirement >= 0.7
    assert np.isfinite(v.simulated_snr_db) and 0 < v.margin_db < 8
    assert v.result.snr_db.size >= 8 and "coarse" in v.result.settings
    d = v.as_dict()
    assert d["requirement"]["frc"] == "G-FR1-A3-8" and d["passed"]
    assert int(L.__version__.split(".")[0]) >= 1
