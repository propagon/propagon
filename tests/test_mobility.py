"""Milestone 3: segments, multi-frequency and dual mobility."""
import numpy as np

import propagon as pg


def _bs():
    return pg.Transmitter([0, 0, 25], pg.AntennaArray(1, 1, "V", "omni"), (0, 10, 0))


def _drive(distance=100.0, seed=3, spacing=0.25, **kw):
    sim = pg.Simulation("UMi", fc=3.5e9, seed=seed)
    tr = pg.Track.linear([60, -40, 1.5], heading=90, distance=distance, speed=10.0,
                         spacing=spacing)
    ue = pg.Receiver(tr, pg.AntennaArray(1, 1, "V", "omni"))
    return sim.run(_bs(), ue, **kw)


def test_short_track_is_one_segment():
    ch = _drive(distance=20.0)
    assert len(ch.segments) == 1


def test_long_track_has_overlapping_segments():
    ch = _drive(distance=100.0)
    assert len(ch.segments) >= 4
    for a, b in zip(ch.segments, ch.segments[1:]):
        assert b["start"] < a["stop"]  # overlap region exists
    assert ch.coeff.shape[0] == ch.rx_positions.shape[0]
    total = np.zeros(ch.coeff.shape[0])
    for sg in ch.segments:
        total[sg["start"]:sg["stop"]] += sg["weight"]
    np.testing.assert_allclose(total, 1.0, atol=1e-12)  # power weights sum to one
    assert np.all(np.isfinite(ch.coeff)) and np.all(ch.delays >= 0)


def test_segment_transitions_are_smooth():
    """Cross-fades add no jumps beyond the shadow-fading texture itself.

    A hard switch between segments would step by the full LOS/NLOS loss
    difference (often 10 dB or more). With the crossfade, steps inside the
    overlap windows stay in line with the steps elsewhere on the track.
    """
    for seed in range(4):
        ch = _drive(seed=seed, spacing=0.1)
        d = np.abs(np.diff(ch.loss_db))
        m = np.zeros(d.size, bool)
        for a, b in zip(ch.segments, ch.segments[1:]):
            m[b["start"]:a["stop"] - 1] = True
        assert m.any() and (~m).any()
        assert d[m].max() < 1.5 * d[~m].max() + 0.5
        p = np.sum(np.abs(ch.coeff[:, 0, 0, :]) ** 2, axis=-1)
        assert np.all(p > 0)


def test_segmentation_can_be_disabled():
    ch = _drive(distance=100.0, segment_length=None)
    assert len(ch.segments) == 1


def test_multifrequency_shares_state_and_geometry():
    sim = pg.Simulation("UMa", fc=3.5e9, seed=11)
    tr = pg.Track.linear([150, 40, 1.5], heading=0, distance=2.0, speed=1.0, spacing=0.1)
    ue = pg.Receiver(tr, pg.AntennaArray(1, 1, "V", "omni"))
    chs = sim.run_multifrequency(_bs(), ue, [3.5e9, 28e9])
    assert chs[0].fc == 3.5e9 and chs[1].fc == 28e9
    assert chs[0].los == chs[1].los
    assert chs[0].state == chs[1].state
    # higher carrier: more path loss
    assert np.mean(chs[1].loss_db) > np.mean(chs[0].loss_db)


def test_moving_tx_los_doppler():
    """Static RX, TX driving straight at it: LOS phase rotates at v/lambda."""
    fc, v, dt = 3.5e9, 20.0, 1e-3
    lam = pg.wavelength(fc)
    n = 201
    tx_tr = pg.Track.linear([0, 0, 1.5], heading=0, distance=v * dt * (n - 1), speed=v,
                            n_snapshots=n)
    rx_tr = pg.Track.linear([200, 0, 1.5], heading=90, distance=0.0, speed=v,
                            n_snapshots=n)
    sim = pg.Simulation("UMi", fc=fc, seed=3)
    rx_tr.add_segment(0, state="LOS")
    tx = pg.Transmitter(array=pg.AntennaArray(1, 1, "V", "omni"), track=tx_tr)
    rx = pg.Receiver(rx_tr, pg.AntennaArray(1, 1, "V", "omni"))
    ch = sim.run(tx, rx)
    # first path is the direct path whenever LOS; its delay shrinks at v/c
    d = ch.delays[:, 0]
    rate = (d[-1] - d[0]) / (tx_tr.times[-1] - tx_tr.times[0])
    np.testing.assert_allclose(rate, -v / pg.SPEED_OF_LIGHT, rtol=1e-3)
    assert ch.los
    if ch.los:
        ph = np.unwrap(np.angle(ch.coeff[:, 0, 0, 0]))
        f_d = (ph[-1] - ph[0]) / (2 * np.pi * (tx_tr.times[-1] - tx_tr.times[0]))
        np.testing.assert_allclose(f_d, v / lam, rtol=1e-3)


def test_moving_tx_requires_matching_snapshots():
    tx_tr = pg.Track.linear([0, 0, 1.5], heading=0, distance=1.0, speed=1.0, n_snapshots=5)
    rx_tr = pg.Track.linear([50, 0, 1.5], heading=0, distance=1.0, speed=1.0, n_snapshots=7)
    tx = pg.Transmitter(track=tx_tr)
    rx = pg.Receiver(rx_tr)
    try:
        pg.Simulation("UMi", seed=1).run(tx, rx)
    except ValueError:
        return
    raise AssertionError("expected ValueError")
