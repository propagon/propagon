"""Propagon channels in Sionna PHY and MATLAB's 5G Toolbox (3.3)."""
import shutil
import subprocess

import numpy as np
import pytest

import propagon as pg
from propagon import atlas, interop
from propagon.cdl import CDL, TDL

FC = 3.5e9
BS, UE = pg.AntennaArray(rows=2, cols=2, polarization="X"), pg.AntennaArray(rows=1, cols=2)


@pytest.fixture(scope="module")
def scenario():
    ue = atlas.DeviceSet("ue", [[40, -40, 1.5], [-42, 30, 1.5], [0, -42, 1.5], [-80, 0, 1.5]],
                         velocities=np.tile([10.0, 5, 0], (4, 1)))
    return atlas.trace_scenario("city", pg.city_grid(3, 3, seed=2), {"bs": np.array([[-42, -42, 10.0], [40, 42, 12]])},
                                {"ue": ue}, FC, max_depth=2)


def test_cir_arrays_give_the_frequency_response(scenario):
    ch = scenario.paths("bs", "ue", FC, 0).to_channel(BS, UE, times=np.arange(3) * 1e-3)[0]
    a, tau = interop.cir_arrays(ch, num_paths=ch.n_paths + 3, dtype=np.complex128)
    assert a.shape == (1, 2, 1, 8, ch.n_paths + 3, 3) and tau.shape == (1, 1, ch.n_paths + 3)
    f = (np.arange(16) - 8) * 30e3
    h = np.einsum("uvpt,pf->tfuv", a[0, :, 0], np.exp(-2j * np.pi * tau[0, 0][:, None] * f))
    ref = ch.frequency_response(16 * 30e3, carriers=(np.arange(16) - 8) / 16)
    assert np.allclose(h[0], ref[0], rtol=1e-9, atol=0)
    strongest, _ = interop.cir_arrays(ch, num_paths=2, dtype=np.complex128)
    p = np.sort(np.sum(np.abs(ch.coeff) ** 2, (0, 1, 2)))[-2:].sum()
    assert np.sum(np.abs(strongest) ** 2) == pytest.approx(p)
    with pytest.raises(ValueError, match="snapshots"):
        interop.cir_arrays(ch, num_time_steps=4)


def test_cir_source_of_a_scenario(scenario):
    with pytest.warns(interop.InteropWarning, match="left out"):
        src = interop.CIRSource.from_scenario(scenario, BS, UE, tx_index=[0, 1], num_rx=1, num_time_steps=4,
                                              sampling_frequency=28e3, normalize=True)
    assert (src.num_rx, src.num_rx_ant, src.num_tx, src.num_tx_ant, src.num_time_steps) == (1, 2, 2, 8, 4)
    got = list(src())
    assert len(got) == len(src.receivers) == 3
    for a, tau in got:
        assert a.shape == (1, 2, 2, 8, src.num_paths, 4) and tau.shape == (1, 2, src.num_paths)
        assert a.dtype == np.complex64 and tau.dtype == np.float32 and tau.min() == 0
        g = np.mean(np.sum(np.abs(a) ** 2, 4), axis=(1, 3, 4))
        assert np.all(np.isclose(g, 1, atol=1e-5) | (g == 0))


def test_cir_source_of_drawn_channels():
    sim = pg.Simulation("UMi", fc=FC, seed=1)
    n = []

    def drops():
        for k in range(4):
            n.append(k)
            yield sim.run(pg.Transmitter(position=[0, 0, 10], array=BS), pg.Receiver(position=[50 + 10 * k, 20, 1.5], array=UE, name=f"u{k}"))
    src = interop.CIRSource(drops, probe=2)
    assert len(n) == 2 and len(list(src())) == 4 and len(n) == 6
    with pytest.raises(ValueError):
        interop.CIRSource([])


def test_sionna_dataset(scenario):
    pytest.importorskip("sionna.phy")
    src = interop.CIRSource.from_scenario(scenario, BS, UE, tx_index=0)
    a, tau = src.dataset(batch_size=2)()
    assert tuple(a.shape) == (2, 1, 2, 1, 8, src.num_paths, 1) and tuple(tau.shape) == (2, 1, 1, src.num_paths)


def test_profiles_of_traced_paths(scenario):
    p = scenario.paths("bs", "ue", FC, 0)
    c = interop.cdl_profile(p, 0, max_doppler=30.0)
    assert c["HasLOSCluster"] and c["KFactorFirstCluster"] == 100 and c["PathDelays"][0] == 0
    assert 10 ** (c["AveragePathGains"] / 10) @ np.ones(len(c["PathDelays"])) == pytest.approx(1)
    v = p.rx[0] - p.tx
    assert c["AnglesAoD"][0] == pytest.approx(np.degrees(np.arctan2(v[1], v[0])))
    assert c["AnglesZoD"][0] == pytest.approx(np.degrees(np.arccos(v[2] / np.linalg.norm(v))))
    t = interop.tdl_profile(p, 0)
    assert t["FadingDistribution"] == "Rician" and np.array_equal(t["PathDelays"], c["PathDelays"])


def test_profiles_of_the_3gpp_models():
    d = interop.cdl_profile(CDL.from_3gpp("D"), fc=FC)
    m = CDL.from_3gpp("D")
    k = 10 * np.log10(m.powers[0] / m.powers[1])
    assert d["HasLOSCluster"] and d["KFactorFirstCluster"] == pytest.approx(k) and len(d["PathDelays"]) == m.n_clusters - 1
    assert list(d["AngleSpreads"]) == [m.c_asd, m.c_asa, m.c_zsd, m.c_zsa] and d["XPR"] == m.xpr_db
    a = interop.tdl_profile(TDL.from_3gpp("A", delay_spread=30e-9))
    assert a["FadingDistribution"] == "Rayleigh" and len(a["PathDelays"]) == 23
    with pytest.raises(ValueError, match="angles"):
        interop.cdl_profile(TDL.from_3gpp("A"), fc=FC)


def test_mat73_layout(tmp_path):
    h5py = pytest.importorskip("h5py")
    f = interop.save_mat73(tmp_path / "x.mat", dict(a=np.arange(24.0).reshape(2, 3, 4), z=np.array([1 + 2j, 3]), s="abc",
                                                    b=True, st=dict(n=np.int32(4)), e=np.zeros((0, 3))))
    raw = open(f, "rb").read(128)
    assert raw.startswith(b"MATLAB 7.3 MAT-file") and raw[124:] == b"\x00\x02IM"
    with h5py.File(f) as h:
        assert h["a"].shape == (4, 3, 2) and h["a"][3, 2, 1] == 23 and h["a"].attrs["MATLAB_class"] == b"double"
        assert h["z"][1, 0]["real"] == 3 and h["z"][0, 0]["imag"] == 2
        assert bytes(h["s"][:, 0].astype(np.uint8)) == b"abc" and h["b"].attrs["MATLAB_class"] == b"logical"
        assert h["st"].attrs["MATLAB_class"] == b"struct" and h["st/n"].attrs["MATLAB_class"] == b"int32"
        assert h["e"].attrs["MATLAB_empty"] == 1 and h["e"][:].tolist() == [0, 3]
    with pytest.raises(ValueError):
        interop.save_mat73(tmp_path / "y.mat", {"1a": 1})


@pytest.mark.skipif(shutil.which("octave") is None, reason="needs GNU Octave")
def test_matlab_5g_functions_run_in_octave(scenario, tmp_path):
    sio = pytest.importorskip("scipy.io")
    pytest.importorskip("h5py")
    from propagon.link import channel as lc
    p = scenario.paths("bs", "ue", FC, 0)
    ch = p.to_channel(pg.AntennaArray(rows=1, cols=2), UE, rx_index=[0])[0]
    interop.save_matlab_channel(tmp_path / "c.mat", ch, cdl=interop.cdl_profile(p, 0), tdl=interop.tdl_profile(p, 0))
    interop.matlab_tools(tmp_path)
    scenario.save(tmp_path / "s.pgs")
    rng = np.random.default_rng(0)
    x = rng.normal(size=(500, 2)) + 1j * rng.normal(size=(500, 2))
    sio.savemat(tmp_path / "x.mat", dict(x=x))
    for n in ("CDL", "TDL"):                         # stand-ins for the toolbox objects
        (tmp_path / f"nr{n}Channel.m").write_text(f"function c = nr{n}Channel()\nc = struct('SampleRate', 30.72e6);\nend\n")
    (tmp_path / "go.m").write_text("""q = load('x.mat');
y = propagon_apply_channel(q.x, 61.44e6, 'c.mat');
H = propagon_channel_grid('c.mat', 30e3, 24);
c = propagon_nr_channel('c.mat', 'CDL');  t = propagon_nr_channel('c.mat', 'TDL');
assert(c.HasLOSCluster && numel(c.AnglesAoD) == numel(c.PathDelays) && strcmp(t.FadingDistribution, 'Rician'));
s = propagon_read_scenario('s.pgs', 1);  P = s.paths;  D = s.devices(2).positions;
save('-v7', 'o.mat', 'y', 'H', 'P', 'D');
""")
    subprocess.run(["octave", "--no-gui", "--quiet", "go.m"], cwd=tmp_path, check=True, timeout=120)
    o = sio.loadmat(tmp_path / "o.mat")
    y = lc.apply_channel_time(x.T, ch, 61.44e6)
    n = min(y.shape[1], len(o["y"]))
    assert n >= 500 and np.abs(o["y"][:n].T - y[:, :n]).max() < 1e-9 * np.abs(y).max()
    H = ch.frequency_response(24 * 30e3, carriers=(np.arange(24) - 12) / 24)[0]
    assert np.allclose(o["H"].reshape(H.shape), H, rtol=1e-9, atol=0)
    P = o["P"][0, 0]
    mine = (P["tx"].ravel() == 1) & (P["rx"].ravel() == 2)
    assert np.allclose(P["a"][:, :, mine].transpose(2, 0, 1), p.a[1, p.valid[1]], rtol=1e-6)
    assert np.allclose(o["D"].T, p.rx)


def test_neoradium_track_and_interpolation(scenario):
    from propagon.interop.neoradium import _interpolate, _Track
    ch = scenario.paths("bs", "ue", FC, 0).to_channel(BS, UE)
    t = _Track([ch[0], ch[1]], 1e-3)
    assert t.at(0.5e-3)[0] is ch[0] and t.at(1e-3) == (ch[1], 1e-3) and t.at(9.0)[0] is ch[1]
    v = np.array([[0.0], [2.0], [6.0]])
    assert _interpolate(np.array([0, 1, 2.0]), v, np.array([-1, 0.5, 1.5, 5]))[:, 0].tolist() == [0, 1, 4, 6]
    with pytest.raises(ValueError, match="interval"):
        _Track([ch[0], ch[1]], None)


def test_neoradium_channel_matrix(scenario):
    nr = pytest.importorskip("neoradium")
    bwp = nr.Carrier(startRb=0, numRbs=25, spacing=30).curBwp
    ch = scenario.paths("bs", "ue", FC, 0).to_channel(BS, UE, times=np.arange(5) * 0.5e-3)[0]
    m = interop.neoradium_channel(ch, bwp, normalizeGains=False, normalizeOutput=False, filterLen=64, delayQuantSize=4096)
    for _ in range(3):
        t = m.chanGainSamples[:-1] / m.sampleRate
        h = m.getChannelMatrix()
        g = m.getPathGains()[:-1]
        f = (np.arange(300) - 150) * 30e3
        ref = np.einsum("lrtp,pk->lkrt", g, np.exp(-2j * np.pi * m.pathDelays[:, None] * 1e-9 * f))
        ref = ref * np.exp(2j * np.pi * f * (m.chanOffset - m.filterDelay) / m.sampleRate)[None, :, None, None]
        assert np.abs(h - ref).max() < 2e-3 * np.abs(ref).max() and t[-1] > t[0]
        m.goNext()
        m.prepareForNextSlot()
    n = interop.neoradium_channel(ch, bwp)
    assert np.mean(np.sum(np.abs(n.getChannelGains()) ** 2, (1, 3))) == pytest.approx(1, rel=0.05)
