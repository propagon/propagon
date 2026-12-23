"""Check the Sionna PHY and NeoRadium bridges (3.3) and write docs/link-tools-benchmark.json.

Each needs its tool and Propagon in one environment::

    python tools/compare_link_tools.py sionna
    python tools/compare_link_tools.py neoradium

Ray-traced channels of two base stations and two users go through Sionna's own
``cir_to_ofdm_channel`` and are compared with the frequency response from
Propagon's path coefficients; ``CIRDataset`` and ``OFDMChannel`` run on batches.
For NeoRadium, its channel matrix is compared with the same response, and an OFDM
waveform through its channel with Propagon's own time-domain channel, over ten
slots. NeoRadium's default filter is short, so both filter settings are reported.
"""
import json
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np

import propagon as pg
from propagon import atlas, interop

FC, N, SPACING = 3.5e9, 64, 30e3
BS, UE = pg.AntennaArray(rows=2, cols=4, polarization="X"), pg.AntennaArray(rows=1, cols=2)


def scenario():
    scene = pg.city_grid(3, 3, seed=2)
    rng = np.random.default_rng(0)
    rx = np.c_[rng.uniform(-100, 100, (80, 2)), np.full(80, 1.5)]
    users = atlas.DeviceSet("ue", rx[scene.inside(rx) < 0], velocities=[10.0, 0.0, 0.0])
    return atlas.trace_scenario("city", scene, {"bs": np.array([[-42, -42, 10.0], [40, -42, 12]])}, {"ue": users}, FC,
                             max_depth=2)


def sionna():
    import torch
    from sionna.phy.channel import OFDMChannel, cir_to_ofdm_channel, subcarrier_frequencies
    from sionna.phy.ofdm import ResourceGrid
    s = scenario()
    links = [s.paths("bs", "ue", FC, j).to_channel(BS, UE, times=np.arange(14) / 28e3) for j in (0, 1)]
    f = subcarrier_frequencies(N, SPACING)
    worst = n = 0
    for i in range(len(links[0])):
        c = [links[0][i], links[1][i]]
        if not all(x.n_paths for x in c):
            continue
        a, tau = interop.cir_arrays([c], dtype=np.complex128)
        h = cir_to_ofdm_channel(f, torch.tensor(a)[None], torch.tensor(tau)[None]).numpy()[0, 0]
        first = min(x.delays[0].min() for x in c)
        for j, x in enumerate(c):
            ref = np.einsum("turp,pf->urtf", x.coeff,
                            np.exp(-2j * np.pi * (x.delays[0] - first)[:, None] * f.numpy()))
            worst = max(worst, float(np.abs(h[:, j] - ref).max() / np.abs(ref).max()))
            n += 1
    src = interop.CIRSource.from_scenario(s, BS, UE, tx_index=[0, 1], num_rx=2, num_time_steps=14, sampling_frequency=28e3)
    model = src.dataset(batch_size=8)
    grid = ResourceGrid(num_ofdm_symbols=14, fft_size=N, subcarrier_spacing=SPACING, num_tx=2, num_streams_per_tx=16)
    y, _ = OFDMChannel(model, grid, return_channel=True)(torch.randn(8, 2, 16, 14, N, dtype=torch.complex64))
    out = dict(sionna=version("sionna"), links=n, max_relative_error=float(f"{worst:.2g}"), batch=list(y.shape))
    assert worst < 1e-9 and torch.isfinite(y.abs()).all()
    return out


def neoradium():
    import neoradium as nr
    from propagon.link.channel import apply_channel_time
    links = scenario().paths("bs", "ue", FC, 0).to_channel(BS, UE, times=np.arange(11) * 0.5e-3)
    links = [c for c in links if c.n_paths][:12]
    rng = np.random.default_rng(1)
    out = dict(neoradium=version("neoradium"), links=len(links), slots=10)
    k = np.arange(300) - 150
    for name, kw in (("default_filter", {}), ("long_filter", dict(filterLen=64, delayQuantSize=4096))):
        worst_h, err, ref_power = 0.0, 0.0, 0.0
        for c in links:
            bwp = nr.Carrier(startRb=0, numRbs=25, spacing=30).curBwp
            m = interop.neoradium_channel(c, bwp, normalizeGains=False, normalizeOutput=False, **kw)
            fs = m.sampleRate
            for _ in range(out["slots"]):
                h = m.getChannelMatrix()
                t = m.chanGainSamples[:-1] / fs
                pos = np.interp(t, c.times, np.arange(len(c.times)))
                i = np.minimum(pos.astype(int), len(c.times) - 2)
                w = (pos - i)[:, None, None, None]
                g = (1 - w) * c.coeff[i] + w * c.coeff[i + 1]
                slot = m.curSlotStart / fs                      # delays are updated once per slot
                tau = np.array([np.interp(slot, c.times, d) for d in c.delays.T])
                tau = tau - tau.min()
                f = k * SPACING
                shift = (m.chanOffset - m.filterDelay) / fs
                ref = np.einsum("lrtp,pk->lkrt", g, np.exp(-2j * np.pi * (tau[:, None] - shift) * f))
                worst_h = max(worst_h, float(np.abs(h - ref).max() / np.abs(ref).max()))
                m.goNext()
                m.prepareForNextSlot()
            # one slot of OFDM symbols on 300 subcarriers through the first snapshot, held still:
            # NeoRadium keeps the gains constant within a symbol, Propagon does not
            one = c.split_snapshots([[0]])[0]
            m = interop.neoradium_channel(one, bwp, normalizeGains=False, normalizeOutput=False, **kw)
            n = int(m.symLens[:-1].sum())
            nfft = bwp.nFFT
            grid = np.zeros((BS.n_ports, n // nfft + 1, nfft), complex)
            grid[:, :, k % nfft] = (rng.choice([-1, 1], grid.shape[:2] + (300,)) + 1j * rng.choice([-1, 1], grid.shape[:2] + (300,)))
            x = np.fft.ifft(grid, axis=-1).reshape(grid.shape[0], -1)[:, :n]
            y = m.applyToSignal(nr.Waveform(x)).waveform
            ref = apply_channel_time(x, one, fs)
            d = int(m.filterDelay)
            a, b = y[:, d + 64:n - 64], ref[:, 64:n - 64 - d]
            err += np.sum(np.abs(a - b) ** 2)
            ref_power += np.sum(np.abs(b) ** 2)
        out[name] = dict(channel_matrix_max_relative_error=float(f"{worst_h:.2g}"),
                         waveform_error_db=round(float(10 * np.log10(err / ref_power)), 1))
    print(out)
    assert out["long_filter"]["channel_matrix_max_relative_error"] < 5e-3 and out["long_filter"]["waveform_error_db"] < -40
    return out


if __name__ == "__main__":
    file = Path(__file__).parents[1].joinpath("docs", "link-tools-benchmark.json")
    results = json.loads(file.read_text()) if file.exists() else {}
    results[sys.argv[1]] = {"sionna": sionna, "neoradium": neoradium}[sys.argv[1]]()
    print(results[sys.argv[1]])
    file.write_text(json.dumps(results, indent=1) + "\n")
