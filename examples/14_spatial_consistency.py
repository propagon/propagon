"""Spatial consistency and path generation (v1.4).

1. Sum-of-sinusoids fields: target vs realised autocorrelation.
2. Small-scale spatial consistency: users a few metres apart see similar clusters.
3. Absolute time of arrival, multi-bounce drifting and wideband rays.
4. A deterministic scatterer added to a stochastic channel; LSP maps.
"""
import numpy as np

import propagon as pg
from propagon.sos import SoS

# 1. Sum-of-sinusoids random fields: their correlation against distance
d = np.array([0, 5, 10, 20, 30])
for acf in ("exp", "gauss", "comb"):
    s = SoS(10.0, acf, 300, 3, rng=1)
    print(f"{acf:5s} ACF target {np.round(s.target_acf(d), 2)}  realised {np.round(s.acf_approx(d), 2)}")

# 2. Spatially consistent small-scale fading: two nearby users get similar clusters
tx = pg.Transmitter([0, 0, 25])
for sc in (False, True):
    sim = pg.Simulation("UMa", fc=3.5e9, seed=1, ssf_consistency=sc, autocorrelation="comb", sos_dims=3)
    rows = []
    for x in (200.0, 201.0, 205.0, 240.0):
        rx = pg.Receiver(position=[x, 20, 1.5], name=f"x{x}")
        cl = sim._segment(tx, rx, np.arange(1), sim._link_rng(tx, rx), 1e7)["channel"].clusters
        rows.append(np.round(cl.delays[1:4] * 1e9))
    print("SSF consistency" if sc else "independent    ", [r.tolist() for r in rows])

# 3. Absolute time of arrival, multi-bounce drifting and wideband sub-paths at 28 GHz
sim = pg.Simulation("UMi", fc=28e9, seed=3, absolute_toa=True, drifting="multi",
                    subpath_method="wideband", bandwidth=800e6, autocorrelation="comb", sos_dims=3)
tr = pg.Track.linear([60, 0, 1.5], heading=90, distance=2.0, spacing=0.05)
rx = pg.Receiver(track=tr)
ch = sim.run(pg.Transmitter([0, 0, 10], array=pg.AntennaArray(4, 8, "X", "3gpp")), rx)
print(f"{ch.state}: {ch.n_paths} paths, ATOA {ch.path_info.get('atoa_delay', 0) * 1e9:.1f} ns, "
      f"rays per cluster {ch.clusters.n_rays}")

# 4. A scatterer you place yourself, added to the stochastic channel
tx = pg.Transmitter([0, 0, 10])
sdc = pg.scatterer_channel(sim, tx, rx, [[30, 20, 5]], k_factor_db=3)
mixed = pg.add_paths(sim.run(tx, rx), sdc)
print("mixed channel LSPs:", {k: round(v * 1e9, 1) if k == "DS" else round(v, 1) for k, v in mixed.lsp.items()})
m = pg.lsp_map(pg.Simulation("UMa", fc=3.5e9, seed=1), pg.Transmitter([0, 0, 25]),
               np.linspace(50, 400, 8), np.linspace(-100, 100, 5))
print("median DS on the map:", round(float(np.nanmedian(m["DS"])) * 1e9), "ns")
