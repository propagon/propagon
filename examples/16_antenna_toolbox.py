"""Antenna toolbox (v1.6): pattern-based arrays, generators, operations, QDANT files."""
import tempfile
from pathlib import Path

import numpy as np

import propagon as pg
from propagon import arrayant as aa

print("element            ports  directivity  HPBW az/el")
for kind, kw in [("half-wave-dipole", {}), ("patch", {}), ("3gpp-macro", {}),
                 ("custom", dict(hpbw_az_deg=40, hpbw_el_deg=20, rear_gain=0.001)),
                 ("parabolic", dict(radius_m=0.15, fc=20e9))]:
    a = aa.generate(kind, **kw)
    bw = a.beamwidth()
    print(f"{kind:18s} {a.n_ports:5d}  {a.directivity_dbi()[0]:6.2f} dBi   "
          f"{bw['azimuth']:5.1f} / {bw['elevation']:5.1f} deg")

# TR 38.901 multi-panel array with column sub-arrays (K = M) and 6 deg tilt
bs = aa.generate("3gpp-mmw", M=4, N=4, fc=28e9, pol=6, tilt_deg=6, Mg=1, Ng=2, res_deg=1)
print(f"\n3gpp-mmw: {bs.n_elements} elements, {bs.n_ports} ports, "
      f"port 1 points to elevation {bs.combine().beamwidth(0)['pointing'][1]:.1f} deg")

# circularly polarized link, both ends facing each other
cp = aa.generate("lhcp-rhcp-dipole", fc=3.5e9)
tx = pg.Transmitter([0, 0, 10], array=cp)
rx = pg.Receiver(track=pg.Track(np.array([[100.0, 0, 10]]), np.zeros(1), np.array([[180.0, 0, 0]])),
                 array=cp)
h = pg.Simulation("Freespace", fc=3.5e9).run(tx, rx).coeff[0].sum(-1)
print("LHCP/RHCP link power (dB):\n", np.round(20 * np.log10(np.abs(h) + 1e-30), 1))

# operations: rotate, append, sub-array, QDANT round trip
patch = aa.generate("patch", fc=3.5e9)
four = patch.rotate(z_deg=0).append(patch.rotate(z_deg=90)).append(patch.rotate(z_deg=180)) \
    .append(patch.rotate(z_deg=-90))
print("\nfour patches, pointing azimuths:",
      [round(four.sub_array([i]).beamwidth()["pointing"][0]) for i in range(4)])
f = Path(tempfile.gettempdir()) / "four_patches.qdant"
pg.write_qdant(f, four.set_grid(res_deg=5))
back, _ = pg.read_qdant(f)
print(f"QDANT round trip: {back[0].n_elements} elements, {f.stat().st_size // 1024} kB")
