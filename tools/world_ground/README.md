# Numbers behind the channel models of Mars and the Moon

They make `propagon/data/world_ground.json` and `docs/world-ground.json` (models `"Mars-plains"`, `"Mars-hills"`, `"Moon-pole"`, `propagon/scenarios/worlds.py`).
Run them here, in this order; together about two hours on four cores. They read public height maps (1 m maps of Mars from HiRISE, 5 m maps of the
lunar south pole from LOLA) and write large files into this folder, which do not belong into the repository.

| step | command | makes |
|---|---|---|
| lines of 5 km on real ground | `python read_mars.py`, `python read_moon.py` | `lines.npz`, `moonlines.npz`, `moonwide.npy`, `moonmid.npy` |
| ground around the places of Mars, for the echoes | `python wide_mars.py` | `wide.npy` |
| free view for masts of 2 to 50 m, and its formula | `python view.py lines.npz`, `python fit_view.py` | the numbers `VIEW` in `fit_loss.py` |
| loss of the wave over the hills | `python loss.py lines.npz sol.npz mars 0 2,5,10,30 0.15,0.4,0.9,2.4,5.8 0.5,1.5,5 1 20` | `sol.npz` (Moon: `moonlines.npz moonsol.npz moon ... 1 40`) |
| echoes of the hills | `python echoes.py lines.npz wide.npy echo.npz mars 10 1` | `echo.npz` (Moon: `moonlines.npz moonwide.npy moonecho.npz moon 10 1 moonmid.npy`) |
| formulas, tried on places not used for them | `python fit_loss.py` | `world_ground_model.json`, `world_ground_check.json` |
| three masts on real ground against the formulas | `python three_masts.py KEPT lines.npz ../../docs/small-hills.json` | KEPT: folder with the 1 m maps, averaged to 10 m |
