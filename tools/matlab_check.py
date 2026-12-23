"""Check Propagon's MATLAB functions in real MATLAB (3.2 and 3.3).

``.github/workflows/matlab.yml`` runs the three steps; MATLAB is free there for a
public repository::

    python tools/matlab_check.py prepare out       # writes the cases
    matlab -batch "addpath tools; matlab_check('out')"
    python tools/matlab_check.py check out         # compares, writes out/matlab-benchmark.json

* 5G Toolbox: TR 38.901 profiles from Propagon as custom ``nrCDLChannel`` and
  ``nrTDLChannel`` against the toolbox's own profiles with the same seed; a waveform
  and a channel grid against Propagon's channel; the scenario reader.
* MATLAB's ray tracer (image and SBR method) in a city from Propagon against
  Propagon's own paths, and Propagon's paths as ``comm.Ray`` objects, with
  their loss computed again by ``raypl`` and a signal through ``comm.RayTracingChannel``.
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import scipy.io as sio

import propagon as pg
from propagon import atlas, interop
from propagon.cdl import CDL, TDL
from propagon.link.channel import apply_channel_time

FC, FS = 3.5e9, 61.44e6
TONES = np.array([-20e6, -5e6, 0.0, 5e6, 20e6])
LINK = 2                                                  # user of the channel file


def city():
    scene = pg.city_grid(3, 3, seed=2, material="itu-concrete")    # the same values as MATLAB's "concrete"
    scene.ground_material = pg.materials.get_material("itu-concrete")
    rng = np.random.default_rng(3)
    rx = np.c_[rng.uniform(-100, 100, (24, 2)), np.full(24, 1.5)]
    return scene, np.array([[-42.0, -42.0, 10.0], [40.0, 42.0, 12.0]]), rx[scene.inside(rx) < 0]


def trace(**kw):
    scene, tx, rx = city()
    users = atlas.DeviceSet("rx", rx, velocities=[10.0, 0.0, 0.0])
    return atlas.trace_scenario("city", scene, {"tx": tx}, {"rx": users}, FC, **{"max_depth": 2, "diffraction": False, **kw})


def channel(sc):
    return sc.paths("tx", "rx", FC, 0).to_channel(pg.AntennaArray(rows=1, cols=2), pg.AntennaArray(rows=1, cols=2),
                                                  rx_index=[LINK])[0]


def signal():
    rng = np.random.default_rng(0)
    return rng.normal(size=(2000, 2)) + 1j * rng.normal(size=(2000, 2))


def prepare(out):
    out.mkdir(parents=True, exist_ok=True)
    scene, tx, rx = city()
    sc = trace()
    sc.save(out / "city.pgs")
    p = sc.paths("tx", "rx", FC, 0)
    interop.save_matlab_channel(out / "channel.mat", channel(sc), cdl=interop.cdl_profile(p, LINK),
                                tdl=interop.tdl_profile(p, LINK))
    interop.save_matlab(sc, out / "from_propagon.mat")
    for m in "AD":
        interop.save_matlab_channel(out / f"CDL_{m}.mat", None, cdl=interop.cdl_profile(CDL.from_3gpp(m), fc=FC, max_doppler=30.0))
        interop.save_matlab_channel(out / f"TDL_{m}.mat", None, tdl=interop.tdl_profile(TDL.from_3gpp(m), max_doppler=30.0))
    walls = scene.triangles()[0]
    ground = np.array([[[-1e3, -1e3, 0], [1e3, -1e3, 0], [1e3, 1e3, 0]], [[-1e3, -1e3, 0], [1e3, 1e3, 0], [-1e3, 1e3, 0]]], float)
    v, faces = np.unique(np.concatenate([walls, ground]).reshape(-1, 3), axis=0, return_inverse=True)
    mat = scene.ground_material
    sio.savemat(out / "case.mat", dict(fc=FC, fs=FS, tx=tx.T, rx=rx.T, x=signal(), tones=TONES, link=LINK + 1.0, vertices=v,
                                       faces=faces.reshape(-1, 3) + 1.0, permittivity=float(np.real(np.ravel(mat.permittivity(FC))[0])),
                                       conductivity=float(np.ravel(mat.conductivity(FC))[0])))


def rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.abs(a - b).max() / np.abs(b).max())


def fields(s):
    return {k: s[k][0, 0] for k in s.dtype.names}


def compare(r):
    return {k: r[k] for k in ("matched", "only_a", "only_b", "path_gain_diff_db", "field_error", "max_delay_diff_s")}


def check(out):
    warnings.simplefilter("ignore", interop.InteropWarning)
    raw = sio.loadmat(out / "result.mat")
    res, errors = dict(matlab=str(raw["release"][0])), {}
    part = {}
    for k, v in raw.items():
        if k[0] != "_" and k != "release":
            part[k] = fields(v)
            if "error" in part[k]:
                errors[k] = str(part.pop(k)["error"][0])
    sc = trace()

    def run(name, f):
        if name in part:
            try:
                res[name] = f(part[name])
            except Exception as e:                           # report every part, then fail
                errors[name] = f"{type(e).__name__}: {e}"

    def waveform(r):
        ch = channel(sc)
        y = apply_channel_time(signal().T, ch, FS)
        H = ch.frequency_response(24 * 30e3, carriers=(np.arange(24) - 12) / 24)[0]
        return dict(time_error=rel(r["y"][:y.shape[1]].T, y), frequency_error=rel(r["H"].reshape(H.shape), H))

    def scenario(r):
        p, q = sc.paths("tx", "rx", FC, 0), fields(r["paths"])
        mine = (q["tx"].ravel() == 1) & (q["rx"].ravel() == LINK + 1)
        return dict(field_error=rel(q["a"][:, :, mine].transpose(2, 0, 1), p.a[LINK, p.valid[LINK]]), position_error=rel(r["rx"].T, p.rx))

    def profiles(r):
        d = {}
        for k, v in r.items():
            a, b = (fields(fields(v)[n]) for n in ("custom", "toolbox"))
            same = a["path_gains"].shape == b["path_gains"].shape
            d[k] = dict(taps=[a["delays"].size, b["delays"].size],
                        delay_error_s=float(np.abs(a["delays"] - b["delays"]).max()) if same else None,
                        gain_error_db=float(np.ptp(a["gains"] - b["gains"])) if same else None,
                        same_seed_path_gain_error=rel(a["path_gains"], b["path_gains"]) if same else None)
        return d

    def custom(r):
        p = sc.paths("tx", "rx", FC, 0)
        want = interop.cdl_profile(p, LINK)["PathDelays"]
        return {k: dict(delay_error_s=float(max(np.abs(want - x).min() for x in fields(v)["delays"].ravel())),
                        taps=int(fields(v)["delays"].size), paths=len(want)) for k, v in r.items()}

    def traced(name, **kw):
        def f(r):
            file = out / f"rays_{name}.mat"
            got = interop.load_matlab(file if file.exists() else out / f"rays_{name}_raw.mat", scene=city()[0])
            mine = trace(**kw)
            pick = lambda s: [s.paths(s.links[0]["tx_set"], s.links[0]["rx_set"], FC, j) for j in range(2)]  # noqa: E731
            for j, (a, b) in enumerate(zip(pick(got), pick(mine))):
                for i, q in zip(*np.nonzero(b.valid)):
                    if name != "image" and np.abs(a.delay[i, a.valid[i]] - b.delay[i, q]).min(initial=1) > 1e-10:
                        print(f"{name}: only Propagon, tx {j}, rx {b.rx[i].round(2)}, {20 * np.log10(abs(b.a[i, q, 0, 0])):.1f} dB, "
                              f"kinds {b.interactions[i, q]}, points {b.points[i, q].round(3).tolist()}")
            q = compare(interop.compare_paths(pick(got), pick(mine)))
            if not file.exists():                            # gains of unpolarized antennas: only the geometry compares
                q = {k: q[k] for k in ("matched", "only_a", "only_b", "max_delay_diff_s")}
            return dict(q, rays=int(r["count"].sum()),
                        seconds=round(float(r["seconds"][0, 0]), 1), phase=got.meta["import_report"]["phase"])
        return f

    def rays_in(r):
        back = interop.load_matlab(out / "back.mat", scene=city()[0])
        g = lambda pl, ph: 10 ** (-np.ravel(pl) / 20) * np.exp(1j * np.ravel(ph))  # noqa: E731
        a, b = g(r["loss_again"], r["phase_again"]), g(r["loss"], r["phase"])
        return dict(round_trip=compare(interop.compare_paths([back.paths("tx", "rx", FC, j) for j in range(2)],
                                                             [sc.paths("tx", "rx", FC, j) for j in range(2)])),
                    raypl_max_db=float(np.abs(20 * np.log10(np.abs(a / b))).max()), raypl_field_error=rel(a, b))

    def ray_channel(r):
        # MATLAB's gain is 10^(-PathLoss/20) exp(+j PhaseShift), the conjugate of Propagon's, but its delays
        # act as exp(-j 2 pi f tau) like Propagon's: its response at f is Propagon's conjugate one at -f
        loss, phase, tau = (np.ravel(r[k]) for k in ("loss", "phase", "delay"))
        g = 10 ** (-loss / 20) * np.exp(1j * phase)
        ref = np.exp(-2j * np.pi * TONES[:, None] * tau) @ g      # the filter delay changes only the phase
        d = {}
        for kind in ("isotropic", "vertical"):
            q = fields(r[kind])
            one, link = np.ravel(q["ray"]), np.ravel(q["link"])
            d[kind] = dict(ray_gain_max_db=float(np.abs(20 * np.log10(np.abs(one / g))).max()),
                           ray_phase_max_rad=float(np.abs(np.angle(one / g)).max()),
                           response_max_db=float(np.abs(20 * np.log10(np.abs(link) / np.abs(ref))).max()))
        return d

    for name, f in (("names", lambda r: dict(refused="".join(np.ravel(r["refused"])).split())), ("waveform", waveform), ("scenario", scenario), ("profiles", profiles), ("custom_profile", custom),
                    ("trace_image", traced("image")), ("trace_sbr", traced("sbr")),
                    ("trace_diffraction", traced("diffraction", max_depth=1, reflection=False, diffraction=True)),
                    ("rays_in", rays_in), ("ray_channel", ray_channel)):
        run(name, f)
    if not errors:                                           # keep it that way
        t, v = res["trace_sbr"], res["ray_channel"]["vertical"]
        limits = {
            "names": not res["names"]["refused"],
            "waveform": max(res["waveform"].values()) < 1e-9,
            "scenario": max(res["scenario"].values()) < 1e-9,
            "profiles": all(q["same_seed_path_gain_error"] < 1e-9 and q["delay_error_s"] < 1e-15 for q in res["profiles"].values()),
            "custom_profile": all(q["delay_error_s"] < 1e-15 for q in res["custom_profile"].values()),
            "trace_sbr": t["only_a"] == 0 and t["only_b"] <= 2 and t["path_gain_diff_db"]["max"] < 1e-3,
            "trace_image": res["trace_image"]["only_a"] == 0 and res["trace_image"]["path_gain_diff_db"]["max"] < 1e-3,
            "trace_diffraction": res["trace_diffraction"]["only_a"] == 0,
            "rays_in": res["rays_in"]["raypl_max_db"] < 1e-2 and res["rays_in"]["round_trip"]["only_b"] == 0,
            "ray_channel": v["ray_gain_max_db"] < 1e-3 and v["response_max_db"] < 0.5}
        errors = {k: "outside its limit" for k, ok in limits.items() if not ok}
    text = json.dumps(res, indent=1, default=lambda x: np.asarray(x).tolist())
    (out / "matlab-benchmark.json").write_text(text + "\n")
    print(text)
    for k, v in errors.items():
        print(f"\nFAILED {k}: {v}")
    sys.exit(bool(errors))


if __name__ == "__main__":
    {"prepare": prepare, "check": check}[sys.argv[1]](Path(sys.argv[2]))
