"""Antenna elements and planar arrays.

An :class:`AntennaArray` holds element positions (in metres, local antenna
coordinates), a polarisation slant per element and an element radiation
pattern. Patterns return the complex far-field components ``(F_theta, F_phi)``
in local coordinates; :meth:`AntennaArray.field_gcs` rotates them into the
global coordinate system for an arbitrary array orientation, following
TR 38.901 Sec. 7.1.

The array boresight is the local +x axis. Columns run along local y and rows
along local z, as in TR 38.901 Sec. 7.3.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .geometry import (
    angles_of,
    phi_hat,
    rotation_matrix,
    theta_hat,
    unit_vector,
    wavelength,
)

# --------------------------------------------------------------------------- #
# Element patterns: power gain (linear) as a function of local angles (rad).
# --------------------------------------------------------------------------- #


def _gain_omni(theta, phi):
    return np.ones(np.broadcast(theta, phi).shape)


def _gain_dipole(theta, phi):
    # Short dipole along local z, normalised to its 1.76 dBi directivity.
    return 1.5 * np.sin(theta) ** 2 + 0.0 * phi


def _gain_3gpp(theta, phi):
    """TR 38.901 Table 7.3-1 element: 65 deg beamwidths, 30 dB limits, 8 dBi."""
    th = np.rad2deg(theta)
    ph = np.rad2deg((phi + np.pi) % (2 * np.pi) - np.pi)
    a_v = -np.minimum(12.0 * ((th - 90.0) / 65.0) ** 2, 30.0)
    a_h = -np.minimum(12.0 * (ph / 65.0) ** 2, 30.0)
    a_db = -np.minimum(-(a_v + a_h), 30.0) + 8.0
    return 10.0 ** (a_db / 10.0)


def _gain_handheld(theta, phi):
    """TR 38.901 Rel-19 Table 7.3-2 handheld-UT element: 125 deg beamwidths,
    22.5 dB limits, 5.3 dBi (boresight along local x)."""
    th = np.rad2deg(theta)
    ph = np.rad2deg((phi + np.pi) % (2 * np.pi) - np.pi)
    a_v = -np.minimum(12.0 * ((th - 90.0) / 125.0) ** 2, 22.5)
    a_h = -np.minimum(12.0 * (ph / 125.0) ** 2, 22.5)
    a_db = -np.minimum(-(a_v + a_h), 22.5) + 5.3
    return 10.0 ** (a_db / 10.0)


ELEMENT_PATTERNS = {
    "handheld": _gain_handheld,
    "omni": _gain_omni,
    "isotropic": _gain_omni,
    "dipole": _gain_dipole,
    "3gpp": _gain_3gpp,
    "38.901": _gain_3gpp,
}

POLARIZATIONS = {
    "V": [0.0],
    "H": [90.0],
    "VH": [0.0, 90.0],
    "X": [45.0, -45.0],
    "cross": [45.0, -45.0],
}


@dataclass
class AntennaArray:
    """A uniform planar array of identical elements (TR 38.901 Sec. 7.3).

    Parameters
    ----------
    rows, cols:
        Number of element rows (vertical, M) and columns (horizontal, N).
    polarization:
        ``"V"``, ``"H"``, ``"VH"`` (co-located V and H) or ``"X"`` (+/-45 deg).
    element:
        Element pattern name: ``"omni"``, ``"dipole"``, ``"3gpp"`` or ``"handheld"`` (TR 38.901 Table 7.3-2).
    v_spacing, h_spacing:
        Element spacing in wavelengths.
    fc:
        Carrier frequency in Hz used to convert spacings to metres. It is set
        automatically by the simulator when left as ``None``.
    electrical_tilt:
        Optional electrical downtilt in degrees. When set, each column of
        ``rows`` elements is combined into one port with the TR 38.901
        Sec. 7.3 weights (a "virtualised" sub-array), so the channel has
        ``cols * n_pol`` ports instead of ``rows * cols * n_pol`` elements.
    """

    rows: int = 1
    cols: int = 1
    polarization: str = "V"
    element: str = "omni"
    v_spacing: float = 0.5
    h_spacing: float = 0.5
    fc: float | None = None
    electrical_tilt: float | None = None
    _custom_gain: object = field(default=None, repr=False)

    def __post_init__(self):
        if self.polarization not in POLARIZATIONS:
            raise ValueError(f"unknown polarization {self.polarization!r}")
        if self._custom_gain is None and self.element not in ELEMENT_PATTERNS:
            raise ValueError(f"unknown element pattern {self.element!r}")

    # ------------------------------------------------------------------ #
    @classmethod
    def omni(cls, polarization="V"):
        """A single isotropic element (handy for UEs and calibration)."""
        return cls(1, 1, polarization, "omni")

    @property
    def slants(self) -> np.ndarray:
        return np.asarray(POLARIZATIONS[self.polarization])

    @property
    def n_pol(self) -> int:
        return len(self.slants)

    @property
    def n_elements(self) -> int:
        return self.rows * self.cols * self.n_pol

    @property
    def n_ports(self) -> int:
        if self.electrical_tilt is None:
            return self.n_elements
        return self.cols * self.n_pol

    def _lambda(self):
        if self.fc is None:
            raise ValueError("set AntennaArray.fc (carrier frequency) first")
        return wavelength(self.fc)

    def element_positions(self) -> np.ndarray:
        """Element positions in metres, local coordinates, shape ``(n_elements, 3)``.

        Ordering: polarisation is the fastest index, then rows, then columns.
        """
        lam = self._lambda()
        z = (np.arange(self.rows) - (self.rows - 1) / 2) * self.v_spacing * lam
        y = (np.arange(self.cols) - (self.cols - 1) / 2) * self.h_spacing * lam
        pos = []
        for c in range(self.cols):
            for r in range(self.rows):
                for _ in range(self.n_pol):
                    pos.append((0.0, y[c], z[r]))
        return np.asarray(pos)

    def element_slants(self) -> np.ndarray:
        return np.tile(self.slants, self.rows * self.cols)

    def port_weights(self) -> np.ndarray | None:
        """Element-to-port combining matrix ``(n_elements, n_ports)`` or ``None``."""
        if self.electrical_tilt is None:
            return None
        lam = self._lambda()
        W = np.zeros((self.n_elements, self.n_ports), dtype=complex)
        t = np.deg2rad(self.electrical_tilt)
        dv = self.v_spacing * lam
        for c in range(self.cols):
            for r in range(self.rows):
                for p in range(self.n_pol):
                    e = (c * self.rows + r) * self.n_pol + p
                    w = np.exp(-1j * 2 * np.pi / lam * r * dv * np.cos(t)) / np.sqrt(self.rows)
                    W[e, c * self.n_pol + p] = w
        return W

    # ------------------------------------------------------------------ #
    def gain_local(self, theta, phi):
        fn = self._custom_gain or ELEMENT_PATTERNS[self.element]
        return fn(theta, phi)

    def field_local(self, theta, phi):
        """Local field components for every element.

        ``theta``/``phi`` (radians) broadcast together to shape ``S``; returns
        ``(F_theta, F_phi)`` each of shape ``S + (n_elements,)``.
        """
        g = np.sqrt(self.gain_local(theta, phi))[..., None]
        z = np.deg2rad(self.element_slants())
        return g * np.cos(z), g * np.sin(z)

    def field_gcs(self, directions, orientation):
        """Element fields for global ``directions`` (unit vectors, shape ``S + (3,)``).

        ``orientation`` is ``(bearing, downtilt, slant)`` in degrees or a
        rotation matrix broadcastable to ``S + (3, 3)``. Returns
        ``(F_theta, F_phi)`` in global coordinates, shape ``S + (n_elements,)``.
        """
        R = _as_rotation(orientation)
        d = np.asarray(directions, dtype=float)
        # local direction: R^T d
        dl = np.einsum("...ji,...j->...i", R, d)
        tl, pl = angles_of(dl)
        f_t, f_p = self.field_local(tl, pl)
        # local spherical basis expressed in global coordinates
        th_l = np.einsum("...ij,...j->...i", R, theta_hat(tl, pl))
        ph_l = np.einsum("...ij,...j->...i", R, phi_hat(pl))
        tg, pg = angles_of(d)
        th_g = theta_hat(tg, pg)
        ph_g = phi_hat(pg)
        c_tt = np.sum(th_l * th_g, -1)[..., None]
        c_pt = np.sum(ph_l * th_g, -1)[..., None]
        c_tp = np.sum(th_l * ph_g, -1)[..., None]
        c_pp = np.sum(ph_l * ph_g, -1)[..., None]
        return f_t * c_tt + f_p * c_pt, f_t * c_tp + f_p * c_pp

    def positions_gcs(self, orientation) -> np.ndarray:
        """Element positions rotated into global coordinates (no translation)."""
        R = _as_rotation(orientation)
        return np.einsum("...ij,ej->...ei", R, self.element_positions())

    def with_fc(self, fc: float) -> "AntennaArray":
        if self.fc == fc:
            return self
        import copy

        new = copy.copy(self)
        new.fc = fc
        return new


class PatternFile:
    """A measured antenna pattern from an MSI Planet file (``.msi``, ``.pln``), as antenna manufacturers publish it.

    Such a file holds the gain and two cuts of the attenuation: the horizontal one (0 is ahead, angles run clockwise
    seen from above) and the vertical one (0 is the horizon ahead, 90 the ground, 180 the horizon behind). Between the
    cuts, the attenuation is interpolated from the front to the back half of the vertical cut (horizontal projection
    interpolation), which gives both cuts back. A gain without a unit is in dBd, as the format says.

    ``array()`` is the antenna for :class:`~propagon.coverage.Site` and the other models. An electrical tilt in the
    file is already in its vertical cut.
    """

    def __init__(self, name, gain_dbi, horizontal, vertical, frequency_hz=None, info=None):
        self.name, self.gain_dbi, self.frequency_hz, self.info = name, float(gain_dbi), frequency_hz, info or {}
        self.horizontal, self.vertical = (self._cut(c) for c in (horizontal, vertical))

    @staticmethod
    def _cut(rows):
        rows = np.asarray(rows, float).reshape(-1, 2)
        a, first = np.unique(rows[:, 0] % 360.0, return_index=True)
        return a, rows[first, 1]

    @classmethod
    def read(cls, path) -> "PatternFile":
        """Read an MSI Planet file; raises ``ValueError`` that says what is wrong with it."""
        import os
        import re
        with open(path, encoding="utf-8", errors="replace") as f:
            lines = [s.strip() for s in f if s.strip()]
        info, cuts, i = {}, {}, 0
        while i < len(lines):
            key, _, value = lines[i].partition(" ") if " " in lines[i] else lines[i].partition("\t")
            key, value, i = key.upper(), value.strip(), i + 1
            if key not in ("HORIZONTAL", "VERTICAL"):
                info.setdefault(key, value)
                continue
            rows = []
            while i < len(lines) and re.match(r"[-+.\d]", lines[i]):
                try:
                    rows.append([float(v) for v in re.split(r"[\s;,]+", lines[i])[:2]])
                except ValueError:
                    raise ValueError(f"{os.path.basename(path)}: cannot read the line {lines[i]!r}") from None
                i += 1
            if len(rows) < 4 or any(len(r) != 2 or not np.isfinite(r).all() for r in rows):
                raise ValueError(f"{os.path.basename(path)}: the {key.lower()} pattern needs an angle and an attenuation in every line")
            cuts[key] = np.array(rows)
        gain = re.match(r"([-+]?[\d.]+)\s*(\w*)", info.get("GAIN", ""))
        if len(cuts) < 2 or not gain:
            raise ValueError(f"{os.path.basename(path)} is not an MSI antenna file: it needs GAIN, HORIZONTAL and VERTICAL")
        for key, c in cuts.items():
            if c[:, 1].max() <= 0:                       # some programs write the attenuation with a minus sign
                c[:, 1] *= -1
            if c[:, 1].min() < 0:
                raise ValueError(f"{os.path.basename(path)}: the {key.lower()} pattern mixes positive and negative attenuations")
        mhz = re.match(r"[\d.]+", info.get("FREQUENCY", ""))
        return cls(info.get("NAME") or os.path.basename(path), float(gain[1]) + (0.0 if gain[2].lower() in ("dbi", "db") else 2.15),
                   cuts["HORIZONTAL"], cuts["VERTICAL"], float(mhz[0]) * 1e6 if mhz else None, info)

    def attenuation_db(self, theta, phi):
        """Attenuation below the gain towards local angles in radians (``theta`` from the zenith, ``phi`` counter-clockwise)."""
        down = np.rad2deg(theta) - 90.0
        side = (np.rad2deg(phi) + 180.0) % 360.0 - 180.0

        def at(cut, angle):
            return np.interp(np.mod(angle, 360.0), *cut, period=360.0)
        w = np.abs(side) / 180.0
        return np.maximum(at(self.horizontal, -side) + (1 - w) * (at(self.vertical, down) - at(self.horizontal, 0.0))
                          + w * (at(self.vertical, 180.0 - down) - at(self.horizontal, 180.0)), 0.0)

    def __call__(self, theta, phi):
        return 10.0 ** ((self.gain_dbi - self.attenuation_db(theta, phi)) / 10.0)

    def beamwidth_deg(self, cut="horizontal") -> float:
        """Width of the main beam where it is 3 dB below its peak, of the ``"horizontal"`` or ``"vertical"`` cut."""
        a = np.arange(0.0, 360.0, 0.1)
        z = np.interp(a, *getattr(self, cut), period=360.0)
        low = np.roll(z - z.min() > 3.0, -int(np.argmin(z)))
        return 360.0 if not low.any() else round(0.1 * float(np.argmax(low) + np.argmax(low[::-1])), 1)

    def array(self, polarization="V") -> AntennaArray:
        """One element with this pattern."""
        return AntennaArray(polarization=polarization, element="file", _custom_gain=self)


def _as_rotation(orientation):
    o = np.asarray(orientation, dtype=float)
    if o.shape[-2:] == (3, 3):
        return o
    return rotation_matrix(o[..., 0], o[..., 1], o[..., 2])


def array_gain_db(array: AntennaArray, theta_deg, phi_deg, orientation=(0, 0, 0)):
    """Total power gain (dBi) of ``array`` towards global direction(s), summed
    over polarisations, using its port weights if any (first port)."""
    d = unit_vector(np.deg2rad(theta_deg), np.deg2rad(phi_deg))
    ft, fp = array.field_gcs(d, orientation)
    lam = array._lambda()
    pos = array.positions_gcs(orientation)
    phase = np.exp(1j * 2 * np.pi / lam * np.einsum("...k,ek->...e", d, pos))
    W = array.port_weights()
    if W is None:
        W = np.eye(array.n_elements)[:, :1]
    gt = np.einsum("...e,ep->...p", ft * phase, W)[..., 0]
    gp = np.einsum("...e,ep->...p", fp * phase, W)[..., 0]
    return 10 * np.log10(np.abs(gt) ** 2 + np.abs(gp) ** 2 + 1e-30)
