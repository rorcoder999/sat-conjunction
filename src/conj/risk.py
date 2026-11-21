"""Collision probability for short-term encounters (Foster 2D) plus a max-Pc bound.

Public TLEs carry no covariance and are good to roughly a kilometre, so every
number produced here is NOTIONAL: it depends on the assumed RIC sigmas in
`CovarianceModel`, not on measured uncertainty. Only real CDMs give operational Pc.

Encounter frame: z along relative velocity, x along the miss vector, y = z cross x.
Combined covariance is projected onto the (x, y) encounter plane. Units: km, km/s.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sgp4.api import Satrec

from .tca import Encounters

RISK_DISCLAIMER = ("NOTIONAL: covariance is an assumed RIC model, not measured. Public TLEs are ~1 km "
                   "accurate with no covariance; use real CDMs for operational Pc.")
SECONDS_PER_DAY = 86400.0
_GL_R, _GL_W = np.polynomial.legendre.leggauss(48)
_U = 0.5 * (_GL_R + 1.0)          # radial nodes on [0, 1]
_UW = 0.5 * _GL_W
_N_THETA = 96
_THETA = 2 * np.pi * (np.arange(_N_THETA) + 0.5) / _N_THETA


@dataclass
class CovarianceModel:
    """Diagonal RIC position sigmas [km], growing linearly with TLE age (days from epoch).

    Defaults are illustrative TLE-scale values, not calibrated numbers.
    """
    base_ric_km: tuple = (0.3, 1.0, 0.3)
    growth_ric_km_per_day: tuple = (0.1, 2.0, 0.1)
    label: str = "assumed RIC sigmas (notional)"

    def sigmas(self, age_days) -> np.ndarray:
        """(n, 3) sigmas for TLE ages given as an array of days."""
        age = np.abs(np.atleast_1d(age_days))[:, None]
        return np.array(self.base_ric_km) + np.array(self.growth_ric_km_per_day) * age


@dataclass
class RiskResult:
    pc: np.ndarray            # Foster 2D probability with the assumed covariance
    pc_max: np.ndarray        # maximum over covariance scale (Alfano-style bound)
    miss_km: np.ndarray
    mahalanobis: np.ndarray   # miss distance in sigma units in the encounter plane
    sigma_plane_km: np.ndarray  # (n, 2) principal 1-sigma axes of the projected covariance
    hbr_km: float
    disclaimer: str = RISK_DISCLAIMER


def ric_matrix(r: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rows are the R, I, C unit vectors in the inertial frame (works on (n,3) batches)."""
    rhat = r / np.linalg.norm(r, axis=-1, keepdims=True)
    c = np.cross(r, v)
    chat = c / np.linalg.norm(c, axis=-1, keepdims=True)
    ihat = np.cross(chat, rhat)
    return np.stack([rhat, ihat, chat], axis=-2)


def encounter_basis(r_rel: np.ndarray, v_rel: np.ndarray) -> np.ndarray:
    """(n, 2, 3) basis of the encounter plane: x along the miss vector, y = z cross x."""
    z = v_rel / np.linalg.norm(v_rel, axis=-1, keepdims=True)
    miss = r_rel - np.einsum("ni,ni->n", r_rel, z)[:, None] * z   # remove any residual along-velocity part
    x = miss / np.maximum(np.linalg.norm(miss, axis=-1, keepdims=True), 1e-300)
    y = np.cross(z, x)
    return np.stack([x, y], axis=1)


def project_covariance(sig_p, sig_s, M_p, M_s, basis) -> np.ndarray:
    """Combined 2x2 plane covariance from per-object diagonal RIC sigmas (n,3) and RIC matrices (n,3,3)."""
    def inertial(sig, M):
        return np.einsum("nki,nk,nkj->nij", M, sig ** 2, M)     # M^T diag(s^2) M
    C = inertial(sig_p, M_p) + inertial(sig_s, M_s)
    return np.einsum("nai,nij,nbj->nab", basis, C, basis)


def foster_pc(miss_km, C2, hbr_km, chunk: int = 2000) -> np.ndarray:
    """Probability mass of N(mu=(miss,0), C2) inside a disc of radius hbr at the origin.

    Gauss-Legendre in radius x uniform in angle; vectorised over encounters.
    """
    miss_km = np.atleast_1d(np.asarray(miss_km, float))
    C2 = np.asarray(C2, float).reshape(-1, 2, 2)
    hbr = np.broadcast_to(np.asarray(hbr_km, float), miss_km.shape)
    out = np.empty(len(miss_km))
    cos_t, sin_t = np.cos(_THETA), np.sin(_THETA)
    for s in range(0, len(miss_km), chunk):
        sl = slice(s, s + chunk)
        d, C, h = miss_km[sl], C2[sl], hbr[sl]
        det = C[:, 0, 0] * C[:, 1, 1] - C[:, 0, 1] ** 2
        inv = np.stack([np.stack([C[:, 1, 1], -C[:, 0, 1]], -1),
                        np.stack([-C[:, 0, 1], C[:, 0, 0]], -1)], -2) / det[:, None, None]
        r = h[:, None, None] * _U[None, :, None]                        # (n, R, 1)
        dx = r * cos_t[None, None, :] - d[:, None, None]                # disc point minus mean
        dy = r * sin_t[None, None, :]
        q = (inv[:, 0, 0, None, None] * dx ** 2 + 2 * inv[:, 0, 1, None, None] * dx * dy
             + inv[:, 1, 1, None, None] * dy ** 2)
        pdf = np.exp(-0.5 * q) / (2 * np.pi * np.sqrt(det))[:, None, None]
        # integral of pdf * r dr dtheta over the disc
        radial = (pdf.sum(axis=2) * (2 * np.pi / _N_THETA)) * r[:, :, 0]
        out[sl] = (radial * (_UW[None, :] * h[:, None])).sum(axis=1)
    return np.clip(out, 0.0, 1.0)


def max_pc(miss_km, C2=None, hbr_km: float = 0.01, exact_below: float = 3.0) -> np.ndarray:
    """Maximum Pc over the overall covariance scale (Alfano-style bound).

    The shape of `C2` is kept (identity, i.e. isotropic, if None); only its size is varied.
    Far from the disc the small-HBR closed form HBR^2 / (e m^2 sqrt(det Cn)) is used; when the
    miss is within `exact_below` x HBR the scale is scanned with the exact integral.
    """
    miss = np.atleast_1d(np.asarray(miss_km, float))
    n = len(miss)
    C2 = np.broadcast_to(np.eye(2), (n, 2, 2)) if C2 is None else np.asarray(C2, float).reshape(n, 2, 2)
    det = C2[:, 0, 0] * C2[:, 1, 1] - C2[:, 0, 1] ** 2
    Cn = C2 / np.sqrt(det)[:, None, None]                      # unit-determinant shape
    Cn_inv = np.stack([np.stack([Cn[:, 1, 1], -Cn[:, 0, 1]], -1),
                       np.stack([-Cn[:, 0, 1], Cn[:, 0, 0]], -1)], -2)
    m2 = Cn_inv[:, 0, 0] * miss ** 2                           # mu = (miss, 0)
    with np.errstate(divide="ignore"):
        approx = np.minimum(hbr_km ** 2 / (np.e * m2), 1.0)
    out = approx.copy()
    near = np.flatnonzero(miss < exact_below * hbr_km)
    if len(near):
        sig = hbr_km * np.logspace(-3, 1, 120)                 # sigma scan, det(Cn)=1 so C = sig^2 Cn
        pcs = np.stack([foster_pc(miss[near], Cn[near] * s ** 2, hbr_km) for s in sig])
        out[near] = pcs.max(axis=0)
    return out


def plane_covariance(sats: list[Satrec], enc: Encounters, model: CovarianceModel | None = None) -> np.ndarray:
    """(n, 2, 2) combined covariance in each encounter plane (x along the miss vector)."""
    model = model or CovarianceModel()
    n = len(enc)
    rp, vp, rs, vs = (np.empty((n, 3)) for _ in range(4))
    age_p, age_s = np.empty(n), np.empty(n)
    for k in range(n):
        for sat, r, v, age in ((sats[enc.sat_i[k]], rp, vp, age_p), (sats[enc.sat_j[k]], rs, vs, age_s)):
            _, pos, vel = sat.sgp4(enc.jd[k], enc.fr[k])
            r[k], v[k] = pos, vel
            age[k] = (enc.jd[k] - sat.jdsatepoch) + (enc.fr[k] - sat.jdsatepochF)
    basis = encounter_basis(rs - rp, vs - vp)
    return project_covariance(model.sigmas(age_p), model.sigmas(age_s),
                              ric_matrix(rp, vp), ric_matrix(rs, vs), basis)


def assess(sats: list[Satrec], enc: Encounters, model: CovarianceModel | None = None,
           hbr_km: float = 0.01) -> RiskResult:
    """Notional Pc and max-Pc for every encounter. `hbr_km` is the combined hard-body radius."""
    n = len(enc)
    if n == 0:
        z = np.empty(0)
        return RiskResult(z, z, z, z, np.empty((0, 2)), hbr_km)
    C2 = plane_covariance(sats, enc, model)
    miss = enc.miss_km
    mahal = np.sqrt(np.maximum(miss ** 2 * (C2[:, 1, 1] / (C2[:, 0, 0] * C2[:, 1, 1] - C2[:, 0, 1] ** 2)), 0))
    sig_plane = np.sqrt(np.linalg.eigvalsh(C2))[:, ::-1]
    return RiskResult(foster_pc(miss, C2, hbr_km), max_pc(miss, C2, hbr_km), miss, mahal, sig_plane, hbr_km)
