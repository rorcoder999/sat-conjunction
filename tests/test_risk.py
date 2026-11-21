import numpy as np
import pytest

from conj import risk, screen, tca
from test_screen import START, population


def iso(sigma, n=1):
    return np.tile(np.eye(2) * sigma ** 2, (n, 1, 1))


def test_foster_matches_closed_form_isotropic_centered():
    for sigma, hbr in [(1.0, 0.1), (0.05, 0.1), (0.2, 0.1)]:
        pc = risk.foster_pc([0.0], iso(sigma), hbr)[0]
        assert pc == pytest.approx(1 - np.exp(-hbr ** 2 / (2 * sigma ** 2)), rel=1e-6)


def test_foster_matches_small_hbr_formula_offset():
    d, hbr = 1.5, 0.01
    C = np.array([[[0.8 ** 2, 0.2], [0.2, 1.2 ** 2]]])
    mu = np.array([d, 0.0])
    m2 = mu @ np.linalg.inv(C[0]) @ mu
    expected = hbr ** 2 / (2 * np.sqrt(np.linalg.det(C[0]))) * np.exp(-0.5 * m2)
    assert risk.foster_pc([d], C, hbr)[0] == pytest.approx(expected, rel=1e-3)


def test_foster_matches_monte_carlo():
    rng = np.random.default_rng(0)
    C = np.array([[[0.09, 0.03], [0.03, 0.04]]])
    d, hbr = 0.25, 0.2
    pts = rng.multivariate_normal([d, 0], C[0], size=2_000_000)
    mc = (np.hypot(pts[:, 0], pts[:, 1]) < hbr).mean()
    assert risk.foster_pc([d], C, hbr)[0] == pytest.approx(mc, abs=4 * np.sqrt(mc / 2e6))


def test_foster_bounds_and_monotonic():
    assert risk.foster_pc([0.0], iso(1e-4), 0.01)[0] == pytest.approx(1.0, abs=1e-6)
    pcs = risk.foster_pc(np.array([0.1, 0.5, 1.0, 3.0]), iso(1.0, 4), 0.01)
    assert (np.diff(pcs) < 0).all() and (pcs > 0).all()
    assert (risk.foster_pc([5.0], iso(0.1), 0.01) == 0).all()


def test_max_pc_isotropic_closed_form_and_upper_bound():
    d, hbr = 1.0, 0.01
    assert risk.max_pc([d], None, hbr)[0] == pytest.approx(hbr ** 2 / (np.e * d ** 2), rel=1e-9)
    # exact scan of sigma reproduces the closed form and bounds every assumed-covariance Pc
    sig = np.logspace(-2, 1, 400)
    scan = max(risk.foster_pc([d], iso(s), hbr)[0] for s in sig)
    assert scan == pytest.approx(risk.max_pc([d], None, hbr)[0], rel=2e-3)
    C = np.array([[[0.5 ** 2, 0], [0, 2.0 ** 2]]])
    assert risk.max_pc([d], C, hbr)[0] >= risk.foster_pc([d], C, hbr)[0]


def test_max_pc_near_miss_uses_exact_branch():
    v = risk.max_pc([0.005], None, 0.01)[0]
    assert v == pytest.approx(1.0, abs=1e-3)      # tiny sigma puts the whole mass inside the disc
    assert 0.0 < risk.max_pc([0.02], None, 0.01)[0] <= 1.0


def test_encounter_basis_orthonormal_and_x_along_miss():
    r, v = np.array([[0.3, 0.4, 0.0]]), np.array([[0.0, 0.0, 12.0]])
    B = risk.encounter_basis(r, v)
    assert B[0, 0] == pytest.approx([0.6, 0.8, 0.0])
    assert B[0] @ B[0].T == pytest.approx(np.eye(2))
    assert np.cross(B[0, 0], B[0, 1]) == pytest.approx([0, 0, 1])


def test_ric_matrix_orthonormal():
    r, v = np.array([[7000.0, 100, 50]]), np.array([[0.1, 7.5, 0.3]])
    M = risk.ric_matrix(r, v)[0]
    assert M @ M.T == pytest.approx(np.eye(3))
    assert M[0] == pytest.approx(r[0] / np.linalg.norm(r[0]))


def test_projection_of_isotropic_covariance_is_isotropic():
    r, v = np.array([[7000.0, 0, 0]]), np.array([[0.0, 7.5, 0]])
    M = risk.ric_matrix(r, v)
    sig = np.array([[0.7, 0.7, 0.7]])
    B = risk.encounter_basis(np.array([[0.0, 0.3, 0.0]]), np.array([[3.0, 0.0, 9.0]]))
    C2 = risk.project_covariance(sig, sig, M, M, B)
    assert C2[0] == pytest.approx(np.eye(2) * 2 * 0.49)


def test_covariance_model_sigmas_grow_with_age():
    a = risk.CovarianceModel((0.3, 1, 0.3), (0, 0, 0))
    b = risk.CovarianceModel((0.3, 5, 0.3), (0, 0, 0))
    assert b.sigmas([0.0])[0, 1] > a.sigmas([0.0])[0, 1]
    m = risk.CovarianceModel()
    assert (m.sigmas([2.0]) > m.sigmas([0.0])).all()
    assert m.sigmas([-2.0]) == pytest.approx(m.sigmas([2.0]))    # age is |days from epoch|


def test_assess_end_to_end():
    sats = population(40, seed=1)
    cands, _ = screen.screen(sats, START, 4 * 3600, 30, 25.0)
    enc = tca.refine(sats, cands, 25.0)
    res = risk.assess(sats, enc)
    assert len(res.pc) == len(enc) > 0
    assert np.isfinite(res.pc).all() and (res.pc >= 0).all() and (res.pc <= 1).all()
    assert (res.pc_max >= res.pc - 1e-12).all()
    assert (res.sigma_plane_km[:, 0] >= res.sigma_plane_km[:, 1]).all()
    assert "NOTIONAL" in res.disclaimer
    # closer encounters are, on the whole, more probable
    order = np.argsort(res.miss_km)
    assert res.pc[order[:3]].mean() > res.pc[order[-3:]].mean()


def test_assess_empty():
    sats = population(2)
    cands, _ = screen.screen(sats, START, 60, 30, 0.001)
    assert len(risk.assess(sats, tca.refine(sats, cands, 0.001)).pc) == 0
