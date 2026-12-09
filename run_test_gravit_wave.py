"""
test_rol2.py -- Validation of Role 1 (TaylorT4 3.5PN) and Role 2.   Run:  python test_rol2.py   (or:  pytest -q test_rol2.py)

All tests use the REAL Role 1 (binary_time_evolution.py); there is no mock.

  A. Coefficients   : modes flux vs F(x) through 3PN; TaylorT4 polynomial vs the series of -F/E'(x) through 3.5PN
                      (exact algebraic identity) and the x^4 scaling of the remaining truncation error.
  B. Harmonics      : _{-2}Y_lm against closed forms and normalization.
  C. Role 1 / conventions: ODE solution vs an independent high-accuracy integration; kinematics sign check;
                      kernel at 0PN vs closed form and vs the quadrupole formula on a circular orbit (h_x sign).
  D. Energy balance : eps_F, eps_h are PN-truncation diagnostics for TaylorT4 (not ~1e-7 as for TaylorT1).
  E. Contracts      : exact 4096 Hz grid, t = 0 at the end, no NaN, taper; Role 1 validation; .npz round trip.
  F. PyCBC TaylorT4 : skipped if PyCBC is not installed (thresholds are PROVISIONAL: calibrate on the 1st run).
  G. Exporter       : smoke test, skipped if pyevtk is not installed.
  H. End to end     : binary_time_evolution .npz  ->  run_rol2.main().
"""
import os, sys, tempfile, traceback
from math import pi, sqrt
from unittest import SkipTest
import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import theoretical_expressions as pnc
import utils as utl
import wave_engine as eng
import run_binary_time_evolution as bte

M1, M2 = 39.2, 31.6
NUS = (0.08, 0.2, 0.25)
_CACHE = {}


def role1(dt=0.5):
    """Real Role 1 output (cached): TaylorT4 3.5PN for GW150914-like masses from 20 Hz to the ISCO."""
    if dt not in _CACHE:
        _CACHE[dt] = bte.standard_binary_time_evolution(0.0, 1e5, dt, 20.0, M1, M2)
    return _CACHE[dt]


# ------------------------------------------------------------------ A
def test_A1_mode_flux_reproduces_F_through_3PN():
    """sum_{l,m>0} (m/2)^2 |H_lm|^2 = F/F_N  coefficient by coefficient through y^6 (all nu, with the log)."""
    L = 0.37
    for nu in NUS:
        ell, mm, C, CL = pnc.mode_table(nu, sqrt(1 - 4*nu))
        tot = np.zeros(pnc.N_FLUX)
        for j in range(len(ell)):
            H = C[j] + L*CL[j]
            tot += (mm[j]/2)**2 * np.convolve(H, np.conj(H))[:pnc.N_FLUX].real
        f, fl = pnc.flux_coeffs(nu)
        assert np.max(np.abs(tot[:7] - (f + L*fl)[:7])) < 1e-9, (nu, tot[:7] - (f + L*fl)[:7])


def _series_ratio_poly(x, nu):
    """Series in y of S_F/S_E through y^7, where F = (32/5) nu^2 x^5 S_F and dE/dx = -(nu/2) S_E."""
    L = np.log(16.0 * x)
    f, fl = pnc.flux_coeffs(nu)
    e = pnc.energy_coeffs(nu)
    SF = f + L * fl
    SE = np.zeros(pnc.N_FLUX)
    for n, en in enumerate(e):
        SE[2*n] = (n + 1) * en
    q = np.zeros(pnc.N_FLUX)
    for k in range(pnc.N_FLUX):
        q[k] = SF[k] - sum(SE[j] * q[k - j] for j in range(1, k + 1))
    return q


def test_A2_taylort4_is_the_3p5PN_expansion_of_F_over_Eprime():
    """xdot_T4 = -F/E' expanded as a series in y through 3.5PN (this checks every c_k of TaylorT4 against E and F)."""
    for nu in NUS:
        for x in (0.02, 0.08, 1/6):
            q = _series_ratio_poly(x, nu)
            y = np.sqrt(x)
            expected = (64.0/5.0) * nu * x**5 * sum(q[k] * y**k for k in range(pnc.N_FLUX))
            got = float(pnc.xdot_taylort4(x, nu))
            assert abs(got/expected - 1) < 1e-12, (nu, x, got/expected - 1)


def test_A3_remaining_truncation_scales_as_x4():
    """The exact ratio -F/E' differs from TaylorT4 only at y^8 = x^4 (4PN): residual(2x)/residual(x) ~ 16."""
    nu = 0.2
    e = pnc.energy_coeffs(nu); f, fl = pnc.flux_coeffs(nu)
    def resid(x):
        ratio = -eng.flux_x(x, f, fl, nu) / eng.denergy_dx(x, e, nu)
        return abs(float(pnc.xdot_taylort4(x, nu)) / ratio - 1)
    r = resid(0.04) / resid(0.02)
    assert 12 < r < 20, r


# ------------------------------------------------------------------ B
def test_B1_spin_weighted_harmonics():
    th, ph = 0.9, 0.4
    c = np.cos(th)
    assert abs(pnc.swsh_m2(2, 2, th, ph) - sqrt(5/(64*pi))*(1 + c)**2*np.exp(2j*ph)) < 1e-14
    assert abs(pnc.swsh_m2(2, -2, th, ph) - sqrt(5/(64*pi))*(1 - c)**2*np.exp(-2j*ph)) < 1e-14
    xs, ws = np.polynomial.legendre.leggauss(60)             # int |Y|^2 dOmega = 1
    for (l, m) in pnc.MODES:
        val = sum(w*abs(pnc.swsh_m2(l, m, np.arccos(u), 0.0))**2 for u, w in zip(xs, ws))*2*pi
        assert abs(val - 1) < 1e-10, (l, m, val)


# ------------------------------------------------------------------ C
def test_C1_role1_vs_independent_integration():
    """Role 1 (RK45, rtol 1e-9) against DOP853 with rtol 1e-13 on the same output times."""
    d = role1(0.5)
    m, nu, _ = utl.mass_params(M1, M2)
    t = d["t"]
    ref = solve_ivp(pnc.taylort4_rhs, [t[0], t[-1]], [d["x_pn"][0], 0.0], t_eval=t, args=(nu,),
                    method="DOP853", rtol=1e-13, atol=1e-15)
    ex = np.max(np.abs(d["x_pn"] / ref.y[0] - 1))
    ep = np.max(np.abs(d["phi"] - ref.y[1]))
    print(f"   [C1] max rel err x = {ex:.2e}, max abs err phi = {ep:.2e} rad")
    assert ex < 1e-7 and ep < 1e-4


def test_C2_role1_ends_exactly_at_isco():
    d = role1(0.5)
    assert abs(d["x_pn"][-1] - 1/6) < 1e-12
    assert np.all(np.diff(d["t"]) > 0)


def test_C3_kinematics_radial_velocity_sign():
    """v from cinem_rec must match d|r1-r2|/dt (the orbit shrinks: negative radial velocity)."""
    d = role1(0.1)
    rel, vel = d["r1"] - d["r2"], d["v1"] - d["v2"]
    r = np.linalg.norm(rel, axis=1)
    rdot_an = np.sum(rel * vel, axis=1) / r
    rdot_fd = np.gradient(r, d["t"], edge_order=2)
    assert np.all(rdot_an < 0)
    assert np.max(np.abs(rdot_fd[2:-2] / rdot_an[2:-2] - 1)) < 1e-3


def test_C4_kernel_0PN_vs_closed_form_and_quadrupole():
    """Waveform kernel with ONLY the (2,2) mode at 0PN, on a circular orbit, against
    (i) the BFIS08 closed form and (ii) Einstein's quadrupole formula on the kinematics (checks the sign of h_x)."""
    nu, x0, iota = 0.2, 0.1, 1.0
    n, dt = 400, 0.5
    om = x0**1.5
    tt = dt * np.arange(n)
    psi = om * tt
    x = np.full(n, x0)
    # kernel with a single mode (2,2) at 0PN
    C = np.zeros((1, pnc.N_AMP), dtype=np.complex128); C[0, 0] = 1.0
    CL = np.zeros_like(C)
    mm = np.array([2], dtype=np.int64)
    Yp, Ym = pnc.angular_factors(np.array([2]), mm, iota, pi/2)
    hp, hc, fl = np.empty(n), np.empty(n), np.empty(n)
    eng.waveform_kernel(x, np.zeros(n), psi, np.full(n, om), C, CL, mm, Yp, Ym, nu, hp, hc, fl)
    hp_cf = -2*nu*x*(1 + np.cos(iota)**2)*np.cos(2*psi)
    hc_cf = -4*nu*x*np.cos(iota)*np.sin(2*psi)
    assert np.max(np.abs(hp - hp_cf)) < 1e-12 and np.max(np.abs(hc - hc_cf)) < 1e-12
    # Einstein quadrupole formula with the analytic circular orbit r = 1/x
    r = (1/x0) * np.stack([np.cos(psi), np.sin(psi), 0*psi], 1)
    v = (om/x0) * np.stack([-np.sin(psi), np.cos(psi), 0*psi], 1)
    a = -om**2 * r
    hp_q, hc_q = eng.h_quadrupole_from_kinematics(r, v, a, nu, iota, pi/2)
    assert np.max(np.abs(hp_q - hp)) < 1e-12 and np.max(np.abs(hc_q - hc)) < 1e-12


# ------------------------------------------------------------------ D
def test_D1_energy_balance():
    """For TaylorT4, eps_F and eps_h measure PN truncation (xdot_T4 is the expansion of -F/E', not equal to it)."""
    out = eng.compute_rol2(role1(0.5), eng.Rol2Config())
    x = out["x"]; ef = np.abs(out["eps_F"]); eh = np.abs(out["eps_h"])
    assert np.nanmax(ef[x < 0.10]) < 0.025                                 # 4PN truncation of the ratio (~1.8% at x=0.1)
    assert np.nanmax(eh[x < 0.10]) < 0.015                                 # h normalization verified to < 1.5%
    assert ef[-1] < 0.12 and eh[-1] < 0.08                                 # at the ISCO truncation dominates
    # exact bookkeeping identity: M(t0) - M(t) = Delta E_orb = E_rad_F / (1 - eps_F)
    dM = out["M_sys_Msun"][0] - out["M_sys_Msun"]
    assert abs(dM[-1] / out["E_rad_F_Msun"][-1] - 1.0 / (1.0 - out["eps_F"][-1])) < 1e-9


def test_D2_epsilon_h_detects_an_amplitude_error():
    """eps_h is the independent test: an amplitude scaled by k must give eps_h = 1 - k^2 (1 - eps_h,base)."""
    d = role1(0.5)
    cfg = eng.Rol2Config()
    base = eng.compute_rol2(d, cfg)
    orig = pnc.mode_table
    def scaled(*a, **k):
        l, m, C, CL = orig(*a, **k)
        return l, m, 1.05*C, 1.05*CL
    pnc.mode_table = scaled
    try:
        bad = eng.compute_rol2(d, cfg)
    finally:
        pnc.mode_table = orig
    i = len(base["t"])//4
    expected = 1 - 1.05**2*(1 - base["eps_h"][i])
    assert abs(bad["eps_h"][i] - expected) < 1e-3
    assert abs(bad["eps_h"][i]) > 0.08                  # a 5 % amplitude error does NOT go unnoticed


# ------------------------------------------------------------------ E
def test_E1_output_contract():
    out = eng.compute_rol2(role1(0.5), eng.Rol2Config(iota=0.7))
    t = out["t"]
    assert t[-1] == 0.0
    assert np.max(np.abs(np.diff(t) - 1/4096)) < 1e-15
    for k in ("h_plus", "h_cross", "f_gw"):
        assert np.all(np.isfinite(out[k])) and len(out[k]) == len(t)
    assert np.all(np.diff(out["f_gw"]) > 0)
    assert 19.9 < out["f_gw"][0] < 20.1 and 60 < out["f_gw"][-1] < 63        # 20 Hz -> ISCO (~62 Hz for 70.8 Msun)
    assert abs(out["h_plus"][0]) < 1e-3*np.abs(out["h_plus"]).max()          # taper at the start
    assert 1e-22 < np.abs(out["h_plus"]).max() < 5e-21                       # order of magnitude at 410 Mpc
    out2 = eng.compute_rol2(role1(0.5), eng.Rol2Config(iota=0.7, DL_Mpc=820.0))
    assert abs(np.abs(out2["h_plus"]).max()/np.abs(out["h_plus"]).max() - 0.5) < 1e-9   # h ∝ 1/D_L


def test_E2_role1_validation():
    good = role1(0.5)
    assert utl.validate_rol1(good)
    bad = dict(good); bad["phi"] = np.mod(good["phi"], 2*pi)
    for b, msg in ((bad, "monotonic"), (dict(good, x_pn=good["x_pn"][::-1]), "x_pn")):
        try:
            utl.validate_rol1(b); raise AssertionError("should have failed")
        except ValueError as e:
            assert msg in str(e)
    try:
        utl.validate_rol1({k: v for k, v in good.items() if k != "m2_Msun"}); raise AssertionError("should have failed")
    except ValueError as e:
        assert "m2_Msun" in str(e)


def test_E3_input_must_be_taylort4_for_its_masses():
    """If the declared masses do not match the x(t) that was integrated, Role 2 refuses the input."""
    wrong = dict(role1(0.5), m2_Msun=10.0)
    try:
        eng.compute_rol2(wrong, eng.Rol2Config()); raise AssertionError("should have failed")
    except ValueError as e:
        assert "TaylorT4" in str(e)


def test_E4_npz_round_trip():
    d = role1(0.5)
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "r1.npz")
        utl.save_rol1(p, d)
        r = utl.load_rol1(p)
    assert utl.validate_rol1(r)
    for k in ("t", "x_pn", "phi", "r1", "r2", "v1", "v2"):
        assert np.array_equal(r[k], d[k]), k
    assert isinstance(r["m1_Msun"], float) and r["integrator"] == "RK45" and r["approximant"] == "TaylorT4 3.5PN"


# ------------------------------------------------------------------ F
def _chirp_metrics(t, hp, hc, fa=25.0, fb=50.0, fref=40.0):
    """Metrics independent of the time alignment (iota=0: h+ + i hx is circular)."""
    dt = t[1] - t[0]
    s = hp + 1j*hc
    amp = np.abs(s)
    ph = np.unwrap(np.angle(s))
    f = np.abs(np.gradient(ph, dt))/(2*pi)
    core = (f > 0.8*fa) & (f < 1.2*fb)
    mono = np.maximum.accumulate(f[core])
    tc, phc, ac = t[core], ph[core], amp[core]
    ta, tb = np.interp([fa, fb], mono, tc)
    return dict(dt_ab=tb - ta, dphi_ab=abs(np.interp(tb, tc, phc) - np.interp(ta, tc, phc)),
                A_ref=np.interp(np.interp(fref, mono, tc), tc, ac))


def compare_with_reference(mine, ref, tol_dt=5e-3, tol_dphi=0.3, tol_amp=0.02):
    m, r = _chirp_metrics(*mine), _chirp_metrics(*ref)
    res = dict(dt_rel=m["dt_ab"]/r["dt_ab"] - 1, dphi_abs=m["dphi_ab"] - r["dphi_ab"], amp_rel=m["A_ref"]/r["A_ref"] - 1)
    ok = abs(res["dt_rel"]) < tol_dt and abs(res["dphi_abs"]) < tol_dphi and abs(res["amp_rel"]) < tol_amp
    return ok, res


def test_F0_metrics_selfcheck():
    out = eng.compute_rol2(role1(0.5), eng.Rol2Config(iota=0.0))
    mine = (out["t"], out["h_plus"], out["h_cross"])
    ok, res = compare_with_reference(mine, mine)
    assert ok and all(abs(v) < 1e-12 for v in res.values())


def test_F1_vs_pycbc():
    """Compares against PyCBC TaylorT4 (the same approximant as Role 1). PROVISIONAL thresholds: the amplitude
    order of the reference (-1 = highest available) must be checked on the first run with PyCBC installed."""
    try:
        from pycbc.waveform import get_td_waveform
    except Exception:
        raise SkipTest("PyCBC not installed")
    DL = 410.0
    d = role1(0.25)
    out = eng.compute_rol2(d, eng.Rol2Config(DL_Mpc=DL, iota=0.0))
    hp, hc = get_td_waveform(approximant="TaylorT4", mass1=M1, mass2=M2, f_lower=20.0, delta_t=1/4096.,
                             distance=DL, inclination=0.0, coa_phase=0.0, phase_order=7, amplitude_order=-1)
    ref = (np.arange(len(hp))/4096.0, np.asarray(hp), np.asarray(hc))
    ok, res = compare_with_reference((out["t"], out["h_plus"], out["h_cross"]), ref)
    print(f"   [PyCBC TaylorT4] dt_rel={res['dt_rel']:+.2e}  dphi={res['dphi_abs']:+.3f} rad  dA_rel={res['amp_rel']:+.2e}")
    assert ok, res


# ------------------------------------------------------------------ G
def test_G1_paraview_export_smoke():
    try:
        import pyevtk  # noqa
    except Exception:
        raise SkipTest("pyevtk not installed")
    import rol2_paraview as pv
    out = eng.compute_rol2(role1(0.5), eng.Rol2Config(iota=0.5))
    with tempfile.TemporaryDirectory() as d:
        w = pv.export_paraview(out, d, n_frames=30, n_wave_frames=6, wave_n=41, trail_points=300)
        for k in ("bodies_pvd", "wavefield_pvd", "trail_m1", "trail_m2", "csv"):
            assert os.path.exists(w[k]), k
        assert open(w["bodies_pvd"]).read().count("<DataSet") == 30
        assert len([f for f in os.listdir(os.path.join(d, "wavefield")) if f.endswith(".vti")]) == 6


# ------------------------------------------------------------------ H
def test_H1_end_to_end_npz_to_h_sim():
    import run_rol2
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "inspiral.npz")
        utl.save_rol1(p, role1(0.5))
        run_rol2.main(["--input", p, "--out", os.path.join(tmp, "out"), "--iota", "0.3"])
        z = np.load(os.path.join(tmp, "out", "h_sim.npz"))
        assert {"t", "h_plus", "h_cross", "f_gw", "meta_json"} <= set(z.files)
        assert float(z["rol1_dt"]) == 0.5 and "TaylorT4" in str(z["meta_json"])
        assert os.path.exists(os.path.join(tmp, "out", "energy_balance.npz"))


# ------------------------------------------------------------------ runner
if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    nfail = 0
    for name, fn in tests:
        try:
            fn(); print(f"PASS  {name}")
        except SkipTest as e:
            print(f"SKIP  {name}  ({e})")
        except Exception:
            nfail += 1; print(f"FAIL  {name}"); traceback.print_exc()
    print(f"\n{len(tests)-nfail}/{len(tests)} without failures (SKIP counts as no failure)")
    sys.exit(1 if nfail else 0)
