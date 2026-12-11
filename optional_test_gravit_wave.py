"""
optional_test_gravit_wave.py -- Optional validation of the whole pipeline (Stage 1 inspiral + IMR, Stage 2 waveform,
Numba integrator, Stage 3 plumbing).   Run:  python optional_test_gravit_wave.py   (or:  pytest -q optional_test_gravit_wave.py)

Everything uses the REAL Stage 1 (imr_engine.standard_binary_time_evolution / numba_binary_time_evolution); no mocks,
except test_K (Stage 3), which injects a synthetic signal through a stub of pycbc.catalog.Merger.

  A. Coefficients   : modes flux vs F(x) through 3PN; TaylorT4 polynomial vs the series of -F/E'(x) through 3.5PN
                      (exact algebraic identity) and the x^4 scaling of the remaining truncation error.
  B. Harmonics      : _{-2}Y_lm against closed forms and normalization.
  C. Stage 1 / conventions: ODE solution vs an independent high-accuracy integration; kinematics sign check;
                      kernel at 0PN vs closed form and vs the quadrupole formula on a circular orbit (h_x sign).
  D. Energy balance : eps_F, eps_h are PN-truncation diagnostics for TaylorT4 (not ~1e-7 as for TaylorT1).
  E. Contracts      : exact 4096 Hz grid, t = 0 at the envelope peak, no NaN, taper; Stage 1 validation; .npz round trip.
  F. PyCBC TaylorT4 : skipped if PyCBC is not installed (thresholds are PROVISIONAL: calibrate on the 1st run).
  G. ParaView       : generate_paraview.export_paraview smoke test on an h_sim.npz.
  H. End to end     : Stage 1 .npz  ->  run_gravitational_wave.main().
  I. Remnant / IMR  : remnant fits, merger bridge, exact phase integral, Stage 1 IMR contract.
  J. Numba          : coefficients vs scipy, shared physics core, numba == solve_ivp, event, errors, driver mode.
  K. Stage 3        : conditioning + matched filter on a synthetic injection (pycbc stubbed; NOT real GWOSC data).
  L. Benchmark      : smoke test of optional_std_vs_numba.py.
"""
import os, sys, tempfile, traceback, types
from math import pi, sqrt
from unittest import SkipTest
import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import theoretical_expressions as pnc
import utils as utl
import imr_engine as imr
import wave_engine as eng

M1, M2 = 39.2, 31.6
NUS = (0.08, 0.2, 0.25)
_CACHE = {}


def stage1(dt=0.5):
    """Real Stage 1 inspiral (cached): TaylorT4 3.5PN for GW150914-like masses from 20 Hz to the ISCO."""
    if ("insp", dt) not in _CACHE:
        _CACHE[("insp", dt)] = imr.standard_binary_time_evolution(0.0, 1e5, dt, 20.0, M1, M2, verbose=False)
    return _CACHE[("insp", dt)]


def stage1_imr(dt=0.5):
    """Stage 1 inspiral + merger + ringdown (cached)."""
    if ("imr", dt) not in _CACHE:
        _CACHE[("imr", dt)] = imr.extend_to_imr(stage1(dt))
    return _CACHE[("imr", dt)]


def stage2(dt=0.5, **cfg):
    return eng.compute_stage2(stage1_imr(dt), eng.Stage2Config(**cfg))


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
    """Stage 1 (RK45, rtol 1e-9) against DOP853 with rtol 1e-13 on the same output times."""
    d = stage1(0.5)
    m, nu, _ = utl.mass_params(M1, M2)
    t = d["t"]
    ref = solve_ivp(pnc.taylort4_rhs, [t[0], t[-1]], [d["x_pn"][0], 0.0], t_eval=t, args=(nu,),
                    method="DOP853", rtol=1e-13, atol=1e-15)
    ex = np.max(np.abs(d["x_pn"] / ref.y[0] - 1))
    ep = np.max(np.abs(d["phi"] - ref.y[1]))
    print(f"   [C1] max rel err x = {ex:.2e}, max abs err phi = {ep:.2e} rad")
    assert ex < 1e-7 and ep < 1e-4


def test_C2_role1_ends_exactly_at_isco():
    d = stage1(0.5)
    assert abs(d["x_pn"][-1] - 1/6) < 1e-12
    assert np.all(np.diff(d["t"]) > 0)


def test_C3_kinematics_radial_velocity_sign():
    """v from cinem_rec must match d|r1-r2|/dt (the orbit shrinks: negative radial velocity)."""
    d = stage1(0.1)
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
    out = eng.compute_stage2(stage1_imr(0.5), eng.Stage2Config())
    x = out["x"]; ef = np.abs(out["eps_F"]); eh = np.abs(out["eps_h"])
    assert np.nanmax(ef[x < 0.10]) < 0.025                                 # 4PN truncation of the ratio (~1.8% at x=0.1)
    assert np.nanmax(eh[x < 0.10]) < 0.015                                 # h normalization verified to < 1.5%
    assert ef[-1] < 0.12 and eh[-1] < 0.08                                 # at the ISCO truncation dominates
    # exact bookkeeping identity: M(t0) - M(t) = Delta E_orb = E_rad_F / (1 - eps_F)
    dM = out["M_sys_Msun"][0] - out["M_sys_Msun"]
    assert abs(dM[-1] / out["E_rad_F_Msun"][-1] - 1.0 / (1.0 - out["eps_F"][-1])) < 1e-9


def test_D2_epsilon_h_detects_an_amplitude_error():
    """eps_h is the independent test: an amplitude scaled by k must give eps_h = 1 - k^2 (1 - eps_h,base)."""
    cfg = eng.Stage2Config()
    d = stage1_imr(0.5)
    base = eng.compute_stage2(stage1_imr(0.5), cfg)
    orig = pnc.mode_table
    def scaled(*a, **k):
        l, m, C, CL = orig(*a, **k)
        return l, m, 1.05*C, 1.05*CL
    pnc.mode_table = scaled
    try:
        bad = eng.compute_stage2(stage1_imr(0.5), cfg)
    finally:
        pnc.mode_table = orig
    i = len(base["t_insp"])//4
    expected = 1 - 1.05**2*(1 - base["eps_h"][i])
    assert abs(bad["eps_h"][i] - expected) < 1e-3
    assert abs(bad["eps_h"][i]) > 0.08                  # a 5 % amplitude error does NOT go unnoticed


# ------------------------------------------------------------------ E
def test_E1_output_contract():
    out = stage2(0.5, iota=0.7)
    t = out["t"]
    assert t[0] < 0.0 < t[-1] and np.isclose(t, 0.0, atol=1e-12).any()          # t = 0 at the envelope peak
    assert np.max(np.abs(np.diff(t) - 1/4096)) < 1e-12
    for k in ("h_plus", "h_cross", "f_gw"):
        assert np.all(np.isfinite(out[k])) and len(out[k]) == len(t)
    assert np.all(np.diff(out["f_gw"]) >= -1e-9)                                  # non-decreasing (constant in the ringdown)
    assert 19.9 < out["f_gw"][0] < 20.1 and 250 < out["f_gw"][-1] < 255          # 20 Hz -> f_QNM (~252 Hz for 70.8 Msun)
    assert abs(out["h_plus"][0]) < 1e-3*np.abs(out["h_plus"]).max()              # taper at the start
    assert 1e-22 < np.abs(out["h_plus"]).max() < 5e-21                           # order of magnitude at 410 Mpc
    out2 = stage2(0.5, iota=0.7, DL_Mpc=820.0)
    assert abs(np.abs(out2["h_plus"]).max()/np.abs(out["h_plus"]).max() - 0.5) < 1e-9   # h ∝ 1/D_L


def test_E2_stage1_validation():
    good = stage1(0.5)
    assert utl.validate_stage1(good)
    bad = dict(good); bad["phi"] = np.mod(good["phi"], 2*pi)
    for b, msg in ((bad, "monotonic"), (dict(good, x_pn=good["x_pn"][::-1]), "x_pn")):
        try:
            utl.validate_stage1(b); raise AssertionError("should have failed")
        except ValueError as e:
            assert msg in str(e)
    try:
        utl.validate_stage1({k: v for k, v in good.items() if k != "m2_Msun"}); raise AssertionError("should have failed")
    except ValueError as e:
        assert "m2_Msun" in str(e)


def test_E3_input_must_be_taylort4_for_its_masses():
    """If the declared masses do not match the x(t) that was integrated, Stage 2 refuses the input."""
    wrong = dict(stage1_imr(0.5), m2_Msun=10.0)
    try:
        eng.compute_stage2(wrong, eng.Stage2Config()); raise AssertionError("should have failed")
    except ValueError as e:
        assert "TaylorT4" in str(e)


def test_E4_npz_round_trip():
    d = stage1_imr(0.5)
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "s1.npz")
        utl.save_stage1(p, d)
        r = utl.load_stage1(p)
    assert utl.validate_stage1(r)
    for k in ("t", "x_pn", "phi", "r1", "r2", "v1", "v2", "mr_t", "mr_f_gw", "mr_phi_gw", "mr_env", "mr_stage"):
        assert np.array_equal(r[k], d[k]), k
    for k in ("imr_t_isco", "imr_t_peak", "imr_t_end", "imr_f_isco", "remnant_a_f", "remnant_f_qnm"):
        assert float(r[k]) == float(d[k]), k
    assert isinstance(r["m1_Msun"], float) and r["integrator"] == "RK45" and r["approximant"] == "TaylorT4 3.5PN"


# ------------------------------------------------------------------ F
def _chirp_metrics(t, hp, hc, fa=25.0, fb=50.0, fref=40.0):
    """Metrics independent of the time alignment (iota=0: h+ + i hx is circular)."""
    dt = t[1] - t[0]
    s = hp + 1j*hc
    amp = np.abs(s)
    ph = np.unwrap(np.angle(s))
    f = np.abs(np.gradient(ph, dt))/(2*pi)
    core = (f > 0.8*fa) & (f < 1.2*fb) & (amp > 1e-3*amp.max())   # skip the zero-amplitude taper samples (undefined phase)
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
    out = eng.compute_stage2(stage1_imr(0.5), eng.Stage2Config(iota=0.0))
    mine = (out["t"], out["h_plus"], out["h_cross"])
    ok, res = compare_with_reference(mine, mine)
    assert ok and all(abs(v) < 1e-12 for v in res.values())


def test_F1_vs_pycbc():
    """Compares against PyCBC TaylorT4 (the same approximant as Stage 1). PROVISIONAL thresholds: the amplitude
    order of the reference (-1 = highest available) must be checked on the first run with PyCBC installed."""
    try:
        from pycbc.waveform import get_td_waveform
    except Exception:
        raise SkipTest("PyCBC not installed")
    DL = 410.0
    d = stage1(0.25)
    out = eng.compute_stage2(d, eng.Stage2Config(DL_Mpc=DL, iota=0.0))
    hp, hc = get_td_waveform(approximant="TaylorT4", mass1=M1, mass2=M2, f_lower=20.0, delta_t=1/4096.,
                             distance=DL, inclination=0.0, coa_phase=0.0, phase_order=7, amplitude_order=-1)
    ref = (np.arange(len(hp))/4096.0, np.asarray(hp), np.asarray(hc))
    ok, res = compare_with_reference((out["t"], out["h_plus"], out["h_cross"]), ref)
    print(f"   [PyCBC TaylorT4] dt_rel={res['dt_rel']:+.2e}  dphi={res['dphi_abs']:+.3f} rad  dA_rel={res['amp_rel']:+.2e}")
    assert ok, res


# ------------------------------------------------------------------ G
def test_G1_paraview_export_smoke():
    import generate_paraview as pv
    out = stage2(0.5, iota=0.5)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "h_sim.npz")
        utl.save_h_sim(p, out, out["meta"])
        pvd = pv.export_paraview(p, os.path.join(d, "pv"), n_frames=12)
        assert os.path.exists(pvd)
        assert open(pvd).read().count("<DataSet") == 12
        frames = [f for f in os.listdir(os.path.join(d, "pv", "frames_imr")) if f.endswith(".vtp")]
        assert len(frames) == 12
        assert "<VTKFile" in open(os.path.join(d, "pv", "frames_imr", sorted(frames)[0])).read()


# ------------------------------------------------------------------ H
def test_H1_end_to_end_npz_to_h_sim():
    import run_gravitational_wave as rgw
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "inspiral.npz")
        utl.save_stage1(p, stage1_imr(0.5))
        rgw.main(["--input", p, "--out", os.path.join(tmp, "out"), "--iota", "0.3"])
        z = np.load(os.path.join(tmp, "out", "h_sim.npz"))
        assert {"t", "h_plus", "h_cross", "f_gw", "meta_json"} <= set(z.files)
        assert float(z["stage1_dt"]) == 0.5 and "TaylorT4" in str(z["meta_json"])
        assert os.path.exists(os.path.join(tmp, "out", "energy_balance.npz"))
        utl.validate_h_sim(utl.load_h_sim(os.path.join(tmp, "out", "h_sim.npz")))


# ------------------------------------------------------------------ I
def test_I1_remnant_and_qnm_fits():
    rem = pnc.remnant_and_qnm_analytical(70.8, 0.25)
    assert abs(rem["a_f"] - 0.687) < 2e-3                                  # equal-mass non-spinning: a_f ~ 0.687
    assert 0.04 < rem["e_rad_frac"] < 0.06 and 240 < rem["f_qnm"] < 270
    om, Q = pnc.qnm_220_fit(0.0)                                           # Schwarzschild limit of the fits
    assert abs(om - 0.3737) < 0.01 and abs(Q - 2.100) < 0.05
    for bad in (0.0, 0.3):
        try:
            pnc.remnant_and_qnm_analytical(70.8, bad); raise AssertionError("should have failed")
        except ValueError:
            pass


def test_I2_merger_bridge_shape_and_exact_phase():
    f_isco, f_qnm, s0, T = 0.01, 0.06, 0.05, 50.0
    u = np.linspace(0, 1, 2001)
    f = imr.merger_frequency(u, f_isco, s0, f_qnm)
    assert abs(f[0] - f_isco) < 1e-15 and abs(f[-1] - f_qnm) < 1e-15 and np.all(np.diff(f) >= -1e-15)
    assert abs((f[1] - f[0]) / (u[1] - u[0]) - s0) < 1e-3 and abs((f[-1] - f[-2]) / (u[1] - u[0])) < 1e-3
    ph = imr.merger_phase(u, T, f_isco, s0, f_qnm)
    ph_num = 2*pi*T*np.concatenate([[0], np.cumsum(0.5*(f[1:] + f[:-1])*np.diff(u))])
    assert np.max(np.abs(ph - ph_num)) < 1e-6                              # closed form == numerical integral of f
    h = imr.hermite_basis_integral(u)
    hb = imr.hermite_basis(u)
    for H, hh in zip(h, hb):
        assert np.max(np.abs(H - np.concatenate([[0], np.cumsum(0.5*(hh[1:] + hh[:-1])*np.diff(u))]))) < 1e-6
    s_clip, clipped = imr.merger_start_slope(1e3, T, f_isco, f_qnm)         # huge slope must be clipped
    assert clipped and abs(s_clip - 2.5*(f_qnm - f_isco)) < 1e-15


def test_I3_stage1_imr_contract():
    d = stage1_imr(0.5)
    assert utl.validate_stage1(d)
    assert d["mr_t"][0] == d["t"][-1] and d["mr_stage"][0] == 0
    assert np.all(np.diff(d["mr_t"]) > 0) and np.all(np.diff(d["mr_phi_gw"]) > 0) and np.all(np.diff(d["mr_f_gw"]) >= -1e-12)
    assert abs(d["mr_phi_gw"][0] - 2*d["phi"][-1]) < 1e-12                  # GW phase = 2 x orbital phase at the anchor
    assert abs(d["mr_f_gw"][-1] - d["remnant_f_qnm_code"]) < 1e-12
    assert d["imr_t_isco"] < d["imr_t_peak"] < d["imr_t_end"]
    try:                                                                   # cannot extend twice
        imr.extend_to_imr(d); raise AssertionError("should have failed")
    except ValueError:
        pass
    short = imr.standard_binary_time_evolution(0.0, 200.0, 0.5, 20.0, M1, M2, verbose=False)   # ISCO not reached
    import warnings
    try:
        imr.extend_to_imr(short); raise AssertionError("should have failed")
    except ValueError as e:
        assert "ISCO" in str(e)


def test_I4_wave_engine_imr_properties():
    out = stage2(0.5)
    t, hp, hc = out["t"], out["h_plus"], out["h_cross"]
    assert np.isclose(t, 0.0, atol=1e-12).any()
    assert abs(np.argmax(out["amp22"]) - np.argmin(np.abs(t))) <= 1         # (2,2) envelope peaks at t = 0
    assert np.all(np.diff(out["stage"].astype(int)) >= 0)
    assert abs(out["meta"]["a_f"] - 0.68) < 0.02 and out["meta"]["is_imr"] == 1
    assert np.abs(hp[t > 0.5*out["meta"]["t_end_s"]]).max() < 1e-2*np.abs(hp).max()      # ringdown has decayed
    wf = eng.ImrWaveform(stage1_imr(0.5), eng.Stage2Config())
    c = eng.check_imr_continuity(wf)
    for k, v in c.items():
        assert v < 1e-3, (k, v)                                              # measured: all < 1e-4 (C1 junctions)
    a, b = wf.evaluate(np.array([-0.02, 0.0, 0.01])), wf.evaluate(np.array([-0.02, 0.0, 0.01]))
    assert np.array_equal(a["h_plus"], b["h_plus"])                          # evaluate() is a pure function of time


# ------------------------------------------------------------------ J
def test_J1_rk45_constants_match_scipy():
    from scipy.integrate import RK45
    for mine, ref in ((imr._RK_C, RK45.C), (imr._RK_A, RK45.A), (imr._RK_B, RK45.B), (imr._RK_E, RK45.E), (imr._RK_P, RK45.P)):
        assert np.array_equal(mine, ref)
    from scipy.integrate._ivp import rk
    assert (rk.SAFETY, rk.MIN_FACTOR, rk.MAX_FACTOR) == (imr._SAFETY, imr._MIN_FACTOR, imr._MAX_FACTOR)


def test_J2_shared_core_matches_wrapper():
    for nu in NUS:
        xs = np.linspace(0.02, 1/6, 50)
        arr = pnc.xdot_taylort4(xs, nu)
        for x, v in zip(xs, arr):
            assert abs(float(pnc.xdot_taylort4(x, nu)) / v - 1) < 1e-14 and abs(pnc._xdot_taylort4_core(float(x), nu) / v - 1) < 1e-14
    assert np.ndim(pnc.xdot_taylort4(np.float64(0.1), 0.25)) == 0              # scalar in -> scalar out
    for bad in (0.0, -0.1, np.array([0.1, -1.0])):
        try:
            pnc.xdot_taylort4(bad, 0.2); raise AssertionError("should have failed")
        except ValueError:
            pass


def _need_numba():
    if not utl.HAVE_NUMBA:
        raise SkipTest("numba not installed")


def test_J3_numba_equals_solve_ivp():
    _need_numba()
    for (m1, m2, f0, dt) in ((M1, M2, 20.0, 0.5), (36.0, 36.0, 25.0, 0.1), (60.0, 10.0, 20.0, 1.0)):
        a = imr.standard_binary_time_evolution(0.0, 1e5, dt, f0, m1, m2, verbose=False)
        b = imr.numba_binary_time_evolution(0.0, 1e5, dt, f0, m1, m2, verbose=False)
        assert len(a["t"]) == len(b["t"]) and b["integrator"] == "RK45-numba"
        assert np.max(np.abs(a["x_pn"]/b["x_pn"] - 1)) < 1e-10, (m1, m2)
        assert np.max(np.abs(a["phi"] - b["phi"])) < 1e-9
        assert abs(a["t"][-1] - b["t"][-1]) < 1e-9 and abs(b["x_pn"][-1] - 1/6) < 1e-12   # same ISCO event
        for k in ("r1", "r2", "v1", "v2"):
            assert np.allclose(a[k], b[k], rtol=1e-8, atol=1e-12)
    # the IMR extension and Stage 2 are fed identically by both integrators
    a, b = imr.extend_to_imr(stage1(0.5)), imr.extend_to_imr(imr.numba_binary_time_evolution(0, 1e5, 0.5, 20.0, M1, M2, verbose=False))
    assert abs(a["imr_t_peak"] - b["imr_t_peak"]) < 1e-8
    oa, ob = eng.compute_stage2(a, eng.Stage2Config()), eng.compute_stage2(b, eng.Stage2Config())
    assert np.max(np.abs(oa["h_plus"] - ob["h_plus"])) < 1e-6 * np.abs(oa["h_plus"]).max()


def test_J4_numba_handles_tf_before_isco_and_bad_input():
    _need_numba()
    import warnings
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        a = imr.standard_binary_time_evolution(0.0, 300.0, 0.5, 20.0, M1, M2, verbose=False)
        b = imr.numba_binary_time_evolution(0.0, 300.0, 0.5, 20.0, M1, M2, verbose=False)
    assert sum("ISCO was not reached" in str(x.message) for x in w) == 2
    assert len(a["t"]) == len(b["t"]) and abs(a["t"][-1] - b["t"][-1]) < 1e-12 and a["x_pn"][-1] < 1/6
    assert np.max(np.abs(a["x_pn"]/b["x_pn"] - 1)) < 1e-10
    try:
        imr.numba_binary_time_evolution(0.0, 1e5, 0.5, 200.0, M1, M2, verbose=False); raise AssertionError("should have failed")
    except ValueError as e:
        assert "ISCO" in str(e)


def test_J4b_buffer_growth_gives_identical_result():
    _need_numba()
    nu, x0, n_out = imr._inspiral_setup(0.0, 1e5, 0.5, 20.0, M1, M2)
    a = imr.integrate_inspiral_numba(0.0, 1e5, 0.5, nu, x0, n_out)
    b = imr.integrate_inspiral_numba(0.0, 1e5, 0.5, nu, x0, n_out, cap0=7)     # forces several doublings
    for u, v in zip(a[:3], b[:3]):
        assert np.array_equal(u, v)
    assert a[3] == b[3]


def test_J5_driver_mode_numba():
    import run_binary_time_evolution as bte
    _need_numba()
    d = bte.imr_binary_time_evolution(0.0, 1e5, 0.5, 20.0, M1, M2, mode="numba", verbose=False)
    assert d["integrator"] == "RK45-numba" and "mr_t" in d and utl.validate_stage1(d)
    try:
        bte.imr_binary_time_evolution(0.0, 1e5, 0.5, 20.0, M1, M2, mode="gpu"); raise AssertionError("should have failed")
    except ValueError:
        pass


# ------------------------------------------------------------------ K
def test_K1_stage3_synthetic_injection():
    """Stage 3 plumbing (PSD, whitening, bandpass, 2-polarization matched filter, template conditioning) on a synthetic
    injection. pycbc is replaced by a stub: this does NOT use real GWOSC data, it only checks the code path."""
    stub = types.ModuleType("pycbc"); cat = types.ModuleType("pycbc.catalog"); cat.Merger = object
    stub.catalog = cat
    saved = {k: sys.modules.get(k) for k in ("pycbc", "pycbc.catalog")}
    sys.modules.update({"pycbc": stub, "pycbc.catalog": cat})
    try:
        import matplotlib; matplotlib.use("Agg")
        import run_wavefront_validation as rwv
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    out = stage2(0.5, iota=0.0)
    dt = 1/4096.0
    n, t_m = 16*4096, 8.0
    rng = np.random.default_rng(1)
    noise = np.fft.irfft(np.fft.rfft(rng.normal(size=n)) / np.sqrt(1 + (20.0/np.maximum(np.fft.rfftfreq(n, dt), 1.0))**4), n)
    noise *= 2e-22 / noise.std()
    hp, hc = out["h_plus"], out["h_cross"]
    k0 = int(round(t_m/dt)) - int(np.argmin(np.abs(out["t"])))
    raw = noise.copy(); raw[k0:k0 + len(hp)] += 0.8*(np.cos(0.7)*hp + np.sin(0.7)*hc)   # arbitrary polarization/phase mix
    times = 1126259462.0 + np.arange(n)*dt - t_m + t_m
    gps, clean, fit = rwv.condition_and_fit_detector(raw, times, float(times[int(t_m/dt)]), dt, hp, hc, dt, True)
    assert fit["match"] > 0.5, fit["match"]                                  # >> the ~0.1 expected for pure noise
    assert abs(fit["dt_shift_ms"]) < 3.0 and np.isfinite(fit["sigma_res"])
    assert abs(np.std(clean[np.abs(gps - times[int(t_m/dt)]) > 1.0]) - 1.0) < 1e-6   # unit-sigma normalization
    # inter-detector delay estimator: shift a pulse by 7 ms
    tt = np.arange(-0.2, 0.2, dt); p = np.exp(-(tt/0.004)**2) * np.sin(2*pi*150*tt)
    d_ms, *_ = utl.measure_cross_correlation_delay(tt, p, tt, np.interp(tt - 0.007, tt, p, left=0, right=0), dt, window_s=0.05)
    assert abs(abs(d_ms) - 7.0) < 0.5


# ------------------------------------------------------------------ L
def test_L1_benchmark_smoke():
    _need_numba()
    import optional_std_vs_numba as bench
    with tempfile.TemporaryDirectory() as tmp:
        res = bench.main(["--n-sims", "3", "--out", tmp, "--dt", "0.5", "--no-cold-start", "--waveform-checks", "1"])
        for f in ("std_vs_numba.png", "std_vs_numba.csv", "std_vs_numba_summary.json"):
            assert os.path.exists(os.path.join(tmp, f)), f
    assert res["n_sims"] == 3 and res["max_rel_dx"] < 1e-9 and res["speedup_integration_median"] > 1.0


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
