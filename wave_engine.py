"""
wave_engine.py -- Stage 2 engine: complete Inspiral-Merger-Ringdown (IMR) waveform h+(t), hx(t) and the inspiral
energy balance, from the Stage 1 output (run_binary_time_evolution.py).

Pipeline
    inspiral  (t <= t_ISCO) : sum of the post-Newtonian modes h_lm (TaylorT4 3.5PN phasing, 3PN amplitudes) evaluated
                              on x(t), phi(t) of Stage 1 with the Numba kernel `waveform_kernel`.
    merger    (t_ISCO < t <= t_peak) : the (2,2) mode follows Stage 1's phenomenological bridge (imr_engine):
                              cubic-Hermite GW frequency f_isco -> f_qnm and envelope A ~ f^(2/3).
    ringdown  (t > t_peak)  : damped Kerr (2,2,0) quasinormal mode, f_qnm and tau_rd from the remnant fits.
Nothing is ever evaluated with the PN formulas beyond the ISCO (they diverge); the PN state AT the ISCO is only
used to anchor the continuation.

Smoothness (verified numerically by `check_imr_continuity`)
    ISCO : (2,2) amplitude C1, GW phase C1 and GW frequency C1.  Stage 1's bridge is C1 with respect to the orbital
           frequency x^(3/2)/pi, whereas the waveform's (2,2) mode also carries the tail phase and the imaginary part of
           H_22. The small mismatch (value, slope) is removed with a correction (d0 + d1 u)(1 - u)^2 that vanishes, with
           zero slope, at the end of the bridge, and the amplitude slope with b*tau*(1 - u)^2.
    peak : Stage 1's envelope has a corner (slope 0 on the merger side, -env/tau on the ringdown side). The ringdown
           envelope is  A_peak e^{-s/tau} [1 + (s/tau) e^{-s/(frac tau)}]: slope 0 at s = 0 (C1) and exactly the
           QNM exponential for s >> tau. Frequency and phase are C1 (frequency 0-slope at the end of the bridge).
    Subdominant modes (l,m) != (2,2): no model exists after the ISCO. Their slowly varying complex amplitude is
           continued with (c0 + beta*tau)(1 - tau/T)^3 (phase-locked to the (2,2) phase) and is therefore C1 at the ISCO
           and zero (C2) at the end of the merger bridge.

Time convention (changed with respect to the inspiral-only engine)
    t = 0 is the PEAK of the (2,2) envelope (end of the merger bridge = start of the ringdown); the ISCO is at
    t_isco_s < 0 (stored in the metadata). The output grid is the lattice t = k/fs, k integer, so t = 0 is a sample and
    dt = 1/fs exactly. Energy-balance arrays live on the inspiral part of the same axis (`t_insp`).

Units: G = c = m = 1 inside (m = m1 + m2, the INITIAL total mass, the same one used by Stage 1 for the code time and for
the QNM frequency/damping time); utils.to_physical() converts to SI. phi_c is the (2,2) GW phase / 2 at t = 0.

Main interface (names used by run_gravitational_wave.py, unchanged): Stage2Config, compute_stage2(stage1, cfg) -> dict,
HAVE_NUMBA. New: ImrWaveform (evaluate the waveform at ANY times), plot_diagnostics, check_imr_continuity.
Removed: resample_inspiral (internal; the IMR grid is now built by ImrWaveform.time_grid).

Contract with the rest of the repository
    utils.load_stage1 / validate_stage1            : Stage 1 .npz (inspiral + optional mr_*, imr_*, remnant_* block)
    utils.save_h_sim(path, out, out["meta"])   : t, h_plus, h_cross, f_gw (full IMR) + numeric metadata
    utils.save_energy_balance(path, out)       : needs out["t_insp"] and the inspiral-grid balance arrays
    run_wavefront_validation.py (utils.load_h_sim)            : reads t, h_plus, h_cross and the scalars is_imr (must be non-zero so
                                                 Stage 3 does NOT append its own merger), f_isco [Hz], f_qnm [Hz],
                                                 tau_rd [s]
"""
from dataclasses import dataclass
from math import pi
import warnings
import numpy as np
from scipy.interpolate import CubicSpline

try:
    from numba import njit, prange
    HAVE_NUMBA = True
except ImportError:                       # fallback: pure Python
    HAVE_NUMBA = False
    def njit(*a, **k):
        if len(a) == 1 and callable(a[0]) and not k:
            return a[0]
        return lambda f: f
    prange = range

import theoretical_expressions as pnc
import imr_engine as imr
import utils as utl

# Fixed truncation orders, in half-PN units (6 = 3PN, 7 = 3.5PN). Stored in the metadata for Stage 3.
PN_ORDER_FLUX = 7
PN_ORDER_ENERGY = 6
PN_ORDER_AMP = 6

STAGE_INSPIRAL, STAGE_MERGER, STAGE_RINGDOWN = imr.STAGE_INSPIRAL, imr.STAGE_MERGER, imr.STAGE_RINGDOWN


# =============================================================================
# Numba kernels (inspiral only; unchanged)
# =============================================================================
@njit(cache=True)
def energy_x(x, e, nu):
    """E(x)/(m c^2) = -(nu x/2) sum_n e[n] x^n   (e: see theoretical_expressions.energy_coeffs)."""
    s = 0.0
    for n in range(e.shape[0] - 1, -1, -1):
        s = s * x + e[n]
    return -0.5 * nu * x * s


@njit(cache=True)
def denergy_dx(x, e, nu):
    """dE/dx in units of m c^2."""
    s = 0.0
    for n in range(e.shape[0] - 1, -1, -1):
        s = s * x + (n + 1) * e[n]
    return -0.5 * nu * s


@njit(cache=True)
def flux_x(x, f, fl, nu):
    """F(x) in units of c^5/G:  (32/5) nu^2 x^5 sum_k (f[k] + fl[k] ln(16x)) sqrt(x)^k."""
    y = np.sqrt(x)
    L = np.log(16.0 * x)
    s = 0.0
    for k in range(f.shape[0] - 1, -1, -1):
        s = s * y + f[k] + L * fl[k]
    return 6.4 * nu * nu * x**5 * s


@njit(cache=True, parallel=True)
def waveform_kernel(x, xdot, psi, psidot, C, CL, mm, Yp, Ym, nu, hp, hc, flux_h):
    """Sum of the h_lm modes and energy flux radiated by the modes.

    Inputs (all float64 except C, CL, Yp, Ym complex128 and mm int64):
        x, xdot, psi, psidot : (N,)    x(t), dx/dt, phase psi(t) and dpsi/dt   [code units]
        C, CL                : (NM,K)  coefficients of y^k and of y^k*ln(16x) in H_lm (with prefactor)
        mm                   : (NM,)   m of each mode (m > 0)
        Yp, Ym               : (NM,)   angular factors (theoretical_expressions.angular_factors)
    Outputs (filled in place; R = 1, m = 1):
        hp, hc  : (N,)  h+ and hx  (multiply by G m/(c^2 D_L) to get the strain)
        flux_h  : (N,)  dE/dt = (R^2/16 pi) sum_{lm} |dh_lm/dt|^2  (both signs of m)
    h_lm = 2 nu x sqrt(16 pi/5) H_lm(x) e^{-i m psi};  dh_lm/dt = (A' xdot - i m psidot A) e^{-i m psi}.
    """
    n = x.shape[0]
    NM = C.shape[0]
    NK = C.shape[1]
    pref = 2.0 * nu * np.sqrt(16.0 * np.pi / 5.0)
    for i in prange(n):
        xi = x[i]
        y = np.sqrt(xi)
        L = np.log(16.0 * xi)
        X = 0.0 + 0.0j
        fsum = 0.0
        for j in range(NM):
            H = 0.0 + 0.0j
            dH = 0.0 + 0.0j
            for k in range(NK):
                c0 = C[j, k]
                c1 = CL[j, k]
                if c0 == 0.0 and c1 == 0.0:
                    continue
                ck = c0 + L * c1
                H += ck * y**k
                dH += (0.5 * k * ck + c1) * y**(k - 2)
            A = pref * xi * H
            Ap = pref * (H + xi * dH)
            ph = np.exp(-1j * mm[j] * psi[i])
            hlm = A * ph
            X += hlm * Yp[j] + np.conj(hlm) * Ym[j]
            hd = (Ap * xdot[i] - 1j * mm[j] * psidot[i] * A) * ph
            fsum += hd.real * hd.real + hd.imag * hd.imag
        hp[i] = X.real
        hc[i] = -X.imag
        flux_h[i] = 2.0 * fsum / (16.0 * np.pi)


@njit(cache=True)
def cumint4(y, dt):
    """4th-order cumulative integral (Lagrange cubic per interval, uniform grid), 0 at the first sample.
    Global error O(dt^4) (the trapezoid rule, O(dt^2), gave ~1e-5 in eps_F at 4096 Hz)."""
    n = y.shape[0]
    out = np.zeros(n)
    for i in range(n - 1):
        if n < 4:
            seg = 12.0 * (y[i] + y[i + 1])
        elif i == 0:
            seg = 9.0 * y[0] + 19.0 * y[1] - 5.0 * y[2] + y[3]
        elif i == n - 2:
            seg = y[n - 4] - 5.0 * y[n - 3] + 19.0 * y[n - 2] + 9.0 * y[n - 1]
        else:
            seg = -y[i - 1] + 13.0 * y[i] + 13.0 * y[i + 1] - y[i + 2]
        out[i + 1] = out[i] + dt * seg / 24.0
    return out


@njit(cache=True)
def energy_flux_arrays(x, e, f, fl, nu):
    """E(x) and F(x) evaluated on an array of x."""
    n = x.shape[0]
    E = np.empty(n)
    F = np.empty(n)
    for i in range(n):
        E[i] = energy_x(x[i], e, nu)
        F[i] = flux_x(x[i], f, fl, nu)
    return E, F


# =============================================================================
# Configuration and small utilities (Python)
# =============================================================================
@dataclass
class Stage2Config:
    DL_Mpc: float = 410.0            # fiducial luminosity distance [Mpc]
    iota: float = 0.0                # inclination [rad]
    phi_c: float = 0.0               # half of the (2,2) GW phase at t = 0 (the peak) [rad]
    phi_obs: float = pi / 2          # observer azimuth (BFIS08 convention: pi/2)
    fs: float = 4096.0               # output sampling rate [Hz]
    include_tail: bool = True        # psi includes the tail logarithm (False -> psi = phi)
    x0_tail: float = None            # x0 of the logarithm; None -> x at the ISCO (only sets the time origin)
    taper_start_s: float = 0.10      # raised-cosine ramp at the beginning of the inspiral
    taper_end_s: float = 0.0         # ramp at the END of the ringdown (0 = none: it already decays to ~e^-15)
    ringdown_smooth_frac: float = 0.5  # rounding time of the envelope peak, in units of tau_rd


def _tail_g_gp(x, nu, x0):
    """g(x) = 3 x^{3/2} (1 - nu x/2) ln(x/x0)  and  g'(x) (psi = phi - g)."""
    x = np.asarray(x, dtype=float)
    lx = np.log(x / x0)
    g = 3.0 * x**1.5 * (1.0 - 0.5 * nu * x) * lx
    gp = 3.0 * ((1.5 * np.sqrt(x) - 1.25 * nu * x**1.5) * lx + np.sqrt(x) * (1.0 - 0.5 * nu * x))
    return g, gp


def tail_phase(x, xdot, phi, phidot, nu, x0):
    """psi = phi - 3 x^{3/2} (1 - nu x/2) ln(x/x0)   (BFIS08 Eq. 8.8) and its time derivative.
    Changing x0 is equivalent to a time shift: delta psi ∝ omega."""
    g, gp = _tail_g_gp(x, nu, x0)
    return phi - g, phidot - gp * xdot


def series_and_deriv(c, cl, x):
    """H(x) = sum_k (c[k] + cl[k] ln 16x) sqrt(x)^k and dH/dx for one mode (NumPy, any array of x).
    Same series as the kernel; used for the state at the ISCO and for the instantaneous frequency."""
    x = np.atleast_1d(np.asarray(x, dtype=float))
    y = np.sqrt(x)
    L = np.log(16.0 * x)
    k = np.arange(len(c), dtype=float)
    ck = c[None, :] + L[:, None] * cl[None, :]
    H = np.sum(ck * y[:, None] ** k[None, :], axis=1)
    dH = np.sum((0.5 * k[None, :] * ck + cl[None, :]) * y[:, None] ** (k[None, :] - 2.0), axis=1)
    return H, dH


def apply_taper(h, fs, t_start_s, t_end_s):
    """Asymmetric Tukey window (raised cosine) at both ends."""
    w = np.ones_like(h)
    n0, n1 = int(round(t_start_s * fs)), int(round(t_end_s * fs))
    if n0 > 1:
        w[:n0] = 0.5 * (1 - np.cos(np.pi * np.arange(n0) / n0))
    if n1 > 1:
        w[-n1:] = 0.5 * (1 + np.cos(np.pi * np.arange(1, n1 + 1) / n1))
    return h * w


def check_taylort4_consistency(stage1, nu, rtol=1e-3):
    """Checks that the input really is a TaylorT4 3.5PN solution for the masses it declares:
    the numerical derivatives of x(t) and phi(t) must match dx/dt = xdot_taylort4(x) and dphi/dt = x^(3/2).
    The first/last two samples are skipped (one-sided derivatives, possibly uneven last spacing)."""
    t = np.asarray(stage1["t"], float)
    x = np.asarray(stage1["x_pn"], float)
    phi = np.asarray(stage1["phi"], float)
    xd_num = np.gradient(x, t, edge_order=2)[2:-2]
    pd_num = np.gradient(phi, t, edge_order=2)[2:-2]
    err_x = np.max(np.abs(xd_num / pnc.xdot_taylort4(x, nu)[2:-2] - 1.0))
    err_p = np.max(np.abs(pd_num / x[2:-2]**1.5 - 1.0))
    if err_x > rtol or err_p > rtol:
        raise ValueError(
            "Stage 1 input is not a TaylorT4 3.5PN solution for these masses "
            f"(max relative error in dx/dt: {err_x:.2e}, in dphi/dt: {err_p:.2e}, tolerance {rtol:g})")


# =============================================================================
# Stage 1 merger-ringdown block: presence, scalars and consistency with imr_engine
# =============================================================================
_IMR_SCALAR_KEYS = ("imr_t_isco", "imr_t_peak", "imr_t_end", "imr_t_merger", "imr_f_isco", "imr_slope_u",
                    "imr_n_tau_ringdown", "remnant_f_qnm_code", "remnant_tau_rd_code", "remnant_f_qnm",
                    "remnant_tau_rd", "remnant_M_f_det_msun", "remnant_a_f", "remnant_e_rad_frac")


def ensure_imr_block(stage1):
    """Returns `stage1` if it already holds the merger-ringdown block (mr_*, imr_*, remnant_*); otherwise (file written
    with --no-imr) builds it with imr_engine.extend_to_imr using its default parameters, and warns."""
    if "mr_t" in stage1:
        return stage1
    warnings.warn("The Stage 1 file has no merger-ringdown block (--no-imr): building it with the imr_engine "
                  "defaults (t_merger = 50, n_tau_ringdown = 15).")
    return imr.extend_to_imr(stage1)


def imr_scalars(stage1):
    """Scalars of the Stage 1 merger-ringdown block, as Python floats (code units unless stated)."""
    missing = [k for k in _IMR_SCALAR_KEYS if k not in stage1]
    if missing:
        raise ValueError("Stage 1 merger-ringdown block is incomplete, missing: " + ", ".join(missing))
    g = lambda k: float(np.asarray(stage1[k]))
    return dict(t_isco=g("imr_t_isco"), t_peak=g("imr_t_peak"), t_end=g("imr_t_end"), T=g("imr_t_merger"),
                f_isco=g("imr_f_isco"), s0=g("imr_slope_u"), n_tau=g("imr_n_tau_ringdown"),
                f_qnm=g("remnant_f_qnm_code"), tau_rd=g("remnant_tau_rd_code"),
                f_qnm_hz=g("remnant_f_qnm"), tau_rd_s=g("remnant_tau_rd"),
                M_f=g("remnant_M_f_det_msun"), a_f=g("remnant_a_f"), e_rad_frac=g("remnant_e_rad_frac"),
                clipped=int(np.asarray(stage1.get("imr_slope_clipped", 0))))


def check_imr_block(stage1, P, rtol=1e-7):
    """The imr_engine functions reused here must reproduce the mr_* arrays written by Stage 1 (otherwise the two
    files come from different versions of the model). Raises ValueError with the largest discrepancy."""
    t = np.asarray(stage1["mr_t"], float)
    f = np.asarray(stage1["mr_f_gw"], float)
    ph = np.asarray(stage1["mr_phi_gw"], float)
    env = np.asarray(stage1["mr_env"], float)
    st = np.asarray(stage1["mr_stage"]).astype(int)
    T, f_isco, s0, f_qnm, tau = P["T"], P["f_isco"], P["s0"], P["f_qnm"], P["tau_rd"]
    ph_isco = 2.0 * float(np.asarray(stage1["phi"])[-1])
    ph_peak = ph_isco + float(imr.merger_phase(1.0, T, f_isco, s0, f_qnm))
    env_peak = float(imr.merger_envelope(f_qnm, f_isco))
    mer, rd = st == STAGE_MERGER, st == STAGE_RINGDOWN
    u = (t[mer] - P["t_isco"]) / T
    s = t[rd] - (P["t_isco"] + T)
    f_m = imr.merger_frequency(u, f_isco, s0, f_qnm)
    errs = {
        "mr_f_gw (merger)": np.max(np.abs(f_m - f[mer])) / f_qnm,
        "mr_phi_gw (merger)": np.max(np.abs(ph_isco + imr.merger_phase(u, T, f_isco, s0, f_qnm) - ph[mer])) / max(1.0, ph_peak),
        "mr_env (merger)": np.max(np.abs(imr.merger_envelope(f_m, f_isco) - env[mer])) / env_peak,
        "mr_f_gw (ringdown)": np.max(np.abs(f[rd] - f_qnm)) / f_qnm,
        "mr_phi_gw (ringdown)": np.max(np.abs(ph_peak + imr.ringdown_phase(s, f_qnm) - ph[rd])) / max(1.0, ph[rd][-1]),
        "mr_env (ringdown)": np.max(np.abs(imr.ringdown_envelope(s, env_peak, tau) - env[rd])) / env_peak,
    }
    bad = {k: v for k, v in errs.items() if not v <= rtol}
    if bad:
        raise ValueError("The merger-ringdown arrays of the Stage 1 file do not match imr_engine's functions: "
                         + ", ".join(f"{k}: {v:.2e}" for k, v in bad.items()))
    return errs


# =============================================================================
# The IMR waveform
# =============================================================================
class ImrWaveform:
    """Complete IMR waveform that can be evaluated at ANY time with `evaluate`.

    Everything is a pure function of time: x(t), phi(t) come from cubic splines of the Stage 1 inspiral (t <= t_ISCO) and
    the merger/ringdown are the closed-form stages of imr_engine plus the smoothing corrections described in the module
    docstring. Attributes of interest: s (seconds per code unit), t_isco, t_peak, t_end (code time), T (merger
    duration), J (state at the ISCO and correction coefficients), dpsi (constant added to psi so that the (2,2) GW
    phase at the peak is 2 phi_c)."""

    def __init__(self, stage1, cfg):
        self.cfg = cfg
        stage1 = ensure_imr_block(stage1)
        self.stage1 = stage1
        self.m1, self.m2 = float(stage1["m1_Msun"]), float(stage1["m2_Msun"])
        self.m, self.nu, self.delta = utl.mass_params(self.m1, self.m2)
        self.phys = utl.to_physical(self.m, cfg.DL_Mpc)
        self.s = self.phys["s_per_code"]
        check_taylort4_consistency(stage1, self.nu)

        self.P = imr_scalars(stage1)
        self.consistency = check_imr_block(stage1, self.P)

        t = np.asarray(stage1["t"], float)
        x = np.asarray(stage1["x_pn"], float)
        phi = np.asarray(stage1["phi"], float)
        if abs(x[-1] - pnc.X_ISCO) > 1e-6:
            raise ValueError(f"The inspiral does not end at the ISCO (x_final = {x[-1]:.6f}): cannot build the IMR waveform")
        self.t0, self.t_isco = float(t[0]), float(t[-1])
        if abs(self.t_isco - self.P["t_isco"]) > 1e-9 * max(1.0, abs(self.t_isco)):
            raise ValueError("imr_t_isco does not match the last inspiral sample")
        self.T = self.P["T"]
        self.t_peak = self.t_isco + self.T
        self.t_end = self.P["t_end"]
        self.x_isco, self.phi_isco = float(x[-1]), float(phi[-1])
        self.sx, self.sp = CubicSpline(t, x), CubicSpline(t, phi)
        self.x0_tail = cfg.x0_tail if cfg.x0_tail is not None else self.x_isco

        self.tables = pnc.mode_table(self.nu, self.delta)
        self.e = pnc.energy_coeffs(self.nu)
        self.f, self.fl = pnc.flux_coeffs(self.nu)
        ell, mm, _, _ = self.tables
        self.Yp, self.Ym = pnc.angular_factors(ell, mm, cfg.iota, cfg.phi_obs)
        self.j22 = int(np.where((ell == 2) & (mm == 2))[0][0])
        self._build_junction()

    # ------------------------------------------------------------------ ISCO state and correction coefficients
    def _build_junction(self):
        nu, T, P, xi = self.nu, self.T, self.P, self.x_isco
        ell, mm, C, CL = self.tables
        j22, x0, tail = self.j22, self.x0_tail, self.cfg.include_tail
        pref = 2.0 * nu * np.sqrt(16.0 * np.pi / 5.0)

        def slog(x):          # d ln S/dx, S = pref x H22 (slowly varying complex amplitude of the (2,2) mode)
            H, dH = series_and_deriv(C[j22], CL[j22], x)
            return 1.0 / x + dH[0] / H[0]

        def theta_rate(x):    # dTheta/dt of the (2,2) mode, Theta = 2 psi - arg(S)   [rad per code time]
            xd = float(pnc.xdot_taylort4(x, nu))
            om = x**1.5
            if tail:
                om = om - float(_tail_g_gp(x, nu, x0)[1]) * xd
            return 2.0 * om - (slog(x) * xd).imag

        xd_i = float(pnc.xdot_taylort4(xi, nu))
        H, _ = series_and_deriv(C[j22], CL[j22], xi)
        S = pref * xi * H[0]
        a_i, alpha_i = abs(S), float(np.angle(S))
        Sl = slog(xi)
        adot_over_a = float((Sl * xd_i).real)
        th_dot = theta_rate(xi)
        h = 2e-4                                       # 4th-order central difference of an analytic function of x
        dth_dx = (-theta_rate(xi + 2 * h) + 8 * theta_rate(xi + h) - 8 * theta_rate(xi - h) + theta_rate(xi - 2 * h)) / (12 * h)
        th_ddot = dth_dx * xd_i
        f_insp, fdot_insp = th_dot / (2 * pi), th_ddot / (2 * pi)      # cycles per code time, per code time^2

        # frequency correction d(u) = (d0 + d1 u)(1-u)^2 on top of Stage 1's bridge: matches f and f' at the ISCO,
        # and vanishes with zero slope at u = 1 (so the junction with the ringdown is untouched)
        d0 = f_insp - P["f_isco"]
        d1 = 2.0 * d0 + T * fdot_insp - P["s0"]
        dphase_m = float(imr.merger_phase(1.0, T, P["f_isco"], P["s0"], P["f_qnm"])) + 2 * pi * T * (d0 / 3.0 + d1 / 12.0)
        theta_isco = 2.0 * self.cfg.phi_c - dphase_m                    # => Theta(peak) = 2 phi_c
        psi0_isco = self.phi_isco - (float(_tail_g_gp(xi, nu, x0)[0]) if tail else 0.0)
        self.dpsi = 0.5 * (theta_isco + alpha_i) - psi0_isco

        # amplitude: A = a_isco [env(f_bridge) + b T u (1-u)^2] matches a and a' at the ISCO
        denv0 = (2.0 / 3.0) * (P["s0"] / T) / P["f_isco"]
        b = adot_over_a - denv0

        # subdominant modes: slowly varying complex amplitude c = A e^{-i (m/2) alpha} and its time derivative
        nm = len(ell)
        c0 = np.zeros(nm, dtype=complex)
        c1 = np.zeros(nm, dtype=complex)
        for j in range(nm):
            if j == j22:
                continue
            Hj, dHj = series_and_deriv(C[j], CL[j], xi)
            A, Ap = pref * xi * Hj[0], pref * (Hj[0] + xi * dHj[0])
            ph = np.exp(-0.5j * mm[j] * alpha_i)
            c0[j] = A * ph
            c1[j] = (Ap - 0.5j * mm[j] * Sl.imag * A) * ph * xd_i

        env_peak = float(imr.merger_envelope(P["f_qnm"], P["f_isco"]))
        self.J = dict(a_isco=a_i, alpha_isco=alpha_i, adot_over_a=adot_over_a, f_insp=f_insp, fdot_insp=fdot_insp,
                      d0=d0, d1=d1, b=b, theta_isco=theta_isco, theta_peak=2.0 * self.cfg.phi_c,
                      a_peak=a_i * env_peak, tau_smooth=self.cfg.ringdown_smooth_frac * P["tau_rd"],
                      c0=c0, c1=c1, pref=pref, xdot_isco=xd_i)

    # ------------------------------------------------------------------ merger + ringdown (code time d since the ISCO)
    def _evaluate_imr(self, d):
        P, J, T = self.P, self.J, self.T
        f_isco, s0, f_qnm, tau = P["f_isco"], P["s0"], P["f_qnm"], P["tau_rd"]
        d = np.asarray(d, dtype=float)
        u = np.clip(d / T, 0.0, 1.0)
        merger = d <= T
        # merger
        f_b = imr.merger_frequency(u, f_isco, s0, f_qnm)
        d0, d1 = J["d0"], J["d1"]
        corr_f = (d0 + d1 * u) * (1.0 - u) ** 2
        corr_ph = 2 * pi * T * (d0 * u + (d1 - 2 * d0) * u**2 / 2 + (d0 - 2 * d1) * u**3 / 3 + d1 * u**4 / 4)
        theta_m = J["theta_isco"] + imr.merger_phase(u, T, f_isco, s0, f_qnm) + corr_ph
        a_m = J["a_isco"] * (imr.merger_envelope(f_b, f_isco) + J["b"] * T * u * (1.0 - u) ** 2)
        # ringdown (damped (2,2,0) QNM, peak rounded with slope 0)
        s = np.maximum(d - T, 0.0)
        theta_r = J["theta_peak"] + imr.ringdown_phase(s, f_qnm)
        a_r = imr.ringdown_envelope(s, J["a_peak"], tau) * (1.0 + (s / tau) * np.exp(-s / J["tau_smooth"]))
        theta = np.where(merger, theta_m, theta_r)
        a = np.where(merger, a_m, a_r)
        f_cyc = np.where(merger, f_b + corr_f, f_qnm)
        # polarizations
        ell, mm, _, _ = self.tables
        X = a * np.exp(-1j * theta) * self.Yp[self.j22] + a * np.exp(1j * theta) * self.Ym[self.j22]
        w = (1.0 - u) ** 3                                           # fade-out window of the subdominant modes
        for j in range(len(ell)):
            if j == self.j22 or (J["c0"][j] == 0 and J["c1"][j] == 0):
                continue
            beta = J["c1"][j] + 3.0 * J["c0"][j] / T
            hj = (J["c0"][j] + beta * (u * T)) * w * np.exp(-0.5j * mm[j] * theta)
            X = X + hj * self.Yp[j] + np.conj(hj) * self.Ym[j]
        return X, a, theta, f_cyc

    # ------------------------------------------------------------------ public evaluation
    def evaluate(self, t_s):
        """Evaluates the waveform at times `t_s` [s, relative to the peak]. Returns a dict with (code units, R = 1, NOT
        scaled to D_L and NOT tapered): h_plus, h_cross, f_cyc (GW frequency of the (2,2) mode, cycles per code time),
        amp22 (|h22|), phase22 (Theta), stage (0/1/2), insp (bool mask) and, for the inspiral samples only (in the
        order of `insp`): x, xdot, phi, psi, flux_h."""
        t_s = np.atleast_1d(np.asarray(t_s, dtype=float))
        d = t_s / self.s + self.T                         # code time elapsed since the ISCO
        insp = d <= 0.0
        n = t_s.size
        hp, hc = np.empty(n), np.empty(n)
        f_cyc, a22, th = np.empty(n), np.empty(n), np.empty(n)
        stage = np.empty(n, dtype=np.int8)
        ins = {}
        if np.any(insp):
            tc = self.t_isco + d[insp]
            if tc.min() < self.t0 - 1e-6:
                raise ValueError("Requested times earlier than the start of the Stage 1 inspiral")
            nu = self.nu
            x = self.sx(tc)
            phi = self.sp(tc)
            xd = pnc.xdot_taylort4(x, nu)                 # exact derivatives from the TaylorT4 equations
            phid = x**1.5
            if self.cfg.include_tail:
                psi, psid = tail_phase(x, xd, phi, phid, nu, self.x0_tail)
            else:
                psi, psid = phi.copy(), phid.copy()
            psi = psi + self.dpsi
            ell, mm, C, CL = self.tables
            hpi, hci, fl_h = np.empty_like(x), np.empty_like(x), np.empty_like(x)
            waveform_kernel(np.ascontiguousarray(x), np.ascontiguousarray(xd),
                            np.ascontiguousarray(psi), np.ascontiguousarray(psid),
                            C, CL, mm, self.Yp, self.Ym, nu, hpi, hci, fl_h)
            H, dH = series_and_deriv(C[self.j22], CL[self.j22], x)
            pref = self.J["pref"]
            hp[insp], hc[insp] = hpi, hci
            a22[insp] = pref * x * np.abs(H)
            th[insp] = 2.0 * psi - np.angle(H)
            f_cyc[insp] = (2.0 * psid - ((1.0 / x + dH / H) * xd).imag) / (2.0 * pi)
            stage[insp] = STAGE_INSPIRAL
            ins = dict(x=x, xdot=xd, phi=phi, psi=psi, flux_h=fl_h)
        if np.any(~insp):
            X, a, theta, fc = self._evaluate_imr(d[~insp])
            hp[~insp], hc[~insp] = X.real, -X.imag
            a22[~insp], th[~insp], f_cyc[~insp] = a, theta, fc
            stage[~insp] = np.where(d[~insp] <= self.T, STAGE_MERGER, STAGE_RINGDOWN)
        return dict(h_plus=hp, h_cross=hc, f_cyc=f_cyc, amp22=a22, phase22=th, stage=stage, insp=insp, **ins)

    def time_grid(self):
        """Uniform lattice t = k/fs (k integer, t = 0 is a sample = the peak) covering the whole signal."""
        fs = self.cfg.fs
        k0 = int(np.ceil((self.t0 - self.t_peak) * self.s * fs - 1e-9))
        k1 = int(np.floor((self.t_end - self.t_peak) * self.s * fs + 1e-9))
        return np.arange(k0, k1 + 1) / fs


# =============================================================================
# Continuity audit
# =============================================================================
def _side_fit(wf, t_code_ref, side, key, eps):
    """Value and first derivative (per code time) at t_code_ref obtained from the cubic fit of 4 samples at distances
    eps, 2 eps, 3 eps, 4 eps on one side (side = -1 left, +1 right)."""
    k = np.arange(1, 5) * eps
    t_code = t_code_ref + side * k
    ev = wf.evaluate((t_code - wf.t_peak) * wf.s)
    p = np.polyfit(side * k, ev[key], 3)
    return p[3], p[2]


def check_imr_continuity(wf, eps=0.05):
    """Jumps of value and slope across the ISCO and across the peak, for the (2,2) amplitude, GW phase and GW frequency,
    and for h+ and hx. Values are normalized: |jump q| / |q| and |jump q'| / (|q| Theta') with Theta' the GW angular
    frequency (rad per code time) at the junction; for the phase the absolute jump in rad and |jump Theta'|/Theta'.
    A perfectly C1 junction gives ~1e-6 or smaller (finite-difference accuracy)."""
    out = {}
    for name, t_ref in (("isco", wf.t_isco), ("peak", wf.t_peak)):
        thd = 2 * pi * (wf.J["f_insp"] if name == "isco" else wf.P["f_qnm"])
        a_ref = abs(_side_fit(wf, t_ref, -1, "amp22", eps)[0])      # h+ and hx cross zero: use |h22| as scale
        for key, label in (("amp22", "amp"), ("phase22", "phase"), ("f_cyc", "freq"), ("h_plus", "hp"), ("h_cross", "hc")):
            vL, dL = _side_fit(wf, t_ref, -1, key, eps)
            vR, dR = _side_fit(wf, t_ref, +1, key, eps)
            if key == "phase22":
                out[f"{name}_{label}_value_jump_rad"] = abs(vR - vL)
                out[f"{name}_{label}_slope_jump_rel"] = abs(dR - dL) / thd
            else:
                ref = a_ref if key in ("h_plus", "h_cross") else max(abs(vL), 1e-300)
                out[f"{name}_{label}_value_jump_rel"] = abs(vR - vL) / ref
                out[f"{name}_{label}_slope_jump_rel"] = abs(dR - dL) / (ref * thd)
    return out


# =============================================================================
# Diagnostic figure
# =============================================================================
def plot_diagnostics(out, path):
    """IMR diagnostic figure (3x2): waveform with the three stages, chirp, amplitude, junction zoom and the inspiral
    energy balance. The truncation residuals eps_F, eps_h are inspiral quantities (t <= t_ISCO) and are drawn only there."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    meta = out["meta"]
    t, ti = out["t"] * 1e3, out["t_insp"] * 1e3
    t_isco = meta["t_isco_s"] * 1e3
    fig, ax = plt.subplots(3, 2, figsize=(13, 11), layout="constrained")

    def shade(a):
        a.axvspan(t_isco, 0.0, color="tab:orange", alpha=0.12, lw=0)
        a.axvspan(0.0, t[-1], color="tab:green", alpha=0.12, lw=0)
        a.axvline(t_isco, color="gray", ls="--", lw=0.9)
        a.axvline(0.0, color="black", ls=":", lw=0.9)

    ax[0, 0].plot(t, out["h_plus"] * 1e21, lw=0.8, label=r"$h_+$")
    ax[0, 0].plot(t, out["h_cross"] * 1e21, lw=0.8, label=r"$h_\times$")
    shade(ax[0, 0])
    ax[0, 0].set(xlabel="t [ms]  (0 = peak; orange = merger, green = ringdown)", ylabel=r"$h\ [10^{-21}]$",
                 title="IMR waveform (3.5PN phasing, 3PN amplitude, Kerr QNM ringdown)")
    ax[0, 0].legend(loc="upper left")
    ax[0, 1].plot(t, out["f_gw"])
    ax[0, 1].axhline(meta["f_isco"], color="gray", ls="--", lw=0.9, label=f"ISCO {meta['f_isco']:.1f} Hz")
    ax[0, 1].axhline(meta["f_qnm"], color="tab:green", ls=":", lw=1.1, label=f"QNM {meta['f_qnm']:.1f} Hz")
    shade(ax[0, 1])
    ax[0, 1].set(xlabel="t [ms]", ylabel=r"$f_{gw}$ [Hz]", title="Chirp, merger bridge and ringdown")
    ax[0, 1].legend(loc="upper left")
    amp = np.maximum(out["amp22"], 1e-300)
    ax[1, 0].semilogy(t, amp)
    shade(ax[1, 0])
    ax[1, 0].set(xlabel="t [ms]", ylabel=r"$|h_{22}|$ (strain)", title="(2,2) amplitude (C1 at the ISCO and at the peak)",
                 ylim=(amp.max() * 1e-7, amp.max() * 3))
    z0, z1 = t_isco - 25.0, 45.0
    m = (t >= z0) & (t <= z1)
    ax[1, 1].plot(t[m], out["h_plus"][m] * 1e21, lw=1.0, label=r"$h_+$")
    ax[1, 1].plot(t[m], out["h_cross"][m] * 1e21, lw=1.0, label=r"$h_\times$")
    shade(ax[1, 1])
    ax[1, 1].set(xlim=(z0, z1), xlabel="t [ms]", ylabel=r"$h\ [10^{-21}]$", title="Zoom: ISCO -> merger -> ringdown")
    ax[1, 1].legend(loc="upper left")
    ax[2, 0].plot(ti, out["E_rad_F_Msun"], label=r"$E_{rad}^F=\int F\,dt$")
    ax[2, 0].plot(ti, out["E_rad_h_Msun"], "--", label=r"$E_{rad}^h$ (from $\dot h_{\ell m}$)")
    ax[2, 0].plot(ti, out["M_sys_Msun"][0] - out["M_sys_Msun"], ":", label=r"$M_{sys}(t_0)-M_{sys}(t)$")
    ax[2, 0].set(xlabel="t [ms]  (inspiral only)", ylabel=r"$[M_\odot c^2]$", title="Inspiral energy balance")
    ax[2, 0].legend()
    ax[2, 1].semilogy(ti, np.abs(out["eps_F"]) + 1e-16, label=r"$|\epsilon_F|$ (T4 vs $-F/E'$ truncation)")
    ax[2, 1].semilogy(ti, np.abs(out["eps_h"]) + 1e-16, label=r"$|\epsilon_h|$ (T4 + mode truncation)")
    ax[2, 1].set(xlabel="t [ms]  (inspiral only, t <= t_ISCO)", ylabel="relative residual",
                 title=r"PN truncation residuals $\epsilon=1-E_{rad}/\Delta E_{orb}$")
    ax[2, 1].legend()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# =============================================================================
# Main interface
# =============================================================================
def compute_stage2(stage1, cfg=None):
    """Computes the complete IMR waveform h+(t), hx(t) and the inspiral energy balance from the Stage 1 output.

    stage1 : dict from utils.load_stage1 (run_binary_time_evolution.py .npz)
        t, x_pn, phi, m1_Msun, m2_Msun and, normally, the merger-ringdown block (mr_*, imr_*, remnant_*). If the block
        is missing it is built with imr_engine.extend_to_imr (warning).
    Returns a dict. FULL IMR axis `t` [s] (t = 0 at the peak, dt = 1/fs exactly):
        t, h_plus, h_cross (dimensionless strain at D_L, only the start is tapered), f_gw [Hz] (instantaneous frequency
        of the (2,2) mode), amp22 (|h22| strain), phase22 (GW phase [rad]), stage (0 inspiral, 1 merger, 2 ringdown),
        t_code (code time of every sample)
    INSPIRAL part of the same axis (t <= t_ISCO), same length as t_insp:
        t_insp, x, phi, psi, xdot, flux_F, flux_h, E_orb_mc2, E_rad_F_mc2, E_rad_h_mc2, eps_F, eps_h, *_Msun, M_sys_Msun
    meta : parameters, remnant (M_f, a_f = chi_f), f_isco = Schwarzschild ISCO GW frequency (x = 1/6) [Hz] (the waveform's own
           (2,2) frequency at t_ISCO is f_gw_isco_waveform: ~1% lower because of the tail phase), f_qnm [Hz], tau_rd [s],
           is_imr = 1, continuity audit (cont_*), energy budget (E_rad_*).
    Residuals (inspiral only, PN-truncation diagnostics; they are NOT defined after the ISCO):
        eps_F = 1 - int(F dt)/Delta E_orb   (TaylorT4 does not satisfy xdot = -F/E' exactly)
        eps_h = 1 - int(flux_h dt)/Delta E_orb  (adds the truncation of the mode amplitudes)
    """
    cfg = cfg or Stage2Config()
    wf = ImrWaveform(stage1, cfg)
    nu, m, s, P, J = wf.nu, wf.m, wf.s, wf.P, wf.J
    t_s = wf.time_grid()
    ev = wf.evaluate(t_s)
    insp = ev["insp"]
    x, xd = ev["x"], ev["xdot"]
    dtc = 1.0 / (cfg.fs * s)

    # --- inspiral energy balance (only t <= t_ISCO) ---------------------------------------------------------------
    E, F = energy_flux_arrays(np.ascontiguousarray(x), wf.e, wf.f, wf.fl, nu)
    E_rad_F = cumint4(F, dtc)
    E_rad_h = cumint4(np.ascontiguousarray(ev["flux_h"]), dtc)
    dE = E[0] - E                                         # energy lost by the orbit (> 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        eps_F = np.where(dE > 0, 1.0 - E_rad_F / dE, np.nan)
        eps_h = np.where(dE > 0, 1.0 - E_rad_h / dE, np.nan)

    # --- informative energy budget of the phenomenological merger-ringdown ((2,2) mode only) ------------------------
    d_all = np.concatenate([[0.0], t_s[~insp] / s + wf.T])
    a_all = np.concatenate([[J["a_isco"]], ev["amp22"][~insp]])
    fc_all = np.concatenate([[J["f_insp"]], ev["f_cyc"][~insp]])
    ad = np.gradient(a_all, d_all, edge_order=2)
    flux_mr = (ad**2 + (2 * pi * fc_all * a_all) ** 2) / (8.0 * pi)
    E_mr = float(np.sum(0.5 * (flux_mr[1:] + flux_mr[:-1]) * np.diff(d_all)))
    E_before = -float(E[0]) * m                           # radiated before f_gw0 (binding energy at the start)
    E_total_model = E_before + float(E_rad_F[-1]) * m + E_mr * m
    E_total_fit = P["e_rad_frac"] * m

    # --- physical units -------------------------------------------------------------------------------------------
    sc = wf.phys["strain_scale"]
    h_plus = apply_taper(ev["h_plus"] * sc, cfg.fs, cfg.taper_start_s, cfg.taper_end_s)
    h_cross = apply_taper(ev["h_cross"] * sc, cfg.fs, cfg.taper_start_s, cfg.taper_end_s)
    f_gw = ev["f_cyc"] / s                                # Hz
    stage = ev["stage"]
    cont = check_imr_continuity(wf)

    meta = dict(m1_Msun=wf.m1, m2_Msun=wf.m2, m_tot_Msun=m, nu=nu, delta=wf.delta,
                DL_Mpc=cfg.DL_Mpc, iota=cfg.iota, phi_c=cfg.phi_c, phi_obs=cfg.phi_obs,
                fs=cfg.fs, approximant="TaylorT4 3.5PN inspiral + phenomenological merger + Kerr QNM ringdown",
                is_imr=1,
                pn_order_flux=PN_ORDER_FLUX, pn_order_energy=PN_ORDER_ENERGY, pn_order_amp=PN_ORDER_AMP,
                include_tail=int(cfg.include_tail),
                x_start=float(x[0]), x_max=float(wf.x_isco),
                f_gw_start=float(f_gw[0]), f_gw_end=float(f_gw[-1]),
                f_isco=float(P["f_isco"] / s), f_gw_isco_waveform=float(J["f_insp"] / s),
                f_qnm=P["f_qnm_hz"], tau_rd=P["tau_rd_s"],
                M_f_det_Msun=P["M_f"], a_f=P["a_f"], chi_f=P["a_f"], e_rad_frac_fit=P["e_rad_frac"],
                t_isco_s=float((wf.t_isco - wf.t_peak) * s), t_peak_s=0.0, t_end_s=float(t_s[-1]),
                t_merger_s=float(wf.T * s), n_tau_ringdown=P["n_tau"],
                bridge_slope_clipped=P["clipped"], ringdown_smooth_frac=cfg.ringdown_smooth_frac,
                n_samples_inspiral=int(np.sum(stage == STAGE_INSPIRAL)),
                n_samples_merger=int(np.sum(stage == STAGE_MERGER)),
                n_samples_ringdown=int(np.sum(stage == STAGE_RINGDOWN)),
                freq_correction_d0=J["d0"], freq_correction_d1=J["d1"], amp_slope_correction_b=J["b"],
                taper_start_s=cfg.taper_start_s, taper_end_s=cfg.taper_end_s,
                strain_scale=sc, s_per_code=s, km_per_code=wf.phys["km_per_code"],
                E_rad_inspiral_Msun=float(E_rad_F[-1] * m), E_rad_mr_model_Msun=E_mr * m,
                E_rad_total_model_Msun=E_total_model, E_rad_total_fit_Msun=E_total_fit,
                t_zero="peak of the (2,2) envelope (end of the merger bridge, start of the ringdown); the ISCO is at "
                       "t_isco_s < 0; t in seconds, dt = 1/fs exactly; energy balance only for t <= t_isco_s",
                **{f"cont_{k}": float(v) for k, v in cont.items()})
    return dict(
        t=t_s, h_plus=h_plus, h_cross=h_cross, f_gw=f_gw, amp22=ev["amp22"] * sc, phase22=ev["phase22"], stage=stage,
        t_code=wf.t_peak + t_s / s,
        t_insp=t_s[insp], x=x, phi=ev["phi"], psi=ev["psi"], xdot=xd, flux_F=F, flux_h=ev["flux_h"],
        E_orb_mc2=E, E_rad_F_mc2=E_rad_F, E_rad_h_mc2=E_rad_h, eps_F=eps_F, eps_h=eps_h,
        E_orb_Msun=E * m, E_rad_F_Msun=E_rad_F * m, E_rad_h_Msun=E_rad_h * m,
        M_sys_Msun=m * (1.0 + E),
        meta=meta)


# =============================================================================
# General quadrupole (0PN) from the kinematics -- baseline used to check conventions (inspiral)
# =============================================================================
def h_quadrupole_from_kinematics(r_rel, v_rel, a_rel, mu, iota, phi_obs=pi / 2):
    """h+ and hx from Einstein's quadrupole formula for a GENERAL planar trajectory (no circular-orbit assumption).

    r_rel, v_rel, a_rel : (N,3)  RELATIVE position, velocity and acceleration r1-r2 (G = c = 1)
    mu                  : reduced mass (in units of m)
    Returns (h+, hx) with R = 1.  I''_ij = 2 mu (v_i v_j + r_(i a_j)).
    Triad (BFIS08): N = (sin(iota) cos(Phi), sin(iota) sin(Phi), cos(iota)), P = N x Z/|N x Z|, Q = N x P."""
    N = np.array([np.sin(iota) * np.cos(phi_obs), np.sin(iota) * np.sin(phi_obs), np.cos(iota)])
    z = np.array([0.0, 0.0, 1.0])
    P = np.cross(N, z)
    P = P / np.linalg.norm(P) if np.linalg.norm(P) > 1e-12 else np.array([np.sin(phi_obs), -np.cos(phi_obs), 0.0])
    Q = np.cross(N, P)
    Iij = 2.0 * mu * (np.einsum("ni,nj->nij", v_rel, v_rel)
                      + 0.5 * (np.einsum("ni,nj->nij", r_rel, a_rel) + np.einsum("ni,nj->nij", a_rel, r_rel)))
    hp = np.einsum("nij,i,j->n", Iij, P, P) - np.einsum("nij,i,j->n", Iij, Q, Q)
    hc = np.einsum("nij,i,j->n", Iij, P, Q) + np.einsum("nij,i,j->n", Iij, Q, P)
    return hp, hc


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        raise SystemExit("usage: python wave_engine.py STAGE1_FILE.npz [iota_rad]   (prints the IMR continuity audit)")
    _r = utl.load_stage1(sys.argv[1])
    utl.validate_stage1(_r)
    _w = ImrWaveform(_r, Stage2Config(iota=float(sys.argv[2]) if len(sys.argv) > 2 else 0.0))
    for _k, _v in check_imr_continuity(_w).items():
        print(f"{_k:34s} {_v:.3e}")
