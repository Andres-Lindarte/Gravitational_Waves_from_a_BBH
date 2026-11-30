"""
rol2_engine.py -- Role 2 computation engine: h+(t), hx(t) and energy balance from the Role 1 output.

Input : the .npz written by binary_time_evolution.py (TaylorT4 3.5PN), loaded with utils.load_rol1.
Orders: phasing / flux at 3.5PN, conservative energy at 3PN, waveform amplitudes at 3PN (all fixed).

Numba kernels @njit(cache=True): energy_x, denergy_dx, flux_x, waveform_kernel, cumint4, energy_flux_arrays.
Everything is computed with G = c = 1 and m = m1 + m2 = 1; the conversion to physical units is done with
utils.to_physical(). If Numba is not installed the same code runs in pure Python (slow but identical).

Main interface:  compute_rol2(rol1: dict, cfg: Rol2Config) -> dict
"""
from dataclasses import dataclass
from math import pi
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

import theorical_expressions as pnc
import utils as utl

# Fixed truncation orders, in half-PN units (6 = 3PN, 7 = 3.5PN). Stored in the metadata for Role 3.
PN_ORDER_FLUX = 7
PN_ORDER_ENERGY = 6
PN_ORDER_AMP = 6


# --- Numba Kernels ---
@njit(cache=True)
def energy_x(x, e, nu):
    """E(x)/(m c^2) = -(nu x/2) sum_n e[n] x^n   (e: see theorical_expressions.energy_coeffs)."""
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
        Yp, Ym               : (NM,)   angular factors (theorical_expressions.angular_factors)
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


# --- Configuration and utilities (Python) ---
@dataclass
class Rol2Config:
    DL_Mpc: float = 410.0            # fiducial luminosity distance [Mpc]
    iota: float = 0.0                # inclination [rad]
    phi_c: float = 0.0               # phase psi at t = 0 [rad]
    phi_obs: float = pi / 2          # observer azimuth (BFIS08 convention: pi/2)
    fs: float = 4096.0               # output sampling rate [Hz]
    include_tail: bool = True        # psi includes the tail logarithm (False -> psi = phi)
    x0_tail: float = None            # x0 of the logarithm; None -> final x (only sets the time origin)
    taper_start_s: float = 0.10
    taper_end_s: float = 0.02


def tail_phase(x, xdot, phi, phidot, nu, x0):
    """psi = phi - 3 x^{3/2} (1 - nu x/2) ln(x/x0)   (BFIS08 Eq. 8.8) and its time derivative.
    Changing x0 is equivalent to a time shift: delta psi ∝ omega."""
    lx = np.log(x / x0)
    g = 3.0 * x**1.5 * (1.0 - 0.5 * nu * x) * lx
    gp = 3.0 * ((1.5 * np.sqrt(x) - 1.25 * nu * x**1.5) * lx + np.sqrt(x) * (1.0 - 0.5 * nu * x))
    return phi - g, phidot - gp * xdot


def check_taylort4_consistency(rol1, nu, rtol=1e-3):
    """Checks that the input really is a TaylorT4 3.5PN solution for the masses it declares:
    the numerical derivatives of x(t) and phi(t) must match dx/dt = xdot_taylort4(x) and dphi/dt = x^(3/2).
    The first/last two samples are skipped (one-sided derivatives, possibly uneven last spacing)."""
    t = np.asarray(rol1["t"], float)
    x = np.asarray(rol1["x_pn"], float)
    phi = np.asarray(rol1["phi"], float)
    xd_num = np.gradient(x, t, edge_order=2)[2:-2]
    pd_num = np.gradient(phi, t, edge_order=2)[2:-2]
    err_x = np.max(np.abs(xd_num / pnc.xdot_taylort4(x, nu)[2:-2] - 1.0))
    err_p = np.max(np.abs(pd_num / x[2:-2]**1.5 - 1.0))
    if err_x > rtol or err_p > rtol:
        raise ValueError(
            "Role 1 input is not a TaylorT4 3.5PN solution for these masses "
            f"(max relative error in dx/dt: {err_x:.2e}, in dphi/dt: {err_p:.2e}, tolerance {rtol:g})")


def resample_inspiral(t_code, x, phi, m_tot, fs):
    """Resamples (x, phi) from Role 1 onto a UNIFORM grid of fs Hz with t = 0 at the last sample.
    Returns t_s, t_code_out, x, phi (cubic splines). The derivatives are NOT taken from the splines: Role 2
    evaluates them exactly from the TaylorT4 equations (dx/dt = xdot_taylort4(x), dphi/dt = x^(3/2))."""
    s_per_code = m_tot * utl.T_SUN
    T_s = (t_code[-1] - t_code[0]) * s_per_code
    n = int(np.floor(T_s * fs + 1e-9)) + 1
    t_s = (np.arange(n) - (n - 1)) / fs                    # spacing exactly 1/fs, ends at 0.0
    tc = t_code[-1] + t_s / s_per_code
    sx, sp = CubicSpline(t_code, x), CubicSpline(t_code, phi)
    return t_s, tc, sx(tc), sp(tc)


def apply_taper(h, fs, t_start_s, t_end_s):
    """Asymmetric Tukey window (raised cosine) at both ends."""
    w = np.ones_like(h)
    n0, n1 = int(round(t_start_s * fs)), int(round(t_end_s * fs))
    if n0 > 1:
        w[:n0] = 0.5 * (1 - np.cos(np.pi * np.arange(n0) / n0))
    if n1 > 1:
        w[-n1:] = 0.5 * (1 + np.cos(np.pi * np.arange(1, n1 + 1) / n1))
    return h * w


# --- Main interface ---
def compute_rol2(rol1, cfg=None):
    """Computes h+(t), hx(t) and the energy balance from the Role 1 output (binary_time_evolution .npz).

    rol1 : dict (see utils.load_rol1)
        t     (N,)  time in G m/c^3        [increasing]
        x_pn  (N,)  post-Newtonian parameter x [dimensionless]
        phi   (N,)  accumulated orbital phase  [rad]
        m1_Msun, m2_Msun                       [detector frame]
    Returns a dict with:
        t (s), h_plus, h_cross (dimensionless, scaled to D_L and tapered), f_gw (Hz), x, phi, psi,
        E_orb_mc2, E_rad_F_mc2, E_rad_h_mc2, eps_F, eps_h, *_Msun (Msun c^2), M_sys_Msun, flux_F, flux_h,
        meta (dict with all parameters)
    Both residuals are PN-truncation diagnostics (see the notes in run_rol2.py):
        eps_F = 1 - int(F dt)/Delta E_orb   (TaylorT4 does not satisfy xdot = -F/E' exactly)
        eps_h = 1 - int(flux_h dt)/Delta E_orb  (adds the truncation of the mode amplitudes)
    """
    cfg = cfg or Rol2Config()
    m1 = float(rol1["m1_Msun"])
    m2 = float(rol1["m2_Msun"])
    m, nu, delta = utl.mass_params(m1, m2)
    phys = utl.to_physical(m, cfg.DL_Mpc)
    check_taylort4_consistency(rol1, nu)

    t_s, tc, x, phi = resample_inspiral(
        np.asarray(rol1["t"], float), np.asarray(rol1["x_pn"], float),
        np.asarray(rol1["phi"], float), m, cfg.fs)
    xd = pnc.xdot_taylort4(x, nu)          # exact derivatives from the TaylorT4 equations
    phid = x**1.5
    dtc = tc[1] - tc[0]

    # --- coefficient tables (Python) -> arrays for the kernels -------------
    e = pnc.energy_coeffs(nu)
    f, fl = pnc.flux_coeffs(nu)
    ell, mm, C, CL = pnc.mode_table(nu, delta)
    Yp, Ym = pnc.angular_factors(ell, mm, cfg.iota, cfg.phi_obs)

    # --- phase psi -----------------------------------------------------------
    if cfg.include_tail:
        x0 = cfg.x0_tail if cfg.x0_tail is not None else x[-1]
        psi, psid = tail_phase(x, xd, phi, phid, nu, x0)
    else:
        psi, psid = phi.copy(), phid.copy()
    psi = psi + (cfg.phi_c - psi[-1])

    # --- mode sum and flux ----------------------------------------------------
    hp = np.empty_like(x); hc = np.empty_like(x); flux_h = np.empty_like(x)
    waveform_kernel(np.ascontiguousarray(x), np.ascontiguousarray(xd),
                    np.ascontiguousarray(psi), np.ascontiguousarray(psid),
                    C, CL, mm, Yp, Ym, nu, hp, hc, flux_h)

    # --- energy balance -------------------------------------------------------
    E, F = energy_flux_arrays(np.ascontiguousarray(x), e, f, fl, nu)
    E_rad_F = cumint4(F, dtc)
    E_rad_h = cumint4(flux_h, dtc)
    dE = E[0] - E                                         # energy lost by the orbit (> 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        eps_F = np.where(dE > 0, 1.0 - E_rad_F / dE, np.nan)
        eps_h = np.where(dE > 0, 1.0 - E_rad_h / dE, np.nan)

    # --- physical units -------------------------------------------------------
    s = phys["strain_scale"]
    h_plus = apply_taper(hp * s, cfg.fs, cfg.taper_start_s, cfg.taper_end_s)
    h_cross = apply_taper(hc * s, cfg.fs, cfg.taper_start_s, cfg.taper_end_s)
    f_gw = phid / (pi * phys["s_per_code"])               # f_gw = omega/pi  [Hz]

    meta = dict(m1_Msun=m1, m2_Msun=m2, m_tot_Msun=m, nu=nu, delta=delta,
                DL_Mpc=cfg.DL_Mpc, iota=cfg.iota, phi_c=cfg.phi_c, phi_obs=cfg.phi_obs,
                fs=cfg.fs, approximant="TaylorT4 3.5PN",
                pn_order_flux=PN_ORDER_FLUX, pn_order_energy=PN_ORDER_ENERGY, pn_order_amp=PN_ORDER_AMP,
                include_tail=int(cfg.include_tail),
                x_start=float(x[0]), x_max=float(x[-1]),
                f_gw_start=float(f_gw[0]), f_gw_end=float(f_gw[-1]),
                taper_start_s=cfg.taper_start_s, taper_end_s=cfg.taper_end_s,
                strain_scale=s, s_per_code=phys["s_per_code"], km_per_code=phys["km_per_code"],
                t_zero="end of the Role 1 integration (ISCO, x = 1/6), not the merger time; "
                       "t in seconds, dt = 1/fs exactly")
    return dict(
        t=t_s, h_plus=h_plus, h_cross=h_cross, f_gw=f_gw, x=x, phi=phi, psi=psi,
        t_code=tc, xdot=xd, flux_F=F, flux_h=flux_h,
        E_orb_mc2=E, E_rad_F_mc2=E_rad_F, E_rad_h_mc2=E_rad_h, eps_F=eps_F, eps_h=eps_h,
        E_orb_Msun=E * m, E_rad_F_Msun=E_rad_F * m, E_rad_h_Msun=E_rad_h * m,
        M_sys_Msun=m * (1.0 + E),
        meta=meta)


# --- General quadrupole (0PN) from the kinematics -- baseline used to check conventions ---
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
