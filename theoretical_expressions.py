"""
theoretical_expressions.py -- Theoretical expressions for the inspiral of a binary black-hole system.
==================================================================================================
Fixed approximant: TaylorT4 at 3.5PN (phasing). Waveform amplitudes at 3PN. No other approximant or
truncation order is selectable.

Notation (G = c = 1, m = m1 + m2 = 1)
    nu    = m1 m2 / m^2           (symmetric mass ratio, 0 < nu <= 1/4)
    delta = (m1 - m2) / m         (>= 0 if m1 >= m2)
    x     = (m*omega)^(2/3),   y = sqrt(x)
    L     = ln(16 x)              (the only logarithm that appears up to 3.5PN)

A series in y = sqrt(x) is stored as an array of powers y^0 ... y^(N-1):
    flux      : N_FLUX = 8 (y^0 ... y^7, i.e. up to 3.5PN)
    amplitudes: N_AMP  = 7 (y^0 ... y^6, i.e. up to 3PN; subdominant modes stop earlier)

The remnant black hole / quasinormal-mode fits used by the merger-ringdown extension (imr_engine.py) also live
here: qnm_220_fit and remnant_and_qnm_analytical.
"""
from math import pi, sqrt, log, factorial, cos, sin
import numpy as np
from scipy import fft, signal
from utils import EULER_GAMMA
import utils as utl

N_FLUX = 8   # powers y^0 ... y^7
N_AMP = 7    # powers y^0 ... y^6
X_ISCO = 1.0 / 6.0   # Schwarzschild ISCO: x = (m*omega)^(2/3) = 1/6


# --- System of diferential equation and stopping condition ---
@utl.njit(cache=True)
def _xdot_taylort4_core(x, nu):  # REFERENCE: Buonanno et al. 2009, Eq. 3.5a and Eq. 3.6
    """Pure-arithmetic core of dx/dt (TaylorT4 3.5PN, G = c = m = 1). `x` can be a float or a float64 array.
    It has no validation and no np.asarray, so the SAME function is (a) called from Python by xdot_taylort4 /
    taylort4_rhs (solve_ivp path) and (b) compiled inside the Numba RK45 kernel (imr_engine).
    dx/dt = (64/5) nu x^5 [1 + c1 x + c15 x^(3/2) + c2 x^2 + c25 x^(5/2) + c3 x^3 + c35 x^(7/2)]"""
    # 3.5PN coefficients (c3 contains the logarithm)
    c1  = -(743.0 / 336.0) - (11.0 / 4.0) * nu
    c15 = 4.0 * np.pi
    c2  = (34103.0 / 18144.0) + (13661.0 / 2016.0) * nu + (59.0 / 18.0) * (nu**2)
    c25 = -((4159.0 / 672.0) + (189.0 / 8.0) * nu) * np.pi
    c3  = (
        (16447322263.0 / 139708800.0)
        - (1712.0 / 105.0) * EULER_GAMMA
        + (16.0 / 3.0) * (np.pi**2)
        - (56198689.0 / 217728.0) * nu
        + (451.0 / 48.0) * (np.pi**2) * nu
        + (541.0 / 896.0) * (nu**2)
        - (5605.0 / 2592.0) * (nu**3)
        - (856.0 / 105.0) * np.log(16.0 * x)
    )
    c35 = (-(4415.0 / 4032.0) + (358675.0 / 6048.0) * nu + (91495.0 / 1512.0) * (nu**2)) * np.pi

    v = np.sqrt(x)   # x^(1/2)
    poly = (1.0 + c1 * x + c15 * x * v + c2 * x**2 + c25 * x**2 * v + c3 * x**3 + c35 * x**3 * v)
    return (64.0 / 5.0) * nu * x**5 * poly


def xdot_taylort4(x, nu):
    """dx/dt of TaylorT4 at 3.5PN (G = c = m = 1). Vectorized: `x` can be a scalar or an array.
    Python-side wrapper: validates x > 0 and delegates to the shared (Numba-compilable) _xdot_taylort4_core."""
    x = np.asarray(x, dtype=float)
    if np.any(x <= 0.0):
        raise ValueError("x must be positive (non-physical post-Newtonian parameter)")
    nu = float(nu)
    if x.ndim == 0:
        return _xdot_taylort4_core(float(x), nu)
    return _xdot_taylort4_core(np.ascontiguousarray(x), nu)


def taylort4_rhs(t, y, nu):  # REFERENCE: Buonanno et al. 2009, Eq. 3.5a and Eq. 3.6
    """Right-hand side of the ODE system solved by Stage 1, y = [x, phi]:
        dx/dt   = xdot_taylort4(x, nu)
        dphi/dt = omega = x^(3/2)"""
    x, _ = y
    return [float(xdot_taylort4(x, nu)), float(x**1.5)]


def ISCO_stop(t, y, nu):  # REFERENCE: Maggiore, Gravitational Waves Vol. 1, Sec. 4.1.1, Eq. 4.38
    """Event function that stops the integration at the Schwarzschild ISCO (x = 1/6)."""
    return y[0] - X_ISCO
ISCO_stop.terminal = True    # stop the integration when the event triggers
ISCO_stop.direction = 1      # only trigger while x is increasing


# --- Remnant black hole and dominant quasinormal mode (inputs of the merger-ringdown extension) ---
def qnm_220_fit(a_f):  # REFERENCE: Berti, Cardoso & Will, Phys. Rev. D 73, 064030 (2006), Table VIII (l = m = 2, n = 0)
    """Fits of the dominant Kerr quasinormal mode (l, m, n) = (2, 2, 0) as a function of the dimensionless spin a_f:
        M_f * omega = f1 + f2 (1 - a_f)^f3        (omega = 2 pi f_qnm, angular frequency; M_f = final mass)
        Q           = q1 + q2 (1 - a_f)^q3        (quality factor, Q = pi f_qnm tau)
    Returns (omega_tilde, Q) with omega_tilde = M_f * omega (dimensionless, G = c = 1).
    The fits are accurate to a few percent for 0 <= a_f <= 0.99 (Schwarzschild limit: exact M omega = 0.3737, Q = 2.100)."""
    if not 0.0 <= a_f < 1.0:
        raise ValueError(f"final spin a_f = {a_f} outside [0, 1)")
    omega_tilde = 1.5251 - 1.1568 * (1.0 - a_f) ** 0.1292
    Q = 0.7000 + 1.4187 * (1.0 - a_f) ** (-0.4990)
    return omega_tilde, Q


def remnant_and_qnm_analytical(m_tot_Msun, nu):  # REFERENCE: Rezzolla et al. 2008 (final spin); Berti, Cardoso & Will 2006 (QNM)
    """Final black hole (Kerr) of a non-spinning binary and its dominant quasinormal mode (l, m, n) = (2, 2, 0).

    Inputs: total (detector-frame) mass in Msun and symmetric mass ratio nu.
    Fits for non-spinning binaries:
        a_f        = sqrt(12) nu - 3.871 nu^2 + 4.028 nu^3     final dimensionless spin
        e_rad_frac = 0.0572 nu + 0.545 nu^2                    total radiated energy / (m c^2)
        M_f        = m (1 - e_rad_frac)                        final mass
        f_qnm      = omega_tilde / (2 pi G M_f/c^3),   tau_rd = Q / (pi f_qnm)
    Returns a dict in physical units (Hz, s, Msun, kg) and in code units G = c = m = 1 (f_qnm_code is the frequency
    multiplied by G m/c^3 and tau_rd_code the damping time divided by G m/c^3, with m the INITIAL total mass)."""
    if not 0.0 < nu <= 0.25:
        raise ValueError(f"symmetric mass ratio nu = {nu} outside (0, 1/4]")
    a_f = np.sqrt(12.0) * nu - 3.871 * nu**2 + 4.028 * nu**3
    e_rad_frac = 0.0572 * nu + 0.545 * nu**2
    M_f_Msun = m_tot_Msun * (1.0 - e_rad_frac)
    omega_tilde, Q_220 = qnm_220_fit(a_f)
    f_qnm = omega_tilde / (2.0 * np.pi * M_f_Msun * utl.T_SUN)       # [Hz]
    tau_rd = Q_220 / (np.pi * f_qnm)                                   # [s]
    s_per_code = m_tot_Msun * utl.T_SUN
    return dict(M_f_det_msun=M_f_Msun, M_f_det_kg=M_f_Msun * utl.MSUN_KG, a_f=a_f, e_rad_frac=e_rad_frac,
                omega_tilde=omega_tilde, Q_220=Q_220, f_qnm=f_qnm, tau_rd=tau_rd,
                f_qnm_code=f_qnm * s_per_code, tau_rd_code=tau_rd / s_per_code)


# --- Post-Newtonian parameter, energy and flux (Quasy-circular orbits, 3.5PN) ---
def post_newtonian_parameters(f_gw, s_per_code):  # REFERENCE: Blanchet, Living Rev. Relativ. 9, 4 (2006)   
    """x = (m omega)^(2/3) with omega = pi f_gw  (s_per_code = G m/c^3 in seconds)."""
    return (np.pi * f_gw * s_per_code) ** (2.0 / 3.0)


def energy_coeffs(nu):  # REFERENCE: Blanchet, Living Rev. Relativ. 17, 2 (2014)
    """E(x) = -(nu x / 2) * sum_n e[n] x^n   [units of m c^2, m = 1].
    Returns e[0..3] (INTEGER powers of x, i.e. up to 3PN). The conservative energy has no half-integer
    terms up to 3PN, so 3PN is the highest conservative order available."""
    return np.array([
        1.0,
        -(3/4 + nu/12),
        -(27/8 - 19*nu/8 + nu**2/24),
        -(675/64 - (34445/576 - 205*pi**2/96)*nu + 155*nu**2/96 + 35*nu**3/5184),
    ])


def flux_coeffs(nu):  # REFERENCE: Blanchet, Living Rev. Relativ. 17, 2 (2014)
    """F(x) = (32/5) nu^2 x^5 * sum_k (f[k] + fl[k] L) y^k ,  L = ln(16x), up to 3.5PN (k <= 7).
    Returns (f, fl), both of length N_FLUX."""
    g = EULER_GAMMA
    f = np.zeros(N_FLUX)
    fl = np.zeros(N_FLUX)
    f[0] = 1.0
    f[2] = -(1247/336 + 35*nu/12)
    f[3] = 4*pi
    f[4] = -44711/9072 + 9271*nu/504 + 65*nu**2/18
    f[5] = -(8191/672 + 583*nu/24)*pi
    f[6] = (6643739519/69854400 + 16*pi**2/3 - 1712*g/105
            + (-134543/7776 + 41*pi**2/48)*nu - 94403*nu**2/3024 - 775*nu**3/324)
    fl[6] = -856/105
    f[7] = (-16285/504 + 214745*nu/1728 + 193385*nu**2/3024)*pi
    return f, fl



# --- Kinematic reconstruction (relative orbit and individual bodies) ---
def cinem_rec(x, phi, m1_Msun, m2_Msun):
    # 0PN CM kinematics: REFERENCE: Blanchet, Living Rev. Relativ. 17, 2 (2014), Sect. 3.4
#   (circular orbit: n, λ, ω=x^{3/2}, CM decomposition y_A = ∓X_A r)   
    """Positions and velocities of both bodies in the centre-of-mass frame, from x(t) and phi(t).
    Units: G = c = m = 1 (positions in units of m, velocities in units of c). Arrays have shape (N, 3).
    The orbit is circular in the plane z = 0 with r = 1/gamma(x) (harmonic coordinates, 2PN) and radial
    velocity dr/dt = -gamma'(x) xdot / gamma^2 (the orbit shrinks while x grows)."""
    x = np.asarray(x, dtype=float)
    phi = np.asarray(phi, dtype=float)
    m, nu, _ = utl.mass_params(m1_Msun, m2_Msun)
    xdot = xdot_taylort4(x, nu)
    gam = gamma_of_x(x, nu)
    r = 1.0 / gam
    rdot = -dgamma_dx(x, nu) / gam**2 * xdot       # chain rule on r = 1/gamma(x)
    omega = x**1.5
    # Unit vectors along the separation and along the orbital motion
    nvec = np.stack([np.cos(phi), np.sin(phi), np.zeros_like(phi)], 1)
    lam = np.stack([-np.sin(phi), np.cos(phi), np.zeros_like(phi)], 1)
    dr = r[:, None] * nvec                                    # relative separation r1 - r2
    dv = rdot[:, None] * nvec + (r * omega)[:, None] * lam    # relative velocity
    X1, X2 = m1_Msun / m, m2_Msun / m

    r1, r2 = X2*dr, -X1*dr
    v1, v2 = X2*dv, -X1*dv
    return r1, r2, v1, v2

def effective_imr_separation(t, f_gw, m1_Msun, m2_Msun):
    """
    Reconstructs continuous orbital phase phi(t) and effective separation r/M across full IMR:
    Keplerian/PN relation r/M = 1/x down to Schwarzschild ISCO (6M), followed by exponential collapse.
    REFERENCE: Maggiore, Gravitational Waves Vol. 1, Sec. 4.1.1 (Eq. 4.38) & Ajith et al., PRD 77, 104017 (2008).
    """
    t = np.asarray(t, dtype=float)
    f_gw = np.asarray(f_gw, dtype=float)
    dt = np.diff(t, prepend=t[0])
    omega_orb = np.pi * f_gw  # dominant (2, 2) mode: f_gw = 2 * f_orb
    phi_orb = np.cumsum(omega_orb * dt)

    m_tot, _, _ = utl.mass_params(m1_Msun, m2_Msun)
    s_per_code = m_tot * utl.T_SUN
    x_pn = post_newtonian_parameters(f_gw, s_per_code)

    r_isco = 1.0 / X_ISCO  # 6.0 M
    idx_isco = int(np.searchsorted(x_pn, X_ISCO))
    r_over_M = np.empty_like(t)
    r_over_M[:idx_isco] = 1.0 / np.maximum(x_pn[:idx_isco], 1e-4)
    if idx_isco < len(t):
        tau_merge = max((t[-1] - t[idx_isco]) / 3.5, 1e-4)
        dt_post = t[idx_isco:] - t[idx_isco]
        r_over_M[idx_isco:] = r_isco * np.exp(-dt_post / tau_merge)
    return phi_orb, r_over_M


def classify_imr_stages(t_arr, f_gw_arr=None):
    """
    Classifies samples into physical IMR regimes:
      0 = Inspiral, 1 = Merger (peak chirp), 2 = Ringdown (post-peak decay).
    REFERENCE: Ajith et al., Phys. Rev. D 77, 104017 (2008) [IMR regime definitions].
    """
    t_arr = np.asarray(t_arr, dtype=float)
    n = len(t_arr)
    if f_gw_arr is not None and len(f_gw_arr) == n:
        f = np.asarray(f_gw_arr, dtype=float)
        idx_peak = int(np.argmax(f))
        f_isco_approx = 0.42 * float(f[idx_peak])
        stages = np.zeros(n, dtype=np.int32)
        stages[f >= f_isco_approx] = 1
        if idx_peak + 1 < n:
            stages[idx_peak + 1:] = 2
        return stages

    t_norm = (t_arr - t_arr[0]) / max(float(t_arr[-1] - t_arr[0]), 1e-9)
    stages = np.zeros(n, dtype=np.int32)
    stages[t_norm >= 0.72] = 1
    stages[t_norm >= 0.88] = 2
    return stages


# --- Modes h_lm ---
#    h_lm = (2 m nu x / R) sqrt(16 pi/5) * H_lm(x) * exp(-i m psi)
#    H_lm(x) = sum_k (C[k] + CL[k] L) y^k      (C, CL complex; they include the mode prefactor)
MODES = [(2, 2), (2, 1), (3, 3), (3, 2), (3, 1),
         (4, 4), (4, 3), (4, 2), (4, 1),
         (5, 5), (5, 3), (5, 1)]
# Omitted on purpose (contribution < 1e-3 of h22 over the inspiral): (5,4), (5,2), l >= 6 and m = 0 (DC memory).


def mode_table(nu, delta):  # REFERENCE: Blanchet, Faye, Iyer & Sinha, CQG 25, 165003 (2008), Sect. IX
                            #            [3PN spherical harmonic modes for numerical relativity]   
    """Returns (ell[NM], m[NM], C[NM, N_AMP], CL[NM, N_AMP]): modes H_lm up to 3PN in the amplitude.
    h22 reaches 3PN (k = 6); the subdominant modes reach at most y^5 (2.5PN)."""
    g = EULER_GAMMA
    d = delta
    I = 1j
    tab = {}

    tab[(2, 2)] = (1.0, {
        0: 1.0,
        2: -107/42 + 55*nu/42,
        3: 2*pi,
        4: -2173/1512 - 1069*nu/216 + 2047*nu**2/1512,
        5: -107*pi/21 + (34*pi/21 - 24*I)*nu,
        6: (27027409/646800 - 856*g/105 + 428*I*pi/105 + 2*pi**2/3
            + (-278185/33264 + 41*pi**2/96)*nu - 20261*nu**2/2772 + 114635*nu**3/99792)},
        {6: -428/105})
    tab[(2, 1)] = (I*d/3, {
        1: 1.0, 3: -17/28 + 5*nu/7,
        4: pi + I*(-1/2 - 2*log(2)),
        5: -43/126 - 509*nu/126 + 79*nu**2/168}, {})
    tab[(3, 3)] = (-0.75*I*sqrt(15/14)*d, {
        1: 1.0, 3: -4 + 2*nu,
        4: 3*pi + I*(-21/5 + 6*log(3/2)),
        5: 123/110 - 1838*nu/165 + 887*nu**2/330}, {})
    tab[(3, 2)] = (sqrt(5/7)/3, {
        2: 1 - 3*nu, 4: -193/90 + 145*nu/18 - 73*nu**2/18,
        5: 2*pi*(1 - 3*nu) + I*(-3 + 66*nu/5)}, {})
    tab[(3, 1)] = (I*d/(12*sqrt(14)), {
        1: 1.0, 3: -8/3 - 2*nu/3,
        4: pi + I*(-7/5 - 2*log(2)),
        5: 607/198 - 136*nu/99 - 247*nu**2/198}, {})
    tab[(4, 4)] = (-(8/9)*sqrt(5/7), {
        2: 1 - 3*nu, 4: -593/110 + 1273*nu/66 - 175*nu**2/22}, {})
    tab[(4, 3)] = (-9*I*d/(4*sqrt(70)), {3: 1 - 2*nu}, {})
    tab[(4, 2)] = (sqrt(5)/63, {
        2: 1 - 3*nu, 4: -437/110 + 805*nu/66 - 19*nu**2/22}, {})
    tab[(4, 1)] = (I*d/(84*sqrt(10)), {3: 1 - 2*nu}, {})
    tab[(5, 5)] = (625*I*d/(96*sqrt(66)), {3: 1 - 2*nu}, {})
    tab[(5, 3)] = (-9*I*d/32*sqrt(3/110), {3: 1 - 2*nu}, {})   # modulus verified (multipoles + 3PN flux)
    tab[(5, 1)] = (I*d/(288*sqrt(385)), {3: 1 - 2*nu}, {})

    NM = len(MODES)
    ell = np.zeros(NM, dtype=np.int64)
    mm = np.zeros(NM, dtype=np.int64)
    C = np.zeros((NM, N_AMP), dtype=np.complex128)
    CL = np.zeros((NM, N_AMP), dtype=np.complex128)
    for j, (l, m) in enumerate(MODES):
        pref, ser, serl = tab[(l, m)]
        ell[j], mm[j] = l, m
        for k, v in ser.items():
            C[j, k] = pref * v
        for k, v in serl.items():
            CL[j, k] = pref * v
    return ell, mm, C, CL


# --- Spin-weight -2 spherical harmonics (BFIS08, Eq. 2.4) ---
def swsh_m2(ell, m, theta, phi):  # REFERENCE: Goldberg, Macfarlane, Newman, Rohrlich & Sudarshan,
                                  #             J. Math. Phys. 8, 2155 (1967) [explicit formula for _s Y_lm, s = -2]   
    """_{-2}Y_lm(theta, phi) = sqrt((2l+1)/4pi) d_2^{lm}(theta) e^{i m phi}."""
    k1 = max(0, m - 2)
    k2 = min(ell + m, ell - 2)
    s = 0.0
    num = sqrt(factorial(ell+m) * factorial(ell-m) * factorial(ell+2) * factorial(ell-2))
    ch, sh = cos(theta/2), sin(theta/2)
    for k in range(k1, k2 + 1):
        den = factorial(k - m + 2) * factorial(ell + m - k) * factorial(ell - k - 2)
        s += ((-1)**k / factorial(k)) * num / den * ch**(2*ell + m - 2*k - 2) * sh**(2*k - m + 2)
    return sqrt((2*ell + 1) / (4*pi)) * s * np.exp(1j * m * phi)


def angular_factors(ell, mm, iota, phi_obs):  # REFERENCE: LIGO-T070072 (arXiv:0709.0093), Eq. (II.6) [decomposition]
                                              # + Eq. (II.7)-(II.8) [explicit SWSH formula]   
    """For each mode (l, m>0):  Yp = Y_lm(iota, phi_obs)  and  Ym = (-1)^l * Y_{l,-m}(iota, phi_obs), so that
        h+ - i hx = sum_modes [ h_lm * Yp + conj(h_lm) * Ym ]."""
    Yp = np.zeros(len(ell), dtype=np.complex128)
    Ym = np.zeros(len(ell), dtype=np.complex128)
    for j in range(len(ell)):
        Yp[j] = swsh_m2(int(ell[j]), int(mm[j]), iota, phi_obs)
        Ym[j] = (-1)**int(ell[j]) * swsh_m2(int(ell[j]), -int(mm[j]), iota, phi_obs)
    return Yp, Ym


# --- Harmonic-coordinate relation between separation and frequency (only to reconstruct r1, r2) ---
def gamma_of_x(x, nu):  # REFERENCE: Blanchet, Faye, Iyer & Sinha, CQG 25, 165003 (2008), Eq. (6.6)
                        #   [2PN inversion of omega^2(gamma) in harmonic coords; 3PN term dropped]
    """gamma = G m/(r c^2) in harmonic coordinates, at 2PN (BFIS08 Eq. 6.6 without the 3PN term)."""
    return x * (1.0 + x * (1.0 - nu/3.0) + x**2 * (1.0 - 65.0*nu/12.0))


def dgamma_dx(x, nu):  # REFERENCE: derivative of gamma_of_x (Blanchet, Faye, Iyer & Sinha, CQG 25, 165003 (2008), Eq. 6.6)
    """d(gamma)/dx for gamma_of_x."""
    return 1.0 + 2.0 * x * (1.0 - nu/3.0) + 3.0 * x**2 * (1.0 - 65.0*nu/12.0)

# Graviational-Wave Data Analysis: PSD, Whitening, Filtering & Matched Filtering

def estimate_psd_welch(strain, dt, segment_s=4.0):
    """
    One-sided Power Spectral Density S_n(f) via Welch's overlapped segment averaging.
    REFERENCE: Welch, IEEE Trans. Audio Electroacoust. 15, 70-73 (1967);
               Allen et al., Phys. Rev. D 85, 122006 (2012) [FINDCHIRP PSD estimation].
    """
    fs = 1.0 / dt
    return signal.welch(strain, fs=fs, nperseg=int(round(segment_s * fs)))


def whiten_strain(strain, dt, freqs_psd, psd):
    """
    Frequency-domain whitening: h_w(f) = h(f) / sqrt(S_n(f) / (2 * dt)).
    Divides each Fourier mode by the noise amplitude spectral density so stationary
    colored detector noise becomes unit-variance white Gaussian noise.
    REFERENCE: Allen et al., Phys. Rev. D 85, 122006 (2012), Sec. II;
               Abbott et al., Class. Quantum Grav. 33, 134001 (2016) [GW150914 data guide].
    """
    hf = fft.rfft(strain)
    freqs_fft = fft.rfftfreq(len(strain), d=dt)
    psd_interp = np.interp(freqs_fft, freqs_psd, psd)
    white_hf = hf / np.sqrt(psd_interp / (dt / 2.0))
    return fft.irfft(white_hf, n=len(strain))


def bandpass_filter(strain, f_low, f_high, dt, order=4):
    """
    Zero-phase forward-backward Butterworth bandpass filter (e.g., 35-350 Hz for GW150914)
    to suppress low-frequency seismic noise and high-frequency quantum shot noise.
    REFERENCE: Abbott et al. (LIGO/Virgo), Phys. Rev. Lett. 116, 061102 (2016), Sec. II & Fig. 1.
    """
    fs = 1.0 / dt
    nyquist = 0.5 * fs
    b, a = signal.butter(order, [f_low / nyquist, f_high / nyquist], btype="band")
    return signal.filtfilt(b, a, strain)


def matched_filter_2pol(data, hp, hc, dt, search_s=0.05, win_pre=0.18, win_post=0.05):
    """
    Analytically maximizes the normalized Match Score (overlap) over coalescence phase phi_c
    and overall amplitude A via Gram-Schmidt orthonormalization of (h_+, h_x), while
    sweeping over time shift Delta_t in [-search_s, +search_s].
    REFERENCE: Maggiore, Gravitational Waves Vol. 1 (2007), Sec. 7.3 (Eq. 7.43-7.55);
               Owen & Sathyaprakash, Phys. Rev. D 60, 022002 (1999).
    """
    peak_det = int(np.argmax(np.abs(data)))
    peak_sim = int(np.argmax(np.hypot(hp, hc)))

    i0 = peak_det - int(round(win_pre / dt))
    i1 = peak_det + int(round(win_post / dt))
    d_win = data[i0:i1]
    d_norm = np.linalg.norm(d_win)
    n_win = len(d_win)

    base_start = peak_sim - int(round(win_pre / dt))
    max_shift = int(round(search_s / dt))

    best = {"match": -1.0}
    for shift in range(-max_shift, max_shift + 1):
        s0 = base_start - shift
        s1 = s0 + n_win
        if s0 < 0 or s1 > len(hp):
            continue

        p = hp[s0:s1]
        c = hc[s0:s1]
        n_p = np.linalg.norm(p)
        if n_p < 1e-12:
            continue

        # Orthonormal basis {e1, e2} spanning the (h+, hx) template plane
        e1 = p / n_p
        c_orth = c - np.dot(c, e1) * e1
        n_c = np.linalg.norm(c_orth)
        e2 = c_orth / n_c if n_c > 1e-12 else np.zeros_like(e1)

        c1 = np.dot(d_win, e1)
        c2 = np.dot(d_win, e2)
        h_opt = c1 * e1 + c2 * e2
        match = float(np.hypot(c1, c2) / d_norm)

        if match > best["match"]:
            best = {
                "match": match,
                "phi_c": float(np.arctan2(c2, c1)),
                "dt_shift_ms": float(shift * dt * 1e3),
                "h_opt": h_opt,
                "residual": d_win - h_opt,
                "t_win": (np.arange(i0, i1) - peak_det) * dt,
                "d_win": d_win,
                "peak_det": peak_det,
            }
    return best
