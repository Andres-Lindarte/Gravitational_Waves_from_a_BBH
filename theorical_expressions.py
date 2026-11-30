"""
theorical_expressions.py  --  Theorical expressions for the inspiral of a binary black hole system.
=================================================================
Notation (G = c = 1, m = m1 + m2 = 1)
    nu    = m1 m2 / m^2           (Simetric mass ratio, 0 < nu <= 1/4)
    delta = (m1 - m2) / m         (>= 0 if m1 >= m2)
    x     = (m*omega)^(2/3),   y = sqrt(x)
    L     = ln(16 x)               (The only log that appears up to 3.5PN)

`pn_order` is meassure in SEMI-ORDERS: 0=0PN, 1=0.5PN, ..., 6=3PN, 7=3.5PN.
A serie in y = sqrt(x) is saved as an array of length 8 (powers y^0..y^7).
"""
from math import pi, sqrt, log, factorial, cos, sin
import numpy as np
from utils import EULER_GAMMA
import utils as utl

NK = 8 # powers y^0 ... y^7


# --- System of diferential equation and stopping condition ---
def taylort4_rhs(t, y, nu): # REFERENCE: Buonanno, 2009, Eq. 3.5a and Eq. 3.6
    """ System of ODE's to solve numerically. Taylor T4 3.5PN
    """
    x, phi = y
    # Validates if x is no physical
    if np.any(np.asarray(x) <= 0.0):
        return [np.nan, np.nan]
    
    # Post-Newtonian 3.5PN coefcicients (G=c=m=1)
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

    # 3.5PN polynomial in x
    v = np.sqrt(x) # Precalculates x^(1/2) for efficiency
    poly = (
        1.0
        + c1 * x
        + c15 * x * v
        + c2 * (x**2)
        + c25 * (x**2) * v
        + c3 * (x**3)
        + c35 * (x**3) * v
    )

    dx_dt = (64.0 / 5.0) * nu * (x**5) * poly
    dphi_dt = x * v  # x^(3/2)

    return [dx_dt, dphi_dt]


def ISCO_stop(t, y, nu): # REFERENCE: Maggiore, Gravitational Waves V1, Sec. 4.1.1, Eq. 4.38 
    """Event funtion to stop the integration (ISCO Schwarzschild)
    """
    return y[0] - (1/6) # stops if x == 1/6 (ISCO Schwarzschild)
ISCO_stop.terminal = True # stops if ISCO_stop == 0
ISCO_stop.direction = 1 # only stops if x is increasing



# --- Post-Newtonian parameter, energy and flux (Quasy-circular orbits, 3.5PN) ---
def post_newtonian_parameters(f_gw, s_per_code): # REFERENCE: 
    return (np.pi * f_gw * s_per_code) ** (2.0 / 3.0) # x = (m ω)^(2/3), ω = π f_gw


def energy_coeffs(nu, pn_order=6): # REFERENCE: 
    """E(x) = -(nu x / 2) * sum_n e[n] x^n   [en unidades de m c^2, m=1].
    Devuelve e[0..3] (potencias ENTERAS de x). No hay términos semienteros
    en la parte conservativa hasta 3PN; `pn_order` recorta 2n <= pn_order."""
    e = np.array([
        1.0,
        -(3/4 + nu/12),
        -(27/8 - 19*nu/8 + nu**2/24),
        -(675/64 - (34445/576 - 205*pi**2/96)*nu + 155*nu**2/96 + 35*nu**3/5184),
    ])
    for n in range(4):
        if 2*n > pn_order:
            e[n] = 0.0
    return e


def flux_coeffs(nu, pn_order=7): # REFERENCE:
    """F(x) = (32/5) nu^2 x^5 * sum_k (f[k] + fl[k] L) y^k ,  L = ln(16x).
    Devuelve (f, fl), ambos de longitud 8."""
    g = EULER_GAMMA
    f = np.zeros(NK)
    fl = np.zeros(NK)
    f[0] = 1.0
    f[2] = -(1247/336 + 35*nu/12)
    f[3] = 4*pi
    f[4] = -44711/9072 + 9271*nu/504 + 65*nu**2/18
    f[5] = -(8191/672 + 583*nu/24)*pi
    f[6] = (6643739519/69854400 + 16*pi**2/3 - 1712*g/105
            + (-134543/7776 + 41*pi**2/48)*nu - 94403*nu**2/3024 - 775*nu**3/324)
    fl[6] = -856/105
    f[7] = (-16285/504 + 214745*nu/1728 + 193385*nu**2/3024)*pi
    f[pn_order+1:] = 0.0
    fl[pn_order+1:] = 0.0
    return f, fl



# --- Cinematic reconstruction ---
def cinem_rec(x, phi, m1_Msun, m2_Msun): # REFERENCE: 
    m, nu, _ = utl.mass_params(m1_Msun, m2_Msun)
    # Evaluates dxdt over the solution points 
    xdot = taylort4_rhs(0.0, [x, phi], nu)[0] # Extract only the first component (dxdt)
    gam = gamma_of_x(x, nu)     # Function from theorical_expressions.py
    r = 1.0 / gam
    # Uses the chain rule 
    rdot = dgamma_dx(x, nu) / gam**2 * xdot   # Function from theorical_expressions.py
    omega = x**1.5
    # Director vectors 
    nvec = np.stack([np.cos(phi), np.sin(phi), np.zeros_like(phi)], 1)
    lam = np.stack([-np.sin(phi), np.cos(phi), np.zeros_like(phi)], 1)
    dr = r[:, None] * nvec
    dv = rdot[:, None] * nvec + (r * omega)[:, None] * lam
    X1, X2 = m1_Msun / m, m2_Msun / m

    r1, r2 = X2*dr, -X1*dr
    v1, v2 = X2*dv, -X1*dv

    return r1, r2, v1, v2


# --- Modes h_lm ---
#    h_lm = (2 m nu x / R) sqrt(16 pi/5) * H_lm(x) * exp(-i m psi)
#    H_lm(x) = sum_k (C[k] + CL[k] L) y^k      (C, CL complex; includes the factor sqrt(16 pi/5) and the prefactor 2 m nu x / R)
MODES = [(2, 2), (2, 1), (3, 3), (3, 2), (3, 1),
         (4, 4), (4, 3), (4, 2), (4, 1),
         (5, 5), (5, 3), (5, 1)]
# Omitted on purpose (aport < 1e-3 of h22 over the inspirall): (5,4), (5,2), ℓ>=6 y m=0 (DC memory).


def mode_table(nu, delta, amp_pn=6): # REFERENCE:
    """Outputs (ell[NM], m[NM], C[NM,NK], CL[NM,NK]) with H_lm truncated to y^k, k<=amp_pn.
    h22 reaches to 3PN (k=6); the subdominant modes reaches to y^5 (2.5PN) as maximum."""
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
    tab[(5, 3)] = (-9*I*d/32*sqrt(3/110), {3: 1 - 2*nu}, {})   # módulo verificado (multipolos + flujo 3PN)
    tab[(5, 1)] = (I*d/(288*sqrt(385)), {3: 1 - 2*nu}, {})

    NM = len(MODES)
    ell = np.zeros(NM, dtype=np.int64)
    mm = np.zeros(NM, dtype=np.int64)
    C = np.zeros((NM, NK), dtype=np.complex128)
    CL = np.zeros((NM, NK), dtype=np.complex128)
    for j, (l, m) in enumerate(MODES):
        pref, ser, serl = tab[(l, m)]
        ell[j], mm[j] = l, m
        for k, v in ser.items():
            if k <= amp_pn:
                C[j, k] = pref * v
        for k, v in serl.items():
            if k <= amp_pn:
                CL[j, k] = pref * v
    return ell, mm, C, CL



# --- Spherical harmonics of spin weight -2  (BFIS08, Eq. 2.4) ---
def swsh_m2(ell, m, theta, phi): # REFERENCE: 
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


def angular_factors(ell, mm, iota, phi_obs): # REFERENCE: 
    """For each mode (l, m>0): Yp = Y_lm(iota, phi_obs) y
    Ym = (-1)^l * Y_{l,-m}(iota, phi_obs), then
        h+ - i hx = sum_modos [ h_lm * Yp + conj(h_lm) * Ym ]."""
    Yp = np.zeros(len(ell), dtype=np.complex128)
    Ym = np.zeros(len(ell), dtype=np.complex128)
    for j in range(len(ell)):
        Yp[j] = swsh_m2(int(ell[j]), int(mm[j]), iota, phi_obs)
        Ym[j] = (-1)**int(ell[j]) * swsh_m2(int(ell[j]), -int(mm[j]), iota, phi_obs)
    return Yp, Ym



# --- Harmonic relation separation-frequencies (only to reconstruct r1, r2) ---
def gamma_of_x(x, nu): # REFERENCE:
    """gamma = G m/(r c^2) en coordenadas armónicas, a 2PN (BFIS08 Eq. 6.6, sin el término 3PN)."""
    return x * (1.0 + x * (1.0 - nu/3.0) + x**2 * (1.0 - 65.0*nu/12.0))


def dgamma_dx(x, nu): # REFERENCE:
    return 1.0 + 2.0 * x * (1.0 - nu/3.0) + 3.0 * x**2 * (1.0 - 65.0*nu/12.0)
