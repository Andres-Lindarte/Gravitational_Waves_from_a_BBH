"""
utils.py -- Constants, units and general use functions.

- Constants: c, G, GM_SUN, MSUN_KG, MPC_M, T_SUN, R_SUN_M, R_SUN_KM, E_SUN_J
- General functions:
    - mass_params(m1, m2) -> (m, nu, delta):
        Calculates total mass, symmetric mass ratio and mass difference ratio.
    - to_physical(m_tot_Msun, DL_Mpc=None) -> dict:
        Returns conversion factors from code units (G=c=m=1) to SI units.
- Rol 1 input/output functions:
    - load_rol1(path) -> dict:
        Loads Rol 1 output from a .npz file and normalizes it to ensure x_pn and phi are present.
    - normalize_rol1(d) -> dict:
        Ensures that x_pn and phi are present in the Rol 1 data, deriving them from r1, r2, v1, v2 if necessary.
    - validate_rol1(d, min_steps_per_orbit=50) -> bool:
        Validates the Rol 1 data, raising ValueError with a clear message if the input does not meet the contract.
- Rol 2 output functions:
    - save_h_sim(path, out, meta):
        Saves the Rol 2 output to a .npz file for use in Rol 3 and ParaView. Includes meta information as JSON.
    - save_energy_balance(path, out):
        Saves the energy balance data from Rol 2 to a .npz file.
"""
import json
from math import pi
import numpy as np

# --- Constants (SI) ---
#   Euler-Maruyama constant
EULER_GAMMA = 0.5772156649015329
#   Light speed (SI units)
C_SI     = 299792458.0
#   Gravitational constant (SI units)
G_SI     = 6.67430e-11
#   Gravitational parameter of the Sun (SI units)
GM_SUN   = 1.32712440018e20            # m^3 s^-2
#   Mass of the Sun (SI units)
MSUN_KG  = GM_SUN / G_SI
#   Megaparsec (SI units)
MPC_M    = 3.0856775814913673e22
#  Time and length units in code units (G=c=m=1)
T_SUN    = GM_SUN / C_SI**3            # G Msun/c^3  [s]      ~ 4.9255e-6
R_SUN_M  = GM_SUN / C_SI**2            # G Msun/c^2  [m]      ~ 1476.6
R_SUN_KM = R_SUN_M / 1e3
E_SUN_J  = MSUN_KG * C_SI**2           # Msun c^2    [J]


# --- General functions ---
def mass_params(m1, m2):
    m = m1 + m2
    nu = m1 * m2 / m**2
    delta = (m1 - m2) / m
    return m, nu, delta


def to_physical(m_tot_Msun, DL_Mpc=None):
    """Factors to change from units G=c=m=1 to SI. Rol 3 y ParaView use the same numbers.
        t_phys[s]  = t_code  * s_per_code        (s_per_code = G m/c^3)
        L_phys[km] = L_code  * km_per_code       (km_per_code = G m/c^2)
        h          = h_code  * strain_scale      (strain_scale = G m/(c^2 D_L))
        E[Msun c^2]= E_code  * m_tot_Msun"""
    out = dict(s_per_code=m_tot_Msun * T_SUN,
               km_per_code=m_tot_Msun * R_SUN_KM,
               Msun_per_code=m_tot_Msun)
    if DL_Mpc is not None:
        out["strain_scale"] = m_tot_Msun * R_SUN_M / (DL_Mpc * MPC_M)
    return out


# --- Rol 1 input/output functions ---
def load_rol1(path):
    """Loads Rol 1 output from a .npz file and normalizes it to ensure x_pn and phi are present."""
    z = np.load(path, allow_pickle=False)
    # Convert to float for all numeric values, and ensure m1, m2, dt, f_gw0 are floats
    d = {k: z[k] for k in z.files}
    for k in ("m1_Msun", "m2_Msun", "dt", "f_gw0"):
        if k in d:
            d[k] = float(d[k])
    return normalize_rol1(d)

# NOTE: It can be deleted 
def normalize_rol1(d):
    d = dict(d)
    if "x_pn" not in d or "phi" not in d:
        need = ("r1", "r2", "v1", "v2")
        if not all(k in d for k in need):
            raise ValueError("Rol 1 debe entregar (x_pn, phi) o bien (r1, r2, v1, v2).")
        dr = np.asarray(d["r1"]) - np.asarray(d["r2"])
        dv = np.asarray(d["v1"]) - np.asarray(d["v2"])
        r2 = dr[:, 0]**2 + dr[:, 1]**2
        omega = (dr[:, 0]*dv[:, 1] - dr[:, 1]*dv[:, 0]) / r2
        d["phi"] = np.unwrap(np.arctan2(dr[:, 1], dr[:, 0]))
        d["x_pn"] = np.abs(omega)**(2.0/3.0)
    return d


def validate_rol1(d, min_steps_per_orbit=50):
    """Validates the Rol 1 data, raising ValueError with a clear message if the input does not meet the contract.
    Contract:
        - t, x_pn, phi must be 1-D arrays of equal length.
        - t must be strictly increasing.
        - phi must be monotonically increasing (unwrapped).
        - x_pn must be in (0, 0.5] (G=c=m=1 units).
        - There must be at least `min_steps_per_orbit` samples per orbit (2*pi / median(diff(phi))).
        - m1_Msun and m2_Msun must be present."""
    t, x, phi = (np.asarray(d[k], dtype=float) for k in ("t", "x_pn", "phi"))
    errs = []
    if not (t.ndim == x.ndim == phi.ndim == 1 and len(t) == len(x) == len(phi)):
        errs.append("t, x_pn, phi must be 1-D arrays of equal length")
    if len(t) < 10:
        errs.append("t, x_pn, phi must have at least 10 samples")
    for name, a in (("t", t), ("x_pn", x), ("phi", phi)):
        if not np.all(np.isfinite(a)):
            errs.append(f"{name} contains NaN/inf")
    if not errs:
        if not np.all(np.diff(t) > 0):
            errs.append("t is not strictly increasing")
        if not np.all(np.diff(phi) > 0):
            errs.append("phi is not monotonically increasing (unwrapped)")
        if np.any(x <= 0) or np.any(x > 0.5):
            errs.append("x_pn out of (0, 0.5] range (G=c=m=1 units)")
        steps = 2*pi / np.median(np.diff(phi))
        if steps < min_steps_per_orbit:
            errs.append(f"only ~{steps:.0f} steps per orbit (< {min_steps_per_orbit})")
        if not np.all(np.diff(x) > 0):
            errs.append("x_pn does not increase with t: did you include the radiation reaction?")
    for k in ("m1_Msun", "m2_Msun"):
        if k not in d:
            errs.append(f"missing {k}")
    if errs:
        raise ValueError("Invalid input for Rol 1:\n  - " + "\n  - ".join(errs))
    return True


# --- Rol 2 output functions ---
def save_h_sim(path, out, meta):
    """h_sim.npz  ->  Rol 3.  Arrays float64; `meta_json` with all parameters."""
    np.savez(path,
             t=out["t"], h_plus=out["h_plus"], h_cross=out["h_cross"], f_gw=out["f_gw"],
             **{k: np.float64(v) for k, v in meta.items()
                if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool)},
             meta_json=json.dumps(meta, default=float))


def save_energy_balance(path, out):
    keys = ("t", "x", "E_orb_mc2", "E_rad_F_mc2", "E_rad_h_mc2", "eps_F", "eps_h",
            "E_orb_Msun", "E_rad_F_Msun", "E_rad_h_Msun", "M_sys_Msun", "flux_F", "flux_h")
    np.savez(path, **{k: out[k] for k in keys})
