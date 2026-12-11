"""
utils.py -- Constants, unit conversions and I/O helpers.

- Constants: EULER_GAMMA, C_SI, G_SI, GM_SUN, MSUN_KG, MPC_M, T_SUN, R_SUN_M, R_SUN_KM, E_SUN_J
- General functions:
    - mass_params(m1, m2) -> (m, nu, delta):
        Total mass, symmetric mass ratio and relative mass difference.
    - to_physical(m_tot_Msun, DL_Mpc=None) -> dict:
        Conversion factors from code units (G = c = m = 1) to SI units.
- Stage 1 input/output functions (Stage 1 = run_binary_time_evolution.py, TaylorT4 3.5PN):
    - save_stage1(path, d):
        Saves the Stage 1 result dictionary to a .npz file.
    - load_stage1(path) -> dict:
        Loads a Stage 1 .npz file (floats cast to Python floats, strings to str).
    - validate_stage1(d, min_steps_per_orbit=50) -> bool:
        Checks the Stage 1 data against the input contract, raising ValueError with a clear message otherwise.
- Stage 2 output functions:
    - save_h_sim(path, out, meta):
        Saves the Stage 2 waveform to a .npz file (input of Stage 3). Metadata is also stored as JSON.
    - save_energy_balance(path, out):
        Saves the Stage 2 energy-balance data to a .npz file.
"""
import csv
import json
from math import pi
import numpy as np
from scipy import signal

# --- Optional Numba support ---
# `njit` is a no-op decorator when Numba is not installed, so the same source runs with or without it
# (pure Python fallback). HAVE_NUMBA tells the callers whether the compiled path is really available.
try:
    from numba import njit
    HAVE_NUMBA = True
except ImportError:                      # pragma: no cover
    HAVE_NUMBA = False

    def njit(*args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return lambda f: f

# --- Constants (SI) ---
#   Euler-Mascheroni constant
EULER_GAMMA = 0.5772156649015329
#   Speed of light [m/s]
C_SI     = 299792458.0
#   Gravitational constant [m^3 kg^-1 s^-2]
G_SI     = 6.67430e-11
#   Gravitational parameter of the Sun, G*Msun [m^3 s^-2]
GM_SUN   = 1.32712440018e20
#   Mass of the Sun [kg]
MSUN_KG  = GM_SUN / G_SI
#   Megaparsec [m]
MPC_M    = 3.0856775814913673e22
#   Solar-mass units in code units (G = c = m = 1)
T_SUN    = GM_SUN / C_SI**3            # G Msun/c^3  [s]      ~ 4.9255e-6
R_SUN_M  = GM_SUN / C_SI**2            # G Msun/c^2  [m]      ~ 1476.6
R_SUN_KM = R_SUN_M / 1e3
E_SUN_J  = MSUN_KG * C_SI**2           # Msun c^2    [J]


# --- General functions ---
def mass_params(m1, m2):
    """Returns (m, nu, delta): total mass, symmetric mass ratio and (m1 - m2)/m (>= 0 if m1 >= m2)."""
    m = m1 + m2
    nu = m1 * m2 / m**2
    delta = (m1 - m2) / m
    return m, nu, delta


def to_physical(m_tot_Msun, DL_Mpc=None):
    """Factors to go from code units (G = c = m = 1) to SI. Stage 3 and ParaView use the same numbers.
        t_phys[s]   = t_code * s_per_code        (s_per_code  = G m/c^3)
        L_phys[km]  = L_code * km_per_code       (km_per_code = G m/c^2)
        h           = h_code * strain_scale      (strain_scale = G m/(c^2 D_L))
        E[Msun c^2] = E_code * m_tot_Msun"""
    out = dict(s_per_code=m_tot_Msun * T_SUN,
               km_per_code=m_tot_Msun * R_SUN_KM,
               Msun_per_code=m_tot_Msun)
    if DL_Mpc is not None:
        out["strain_scale"] = m_tot_Msun * R_SUN_M / (DL_Mpc * MPC_M)
    return out


# --- Stage 1 input/output functions ---
def save_stage1(path, d):
    """Saves the Stage 1 result dictionary to a .npz file."""
    np.savez(path, **{k: (np.ascontiguousarray(v) if isinstance(v, np.ndarray) else v) for k, v in d.items()})


def load_stage1(path):
    """Loads a Stage 1 .npz file written by save_stage1 (no pickles are allowed).
    Scalars m1_Msun, m2_Msun, dt, f_gw0 become Python floats and string fields become str."""
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    for k in ("m1_Msun", "m2_Msun", "dt", "f_gw0"):
        if k in d:
            d[k] = float(d[k])
    for k in ("integrator", "approximant"):
        if k in d:
            d[k] = str(d[k])
    return d


def _imr_errors(d):
    """Contract of the optional merger-ringdown block written by imr_engine.extend_to_imr (empty list if absent)."""
    keys = ("mr_t", "mr_f_gw", "mr_phi_gw", "mr_env", "mr_stage", "imr_t_isco", "imr_t_peak", "imr_t_end")
    present = [k in d for k in keys]
    if not any(present):
        return []
    if not all(present):
        return ["incomplete merger-ringdown data, missing: " + ", ".join(k for k in keys if k not in d)]
    t, f, ph, env, st = (np.asarray(d[k]) for k in ("mr_t", "mr_f_gw", "mr_phi_gw", "mr_env", "mr_stage"))
    if not (t.ndim == 1 and len(t) == len(f) == len(ph) == len(env) == len(st) and len(t) >= 4):
        return ["mr_t, mr_f_gw, mr_phi_gw, mr_env, mr_stage must be 1-D arrays of equal length (>= 4)"]
    errs = []
    if not all(np.all(np.isfinite(a.astype(float))) for a in (t, f, ph, env)):
        return ["merger-ringdown arrays contain NaN/inf"]
    if abs(t[0] - float(d["t"][-1])) > 1e-9 * max(1.0, abs(t[0])):
        errs.append("first mr_t sample must be the last inspiral sample (ISCO anchor)")
    if not np.all(np.diff(t) > 0):
        errs.append("mr_t is not strictly increasing")
    if not np.all(np.diff(ph) > 0):
        errs.append("mr_phi_gw is not strictly increasing")
    if np.any(np.diff(f) < -1e-12) or np.any(f <= 0):
        errs.append("mr_f_gw must be positive and non-decreasing")
    if np.any(env <= 0):
        errs.append("mr_env must be positive")
    if np.any(np.diff(st.astype(int)) < 0) or not set(np.unique(st).tolist()) <= {0, 1, 2}:
        errs.append("mr_stage must be non-decreasing with values in {0, 1, 2}")
    if not (t[0] < float(d["imr_t_peak"]) < t[-1]):
        errs.append("imr_t_peak must lie inside mr_t")
    return errs


def validate_stage1(d, min_steps_per_orbit=50):
    """Validates the Stage 1 data, raising ValueError with a clear message if the input breaks the contract.
    Contract:
        - t, x_pn, phi, m1_Msun and m2_Msun must be present.
        - If the merger-ringdown block (mr_*, imr_*) is present it must be complete and consistent (see _imr_errors).
        - t, x_pn, phi must be 1-D arrays of equal length (at least 10 samples) without NaN/inf.
        - t must be strictly increasing.
        - phi must be strictly increasing (unwrapped orbital phase).
        - x_pn must be in (0, 0.5] (G = c = m = 1 units) and strictly increasing (radiation reaction included).
        - There must be at least `min_steps_per_orbit` samples per orbit (2*pi / median(diff(phi)))."""
    missing = [k for k in ("t", "x_pn", "phi", "m1_Msun", "m2_Msun") if k not in d]
    if missing:
        raise ValueError("Invalid input for Stage 1:\n  - missing " + ", ".join(missing))
    t, x, phi = (np.asarray(d[k], dtype=float) for k in ("t", "x_pn", "phi"))
    errs = []
    if not (t.ndim == x.ndim == phi.ndim == 1 and len(t) == len(x) == len(phi)):
        errs.append("t, x_pn, phi must be 1-D arrays of equal length")
    elif len(t) < 10:
        errs.append("t, x_pn, phi must have at least 10 samples")
    for name, a in (("t", t), ("x_pn", x), ("phi", phi)):
        if not np.all(np.isfinite(a)):
            errs.append(f"{name} contains NaN/inf")
    for k in ("m1_Msun", "m2_Msun"):
        if not float(d[k]) > 0:
            errs.append(f"{k} must be positive")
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
        errs += _imr_errors(d)       # optional merger-ringdown block
    if errs:
        raise ValueError("Invalid input for Stage 1:\n  - " + "\n  - ".join(errs))
    return True


# --- Stage 2 output functions ---
def save_h_sim(path, out, meta):
    """h_sim.npz -> Stage 3. Arrays are float64; numeric metadata are stored as scalars and all of it as `meta_json`."""
    np.savez(path,
             t=out["t"], h_plus=out["h_plus"], h_cross=out["h_cross"], f_gw=out["f_gw"],
             **{k: np.float64(v) for k, v in meta.items()
                if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool)},
             meta_json=json.dumps(meta, default=float))


def save_energy_balance(path, out):
    """energy_balance.npz: orbital energy, radiated energy (from F and from the modes), residuals and fluxes.
    All arrays live on the INSPIRAL grid (the balance is a PN inspiral quantity), so `t` is saved from out["t_insp"],
    which is the inspiral part of the same time axis as h_sim.npz."""
    keys = ("x", "E_orb_mc2", "E_rad_F_mc2", "E_rad_h_mc2", "eps_F", "eps_h",
            "E_orb_Msun", "E_rad_F_Msun", "E_rad_h_Msun", "M_sys_Msun", "flux_F", "flux_h")
    np.savez(path, t=out["t_insp"], **{k: out[k] for k in keys})


# --- Stage 3 output functions ---

def load_h_sim(path="results/h_sim.npz"):
    """Loads h_sim.npz written by save_h_sim (Stage 2 -> Stage 3)."""
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    if "meta_json" in d:
        d["meta"] = json.loads(str(d["meta_json"]))
    for k, v in list(d.items()):
        if k not in ("t", "h_plus", "h_cross", "f_gw", "meta", "meta_json") and np.ndim(v) == 0:
            d[k] = float(v)
    return d


def validate_h_sim(d):
    """Validates the Stage 2 waveform contract (full 3.5PN IMR at uniform sampling)."""
    missing = [k for k in ("t", "h_plus", "h_cross", "f_gw") if k not in d]
    if missing:
        raise ValueError("Invalid h_sim.npz for Stage 3:\n  - missing " + ", ".join(missing))

    t, hp, hc, fgw = (np.asarray(d[k], dtype=float) for k in ("t", "h_plus", "h_cross", "f_gw"))
    errs = []
    if not (t.ndim == hp.ndim == hc.ndim == fgw.ndim == 1 and len(t) == len(hp) == len(hc) == len(fgw)):
        errs.append("t, h_plus, h_cross, f_gw must be 1-D arrays of equal length")
    elif len(t) < 10:
        errs.append("waveform arrays must have at least 10 samples")

    for name, a in (("t", t), ("h_plus", hp), ("h_cross", hc), ("f_gw", fgw)):
        if not np.all(np.isfinite(a)):
            errs.append(f"{name} contains NaN/inf")

    if not errs:
        dt_arr = np.diff(t)
        if not np.all(dt_arr > 0):
            errs.append("t is not strictly increasing")
        elif not np.allclose(dt_arr, dt_arr[0], rtol=1e-5):
            errs.append("t is not uniformly sampled")
        if not bool(int(d.get("is_imr", 0))):
            errs.append("h_sim.npz must be a complete IMR waveform (is_imr=1)")
        meta = d.get("meta", {})
        pn_flux = int(meta.get("pn_order_flux", d.get("pn_order_flux", 7)))
        if pn_flux != 7:
            errs.append(f"expected TaylorT4 3.5PN (pn_order_flux=7), got {pn_flux}")

    if errs:
        raise ValueError("Invalid h_sim.npz for Stage 3:\n  - " + "\n  - ".join(errs))
    return True

# --- Signal-processing & conditioning helpers ---
def prepare_template_series(arr, dt_sim, dt_target, target_len, already_tapered=True, taper_start_s=0.10):
    """Resamples if needed, applies a Hann start taper if not already tapered, and zero-pads to center."""
    if not np.isclose(dt_sim, dt_target):
        num_samples = int(round(len(arr) * (dt_sim / dt_target)))
        arr = signal.resample(arr, num_samples)

    out = np.asarray(arr, dtype=float).copy()
    if not already_tapered:
        n_start = min(int(round(taper_start_s / dt_target)), len(out) // 4)
        if n_start > 1:
            ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(n_start) / n_start))
            out[:n_start] *= ramp

    if len(out) < target_len:
        pad = target_len - len(out)
        out = np.pad(out, (pad // 2, pad - pad // 2))
    return out[:target_len]


def measure_cross_correlation_delay(t_ref, sig_ref, t_other, sig_other, dt, window_s=0.05):
    """Measures time delay (ms) maximizing cross-correlation within [-window_s, window_s]."""
    mask_ref = (t_ref >= -window_s) & (t_ref <= window_s)
    mask_oth = (t_other >= -window_s) & (t_other <= window_s)
    seg_ref = sig_ref[mask_ref]
    seg_oth = sig_other[mask_oth]

    corr = signal.correlate(seg_ref, seg_oth, mode="full")
    lags = signal.correlation_lags(len(seg_ref), len(seg_oth), mode="full")
    best_lag = int(lags[int(np.argmax(corr))])
    delay_ms = float(best_lag * dt * 1e3)

    t_coinc_ms = t_ref[mask_ref] * 1e3
    other_shifted = np.interp(t_coinc_ms, t_other[mask_oth] * 1e3 + delay_ms, seg_oth)
    return delay_ms, t_coinc_ms, seg_ref, seg_oth, other_shifted

def save_validation_bundle(path, bundle):
    """Saves the Role 3 validation bundle dictionary to a .npz file."""
    np.savez(
        path,
        **{k: (np.ascontiguousarray(v) if isinstance(v, np.ndarray) else v) for k, v in bundle.items()},
    )

