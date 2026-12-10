"""
imr_extension.py -- Merger and ringdown extension of the Stage 1 inspiral (TaylorT4 3.5PN).

Takes the dictionary / .npz written by run_binary_time_evolution.py (inspiral, ends at the Schwarzschild ISCO) and
appends a phenomenological merger and ringdown, following extension_proposal.py. The inspiral itself is NOT recomputed.

Units: G = c = m = 1 (m = m1 + m2, the initial total mass): time in G m/c^3, GW frequency in c^3/(G m), the
envelope is dimensionless. Every stage is a pure function of time, so the same functions can be evaluated on any grid.

Model (all stages are tied together with C0 continuity in phase and envelope, C1 in the frequency at the ISCO):
    inspiral : f_gw = x^(3/2)/pi, GW phase = 2 phi, envelope ∝ x (Newtonian scaling, normalized to 1 at the ISCO).
    merger   : f_gw(t) is a cubic Hermite bridge from f_isco (slope = df/dt at the ISCO) to f_qnm (zero slope) lasting
               T_merger. The envelope keeps the Newtonian scaling A ∝ x ∝ f^(2/3):  env = (f/f_isco)^(2/3).
               The GW phase is the EXACT integral of the cubic (no quadrature error).
    ringdown : constant frequency f_qnm, envelope env_peak * exp(-(t - t_peak)/tau_rd) (damped (2,2,0) Kerr QNM),
               with f_qnm and tau_rd from the remnant fits (theorical_expressions.remnant_and_qnm_analytical).
t = t_peak (end of the merger bridge, maximum of the envelope) separates merger from ringdown.

Keys added to the Stage 1 dictionary by extend_to_imr (all numeric arrays are float64 except mr_stage):
    mr_t, mr_f_gw, mr_phi_gw, mr_env, mr_stage   merger+ringdown arrays. The FIRST sample is the ISCO anchor (it is
                                                 the last inspiral sample); stage: 0 = inspiral/ISCO anchor,
                                                 1 = merger, 2 = ringdown. mr_phi_gw is the GW phase (= 2 * orbital phase).
    imr_t_isco, imr_t_peak, imr_t_end            [G m/c^3]
    imr_t_merger, imr_n_tau_ringdown, imr_f_isco, imr_df_dt_isco, imr_slope_u, imr_slope_clipped
    remnant_*                                    everything returned by remnant_and_qnm_analytical
No positions/velocities (r1, r2, v1, v2) exist after the ISCO: the two-body picture ends there.
"""
import warnings
import numpy as np
from math import pi
import theoretical_expressions as thexp
import utils as utl
from scipy.integrate import solve_ivp


STAGE_INSPIRAL, STAGE_MERGER, STAGE_RINGDOWN = 0, 1, 2
MR_ARRAY_KEYS = ("mr_t", "mr_f_gw", "mr_phi_gw", "mr_env", "mr_stage")
IMR_SCALAR_KEYS = ("imr_t_isco", "imr_t_peak", "imr_t_end")

# --- Inspiral ---
def standard_binary_time_evolution(t_0, t_f, dt, f_gw_0, m1_Msun, m2_Msun):
    """Solves TaylorT4 3.5PN with solve_ivp (RK45) from f_gw_0 [Hz] until the ISCO or until t_f.

    t_0, t_f, dt are in code units (G m/c^3). The output is sampled every `dt` and, if the ISCO is reached,
    one last sample is appended exactly at the ISCO event."""
    m, nu, _ = utl.mass_params(m1_Msun, m2_Msun)    # nu = 0.25 for equal masses (GW150914: 0.247)
    s_per_code = m * utl.T_SUN
    x0 = thexp.post_newtonian_parameters(f_gw_0, s_per_code)
    if x0 >= thexp.X_ISCO:
        raise ValueError(f"f_gw0 = {f_gw_0} Hz is at or above the ISCO frequency for m = {m} Msun (x0 = {x0:.4f} >= 1/6)")

    # Output grid: t_0 + k*dt, never beyond t_f (np.arange(t_0, t_f+dt, dt) can overshoot t_f by rounding)
    n_out = int(np.floor((t_f - t_0) / dt + 1e-9)) + 1
    t_eval = t_0 + dt * np.arange(n_out)

    print("Solving the TaylorT4 3.5PN ODEs with solve_ivp (RK45)...")
    sol = solve_ivp(thexp.taylort4_rhs, t_span=[t_0, t_f], y0=[x0, 0.0], t_eval=t_eval,
                    events=thexp.ISCO_stop, args=(nu,), method="RK45",
                    rtol=1e-9, atol=1e-11, first_step=1.0)
    if sol.status == -1:
        raise RuntimeError(f"solve_ivp failed: {sol.message}")

    t, x, phi = sol.t, sol.y[0], sol.y[1]
    if sol.status == 1 and sol.t_events[0].size:       # ISCO reached: append the exact event point
        t_isco = float(sol.t_events[0][0])
        x_isco, phi_isco = (float(v) for v in sol.y_events[0][0])
        if t_isco > t[-1]:
            t, x, phi = np.append(t, t_isco), np.append(x, x_isco), np.append(phi, phi_isco)
    else:
        warnings.warn(f"The ISCO was not reached before t_f = {t_f:g}; the inspiral is incomplete (increase --tf).")

    # Kinematic reconstruction of both bodies
    r1, r2, v1, v2 = thexp.cinem_rec(x, phi, m1_Msun, m2_Msun)

    return dict(t=t, x_pn=x, phi=phi, r1=r1, r2=r2, v1=v1, v2=v2,
                m1_Msun=m1_Msun, m2_Msun=m2_Msun, integrator="RK45", approximant="TaylorT4 3.5PN",
                dt=dt, f_gw0=f_gw_0)

# --- State of the system at the end of the inspiral ---
def gw_frequency_of_x(x):
    """f_gw in code units: omega = x^(3/2) and f_gw = omega/pi (the (2,2) mode radiates at twice the orbital frequency)."""
    return x**1.5 / np.pi


def gw_frequency_rate(x, nu):
    """df_gw/dt in code units at post-Newtonian parameter x (chain rule with the TaylorT4 3.5PN dx/dt)."""
    return 1.5 * np.sqrt(x) * float(thexp.xdot_taylort4(x, nu)) / np.pi


def inspiral_end_state(d, atol=1e-6):
    """Orbital state at the last inspiral sample, which must be the ISCO (x = 1/6).
    Returns t_isco, x_isco, phi_gw_isco (= 2 phi), f_isco, df_dt_isco, m_tot_Msun, nu."""
    x = np.asarray(d["x_pn"], float)
    if abs(x[-1] - thexp.X_ISCO) > atol:
        raise ValueError(f"The inspiral does not end at the ISCO (x_final = {x[-1]:.6f}, expected 1/6): "
                         "cannot attach the merger. Increase --tf so that the integration reaches the ISCO.")
    m, nu, _ = utl.mass_params(float(d["m1_Msun"]), float(d["m2_Msun"]))
    xi = float(x[-1])
    return dict(t_isco=float(d["t"][-1]), x_isco=xi, phi_gw_isco=2.0 * float(d["phi"][-1]),
                f_isco=float(gw_frequency_of_x(xi)), df_dt_isco=gw_frequency_rate(xi, nu),
                m_tot_Msun=m, nu=nu)


# --- Merger bridge: cubic Hermite interpolation of the GW frequency ---
def hermite_basis(u):
    """Cubic Hermite basis on u in [0, 1]: h00 (value at 0), h10 (slope at 0), h01 (value at 1). The slope at 1 is zero."""
    u = np.asarray(u, dtype=float)
    return (2*u**3 - 3*u**2 + 1.0), (u**3 - 2*u**2 + u), (-2*u**3 + 3*u**2)


def hermite_basis_integral(u):
    """Exact antiderivatives (from 0) of hermite_basis: H00, H10, H01."""
    u = np.asarray(u, dtype=float)
    return (u**4/2 - u**3 + u), (u**4/4 - 2*u**3/3 + u**2/2), (-u**4/2 + u**3)


def merger_start_slope(df_dt_isco, t_merger, f_isco, f_qnm):
    """Slope df/du of the bridge at u = 0 (u = (t - t_isco)/t_merger), in units of frequency.
    It would be df_dt_isco * t_merger to make f(t) C1 at the ISCO, but it is clipped to [0, 2.5 (f_qnm - f_isco)]:
    with a zero slope at the end, a cubic Hermite bridge is guaranteed monotone (Fritsch-Carlson) only for
    s0 <= 3 (f_qnm - f_isco); the factor 2.5 keeps a safety margin. Returns (s0, was_clipped)."""
    delta_f = f_qnm - f_isco
    if delta_f <= 0.0:
        raise ValueError(f"f_qnm = {f_qnm:.5f} must be above f_isco = {f_isco:.5f} (code units)")
    raw = df_dt_isco * t_merger
    s0 = float(np.clip(raw, 0.0, 2.5 * delta_f))
    return s0, bool(s0 != raw)


def merger_frequency(u, f_isco, s0, f_qnm):
    """GW frequency of the bridge, code units: f(u) = f_isco h00 + s0 h10 + f_qnm h01."""
    h00, h10, h01 = hermite_basis(u)
    return f_isco * h00 + s0 * h10 + f_qnm * h01


def merger_phase(u, t_merger, f_isco, s0, f_qnm):
    """GW phase accumulated since the ISCO, Phi(u) - Phi_isco = 2 pi t_merger * int_0^u f du' (exact, closed form)."""
    H00, H10, H01 = hermite_basis_integral(u)
    return 2.0 * pi * t_merger * (f_isco * H00 + s0 * H10 + f_qnm * H01)


def merger_envelope(f, f_isco):
    """Envelope normalized to 1 at the ISCO, with the Newtonian scaling A ∝ x ∝ f^(2/3)."""
    return (np.asarray(f, dtype=float) / f_isco) ** (2.0 / 3.0)


def build_merger(state, f_qnm, t_merger, dt):
    """Samples the merger bridge at t_isco + k dt, k = 1..n_m. The duration is snapped to the grid, T = n_m dt, so
    the last sample is exactly the peak (u = 1) and the bridge duration, slope and phase are all consistent."""
    n_m = max(2, int(round(t_merger / dt)))
    T = n_m * dt
    s0, clipped = merger_start_slope(state["df_dt_isco"], T, state["f_isco"], f_qnm)
    k = np.arange(1, n_m + 1)
    u = k / n_m
    f = merger_frequency(u, state["f_isco"], s0, f_qnm)
    return dict(t=state["t_isco"] + k * dt, f=f,
                phi=state["phi_gw_isco"] + merger_phase(u, T, state["f_isco"], s0, f_qnm),
                env=merger_envelope(f, state["f_isco"]), t_merger=T, s0=s0, clipped=clipped)


# --- Ringdown: damped (2,2,0) quasinormal mode ---
def ringdown_envelope(t_since_peak, env_peak, tau_rd):
    """Exponentially damped envelope, continuous with the merger at the peak."""
    return env_peak * np.exp(-np.asarray(t_since_peak, dtype=float) / tau_rd)


def ringdown_phase(t_since_peak, f_qnm):
    """GW phase accumulated since the peak at the constant QNM frequency."""
    return 2.0 * pi * f_qnm * np.asarray(t_since_peak, dtype=float)


def build_ringdown(t_peak, phi_peak, env_peak, f_qnm, tau_rd, n_tau, dt):
    """Samples the ringdown at t_peak + k dt, k = 1..n_rd, with n_rd dt ≈ n_tau * tau_rd."""
    n_rd = max(2, int(round(n_tau * tau_rd / dt)))
    ts = np.arange(1, n_rd + 1) * dt
    return dict(t=t_peak + ts, f=np.full(n_rd, f_qnm), phi=phi_peak + ringdown_phase(ts, f_qnm),
                env=ringdown_envelope(ts, env_peak, tau_rd))


# --- Assembly ---
def extend_to_imr(d, t_merger=50.0, n_tau_ringdown=15.0):
    """Extends the Stage 1 inspiral dictionary `d` with the merger and ringdown. Returns a NEW dictionary.

    t_merger        duration of the merger bridge in G m/c^3 (default 50 ≈ 17 ms for m = 70.8 Msun; it is snapped to a
                    multiple of d["dt"]). The proposal used a fixed 18 ms.
    n_tau_ringdown  ringdown length in damping times (default 15 ≈ 60 ms for GW150914, as in the proposal; the
                    envelope has decayed to e^-15 ≈ 3e-7 of the peak)."""
    if "mr_t" in d:
        raise ValueError("This dictionary already contains merger-ringdown data")
    dt = float(d["dt"])
    st = inspiral_end_state(d)
    rem = thexp.remnant_and_qnm_analytical(st["m_tot_Msun"], st["nu"])
    f_qnm, tau_rd = rem["f_qnm_code"], rem["tau_rd_code"]

    mer = build_merger(st, f_qnm, t_merger, dt)
    t_peak, phi_peak, env_peak = mer["t"][-1], mer["phi"][-1], mer["env"][-1]
    rd = build_ringdown(t_peak, phi_peak, env_peak, f_qnm, tau_rd, n_tau_ringdown, dt)

    def join(key):   # ISCO anchor + merger + ringdown
        anchor = {"t": st["t_isco"], "f": st["f_isco"], "phi": st["phi_gw_isco"], "env": 1.0}[key]
        return np.concatenate([[anchor], mer[key], rd[key]])
    stage = np.concatenate([[STAGE_INSPIRAL], np.full(len(mer["t"]), STAGE_MERGER),
                            np.full(len(rd["t"]), STAGE_RINGDOWN)]).astype(np.int8)

    out = dict(d)
    out.update(mr_t=join("t"), mr_f_gw=join("f"), mr_phi_gw=join("phi"), mr_env=join("env"), mr_stage=stage,
               imr_t_isco=st["t_isco"], imr_t_peak=float(t_peak), imr_t_end=float(rd["t"][-1]),
               imr_t_merger=float(mer["t_merger"]), imr_n_tau_ringdown=float(n_tau_ringdown),
               imr_f_isco=st["f_isco"], imr_df_dt_isco=st["df_dt_isco"], imr_slope_u=mer["s0"],
               imr_slope_clipped=int(mer["clipped"]))
    out.update({f"remnant_{k}": float(v) for k, v in rem.items()})
    return out


def imr_timeline(d):
    """Full IMR timeline (inspiral + merger + ringdown) as one set of arrays, for plots and analysis.
    Returns t, f_gw, phi_gw, env, stage. The inspiral envelope is the Newtonian x/x_isco (the Stage 2 waveform uses the
    full 3PN amplitude instead); the ISCO anchor is not duplicated."""
    x = np.asarray(d["x_pn"], float)
    return dict(t=np.concatenate([d["t"], d["mr_t"][1:]]),
                f_gw=np.concatenate([gw_frequency_of_x(x), d["mr_f_gw"][1:]]),
                phi_gw=np.concatenate([2.0 * np.asarray(d["phi"], float), d["mr_phi_gw"][1:]]),
                env=np.concatenate([x / x[-1], d["mr_env"][1:]]),
                stage=np.concatenate([np.zeros(len(x), dtype=np.int8), d["mr_stage"][1:]]))
