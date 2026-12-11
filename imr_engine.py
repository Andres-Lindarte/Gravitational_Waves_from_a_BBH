"""
imr_engine.py -- Inspiral integrators (solve_ivp / Numba) and merger and ringdown extension of the Stage 1 inspiral (TaylorT4 3.5PN).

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
               with f_qnm and tau_rd from the remnant fits (theoretical_expressions.remnant_and_qnm_analytical).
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

# --- Inspiral: shared setup / finalization, and two interchangeable integrators ---
def _inspiral_setup(t_0, t_f, dt, f_gw_0, m1_Msun, m2_Msun):
    """Common to both integrators: mass parameters, initial x0 and the number of output times of the grid
    t_0 + k*dt, k = 0..n_out-1 (never beyond t_f; np.arange(t_0, t_f+dt, dt) can overshoot t_f by rounding)."""
    m, nu, _ = utl.mass_params(m1_Msun, m2_Msun)    # nu = 0.25 for equal masses (GW150914: 0.247)
    x0 = thexp.post_newtonian_parameters(f_gw_0, m * utl.T_SUN)
    if x0 >= thexp.X_ISCO:
        raise ValueError(f"f_gw0 = {f_gw_0} Hz is at or above the ISCO frequency for m = {m} Msun (x0 = {x0:.4f} >= 1/6)")
    n_out = int(np.floor((t_f - t_0) / dt + 1e-9)) + 1
    return nu, float(x0), n_out


def _finalize_inspiral(t, x, phi, isco, t_f, m1_Msun, m2_Msun, dt, f_gw_0, integrator):
    """Common to both integrators: appends the exact ISCO point (`isco` = (t, x, phi) or None), reconstructs the
    two bodies and builds the Stage 1 dictionary."""
    if isco is not None:
        if isco[0] > t[-1]:
            t, x, phi = np.append(t, isco[0]), np.append(x, isco[1]), np.append(phi, isco[2])
    else:
        warnings.warn(f"The ISCO was not reached before t_f = {t_f:g}; the inspiral is incomplete (increase --tf).")
    r1, r2, v1, v2 = thexp.cinem_rec(x, phi, m1_Msun, m2_Msun)
    return dict(t=t, x_pn=x, phi=phi, r1=r1, r2=r2, v1=v1, v2=v2,
                m1_Msun=m1_Msun, m2_Msun=m2_Msun, integrator=integrator, approximant="TaylorT4 3.5PN",
                dt=dt, f_gw0=f_gw_0)


# Integrator settings shared by both backends (identical => results comparable to ~1e-10)
RTOL, ATOL, FIRST_STEP = 1e-9, 1e-11, 1.0


def integrate_inspiral_standard(t_0, t_f, dt, nu, x0, n_out):
    """solve_ivp (RK45) integration on the grid t_0 + k*dt. Returns t, x, phi and `isco` = (t, x, phi) of the event or None."""
    t_eval = t_0 + dt * np.arange(n_out)
    sol = solve_ivp(thexp.taylort4_rhs, t_span=[t_0, t_f], y0=[x0, 0.0], t_eval=t_eval,
                    events=thexp.ISCO_stop, args=(nu,), method="RK45",
                    rtol=RTOL, atol=ATOL, first_step=FIRST_STEP)
    if sol.status == -1:
        raise RuntimeError(f"solve_ivp failed: {sol.message}")
    isco = None
    if sol.status == 1 and sol.t_events[0].size:
        isco = (float(sol.t_events[0][0]), *(float(v) for v in sol.y_events[0][0]))
    return sol.t, sol.y[0], sol.y[1], isco


def standard_binary_time_evolution(t_0, t_f, dt, f_gw_0, m1_Msun, m2_Msun, verbose=True):
    """Solves TaylorT4 3.5PN with solve_ivp (RK45) from f_gw_0 [Hz] until the ISCO or until t_f.

    t_0, t_f, dt are in code units (G m/c^3). The output is sampled every `dt` and, if the ISCO is reached,
    one last sample is appended exactly at the ISCO event."""
    nu, x0, n_out = _inspiral_setup(t_0, t_f, dt, f_gw_0, m1_Msun, m2_Msun)
    if verbose:
        print("Solving the TaylorT4 3.5PN ODEs with solve_ivp (RK45)...")
    t, x, phi, isco = integrate_inspiral_standard(t_0, t_f, dt, nu, x0, n_out)
    return _finalize_inspiral(t, x, phi, isco, t_f, m1_Msun, m2_Msun, dt, f_gw_0, "RK45")


# --- Numba RK45 (Dormand-Prince 5(4)) : a line-by-line port of scipy.integrate.RK45 + solve_ivp ---
# Coefficients copied from scipy/integrate/_ivp/rk.py (the tests compare them with the installed scipy).
_RK_C = np.array([0, 1/5, 3/10, 4/5, 8/9, 1])
_RK_A = np.array([
    [0, 0, 0, 0, 0],
    [1/5, 0, 0, 0, 0],
    [3/40, 9/40, 0, 0, 0],
    [44/45, -56/15, 32/9, 0, 0],
    [19372/6561, -25360/2187, 64448/6561, -212/729, 0],
    [9017/3168, -355/33, 46732/5247, 49/176, -5103/18656]])
_RK_B = np.array([35/384, 0, 500/1113, 125/192, -2187/6784, 11/84])
_RK_E = np.array([-71/57600, 0, 71/16695, -71/1920, 17253/339200, -22/525, 1/40])
_RK_P = np.array([
    [1, -8048581381/2820520608, 8663915743/2820520608, -12715105075/11282082432],
    [0, 0, 0, 0],
    [0, 131558114200/32700410799, -68118460800/10900136933, 87487479700/32700410799],
    [0, -1754552775/470086768, 14199869525/1410260304, -10690763975/1880347072],
    [0, 127303824393/49829197408, -318862633887/49829197408, 701980252875/199316789632],
    [0, -282668133/205662961, 2019193451/616988883, -1453857185/822651844],
    [0, 40617522/29380423, -110615467/29380423, 69997945/29380423]])
_SAFETY, _MIN_FACTOR, _MAX_FACTOR = 0.9, 0.2, 10.0   # scipy's step-size controller constants
_EXPONENT = -1.0 / 5.0                                # -1/(error_estimator_order + 1)

# Kernel status codes
_ST_DONE, _ST_ISCO, _ST_STEP_TOO_SMALL, _ST_BAD_X, _ST_BUFFER_FULL = 0, 1, -1, -2, -3


@utl.njit(cache=True)
def _rhs2(x, nu, f):
    """Same right-hand side as thexp.taylort4_rhs, written into f = [dx/dt, dphi/dt] (shared physics core)."""
    f[0] = thexp._xdot_taylort4_core(x, nu)
    f[1] = x ** 1.5


@utl.njit(cache=True)
def _rk45_isco_kernel(t0, t_f, x0, nu, first_step, rtol, atol, dt, n_eval, x_out, phi_out):
    """RK45 with adaptive step, dense output and a terminal ISCO event (x = 1/6, rising), reproducing solve_ivp.
    Fills x_out/phi_out at the output times t0 + dt*k (k < n_eval) that are <= the stop time; if x_out is too short
    it returns status _ST_BUFFER_FULL (the caller enlarges the buffers and reruns). Returns
    (n_out, status, t_event, x_event, phi_event, n_steps, n_rhs)."""
    A, B, C, E, P = _RK_A, _RK_B, _RK_C, _RK_E, _RK_P
    X_ISCO = thexp.X_ISCO
    cap = x_out.shape[0]
    y = np.array([x0, 0.0])
    y_new = np.zeros(2)
    K = np.zeros((7, 2))
    ytmp = np.zeros(2)
    Q = np.zeros((2, 4))
    t = t0
    _rhs2(y[0], nu, K[0])
    n_rhs = 1
    h_abs = first_step
    n_steps = 0
    n_out = 0
    g_old = y[0] - X_ISCO
    status = _ST_DONE
    t_ev, x_ev, phi_ev = 0.0, 0.0, 0.0

    while True:
        # --- one accepted step (scipy RungeKutta._step_impl) ---
        min_step = 10.0 * abs(np.nextafter(t, np.inf) - t)
        if h_abs < min_step:
            h_abs = min_step
        step_accepted = False
        step_rejected = False
        while not step_accepted:
            if h_abs < min_step:
                return n_out, _ST_STEP_TOO_SMALL, t_ev, x_ev, phi_ev, n_steps, n_rhs
            t_new = t + h_abs
            if t_new - t_f > 0.0:
                t_new = t_f
            h = t_new - t
            h_abs = abs(h)
            for s in range(1, 6):                       # stages 2..6
                for j in range(2):
                    dy = 0.0
                    for k in range(s):
                        dy += K[k, j] * A[s, k]
                    ytmp[j] = y[j] + dy * h
                if ytmp[0] <= 0.0:
                    return n_out, _ST_BAD_X, t_ev, x_ev, phi_ev, n_steps, n_rhs
                _rhs2(ytmp[0], nu, K[s])
                n_rhs += 1
            for j in range(2):
                acc = 0.0
                for k in range(6):
                    acc += K[k, j] * B[k]
                y_new[j] = y[j] + h * acc
            if y_new[0] <= 0.0:
                return n_out, _ST_BAD_X, t_ev, x_ev, phi_ev, n_steps, n_rhs
            _rhs2(y_new[0], nu, K[6])                   # FSAL stage
            n_rhs += 1
            # RMS error norm with scale = atol + max(|y|, |y_new|) rtol
            err2 = 0.0
            for j in range(2):
                e = 0.0
                for k in range(7):
                    e += K[k, j] * E[k]
                sc = atol + max(abs(y[j]), abs(y_new[j])) * rtol
                err2 += (e * h / sc) ** 2
            error_norm = np.sqrt(err2) / np.sqrt(2.0)
            if error_norm < 1.0:
                if error_norm == 0.0:
                    factor = _MAX_FACTOR
                else:
                    factor = min(_MAX_FACTOR, _SAFETY * error_norm ** _EXPONENT)
                if step_rejected:
                    factor = min(1.0, factor)
                h_acc = h
                h_abs *= factor
                step_accepted = True
            else:
                h_abs *= max(_MIN_FACTOR, _SAFETY * error_norm ** _EXPONENT)
                step_rejected = True
        n_steps += 1
        t_old = t
        t = t_new
        # --- dense output polynomial of this step: y(t_old + h s) = y_old + h Q [s, s^2, s^3, s^4] ---
        for j in range(2):
            for m in range(4):
                q = 0.0
                for k in range(7):
                    q += K[k, j] * P[k, m]
                Q[j, m] = q
        g_new = y_new[0] - X_ISCO
        t_end = t
        hit = (g_old <= 0.0) and (g_new >= 0.0)         # event direction +1
        if hit:                                         # locate the root on the dense polynomial (bisection)
            lo, hi = t_old, t
            for _ in range(200):
                mid = 0.5 * (lo + hi)
                s_ = (mid - t_old) / h_acc
                xm = y[0] + h_acc * (Q[0, 0]*s_ + Q[0, 1]*s_**2 + Q[0, 2]*s_**3 + Q[0, 3]*s_**4)
                if xm - X_ISCO < 0.0:
                    lo = mid
                else:
                    hi = mid
                if hi - lo <= 4.0 * 2.220446049250313e-16 * max(abs(hi), 1e-300):
                    break
            t_end = 0.5 * (lo + hi)
            s_ = (t_end - t_old) / h_acc
            t_ev = t_end
            x_ev = y[0] + h_acc * (Q[0, 0]*s_ + Q[0, 1]*s_**2 + Q[0, 2]*s_**3 + Q[0, 3]*s_**4)
            phi_ev = y[1] + h_acc * (Q[1, 0]*s_ + Q[1, 1]*s_**2 + Q[1, 2]*s_**3 + Q[1, 3]*s_**4)
        # --- fill the requested output times in (t_old, t_end] (and t_0 on the first step) ---
        while n_out < n_eval and (t0 + dt * n_out) <= t_end:
            if n_out >= cap:
                return n_out, _ST_BUFFER_FULL, t_ev, x_ev, phi_ev, n_steps, n_rhs
            s_ = ((t0 + dt * n_out) - t_old) / h_acc
            x_out[n_out] = y[0] + h_acc * (Q[0, 0]*s_ + Q[0, 1]*s_**2 + Q[0, 2]*s_**3 + Q[0, 3]*s_**4)
            phi_out[n_out] = y[1] + h_acc * (Q[1, 0]*s_ + Q[1, 1]*s_**2 + Q[1, 2]*s_**3 + Q[1, 3]*s_**4)
            n_out += 1
        if hit:
            return n_out, _ST_ISCO, t_ev, x_ev, phi_ev, n_steps, n_rhs
        # --- accept: y <- y_new, FSAL: K[0] <- K[6] ---
        for j in range(2):
            y[j] = y_new[j]
            K[0, j] = K[6, j]
        g_old = g_new
        if t_f - t <= 0.0:
            return n_out, _ST_DONE, t_ev, x_ev, phi_ev, n_steps, n_rhs


def integrate_inspiral_numba(t_0, t_f, dt, nu, x0, n_out, cap0=None):
    """Numba RK45 integration (same arguments/results as integrate_inspiral_standard). The output buffers are
    preallocated NumPy arrays filled in place by the compiled kernel. Their initial size is a guess based on the
    Newtonian chirp time (x0 -> infinity, 5/(256 nu x0^4)) with a margin; if it was too small the buffers are doubled
    and the (deterministic, ~ms) integration is repeated. This avoids reserving the whole t_f/dt grid (1e6 points for
    the default t_f = 1e5, dt = 0.1)."""
    t_newton = 5.0 / (256.0 * nu * x0**4)
    cap = int(min(n_out, cap0 if cap0 else 1.5 * t_newton / dt + 64))   # cap0: tests force a tiny buffer
    while True:
        x_out, phi_out = np.empty(cap), np.empty(cap)
        n, st, t_ev, x_ev, phi_ev, n_steps, n_rhs = _rk45_isco_kernel(
            float(t_0), float(t_f), float(x0), float(nu), FIRST_STEP, RTOL, ATOL, float(dt), int(n_out), x_out, phi_out)
        if st != _ST_BUFFER_FULL:
            break
        cap = min(n_out, 2 * cap)
    if st == _ST_STEP_TOO_SMALL:
        raise RuntimeError("Numba RK45 failed: required step size is too small")
    if st == _ST_BAD_X:
        raise ValueError("x must be positive (non-physical post-Newtonian parameter) during the integration")
    isco = (t_ev, x_ev, phi_ev) if st == _ST_ISCO else None
    return t_0 + dt * np.arange(n), x_out[:n].copy(), phi_out[:n].copy(), isco


def numba_binary_time_evolution(t_0, t_f, dt, f_gw_0, m1_Msun, m2_Msun, verbose=True):
    """Counterpart of standard_binary_time_evolution: same inputs, same output dictionary (integrator = "RK45-numba"),
    but the ODE integration runs in a Numba-compiled RK45 kernel (the first call in a process pays the JIT compile
    time, or loads it from the on-disk cache)."""
    if not utl.HAVE_NUMBA:
        raise ImportError("numba is not installed: use standard_binary_time_evolution (pip install numba)")
    nu, x0, n_out = _inspiral_setup(t_0, t_f, dt, f_gw_0, m1_Msun, m2_Msun)
    if verbose:
        print("Solving the TaylorT4 3.5PN ODEs with the Numba RK45 kernel...")
    t, x, phi, isco = integrate_inspiral_numba(t_0, t_f, dt, nu, x0, n_out)
    return _finalize_inspiral(t, x, phi, isco, t_f, m1_Msun, m2_Msun, dt, f_gw_0, "RK45-numba")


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
