"""
binary_time_evolution.py -- Role 1: time evolution of a quasi-circular binary with TaylorT4 at 3.5PN.

Integrates the system  dx/dt = TaylorT4(x),  dphi/dt = x^(3/2)  (G = c = m = 1 units, t in G m/c^3)
from an initial gravitational-wave frequency until the Schwarzschild ISCO (x = 1/6), and writes a .npz file
that Role 2 (run_rol2.py / rol2_engine.py) reads directly.

Output .npz (see utils.save_rol1 / utils.load_rol1):
    t        (N,)    time [G m/c^3], strictly increasing; the last sample is exactly the ISCO
    x_pn     (N,)    post-Newtonian parameter x = (m omega)^(2/3)
    phi      (N,)    unwrapped orbital phase [rad]
    r1, r2   (N, 3)  positions of the bodies in the CM frame [m]      (G = c = m = 1 units)
    v1, v2   (N, 3)  velocities of the bodies in the CM frame [c]
    m1_Msun, m2_Msun, dt, f_gw0, integrator, approximant
"""
import os
import argparse
import warnings
import numpy as np
from scipy.integrate import solve_ivp
import utils as utl
import theorical_expressions as thexp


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
    

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TaylorT4 3.5PN binary time evolution (Role 1)")
    parser.add_argument("--mode", choices=["std", "numba"], default="std", help="Execution mode of the simulation ('numba' is not implemented yet)")
    parser.add_argument("--t0", type=float, default=0.0, help="Initial time of the simulation [G m/c^3]")
    parser.add_argument("--tf", type=float, default=1e5, help="Maximum final time of the simulation [G m/c^3]")
    parser.add_argument("--dt", type=float, default=0.1, help="Output time step [G m/c^3]")
    parser.add_argument("--fgw0", type=float, default=20.0, help="Initial gravitational-wave frequency [Hz]")
    parser.add_argument("--m1_Msun", type=float, default=39.2, help="Mass of the first black hole [Msun]")
    parser.add_argument("--m2_Msun", type=float, default=31.6, help="Mass of the second black hole [Msun]")
    args = parser.parse_args()

    if args.mode == "std":
        _, nu, _ = utl.mass_params(args.m1_Msun, args.m2_Msun)
        results = standard_binary_time_evolution(args.t0, args.tf, args.dt, args.fgw0, args.m1_Msun, args.m2_Msun)
        os.makedirs("results", exist_ok=True)
        fname = f"results/inspiral_output_{args.mode}_nu{nu:.3f}.npz"
        utl.save_rol1(fname, results)
        print(f"{fname}: N={len(results['t'])}, x: {results['x_pn'][0]:.4f} -> {results['x_pn'][-1]:.4f}")
    else:
        raise NotImplementedError("The 'numba' mode of Role 1 is not implemented yet")