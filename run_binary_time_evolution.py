"""
run_binary_time_evolution.py -- Role 1: time evolution of a quasi-circular binary, inspiral + merger + ringdown (IMR).

    1. INSPIRAL: TaylorT4 at 3.5PN. Integrates  dx/dt = TaylorT4(x),  dphi/dt = x^(3/2)  (G = c = m = 1 units, t in
       G m/c^3) from an initial gravitational-wave frequency until the Schwarzschild ISCO (x = 1/6).
    2. MERGER + RINGDOWN (imr_extension.py): phenomenological bridge from the ISCO frequency to the quasinormal-mode
       frequency of the remnant black hole, followed by a damped (2,2,0) ringdown. Can be skipped with --no-imr.

and writes ONE .npz that Role 2 (run_rol2.py / rol2_engine.py) reads directly.

Output .npz (see utils.save_rol1 / utils.load_rol1):
  Inspiral (always):
    t        (N,)    time [G m/c^3], strictly increasing; the last sample is exactly the ISCO
    x_pn     (N,)    post-Newtonian parameter x = (m omega)^(2/3)
    phi      (N,)    unwrapped orbital phase [rad]
    r1, r2   (N, 3)  positions of the bodies in the CM frame [G m/c^2]   (G = c = m = 1 units)
    v1, v2   (N, 3)  velocities of the bodies in the CM frame [c]
    m1_Msun, m2_Msun, dt, f_gw0, integrator, approximant
  Merger + ringdown (unless --no-imr): mr_*, imr_*, remnant_*  (documented in imr_extension.py)
"""
import os
import argparse
import warnings
import numpy as np
from scipy.integrate import solve_ivp
import utils as utl
import theoretical_expressions as thexp
import imr_engine as imr


# --- Inspiral + merger + ringdown ---
def imr_binary_time_evolution(t_0, t_f, dt, f_gw_0, m1_Msun, m2_Msun, t_merger=50.0, n_tau_ringdown=15.0):
    """TaylorT4 3.5PN inspiral followed by the merger and ringdown of imr_extension (see its docstring)."""
    d = imr.standard_binary_time_evolution(t_0, t_f, dt, f_gw_0, m1_Msun, m2_Msun)
    return imr.extend_to_imr(d, t_merger=t_merger, n_tau_ringdown=n_tau_ringdown)


# --- Reporting and diagnostic figure ---
def print_imr_summary(d):
    """Prints the remnant properties and the duration of each stage (physical units)."""
    m = d["m1_Msun"] + d["m2_Msun"]
    s = m * utl.T_SUN
    print("--- Merger + ringdown ---")
    print(f"ISCO (end of the inspiral):  f_gw = {d['imr_f_isco'] / s:7.2f} Hz")
    print(f"Merger bridge:               {d['imr_t_merger'] * s * 1e3:7.2f} ms  -> f_gw = {d['remnant_f_qnm']:.2f} Hz")
    print(f"Ringdown:                    {(d['imr_t_end'] - d['imr_t_peak']) * s * 1e3:7.2f} ms "
          f"({d['imr_n_tau_ringdown']:g} damping times)")
    print(f"Final mass (detector frame): {d['remnant_M_f_det_msun']:7.2f} Msun   "
          f"radiated energy: {d['remnant_e_rad_frac'] * 100:.2f} %")
    print(f"Final spin a_f:              {d['remnant_a_f']:7.3f}")
    print(f"QNM (2,2,0): f = {d['remnant_f_qnm']:.2f} Hz, tau = {d['remnant_tau_rd'] * 1e3:.2f} ms, Q = {d['remnant_Q_220']:.3f}")
    if d["imr_slope_clipped"]:
        print("NOTE: the initial slope of the merger bridge was clipped (see imr_extension.merger_start_slope).")


def plot_imr_evolution(d, path):
    """Three-panel figure: orbital separation (inspiral), GW frequency and normalized envelope through the IMR."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    m = d["m1_Msun"] + d["m2_Msun"]
    s_ms, km = m * utl.T_SUN * 1e3, m * utl.R_SUN_KM
    tl = imr.imr_timeline(d)
    t_ms = (tl["t"] - d["imr_t_peak"]) * s_ms                 # t = 0 at the peak
    t_isco_ms = (d["imr_t_isco"] - d["imr_t_peak"]) * s_ms
    r_km = np.linalg.norm(d["r1"] - d["r2"], axis=1) * km
    f_hz = tl["f_gw"] / (m * utl.T_SUN)
    fig, ax = plt.subplots(3, 1, figsize=(11, 8), sharex=True, layout="constrained")
    ax[0].plot((d["t"] - d["imr_t_peak"]) * s_ms, r_km, color="tab:green", lw=1.6)
    ax[0].set(ylabel="Separation r [km]", title="Role 1 - orbital dynamics and IMR coupling")
    ax[1].plot(t_ms, f_hz, color="tab:red", lw=1.8); ax[1].set_ylabel("GW frequency [Hz]")
    ax[2].plot(t_ms, tl["env"], color="tab:orange", lw=1.4)
    ax[2].set(ylabel=r"Envelope $A/A_{ISCO}$ (Newtonian in the inspiral)", xlabel="Time relative to the peak [ms]")
    for a in ax:
        a.axvline(t_isco_ms, color="gray", ls="--", lw=1, label="ISCO (end of inspiral)")
        a.axvline(0.0, color="black", ls=":", lw=1, label="Peak (end of merger / start of ringdown)")
    ax[0].legend(loc="upper left")
    ax[2].set_xlim(-200, (d["imr_t_end"] - d["imr_t_peak"]) * s_ms)
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Binary time evolution (Role 1): TaylorT4 3.5PN inspiral + merger + ringdown")
    parser.add_argument("--mode", choices=["std", "numba"], default="std", help="Execution mode of the simulation ('numba' is not implemented yet)")
    parser.add_argument("--t0", type=float, default=0.0, help="Initial time of the simulation [G m/c^3]")
    parser.add_argument("--tf", type=float, default=1e5, help="Maximum final time of the inspiral [G m/c^3]")
    parser.add_argument("--dt", type=float, default=0.1, help="Output time step [G m/c^3]")
    parser.add_argument("--fgw0", type=float, default=20.0, help="Initial gravitational-wave frequency [Hz]")
    parser.add_argument("--m1_Msun", type=float, default=39.2, help="Mass of the first black hole [Msun]")
    parser.add_argument("--m2_Msun", type=float, default=31.6, help="Mass of the second black hole [Msun]")
    parser.add_argument("--no-imr", action="store_true", help="Inspiral only: do not append the merger and ringdown")
    parser.add_argument("--t-merger", type=float, default=50.0, help="Duration of the merger bridge [G m/c^3]")
    parser.add_argument("--n-tau-rd", type=float, default=15.0, help="Ringdown length in damping times")
    parser.add_argument("--plot", action="store_true", help="Save results/imr_evolution.png (needs the IMR extension)")
    args = parser.parse_args()

    if args.mode != "std":
        raise NotImplementedError("The 'numba' mode of Role 1 is not implemented yet")
    _, nu, _ = utl.mass_params(args.m1_Msun, args.m2_Msun)
    results = imr.standard_binary_time_evolution(args.t0, args.tf, args.dt, args.fgw0, args.m1_Msun, args.m2_Msun)
    if not args.no_imr:
        results = imr.extend_to_imr(results, t_merger=args.t_merger, n_tau_ringdown=args.n_tau_rd)
    os.makedirs("results", exist_ok=True)
    fname = f"results/inspiral_output_{args.mode}_nu{nu:.3f}.npz"
    utl.save_rol1(fname, results)
    print(f"{fname}: N={len(results['t'])}, x: {results['x_pn'][0]:.4f} -> {results['x_pn'][-1]:.4f}")
    if not args.no_imr:
        print_imr_summary(results)
        print(f"merger+ringdown samples: {len(results['mr_t']) - 1}")
        if args.plot:
            plot_imr_evolution(results, "results/imr_evolution.png")
            print("results/imr_evolution.png")
