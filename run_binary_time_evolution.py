"""
run_binary_time_evolution.py -- Stage 1: time evolution of a quasi-circular binary, inspiral + merger + ringdown (IMR).

    1. INSPIRAL: TaylorT4 at 3.5PN. Integrates  dx/dt = TaylorT4(x),  dphi/dt = x^(3/2)  (G = c = m = 1 units, t in
       G m/c^3) from an initial gravitational-wave frequency until the Schwarzschild ISCO (x = 1/6).
       Two interchangeable integrators (--mode):  std   -> scipy solve_ivp (RK45)
                                                  numba -> Numba-compiled RK45 kernel (same algorithm, same tolerances)
    2. MERGER + RINGDOWN (imr_engine.py): phenomenological bridge from the ISCO frequency to the quasinormal-mode
       frequency of the remnant black hole, followed by a damped (2,2,0) ringdown. Can be skipped with --no-imr.

and writes ONE .npz that Stage 2 (run_gravitational_wave.py / wave_engine.py) reads directly.

Usage
    python run_binary_time_evolution.py --t0 0 --tf 1e5 --dt 0.1 --fgw0 20 --m1_Msun 39.2 --m2_Msun 31.6 [--mode numba]

Output .npz (see utils.save_stage1 / utils.load_stage1 for details):
  Inspiral (always):
    t        (N,)    time [G m/c^3], strictly increasing; the last sample is exactly the ISCO
    x_pn     (N,)    post-Newtonian parameter x = (m omega)^(2/3)
    phi      (N,)    unwrapped orbital phase [rad]
    r1, r2   (N, 3)  positions of the bodies in the CM frame [G m/c^2]   (G = c = m = 1 units)
    v1, v2   (N, 3)  velocities of the bodies in the CM frame [c]
    m1_Msun, m2_Msun, dt, f_gw0, integrator, approximant
  Merger + ringdown (unless --no-imr): mr_*, imr_*, remnant_*  (documented in imr_engine.py)
"""
import os
import argparse
import utils as utl
import imr_engine as imr


# --- Inspiral + merger + ringdown ---
def imr_binary_time_evolution(t_0, t_f, dt, f_gw_0, m1_Msun, m2_Msun, t_merger=50.0, n_tau_ringdown=15.0,
                              mode="std", verbose=True):
    """TaylorT4 3.5PN inspiral (mode "std": solve_ivp, "numba": Numba RK45) followed by the merger and ringdown of
    imr_engine (see its docstring)."""
    if mode == "std":
        d = imr.standard_binary_time_evolution(t_0, t_f, dt, f_gw_0, m1_Msun, m2_Msun, verbose=verbose)
    elif mode == "numba":
        d = imr.numba_binary_time_evolution(t_0, t_f, dt, f_gw_0, m1_Msun, m2_Msun, verbose=verbose)
    else:
        raise ValueError(f"unknown mode {mode!r} (use 'std' or 'numba')")
    return imr.extend_to_imr(d, t_merger=t_merger, n_tau_ringdown=n_tau_ringdown)


# --- Reporting ---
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
        print("NOTE: the initial slope of the merger bridge was clipped (see imr_engine.merger_start_slope).")



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Binary time evolution (Stage 1): TaylorT4 3.5PN inspiral + merger + ringdown")
    parser.add_argument("--mode", choices=["std", "numba"], default="std", help="Integrator: 'std' = scipy solve_ivp, 'numba' = Numba RK45 kernel")
    parser.add_argument("--t0", type=float, default=0.0, help="Initial time of the simulation [G m/c^3]")
    parser.add_argument("--tf", type=float, default=1e5, help="Maximum final time of the inspiral [G m/c^3]")
    parser.add_argument("--dt", type=float, default=0.1, help="Output time step [G m/c^3]")
    parser.add_argument("--fgw0", type=float, default=20.0, help="Initial gravitational-wave frequency [Hz]")
    parser.add_argument("--m1_Msun", type=float, default=39.2, help="Mass of the first black hole [Msun]")
    parser.add_argument("--m2_Msun", type=float, default=31.6, help="Mass of the second black hole [Msun]")
    parser.add_argument("--no-imr", action="store_true", help="Inspiral only: do not append the merger and ringdown")
    parser.add_argument("--t-merger", type=float, default=50.0, help="Duration of the merger bridge [G m/c^3]")
    parser.add_argument("--n-tau-rd", type=float, default=15.0, help="Ringdown length in damping times")
    args = parser.parse_args()

    _, nu, _ = utl.mass_params(args.m1_Msun, args.m2_Msun)
    if args.no_imr:
        run = imr.numba_binary_time_evolution if args.mode == "numba" else imr.standard_binary_time_evolution
        results = run(args.t0, args.tf, args.dt, args.fgw0, args.m1_Msun, args.m2_Msun)
    else:
        results = imr_binary_time_evolution(args.t0, args.tf, args.dt, args.fgw0, args.m1_Msun, args.m2_Msun,
                                            t_merger=args.t_merger, n_tau_ringdown=args.n_tau_rd, mode=args.mode)
    os.makedirs("results", exist_ok=True)
    fname = f"results/inspiral_output_{args.mode}_nu{nu:.3f}.npz"
    utl.save_stage1(fname, results)
    print(f"{fname}: N={len(results['t'])}, x: {results['x_pn'][0]:.4f} -> {results['x_pn'][-1]:.4f}")
    if not args.no_imr:
        print_imr_summary(results)
        print(f"merger+ringdown samples: {len(results['mr_t']) - 1}")
