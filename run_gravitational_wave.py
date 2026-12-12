"""
run_gravitational_wave.py -- Stage 2 driver:  Stage 1 .npz  ->  h_sim.npz (Stage 3), energy_balance.npz, (ParaView files: generate_paraview.py).

The input is the file written by run_binary_time_evolution.py.

Usage
    python run_gravitational_wave.py --input results/inspiral_output_std_nu0.247.npz --out results --DL 410 --iota 0.0 --no-plot

Outputs in --out:
    h_sim.npz           t[s], h_plus, h_cross, f_gw[Hz] + meta (for Stage 3; exactly 4096 Hz, t = 0 at the peak)
    energy_balance.npz  t, x, E_orb, E_rad^F, E_rad^h, eps_F, eps_h, M_sys(t) [M_sun], fluxes (inspiral only)
    diagnostics.png     (--no-plot disables this)

Fixed approximant: TaylorT4 3.5PN inspiral + phenomenological merger + Kerr QNM ringdown. Stage 1 must come from run_binary_time_evolution.py.
"""
import argparse
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import utils as utl
import wave_engine as eng

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", "--stage1", dest="input", required=True,
                    help=".npz written by run_binary_time_evolution.py (Stage 1 output)")
    ap.add_argument("--out", default="results", help="output directory (h_sim.npz, energy_balance.npz, diagnostics.png)")
    ap.add_argument("--DL", type=float, default=410.0, help="luminosity distance [Mpc]")
    ap.add_argument("--iota", type=float, default=0.0, help="inclination [rad]")
    ap.add_argument("--phic", type=float, default=0.0, help="half of the (2,2) GW phase at t=0 (peak) [rad]")
    ap.add_argument("--no-tail", action="store_true", help="do not include the tail logarithm in psi")
    ap.add_argument("--no-plot", action="store_true", help="do not display plots")
    a = ap.parse_args(argv)

    stage1 = utl.load_stage1(a.input)
    utl.validate_stage1(stage1)
    os.makedirs(a.out, exist_ok=True)

    cfg = eng.Stage2Config(DL_Mpc=a.DL, iota=a.iota, phi_c=a.phic, include_tail=not a.no_tail)
    out = eng.compute_stage2(stage1, cfg)
    out["meta"]["stage1_file"] = os.path.basename(a.input)
    out["meta"]["stage1_integrator"] = str(stage1.get("integrator", "unknown"))
    for k in ("dt", "f_gw0"):
        if k in stage1:
            out["meta"][f"stage1_{k}"] = float(stage1[k])
    utl.save_h_sim(os.path.join(a.out, "h_sim.npz"), out, out["meta"])
    utl.save_energy_balance(os.path.join(a.out, "energy_balance.npz"), out)

    m = out["meta"]
    print(f"numba: {eng.HAVE_NUMBA} | m1={m['m1_Msun']} m2={m['m2_Msun']} Msun, nu={m['nu']:.5f}, DL={m['DL_Mpc']} Mpc")
    print(f"signal: {out['t'][-1] - out['t'][0]:.4f} s, {len(out['t'])} samples at {m['fs']:.0f} Hz, "
          f"f_gw {m['f_gw_start']:.1f} -> {m['f_gw_end']:.1f} Hz, x {m['x_start']:.4f} -> {m['x_max']:.4f}")
    print(f"max|h+|={np.abs(out['h_plus']).max():.3e}  max|hx|={np.abs(out['h_cross']).max():.3e}")
    print(f"E_rad (F)={out['E_rad_F_Msun'][-1]:.4f}  E_rad (h)={out['E_rad_h_Msun'][-1]:.4f}  "
          f"M(t0)-M(t_end)={out['M_sys_Msun'][0]-out['M_sys_Msun'][-1]:.4f}  [Msun c^2]")
    print(f"eps_F final={out['eps_F'][-1]:+.2e} (T4 vs -F/E' truncation)   "
          f"eps_h final={out['eps_h'][-1]:+.2e} (T4 + mode truncation)")
    if not a.no_plot:
        eng.plot_diagnostics(out, os.path.join(a.out, "diagnostics.png"))
    return out


if __name__ == "__main__":
    main()
