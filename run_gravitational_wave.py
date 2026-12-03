"""
run_rol2.py -- Role 2 driver:  Role 1 .npz  ->  h_sim.npz (Role 3), energy_balance.npz, ParaView.

The input is the file written by binary_time_evolution.py.

Usage
    python run_binary_time_evolution.py                       # writes results/inspiral_output_std_nu0.247.npz
    python run_gravitational_wave.py --input results/inspiral_output_std_nu0.247.npz --out rol2_out --DL 410 --iota 0.0 --paraview --plot

Outputs in --out:
    h_sim.npz           t[s], h_plus, h_cross, f_gw[Hz] + meta (for Role 3; exactly 4096 Hz, t = 0 at the end)
    energy_balance.npz  t, x, E_orb, E_rad^F, E_rad^h, eps_F, eps_h, M_sys(t) [M_sun], fluxes
    diagnostics.png     (--plot)     paraview/  (--paraview)

Fixed approximant: TaylorT4 3.5PN (phasing/flux), 3PN amplitudes. Role 1 must come from binary_time_evolution.py.
"""
import argparse
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import utils as utl
import wave_engine as eng


def plot_diagnostics(out, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = out["t"]
    fig, ax = plt.subplots(2, 2, figsize=(12, 7.5))
    ax[0, 0].plot(t, out["h_plus"]*1e21, lw=0.9, label=r"$h_+$")
    ax[0, 0].plot(t, out["h_cross"]*1e21, lw=0.9, label=r"$h_\times$")
    ax[0, 0].set(xlabel="t [s]  (0 = end of the integration, ISCO)", ylabel=r"$h\ [10^{-21}]$",
                 title=f"Waveform (TaylorT4 3.5PN phasing, {out['meta']['pn_order_amp']/2:g}PN amplitude)")
    ax[0, 0].legend()
    ax[0, 1].plot(t, out["f_gw"]); ax[0, 1].set(xlabel="t [s]", ylabel=r"$f_{gw}$ [Hz]", title="Chirp")
    ax[1, 0].plot(t, out["E_rad_F_Msun"], label=r"$E_{rad}^F=\int F\,dt$")
    ax[1, 0].plot(t, out["E_rad_h_Msun"], "--", label=r"$E_{rad}^h$ (from $\dot h_{\ell m}$)")
    ax[1, 0].plot(t, out["M_sys_Msun"][0] - out["M_sys_Msun"], ":", label=r"$M_{sys}(t_0)-M_{sys}(t)$")
    ax[1, 0].set(xlabel="t [s]", ylabel=r"$[M_\odot c^2]$", title="Energy balance"); ax[1, 0].legend()
    ax[1, 1].semilogy(t, np.abs(out["eps_F"]) + 1e-16, label=r"$|\epsilon_F|$ (T4 vs $-F/E'$ truncation)")
    ax[1, 1].semilogy(t, np.abs(out["eps_h"]) + 1e-16, label=r"$|\epsilon_h|$ (T4 + mode truncation)")
    ax[1, 1].set(xlabel="t [s]", ylabel="relative residual", title=r"$\epsilon=1-E_{rad}/\Delta E_{orb}$"); ax[1, 1].legend()
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", "--rol1", dest="input", required=True,
                    help=".npz written by binary_time_evolution.py (Role 1 output)")
    ap.add_argument("--out", default="rol2_out")
    ap.add_argument("--DL", type=float, default=410.0, help="luminosity distance [Mpc]")
    ap.add_argument("--iota", type=float, default=0.0, help="inclination [rad]")
    ap.add_argument("--phic", type=float, default=0.0, help="phase psi at t=0 [rad]")
    ap.add_argument("--no-tail", action="store_true", help="do not include the tail logarithm in psi")
    ap.add_argument("--paraview", action="store_true"); ap.add_argument("--frames", type=int, default=600)
    ap.add_argument("--wave-frames", type=int, default=150)
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args(argv)

    rol1 = utl.load_rol1(a.input)
    utl.validate_rol1(rol1)
    os.makedirs(a.out, exist_ok=True)

    cfg = eng.Rol2Config(DL_Mpc=a.DL, iota=a.iota, phi_c=a.phic, include_tail=not a.no_tail)
    out = eng.compute_rol2(rol1, cfg)
    out["meta"]["rol1_file"] = os.path.basename(a.input)
    out["meta"]["rol1_integrator"] = str(rol1.get("integrator", "unknown"))
    for k in ("dt", "f_gw0"):
        if k in rol1:
            out["meta"][f"rol1_{k}"] = float(rol1[k])
    utl.save_h_sim(os.path.join(a.out, "h_sim.npz"), out, out["meta"])
    utl.save_energy_balance(os.path.join(a.out, "energy_balance.npz"), out)

    m = out["meta"]
    print(f"numba: {eng.HAVE_NUMBA} | m1={m['m1_Msun']} m2={m['m2_Msun']} Msun, nu={m['nu']:.5f}, DL={m['DL_Mpc']} Mpc")
    print(f"signal: {-out['t'][0]:.4f} s, {len(out['t'])} samples at {m['fs']:.0f} Hz, "
          f"f_gw {m['f_gw_start']:.1f} -> {m['f_gw_end']:.1f} Hz, x {m['x_start']:.4f} -> {m['x_max']:.4f}")
    print(f"max|h+|={np.abs(out['h_plus']).max():.3e}  max|hx|={np.abs(out['h_cross']).max():.3e}")
    print(f"E_rad (F)={out['E_rad_F_Msun'][-1]:.4f}  E_rad (h)={out['E_rad_h_Msun'][-1]:.4f}  "
          f"M(t0)-M(t_end)={out['M_sys_Msun'][0]-out['M_sys_Msun'][-1]:.4f}  [Msun c^2]")
    print(f"eps_F final={out['eps_F'][-1]:+.2e} (T4 vs -F/E' truncation)   "
          f"eps_h final={out['eps_h'][-1]:+.2e} (T4 + mode truncation)")
    if a.plot:
        plot_diagnostics(out, os.path.join(a.out, "diagnostics.png"))
    if a.paraview:
        import rol2_paraview as pv
        w = pv.export_paraview(out, os.path.join(a.out, "paraview"), n_frames=a.frames, n_wave_frames=a.wave_frames)
        print("ParaView:", ", ".join(os.path.relpath(p, a.out) for p in w.values()))
    return out


if __name__ == "__main__":
    main()
