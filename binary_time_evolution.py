from scipy.integrate import solve_ivp
import numpy as np
import os
import argparse 
import utils as utl
from utils import EULER_GAMMA
import theorical_expressions as thexp


def standard_binary_time_evolution(t_0, t_f, dt, f_gw_0, m1_Msun, m2_Msun, m, nu):
    """ Solve the system using solve_ivp
    """
    s_per_code = m * utl.T_SUN
    x0 = thexp.post_newtonian_parameters(f_gw_0, s_per_code)
    X_0 = [x0, 0.0] # Initial conditions
    ARGS = (nu,) # Mass ratio nu = 0.25 for equal mass binaries GW150914: 0.247

    # Solving the system
    print("Solving the system of ODEs with solve_ibp (standar excecution)...")
    sol = solve_ivp(thexp.taylort4_rhs, 
                    t_span=[t_0, t_f], 
                    t_eval=np.arange(t_0, t_f+dt, dt), 
                    events=thexp.ISCO_stop, y0=X_0, 
                    args=ARGS,
                    rtol=1e-9, atol=1e-11, first_step=1.0)

    # Cinematic reconstruction
    r1, r2, v1, v2 = thexp.cinem_rec(sol.y[0], sol.y[1], m1_Msun, m2_Msun)

    return dict(t=sol.t, x_pn=sol.y[0], phi=sol.y[1], r1=r1, r2=r2, v1=v1, v2=v2,
                    m1_Msun=m1_Msun, m2_Msun=m2_Msun, integrator="RK45", dt=dt,
                    f_gw0=f_gw_0)
    

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Standard Binary Time Evolution")
    parser.add_argument("--mode", choices=["std", "numba"], default="std", help="Set the excecution mode of the simulation")
    parser.add_argument("--t0", type=float, default=0.0, help="Initial time of the numerical simulation")
    parser.add_argument("--tf", type=float, default=1e5, help="Final time of the numerical simulation")
    parser.add_argument("--dt", type=float, default=0.1, help="Time step of the numerical simulation")
    parser.add_argument("--fgw0", type=float, default=20.0, help="Initial gravitational frequency of the simulation")
    parser.add_argument("--m1_Msun", type=float, default=39.2, help="Relative mass of the first black hole")
    parser.add_argument("--m2_Msun", type=float, default=31.6, help="Relative mass of the second black hole")
    args = parser.parse_args()

    if args.mode == "std":
        m, nu, _ = utl.mass_params(args.m1_Msun, args.m2_Msun)
        results = standard_binary_time_evolution(args.t0, args.tf, args.dt, args.fgw0, args.m1_Msun, args.m2_Msun, m, nu)
        # Save results
        os.makedirs("results", exist_ok=True)
        utl.save_rol1(f"results/inspiral_output_{args.mode}_v{nu:.3f}.npz", results)
        print(f"nspiral_output_{args.mode}_v{nu:.3f}.npz: N={len(results['t'])}, x: {results['x_pn'][0]:.4f} -> {results['x_pn'][-1]:.4f}")
        
    elif args.mode == "numba":
        pass