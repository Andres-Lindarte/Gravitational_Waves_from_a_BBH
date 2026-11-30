from scipy.integrate import solve_ivp
import numpy as np
import os
import argparse 
import utils as utl
from utils import EULER_GAMMA
import theorical_expressions as thexp


def standard_binary_time_evolution(mode, t_0, t_f, dt, f_gw_0, m1_Msun, m2_Msun):
    """ Solve the system using solve_ivp
    """
    m, nu, _ = utl.mass_params(m1_Msun, m2_Msun)
    s_per_code = m * utl.T_SUN
    x0 = thexp.post_newtonian_parameters(f_gw_0, s_per_code)
    X_0 = [x0, 0.0] # Initial conditions
    ARGS = (nu,) # Mass ratio nu = 0.25 for equal mass binaries GW150914: 0.247

    print("Solving the system of ODEs with solve_ibp (standar excecution)...")
    sol = solve_ivp(thexp.taylort4_rhs, 
                    t_span=[t_0, t_f], 
                    t_eval=np.arange(t_0, t_f+dt, dt), 
                    events=thexp.ISCO_stop, y0=X_0, 
                    args=ARGS)

    os.makedirs("results", exist_ok=True)
    
    return dict(t=sol.t, x_pn=sol.y[0], phi=sol.y[1], r1=X2 * dr, r2=-X1 * dr, v1=X2 * dv, v2=-X1 * dv,
                    m1_Msun=m1_Msun, m2_Msun=m2_Msun, rr_scheme=rr_scheme, integrator="RK4", dt=dt,
                    f_gw0=f_gw0, pn_order_dyn=pn_order)
    

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Standard Binary Time Evolution")
    parser.add_argument("--mode", choices=["std", "numba"], default="std", help="Set the excecution mode of the simulation")
    parser.add_argument("--t0", type=float, default=0.0, help="Initial time of the numerical simulation")
    parser.add_argument("--tf", type=float, default=1e5, help="Final time of the numerical simulation")
    parser.add_argument("--dt", type=float, default=0.1, help="Time step of the numerical simulation")
    parser.add_argument("--fgw0", type=float, default=20.0, help="Initial gravitational frequency of the simulation")
    parser.add_argument("--m1_Msun", type=float, default=39.2, help="Relative mass of the first black hole")
    parser.add_argument("--m2_Msun", type=float, default=31.6, help="Relative mass of the second black hole")
    
    standard_binary_time_evolution()