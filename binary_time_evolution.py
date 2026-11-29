from scipy.integrate import solve_ivp
import numpy as np
import os
import argparse 
from utils import EULER_GAMMA
from theorical_expressions import taylort4_rhs, ISCO_stop


def standard_binary_time_evolution():
    """ Solve the system using solve_ivp
    """
    T_0 = 0.0
    T_F = 1e5
    F_GW_0 = 20.0 # Initial GW frequency in Hz
    x0 = (np.pi * F_GW_0 * 1e-3) ** (2.0 / 3.0) # x = (m ω)^(2/3), ω = π f_gw
    X_0 = [x0, 0.0] # Initial conditions
    ARGS = (0.25,) # Mass ratio nu = 0.25 for equal mass binaries GW150914: 0.247
    DT = 0.1

    print("Solving the system of ODEs with solve_ibp (standar excecution)...")
    sol = solve_ivp(taylort4_rhs, 
                    t_span=[T_0, T_F], 
                    t_eval=np.arange(T_0, T_F+DT, DT), 
                    events=ISCO_stop, y0=X_0, 
                    args=ARGS)

    os.makedirs("results", exist_ok=True)
    fout = open("results/std_binary_time_evolution.txt", "w")
    fout.write("# t x phi\n")
    for t, x, phi in zip(sol.t, sol.y[0], sol.y[1]):
        fout.write(f"{t:.6e} {x:.6e} {phi:.6e}\n")
    fout.close()

    # Plotting the results
    """
    sns.set(style="whitegrid")
    fig, ax = plt.subplots(2, 1, figsize=(10, 8))
    ax[0].plot(sol.t, sol.y[0], label="x(t)", color="blue")
    ax[0].set_xlabel("Time [s]")
    ax[0].set_ylabel("x")
    ax[0].set_title("Evolution of x over time")
    ax[0].legend()

    ax[1].plot(sol.t, sol.y[1], label="phi(t)", color="orange")
    ax[1].set_xlabel("Time [s]")
    ax[1].set_ylabel("phi [rad]")
    ax[1].set_title("Evolution of phi over time")
    ax[1].legend()

    plt.tight_layout()
    plt.savefig("results/std_binary_time_evolution.png", dpi=300)
    """

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Standard Binary Time Evolution")

    standard_binary_time_evolution()