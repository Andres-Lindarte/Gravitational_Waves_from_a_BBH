from scipy.integrate import solve_ivp


def generate_imr_analytical(
    m1_src_msun=36.0,
    m2_src_msun=29.0,
    z=0.09,
    D_mpc=410.0,
    f_start=20.0,
    dt=1.0 / 4096.0,
    t_merger=0.018,
    t_rd=0.060,
):
    """
    Genera la evolución completa Inspiral (RK45 adaptativo TaylorT4 1.5PN) +
    Merger (empalme C1 de Hermite) + Ringdown (Kerr QNM 220).
    """
    # Masas desplazadas al rojo (marco del detector)
    m1 = m1_src_msun * (1.0 + z) * M_sun
    m2 = m2_src_msun * (1.0 + z) * M_sun
    M = m1 + m2
    mu = (m1 * m2) / M
    eta = mu / M
    D = D_mpc * Mpc
    M_sec = G * M / (c ** 3)

    # --------------------------------------------------------------------------
    # FASE 1: INSPIRAL (CHIRP) — RK45 ADAPTATIVO (DORMAND-PRINCE)
    # --------------------------------------------------------------------------
    x_start = (np.pi * M_sec * f_start) ** (2.0 / 3.0)
    x_isco = 1.0 / 6.0

    def derivatives(t, state):
        x, _ = state
        dx_dt = (64.0 / 5.0) * (eta / M_sec) * (x ** 5) * (
            1.0
            - (743.0 / 336.0 + (11.0 / 4.0) * eta) * x
            + 4.0 * np.pi * (x ** 1.5)
        )
        omega = (x ** 1.5) / M_sec
        return [dx_dt, omega]

    # Evento terminal: detiene RK45 en el instante exacto en que x alcanza x_isco
    def hit_isco(t, state):
        return state[0] - x_isco

    hit_isco.terminal = True
    hit_isco.direction = 1

    sol = solve_ivp(
        derivatives,
        t_span=(0.0, 100.0),
        y0=[x_start, 0.0],
        method="RK45",
        events=hit_isco,
        dense_output=True,
        rtol=1e-10,
        atol=1e-12,
    )

    if len(sol.t_events[0]) == 0:
        raise RuntimeError("La integración no alcanzó la ISCO dentro de t_span.")

    t_isco = float(sol.t_events[0][0])

    # Malla uniforme a 4096 Hz alineada para terminar exactamente en t_isco
    n_insp = int(np.floor(t_isco / dt)) + 1
    t_insp_grid = np.clip(t_isco - np.arange(n_insp - 1, -1, -1) * dt, 0.0, t_isco)
    x_arr, phi_orb = sol.sol(t_insp_grid)

    # Variables físicas del inspiral
    r_arr = (G * M / (c ** 2)) / x_arr
    f_insp = (x_arr ** 1.5) / (np.pi * M_sec)
    A_insp = (4.0 * G * mu / (c ** 2 * D)) * x_arr
    phi_gw_insp = 2.0 * phi_orb

    # Condiciones de frontera exactas en ISCO (derivada analítica, sin error numérico)
    f_isco = float(f_insp[-1])
    dx_dt_isco, _ = derivatives(t_isco, [x_isco, phi_orb[-1]])
    df_dt_isco = 1.5 * (x_isco ** 0.5) / (np.pi * M_sec) * dx_dt_isco
    A_isco = float(A_insp[-1])
    phi_isco = float(phi_gw_insp[-1])

    # --------------------------------------------------------------------------
    # PARÁMETROS ANALÍTICOS DEL REMANENTE Y DEL RINGDOWN
    # --------------------------------------------------------------------------
    qnm = remnant_and_qnm_analytical(M, eta)
    f_qnm = qnm["f_qnm"]
    tau_rd = qnm["tau_rd"]

    # --------------------------------------------------------------------------
    # FASE 2: PUENTE MERGER (SPLINE CÚBICO DE HERMITE CON CONTINUIDAD C1)
    # --------------------------------------------------------------------------
    n_m = max(2, int(round(t_merger / dt)))
    u = np.linspace(1.0 / n_m, 1.0, n_m)
    s0 = np.clip(df_dt_isco * t_merger, 0.0, 2.5 * (f_qnm - f_isco))

    f_m = (
        (2.0 * u**3 - 3.0 * u**2 + 1.0) * f_isco
        + (u**3 - 2.0 * u**2 + u) * s0
        + (-2.0 * u**3 + 3.0 * u**2) * f_qnm
    )
    A_m = A_isco * (f_m / f_isco) ** (2.0 / 3.0)
    phi_gw_m = phi_isco + np.cumsum(2.0 * np.pi * f_m) * dt

    # --------------------------------------------------------------------------
    # FASE 3: RINGDOWN ANALÍTICO (MODO CUASINORMAL 220 AMORTIGUADO)
    # --------------------------------------------------------------------------
    n_rd = int(round(t_rd / dt))
    t_rd_arr = np.arange(1, n_rd + 1) * dt
    f_rd = np.full(n_rd, f_qnm)
    A_rd = A_m[-1] * np.exp(-t_rd_arr / tau_rd)
    phi_gw_rd = phi_gw_m[-1] + 2.0 * np.pi * f_qnm * t_rd_arr

    # --------------------------------------------------------------------------
    # ENSAMBLE COMPLETO (IMR) Y POLARIZACIONES (h_+, h_x)
    # --------------------------------------------------------------------------
    f_full = np.concatenate([f_insp, f_m, f_rd])
    A_full = np.concatenate([A_insp, A_m, A_rd])
    phi_full = np.concatenate([phi_gw_insp, phi_gw_m, phi_gw_rd])

    idx_isco = len(f_insp) - 1
    idx_peak = len(f_insp) + n_m - 1
    t_full = (np.arange(len(f_full)) - idx_peak) * dt

    h_plus = A_full * np.cos(phi_full)
    h_cross = A_full * np.sin(phi_full)

    return {
        "t": t_full,
        "h_plus": h_plus,
        "h_cross": h_cross,
        "f_gw": f_full,
        "A_env": A_full,
        "phi_gw": phi_full,
        "r_insp_km": r_arr / 1e3,
        "t_insp": t_full[: len(f_insp)],
        "t_isco": t_full[idx_isco],
        "f_isco": f_isco,
        "qnm": qnm,
        "dt": dt,
        "n_rk45_steps": len(sol.t) - 1,
    }
