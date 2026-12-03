import os
import warnings
warnings.filterwarnings("ignore", "Wswiglal-redir-stdio")

import numpy as np
import matplotlib.pyplot as plt
from scipy import fft, signal
from scipy.integrate import solve_ivp
from pycbc.catalog import Merger

G = 6.67430e-11
c = 2.99792458e8
M_sun = 1.98847e30
Mpc = 3.08567758e22


# ==============================================================================
# 1. FÍSICA ANALÍTICA 3.5 PN + KERR QNM Y ACOPLAMIENTO IMR
# ==============================================================================
def taylort4_35pn_coeffs(eta):
    """Coeficientes exactos de TaylorT4 hasta 3.5PN (Buonanno et al. 2009)."""
    a2 = -(743.0 / 336.0 + (11.0 / 4.0) * eta)                       # 1.0 PN
    a3 = 4.0 * np.pi                                                 # 1.5 PN (cola)
    a4 = 34103.0 / 18144.0 + (13661.0 / 2016.0) * eta + (59.0 / 18.0) * (eta ** 2)  # 2.0 PN
    a5 = -(4159.0 / 672.0 + (189.0 / 8.0) * eta) * np.pi             # 2.5 PN

    a6_const = (
        16447322263.0 / 139708800.0
        + (16.0 / 3.0) * (np.pi ** 2)
        - (1712.0 / 105.0) * np.euler_gamma
        + (-56198689.0 / 217728.0 + (451.0 / 48.0) * (np.pi ** 2)) * eta
        + (541.0 / 896.0) * (eta ** 2)
        - (5605.0 / 2592.0) * (eta ** 3)
    )
    a6_log = -856.0 / 105.0                                          # 3.0 PN

    a7 = (
        -4415.0 / 4032.0
        + (358675.0 / 6048.0) * eta
        + (91495.0 / 1512.0) * (eta ** 2)
    ) * np.pi                                                        # 3.5 PN

    return a2, a3, a4, a5, a6_const, a6_log, a7


def remnant_and_qnm_analytical(M_det_kg, eta):
    """Propiedades analíticas del remanente Kerr y QNM (2,2,0) (Berti et al. 2006)."""
    a_f = np.sqrt(12.0) * eta - 3.871 * (eta ** 2) + 4.028 * (eta ** 3)
    e_rad_frac = 0.0572 * eta + 0.545 * (eta ** 2)

    M_f_det_kg = M_det_kg * (1.0 - e_rad_frac)
    M_f_sec = G * M_f_det_kg / (c ** 3)

    omega_tilde = 1.5251 - 1.1568 * ((1.0 - a_f) ** 0.1292)
    Q_220 = 0.7000 + 1.4187 * ((1.0 - a_f) ** (-0.4990))

    f_qnm = omega_tilde / (2.0 * np.pi * M_f_sec)
    tau_rd = Q_220 / (np.pi * f_qnm)
    return f_qnm, tau_rd


def append_merger_ringdown(h_plus, h_cross, dt, f_isco=62.1, f_qnm=250.0,
                           tau_rd=0.00403, t_merger=0.018, t_rd_len=0.060):
    """Conecta suavemente el fin del inspiral (ISCO) con el merger y el ringdown."""
    z_insp = h_plus + 1j * h_cross

    A_isco = np.abs(z_insp[-1])
    phi_isco = np.angle(z_insp[-1])

    # Puente suave C1 Plunge/Merger: f_isco -> f_qnm
    n_m = max(2, int(round(t_merger / dt)))
    u = np.linspace(1.0 / n_m, 1.0, n_m)
    smooth = 0.5 * (1.0 - np.cos(np.pi * u))
    f_m = f_isco + (f_qnm - f_isco) * smooth
    A_m = A_isco * (f_m / f_isco) ** (2.0 / 3.0)
    phi_m = phi_isco + np.cumsum(2.0 * np.pi * f_m) * dt
    z_merger = A_m * np.exp(1j * phi_m)

    # Cola Ringdown (modo cuasinormal 220 de Kerr)
    n_rd = int(round(t_rd_len / dt))
    t_rd = np.arange(1, n_rd + 1) * dt
    z_rd = A_m[-1] * np.exp(-t_rd / tau_rd) * np.exp(
        1j * (phi_m[-1] + 2.0 * np.pi * f_qnm * t_rd)
    )

    z_full = np.concatenate([z_insp, z_merger, z_rd])
    return np.real(z_full), np.imag(z_full)


def generate_imr_35pn_fallback(dt=1.0 / 4096.0, m1_src=36.0, m2_src=29.0, z=0.09,
                               D_mpc=410.0, f_start=20.0, t_merger=0.018, t_rd=0.060):
    """Generador autónomo RK45 TaylorT4 3.5PN + Hermite C1 + Kerr QNM (si no hay .npz)."""
    m1 = m1_src * (1.0 + z) * M_sun
    m2 = m2_src * (1.0 + z) * M_sun
    M = m1 + m2
    mu = (m1 * m2) / M
    eta = mu / M
    D = D_mpc * Mpc
    M_sec = G * M / (c ** 3)

    a2, a3, a4, a5, a6_const, a6_log, a7 = taylort4_35pn_coeffs(eta)
    x_start = (np.pi * M_sec * f_start) ** (2.0 / 3.0)
    x_isco = 1.0 / 6.0

    def derivatives(t, state):
        x, _ = state
        y = np.sqrt(x)
        pn_series = (
            1.0
            + a2 * x
            + a3 * (y ** 3)
            + a4 * (x ** 2)
            + a5 * (y ** 5)
            + (a6_const + a6_log * np.log(16.0 * x)) * (x ** 3)
            + a7 * (y ** 7)
        )
        dx_dt = (64.0 / 5.0) * (eta / M_sec) * (x ** 5) * pn_series
        omega = (y ** 3) / M_sec
        return [dx_dt, omega]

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
    t_isco = float(sol.t_events[0][0])

    n_insp = int(np.floor(t_isco / dt)) + 1
    t_insp_grid = np.clip(t_isco - np.arange(n_insp - 1, -1, -1) * dt, 0.0, t_isco)
    x_arr, phi_orb = sol.sol(t_insp_grid)

    f_insp = (x_arr ** 1.5) / (np.pi * M_sec)
    A_insp = (4.0 * G * mu / (c ** 2 * D)) * x_arr
    phi_gw_insp = 2.0 * phi_orb

    f_isco = float(f_insp[-1])
    dx_dt_isco, _ = derivatives(t_isco, [x_isco, phi_orb[-1]])
    df_dt_isco = 1.5 * (x_isco ** 0.5) / (np.pi * M_sec) * dx_dt_isco
    A_isco = float(A_insp[-1])
    phi_isco = float(phi_gw_insp[-1])

    f_qnm, tau_rd = remnant_and_qnm_analytical(M, eta)

    # Puente Merger C1 de Hermite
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

    # Ringdown Kerr QNM 220
    n_rd = int(round(t_rd / dt))
    t_rd_arr = np.arange(1, n_rd + 1) * dt
    A_rd = A_m[-1] * np.exp(-t_rd_arr / tau_rd)
    phi_gw_rd = phi_gw_m[-1] + 2.0 * np.pi * f_qnm * t_rd_arr

    A_full = np.concatenate([A_insp, A_m, A_rd])
    phi_full = np.concatenate([phi_gw_insp, phi_gw_m, phi_gw_rd])

    hp = A_full * np.cos(phi_full)
    hc = A_full * np.sin(phi_full)
    meta = {"f_isco": f_isco, "f_qnm": f_qnm, "tau_rd": tau_rd}
    return hp, hc, dt, "IMR 3.5PN (RK45 + Hermite + Kerr QNM)", meta


def load_simulation(npz_path=None, dt_fallback=1.0 / 4096.0):
    """
    Carga la simulación 3.5PN desde h_sim.npz (Rol 1 o Rol 2).
    Si no existe archivo, importa rol1_imr_dynamics o ejecuta el generador 3.5PN interno.
    """
    candidates = [npz_path] if npz_path else ["h_sim.npz", os.path.join("rol2_out", "h_sim.npz")]
    found_path = next((p for p in candidates if p and os.path.exists(p)), None)

    if found_path is not None:
        data = np.load(found_path)
        hp = data["h_plus"].astype(float)
        hc = data["h_cross"].astype(float)
        t = data["t"].astype(float)
        dt_sim = float(t[1] - t[0])
        meta = {
            "f_isco": float(data["f_isco"]) if "f_isco" in data else 62.1,
            "f_qnm": float(data["f_qnm"]) if "f_qnm" in data else 250.0,
            "tau_rd": float(data["tau_rd"]) if "tau_rd" in data else 0.00403,
        }

        if "is_imr" in data and bool(data["is_imr"]):
            return hp, hc, dt_sim, "Rol 1+2 (IMR RK45 3.5PN + Kerr QNM)", meta

        taper_end = float(data["taper_end_s"]) if "taper_end_s" in data else 0.02
        n_end = int(round(taper_end / dt_sim))
        if n_end > 2 and len(hp) > n_end + 10:
            hp, hc = hp[:-n_end], hc[:-n_end]

        hp, hc = append_merger_ringdown(
            hp, hc, dt_sim,
            f_isco=meta["f_isco"], f_qnm=meta["f_qnm"], tau_rd=meta["tau_rd"]
        )
        return hp, hc, dt_sim, "Rol 2 (3.5PN Inspiral + Extensión IMR)", meta

    try:
        from rol1_imr_dynamics import generate_imr_analytical
        sim = generate_imr_analytical(dt=dt_fallback)
        q = sim["qnm"]
        meta = {"f_isco": sim["f_isco"], "f_qnm": q["f_qnm"], "tau_rd": q["tau_rd"]}
        return sim["h_plus"], sim["h_cross"], sim["dt"], "Rol 1 Directo (IMR RK45 3.5PN + Kerr QNM)", meta
    except ImportError:
        return generate_imr_35pn_fallback(dt=dt_fallback)


# ==============================================================================
# 2. PROCESAMIENTO DE SEÑALES Y MATCHED FILTERING EXACTO (Δt, φ_c, Amplitud)
# ==============================================================================
def get_psd(strain, dt):
    fs = 1.0 / dt
    return signal.welch(strain, fs=fs, nperseg=int(4 * fs))


def whiten(strain, dt, freqs_psd, psd):
    hf = fft.rfft(strain)
    freqs_fft = fft.rfftfreq(len(strain), d=dt)
    psd_interp = np.interp(freqs_fft, freqs_psd, psd)
    white_hf = hf / np.sqrt(psd_interp / (dt / 2.0))
    return fft.irfft(white_hf, n=len(strain))


def bandpass(strain, f_low, f_high, dt):
    fs = 1.0 / dt
    nyquist = 0.5 * fs
    b, a = signal.butter(4, [f_low / nyquist, f_high / nyquist], btype="band")
    return signal.filtfilt(b, a, strain)


def prepare_template(arr, dt_sim, dt_target, target_len, taper_start_s=0.10):
    """Remuestrea, suaviza SOLO el inicio (sin tocar el ringdown) y centra con ceros."""
    if not np.isclose(dt_sim, dt_target):
        num_samples = int(round(len(arr) * (dt_sim / dt_target)))
        arr = signal.resample(arr, num_samples)

    out = arr.copy()
    n_start = min(int(round(taper_start_s / dt_target)), len(out) // 4)
    if n_start > 1:
        ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(n_start) / n_start))
        out[:n_start] *= ramp

    if len(out) < target_len:
        pad = target_len - len(out)
        out = np.pad(out, (pad // 2, pad - pad // 2))
    return out[:target_len]


def fit_template_2pol(data, hp, hc, dt, search_s=0.05, win_pre=0.18, win_post=0.05):
    """
    Maximiza analíticamente el Match Score sobre fase φ_c y amplitud A
    (Gram-Schmidt sobre h+, hx), barriendo el desplazamiento temporal Δt.
    """
    peak_det = int(np.argmax(np.abs(data)))
    peak_sim = int(np.argmax(np.hypot(hp, hc)))

    i0 = peak_det - int(round(win_pre / dt))
    i1 = peak_det + int(round(win_post / dt))
    d_win = data[i0:i1]
    d_norm = np.linalg.norm(d_win)
    n_win = len(d_win)

    base_start = peak_sim - int(round(win_pre / dt))
    max_shift = int(round(search_s / dt))

    best = {"match": -1.0}
    for shift in range(-max_shift, max_shift + 1):
        s0 = base_start - shift
        s1 = s0 + n_win
        if s0 < 0 or s1 > len(hp):
            continue

        p = hp[s0:s1]
        c = hc[s0:s1]
        n_p = np.linalg.norm(p)
        if n_p < 1e-12:
            continue

        e1 = p / n_p
        c_orth = c - np.dot(c, e1) * e1
        n_c = np.linalg.norm(c_orth)
        e2 = c_orth / n_c if n_c > 1e-12 else np.zeros_like(e1)

        c1 = np.dot(d_win, e1)
        c2 = np.dot(d_win, e2)
        h_opt = c1 * e1 + c2 * e2
        match = np.hypot(c1, c2) / d_norm

        if match > best["match"]:
            best = {
                "match": match,
                "phi_c": np.arctan2(c2, c1),
                "dt_shift_ms": shift * dt * 1e3,
                "h_opt": h_opt,
                "residual": d_win - h_opt,
                "t_win": (np.arange(i0, i1) - peak_det) * dt,
                "d_win": d_win,
                "peak_det": peak_det,
            }
    return best


# ==============================================================================
# 3. EJECUCIÓN PRINCIPAL: VALIDACIÓN EN H1 Y L1
# ==============================================================================
if __name__ == "__main__":
    merger = Merger("GW150914")
    hp_raw, hc_raw, dt_sim, sim_label, meta = load_simulation()
    print(f"Plantilla cargada: {sim_label}")
    print(
        f"Parámetros físicos: f_ISCO = {meta['f_isco']:.1f} Hz | "
        f"f_QNM = {meta['f_qnm']:.1f} Hz | tau_RD = {meta['tau_rd']*1e3:.2f} ms\n"
    )

    fig, axes = plt.subplots(3, 2, figsize=(14, 11), layout="constrained")
    results = {}

    for col, det in enumerate(["H1", "L1"]):
        ts = merger.strain(det)
        raw_strain = ts.numpy()
        dt = ts.delta_t
        trim = int(2.0 / dt)

        freqs_psd, psd = get_psd(raw_strain, dt)
        clean_raw = bandpass(whiten(raw_strain, dt, freqs_psd, psd), 35, 350, dt)[trim:-trim]
        gps_times = ts.sample_times.numpy()[trim:-trim]

        off_source = np.abs(gps_times - merger.time) > 1.0
        noise_std = np.std(clean_raw[off_source])
        clean_strain = clean_raw / noise_std

        hp_ready = prepare_template(hp_raw, dt_sim, dt, len(raw_strain))
        hc_ready = prepare_template(hc_raw, dt_sim, dt, len(raw_strain))
        hp_clean = bandpass(whiten(hp_ready, dt, freqs_psd, psd), 35, 350, dt)[trim:-trim] / noise_std
        hc_clean = bandpass(whiten(hc_ready, dt, freqs_psd, psd), 35, 350, dt)[trim:-trim] / noise_std

        fit = fit_template_2pol(clean_strain, hp_clean, hc_clean, dt)
        res_std = np.std(fit["residual"])
        results[det] = {"gps": gps_times, "clean": clean_strain, "dt": dt}

        print(
            f"[{det}] Match Score = {fit['match']:.3f} | "
            f"φ_c = {np.degrees(fit['phi_c']):6.1f}° | "
            f"Δt ajuste = {fit['dt_shift_ms']:+.2f} ms | "
            f"σ_residuo = {res_std:.2f}σ"
        )

        # Fila 1: Observación vs. Plantilla Optimizada
        axes[0, col].plot(fit["t_win"], fit["d_win"], color="tab:blue", lw=1.2, label=f"{det} Real")
        axes[0, col].plot(fit["t_win"], fit["h_opt"], color="tab:orange", lw=1.6, ls="--", label=sim_label)
        axes[0, col].set_title(
            f"{det} — Match: {fit['match']:.3f} | φ_c: {np.degrees(fit['phi_c']):.1f}°"
        )
        axes[0, col].set_ylabel("Whitened Strain (σ)")
        axes[0, col].set_xlim(-0.18, 0.05)
        axes[0, col].legend(loc="upper left", fontsize=8)

        # Fila 2: Residuo calibrado en unidades de σ
        axes[1, col].plot(fit["t_win"], fit["residual"], color="tab:purple", lw=1.1)
        axes[1, col].axhspan(-1, 1, color="gray", alpha=0.15, label="Ruido ±1σ")
        axes[1, col].axhline(0, color="gray", ls=":", lw=0.8)
        axes[1, col].set_title(f"{det} — Residuo (σ_res = {res_std:.2f}σ; ruido ideal = 1.0σ)")
        axes[1, col].set_ylabel("Residuo (σ)")
        axes[1, col].set_xlabel("Tiempo relativo a la fusión (s)")
        axes[1, col].set_xlim(-0.18, 0.05)
        axes[1, col].legend(loc="upper left", fontsize=8)

        # Fila 3: Espectrograma de amplitud con frecuencias físicas superpuestas
        f_spec, t_spec, Sxx = signal.spectrogram(
            clean_strain, fs=1.0 / dt, nperseg=256, noverlap=244, window="hann"
        )
        t_spec_aligned = t_spec - (fit["peak_det"] * dt)
        amp_spec = np.sqrt(Sxx)
        vmax = np.percentile(amp_spec[(f_spec >= 35) & (f_spec <= 350)], 99.5)
        axes[2, col].pcolormesh(
            t_spec_aligned, f_spec, amp_spec, shading="gouraud", cmap="magma", vmin=0, vmax=vmax
        )
        axes[2, col].axhline(meta["f_isco"], color="cyan", ls="--", lw=1.0, label=f"ISCO ({meta['f_isco']:.0f} Hz)")
        axes[2, col].axhline(meta["f_qnm"], color="lime", ls=":", lw=1.1, label=f"Ringdown QNM ({meta['f_qnm']:.0f} Hz)")
        axes[2, col].set_title(f"{det} — Espectrograma Tiempo-Frecuencia (Chirp)")
        axes[2, col].set_ylabel("Frecuencia (Hz)")
        axes[2, col].set_xlabel("Tiempo relativo a la fusión (s)")
        axes[2, col].set_xlim(-0.18, 0.05)
        axes[2, col].set_ylim(35, 350)
        axes[2, col].legend(loc="upper left", fontsize=8)

    fig.savefig("rol3_validation_diagnostics.png", dpi=200)
    plt.show()

    # ==========================================================================
    # 4. MEDICIÓN CUANTITATIVA DEL RETRASO H1 vs. L1 (~6.9 ms)
    # ==========================================================================
    t_h1 = results["H1"]["gps"] - merger.time
    t_l1 = results["L1"]["gps"] - merger.time
    dt = results["H1"]["dt"]

    mask_h1 = (t_h1 >= -0.05) & (t_h1 <= 0.05)
    mask_l1 = (t_l1 >= -0.05) & (t_l1 <= 0.05)
    h1_seg = results["H1"]["clean"][mask_h1]
    l1_seg = results["L1"]["clean"][mask_l1]

    corr = signal.correlate(h1_seg, -l1_seg, mode="full")
    lags = signal.correlation_lags(len(h1_seg), len(l1_seg), mode="full")
    best_lag = lags[np.argmax(corr)]
    delay_ms = best_lag * dt * 1e3
    print(f"\nRetraso inter-detector medido (L1 -> H1): {delay_ms:.2f} ms (valor LIGO ~ 6.9 ms)")

    fig2 = plt.figure(figsize=(10, 4), layout="constrained")
    plt.plot(t_h1[mask_h1] * 1e3, h1_seg, label="H1 (Hanford)", lw=1.4)
    plt.plot(t_l1[mask_l1] * 1e3, -l1_seg, label="L1 (Livingston, invertido)", lw=1.2, ls=":", alpha=0.8)
    plt.plot(
        t_l1[mask_l1] * 1e3 + delay_ms, -l1_seg,
        label=f"L1 desplazado +{delay_ms:.2f} ms", lw=1.4, ls="--"
    )
    plt.xlim(-40, 40)
    plt.xlabel(f"Tiempo relativo al GPS {merger.time} (ms)")
    plt.ylabel("Whitened Strain (σ)")
    plt.title(f"Coincidencia H1 vs. L1 — Retraso medido por correlación: {delay_ms:.2f} ms")
    plt.legend()
    fig2.savefig("rol3_h1_l1_delay.png", dpi=200)
    plt.show()
