import os
import warnings
warnings.filterwarnings("ignore", "Wswiglal-redir-stdio")

import numpy as np
import matplotlib.pyplot as plt
from scipy import fft, signal
from pycbc.catalog import Merger

# ==============================================================================
# 1. GENERACIÓN DE ONDA COMPLETA (h_plus, h_cross): ROL 2 O MANUAL CORREGIDA
# ==============================================================================
def append_merger_ringdown(h_plus, h_cross, dt, f_isco=62.1, f_qnm=252.3,
                           tau_rd=0.00407, t_merger=0.016, t_rd_len=0.06):
    """Conecta suavemente el fin del inspiral (ISCO) con el merger y el ringdown."""
    z_insp = h_plus + 1j * h_cross

    # Envolvente y fase instantánea reales en el último punto (sin salto de fase)
    A_isco = np.abs(z_insp[-1])
    phi_isco = np.angle(z_insp[-1])

    # Puente suave Plunge/Merger: rampa monótona de frecuencia de f_isco -> f_qnm
    n_m = max(2, int(round(t_merger / dt)))
    u = np.linspace(1.0 / n_m, 1.0, n_m)
    f_m = f_isco + (f_qnm - f_isco) * (u ** 2)
    A_m = A_isco * (f_m / f_isco) ** (2.0 / 3.0)
    phi_m = phi_isco + np.cumsum(2.0 * np.pi * f_m) * dt
    z_merger = A_m * np.exp(1j * phi_m)

    # Cola Ringdown (modo cuasinormal l=2, m=2, n=0 del agujero final Kerr)
    n_rd = int(round(t_rd_len / dt))
    t_rd = np.arange(1, n_rd + 1) * dt
    z_rd = A_m[-1] * np.exp(-t_rd / tau_rd) * np.exp(
        1j * (phi_m[-1] + 2.0 * np.pi * f_qnm * t_rd)
    )

    z_full = np.concatenate([z_insp, z_merger, z_rd])
    return np.real(z_full), np.imag(z_full)


def generate_manual_gw150914(dt=1.0 / 4096.0):
    """Simulación RK4 1PN en marco del detector (z=0.09) con h+ y hx completos."""
    G = 6.67430e-11
    c = 2.99792458e8
    M_sun = 1.98847e30
    Mpc = 3.08567758e22

    # Masas en el marco del detector: M_det = (1 + z) * M_src (z ≈ 0.09)
    m1, m2 = 39.2 * M_sun, 31.6 * M_sun
    M = m1 + m2
    mu = (m1 * m2) / M
    D = 410.0 * Mpc
    r_isco = 6.0 * G * M / (c ** 2)

    def derivatives(state):
        r, _ = state
        dr_dt = -(64.0 / 5.0) * (G**3 * mu * M**2) / (c**5 * r**3)
        omega = np.sqrt(G * M / r**3) * (
            1.0 - (3.0 * G * M / (2.0 * c**2 * r)) * (1.0 - mu / (3.0 * M))
        )
        return np.array([dr_dt, omega])

    state = np.array([15.0 * r_isco, 0.0])
    r_hist, phi_hist = [], []
    while state[0] > r_isco:
        r_hist.append(state[0])
        phi_hist.append(state[1])
        k1 = derivatives(state)
        k2 = derivatives(state + 0.5 * dt * k1)
        k3 = derivatives(state + 0.5 * dt * k2)
        k4 = derivatives(state + dt * k3)
        state = state + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

    r_arr = np.array(r_hist)
    phi_arr = np.array(phi_hist)
    omega_arr = np.sqrt(G * M / r_arr**3)

    # Envolvente y dos polarizaciones (face-on)
    amp = 4.0 * G * mu * (r_arr**2) * (omega_arr**2) / (c**4 * D)
    hp_insp = amp * np.cos(2.0 * phi_arr)
    hc_insp = amp * np.sin(2.0 * phi_arr)

    f_isco_actual = omega_arr[-1] / np.pi
    hp, hc = append_merger_ringdown(hp_insp, hc_insp, dt, f_isco=f_isco_actual)
    return hp, hc, dt, "Simulación Manual (RK4 1PN + Merger/RD)"


def load_simulation(npz_path="h_sim.npz", dt_fallback=1.0 / 4096.0):
    """Carga h_sim.npz de Rol 2 si existe; si no, usa la simulación manual."""
    if os.path.exists(npz_path):
        data = np.load(npz_path)
        hp = data["h_plus"].astype(float)
        hc = data["h_cross"].astype(float)
        t = data["t"].astype(float)
        dt_sim = float(t[1] - t[0])

        # Deshacer taper final de 20 ms de Rol 2 antes de empalmar merger+ringdown
        n_end = int(round(0.02 / dt_sim))
        if n_end > 2 and len(hp) > n_end + 10:
            hp, hc = hp[:-n_end], hc[:-n_end]

        hp, hc = append_merger_ringdown(hp, hc, dt_sim, f_isco=62.1)
        return hp, hc, dt_sim, "Rol 2 (3.5PN 12 modos + Merger/RD)"
    return generate_manual_gw150914(dt=dt_fallback)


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

        # Base ortonormal (e1, e2) en la ventana de análisis
        e1 = p / n_p
        c_orth = c - np.dot(c, e1) * e1
        n_c = np.linalg.norm(c_orth)
        e2 = c_orth / n_c if n_c > 1e-12 else np.zeros_like(e1)

        # Proyección óptima: resuelve amplitud y fase φ_c en forma cerrada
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
merger = Merger("GW150914")
hp_raw, hc_raw, dt_sim, sim_label = load_simulation("h_sim.npz")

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

    # Calibración verdadera a unidades de σ usando ruido fuera del evento (|t - t0| > 1 s)
    off_source = np.abs(gps_times - merger.time) > 1.0
    noise_std = np.std(clean_raw[off_source])
    clean_strain = clean_raw / noise_std

    # Procesamiento idéntico para ambas polarizaciones de la simulación
    hp_ready = prepare_template(hp_raw, dt_sim, dt, len(raw_strain))
    hc_ready = prepare_template(hc_raw, dt_sim, dt, len(raw_strain))
    hp_clean = bandpass(whiten(hp_ready, dt, freqs_psd, psd), 35, 350, dt)[trim:-trim] / noise_std
    hc_clean = bandpass(whiten(hc_ready, dt, freqs_psd, psd), 35, 350, dt)[trim:-trim] / noise_std

    # Ajuste óptimo sobre (Δt, φ_c, amplitud)
    fit = fit_template_2pol(clean_strain, hp_clean, hc_clean, dt)
    res_std = np.std(fit["residual"])
    results[det] = {"gps": gps_times, "clean": clean_strain, "dt": dt}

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

    # Fila 3: Espectrograma de amplitud mejorado (contraste del chirp)
    f_spec, t_spec, Sxx = signal.spectrogram(
        clean_strain, fs=1.0 / dt, nperseg=256, noverlap=244, window="hann"
    )
    t_spec_aligned = t_spec - (fit["peak_det"] * dt)
    amp_spec = np.sqrt(Sxx)
    vmax = np.percentile(amp_spec[(f_spec >= 35) & (f_spec <= 350)], 99.5)
    axes[2, col].pcolormesh(
        t_spec_aligned, f_spec, amp_spec, shading="gouraud", cmap="magma", vmin=0, vmax=vmax
    )
    axes[2, col].set_title(f"{det} — Espectrograma Tiempo-Frecuencia (Chirp)")
    axes[2, col].set_ylabel("Frecuencia (Hz)")
    axes[2, col].set_xlabel("Tiempo relativo a la fusión (s)")
    axes[2, col].set_xlim(-0.18, 0.05)
    axes[2, col].set_ylim(35, 350)

plt.show()

# ==============================================================================
# 4. MEDICIÓN CUANTITATIVA DEL RETRASO H1 vs. L1 (~6.9 ms)
# ==============================================================================
t_h1 = results["H1"]["gps"] - merger.time
t_l1 = results["L1"]["gps"] - merger.time
dt = results["H1"]["dt"]

mask_h1 = (t_h1 >= -0.05) & (t_h1 <= 0.05)
mask_l1 = (t_l1 >= -0.05) & (t_l1 <= 0.05)
h1_seg = results["H1"]["clean"][mask_h1]
l1_seg = results["L1"]["clean"][mask_l1]

# Correlación cruzada entre H1 y -L1 para medir Δt automáticamente
corr = signal.correlate(h1_seg, -l1_seg, mode="full")
lags = signal.correlation_lags(len(h1_seg), len(l1_seg), mode="full")
best_lag = lags[np.argmax(corr)]
delay_ms = best_lag * dt * 1e3

plt.figure(figsize=(10, 4), layout="constrained")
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
plt.show()
