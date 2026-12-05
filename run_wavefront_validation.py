import argparse
import json
import os
import sys
import warnings
warnings.filterwarnings("ignore", "Wswiglal-redir-stdio")

import numpy as np
import matplotlib.pyplot as plt
from scipy import fft, signal
from pycbc.catalog import Merger

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import utils as utl


# ==============================================================================
# 1. LOADING THE 3.5 PN IMR SIMULATION (VIA UTILS / ROLE 2)
# ==============================================================================
def get_simulation_waveform(npz_path=None):
    """
    Loads and validates the complete 3.5PN IMR waveform from rol2_out/h_sim.npz using utils.
    If the file has not yet been generated on disk, runs the official Role 1 -> Role 2 pipeline.
    """
    candidates = [npz_path] if npz_path else [os.path.join("rol2_out", "h_sim.npz"), "h_sim.npz"]
    found_path = next((p for p in candidates if p and os.path.exists(p)), None)

    if found_path is not None:
        sim = utl.load_h_sim(found_path)
        utl.validate_h_sim(sim)
        return sim, found_path

    import imr_engine as imr
    import wave_engine as eng

    rol1_path = os.path.join("results", "inspiral_output_std_nu0.247.npz")
    if os.path.exists(rol1_path):
        rol1 = utl.load_rol1(rol1_path)
    else:
        rol1 = imr.standard_binary_time_evolution(0.0, 1e5, 0.1, 20.0, 39.2, 31.6)
        rol1 = imr.extend_to_imr(rol1)

    out = eng.compute_rol2(rol1, eng.Rol2Config())
    sim = {
        "t": out["t"],
        "h_plus": out["h_plus"],
        "h_cross": out["h_cross"],
        "f_gw": out["f_gw"],
        "is_imr": 1,
        "meta": out["meta"],
    }
    utl.validate_h_sim(sim)
    return sim, "memory (imr_engine + wave_engine 3.5PN)"


# ==============================================================================
# 2. SIGNAL PROCESSING AND EXACT MATCHED FILTERING (Δt, φ_c, Amplitude)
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


def prepare_template(arr, dt_sim, dt_target, target_len, already_tapered=True, taper_start_s=0.10):
    """Resamples if necessary, tapers the start if Role 2 did not already do so, and zero-pads to center."""
    if not np.isclose(dt_sim, dt_target):
        num_samples = int(round(len(arr) * (dt_sim / dt_target)))
        arr = signal.resample(arr, num_samples)

    out = arr.copy()
    if not already_tapered:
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
    Analytically maximizes the Match Score over phase φ_c and amplitude A
    (Gram-Schmidt over h+, hx), sweeping over time shift Δt.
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
# 3. MAIN EXECUTION: VALIDATION ON H1 AND L1
# ==============================================================================
def main(argv=None):
    parser = argparse.ArgumentParser(description="Role 3: LIGO H1/L1 wavefront validation for GW150914")
    parser.add_argument("--input", default=None, help="Path to Role 2 h_sim.npz (default: rol2_out/h_sim.npz)")
    parser.add_argument("--out", default="rol3_out", help="Output directory (default: rol3_out)")
    parser.add_argument("--paraview", action="store_true", help="Export ParaView-ready files via rol3_paraview.py")
    parser.add_argument("--no-show", action="store_true", help="Save figures without opening interactive windows")
    args = parser.parse_args(argv)

    os.makedirs(args.out, exist_ok=True)

    merger = Merger("GW150914")
    sim, source_label = get_simulation_waveform(args.input)
    meta = sim.get("meta", {})

    t_sim = np.asarray(sim["t"], dtype=float)
    hp_raw = np.asarray(sim["h_plus"], dtype=float)
    hc_raw = np.asarray(sim["h_cross"], dtype=float)
    dt_sim = float(t_sim[1] - t_sim[0])

    f_isco = float(meta.get("f_isco", sim.get("f_isco", 62.1)))
    f_qnm = float(meta.get("f_qnm", sim.get("f_qnm", 250.0)))
    tau_rd = float(meta.get("tau_rd", sim.get("tau_rd", 0.00403)))
    already_tapered = float(meta.get("taper_start_s", sim.get("taper_start_s", 0.0))) > 0.0

    print(f"Template validated from: {source_label}")
    print(f"Model: {meta.get('approximant', 'TaylorT4 3.5PN + IMR C1')}")
    print(f"Physical frequencies: f_ISCO = {f_isco:.1f} Hz | f_QNM = {f_qnm:.1f} Hz | tau_RD = {tau_rd*1e3:.2f} ms\n")

    fig, axes = plt.subplots(3, 2, figsize=(14, 11), layout="constrained")
    results = {}
    fits = {}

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

        hp_ready = prepare_template(hp_raw, dt_sim, dt, len(raw_strain), already_tapered=already_tapered)
        hc_ready = prepare_template(hc_raw, dt_sim, dt, len(raw_strain), already_tapered=already_tapered)
        hp_clean = bandpass(whiten(hp_ready, dt, freqs_psd, psd), 35, 350, dt)[trim:-trim] / noise_std
        hc_clean = bandpass(whiten(hc_ready, dt, freqs_psd, psd), 35, 350, dt)[trim:-trim] / noise_std

        fit = fit_template_2pol(clean_strain, hp_clean, hc_clean, dt)
        res_std = np.std(fit["residual"])
        fit["sigma_res"] = res_std
        fits[det] = fit
        results[det] = {"gps": gps_times, "clean": clean_strain, "dt": dt}

        print(
            f"[{det}] Match Score = {fit['match']:.3f} | "
            f"φ_c = {np.degrees(fit['phi_c']):6.1f}° | "
            f"Δt shift = {fit['dt_shift_ms']:+.2f} ms | "
            f"σ_residual = {res_std:.2f}σ"
        )

        # Row 1: Observation vs. Optimized Template
        axes[0, col].plot(fit["t_win"], fit["d_win"], color="tab:blue", lw=1.2, label=f"{det} Real")
        axes[0, col].plot(fit["t_win"], fit["h_opt"], color="tab:orange", lw=1.6, ls="--", label="3.5PN IMR Simulation")
        axes[0, col].set_title(f"{det} — Match: {fit['match']:.3f} | φ_c: {np.degrees(fit['phi_c']):.1f}°")
        axes[0, col].set_ylabel("Whitened Strain (σ)")
        axes[0, col].set_xlim(-0.18, 0.05)
        axes[0, col].legend(loc="upper left", fontsize=8)

        # Row 2: Calibrated residual in σ units
        axes[1, col].plot(fit["t_win"], fit["residual"], color="tab:purple", lw=1.1)
        axes[1, col].axhspan(-1, 1, color="gray", alpha=0.15, label="Noise ±1σ")
        axes[1, col].axhline(0, color="gray", ls=":", lw=0.8)
        axes[1, col].set_title(f"{det} — Residual (σ_res = {res_std:.2f}σ; ideal noise = 1.0σ)")
        axes[1, col].set_ylabel("Residual (σ)")
        axes[1, col].set_xlabel("Time relative to merger (s)")
        axes[1, col].set_xlim(-0.18, 0.05)
        axes[1, col].legend(loc="upper left", fontsize=8)

        # Row 3: Amplitude spectrogram with overlaid physical frequencies
        f_spec, t_spec, Sxx = signal.spectrogram(
            clean_strain, fs=1.0 / dt, nperseg=256, noverlap=244, window="hann"
        )
        t_spec_aligned = t_spec - (fit["peak_det"] * dt)
        amp_spec = np.sqrt(Sxx)
        vmax = np.percentile(amp_spec[(f_spec >= 35) & (f_spec <= 350)], 99.5)
        axes[2, col].pcolormesh(
            t_spec_aligned, f_spec, amp_spec, shading="gouraud", cmap="magma", vmin=0, vmax=vmax
        )
        axes[2, col].axhline(f_isco, color="cyan", ls="--", lw=1.0, label=f"ISCO ({f_isco:.0f} Hz)")
        axes[2, col].axhline(f_qnm, color="lime", ls=":", lw=1.1, label=f"Ringdown QNM ({f_qnm:.0f} Hz)")
        axes[2, col].set_title(f"{det} — Time-Frequency Spectrogram (Chirp)")
        axes[2, col].set_ylabel("Frequency (Hz)")
        axes[2, col].set_xlabel("Time relative to merger (s)")
        axes[2, col].set_xlim(-0.18, 0.05)
        axes[2, col].set_ylim(35, 350)
        axes[2, col].legend(loc="upper left", fontsize=8)

    fig.savefig(os.path.join(args.out, "wavefront_validation_diagnostics.png"), dpi=200)

    # ==========================================================================
    # 4. QUANTITATIVE MEASUREMENT OF THE H1 vs. L1 DELAY (~6.9 ms)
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
    print(f"\nMeasured inter-detector delay (L1 -> H1): {delay_ms:.2f} ms (LIGO value ~ 6.9 ms)")

    t_coinc_ms = t_h1[mask_h1] * 1e3
    l1_shifted = np.interp(t_coinc_ms, t_l1[mask_l1] * 1e3 + delay_ms, -l1_seg)

    fig2 = plt.figure(figsize=(10, 4), layout="constrained")
    plt.plot(t_coinc_ms, h1_seg, label="H1 (Hanford)", lw=1.4)
    plt.plot(t_l1[mask_l1] * 1e3, -l1_seg, label="L1 (Livingston, inverted)", lw=1.2, ls=":", alpha=0.8)
    plt.plot(
        t_l1[mask_l1] * 1e3 + delay_ms, -l1_seg,
        label=f"L1 shifted +{delay_ms:.2f} ms", lw=1.4, ls="--"
    )
    plt.xlim(-40, 40)
    plt.xlabel(f"Time relative to GPS {merger.time} (ms)")
    plt.ylabel("Whitened Strain (σ)")
    plt.title(f"H1 vs. L1 Coincidence — Correlation-measured delay: {delay_ms:.2f} ms")
    plt.legend()
    fig2.savefig(os.path.join(args.out, "wavefront_h1_l1_delay.png"), dpi=200)

    # ==========================================================================
    # 5. SAVE VALIDATION BUNDLE (.NPZ) & DELEGATE PARAVIEW EXPORT
    # ==========================================================================
    val_bundle = {
        "t_win": fits["H1"]["t_win"],
        "H1_strain": fits["H1"]["d_win"],
        "H1_template": fits["H1"]["h_opt"],
        "H1_residual": fits["H1"]["residual"],
        "L1_strain": fits["L1"]["d_win"],
        "L1_template": fits["L1"]["h_opt"],
        "L1_residual": fits["L1"]["residual"],
        "H1_match": np.float64(fits["H1"]["match"]),
        "H1_phi_c_deg": np.float64(np.degrees(fits["H1"]["phi_c"])),
        "H1_dt_shift_ms": np.float64(fits["H1"]["dt_shift_ms"]),
        "H1_sigma_res": np.float64(fits["H1"]["sigma_res"]),
        "L1_match": np.float64(fits["L1"]["match"]),
        "L1_phi_c_deg": np.float64(np.degrees(fits["L1"]["phi_c"])),
        "L1_dt_shift_ms": np.float64(fits["L1"]["dt_shift_ms"]),
        "L1_sigma_res": np.float64(fits["L1"]["sigma_res"]),
        "t_coinc_ms": t_coinc_ms,
        "H1_coinc": h1_seg,
        "L1_coinc_inv": -l1_seg,
        "L1_coinc_shifted": l1_shifted,
        "delay_ms": np.float64(delay_ms),
        "f_isco": np.float64(f_isco),
        "f_qnm": np.float64(f_qnm),
        "tau_rd": np.float64(tau_rd),
        "h_sim_path": source_label if os.path.exists(source_label) else "",
        "meta_json": json.dumps(meta, default=float),
    }
    npz_out = os.path.join(args.out, "wavefront_validation.npz")
    np.savez(npz_out, **val_bundle)
    print(f"Saved validation bundle: {npz_out}")

    if args.paraview:
        import rol3_paraview as pv
        h_sim_arg = source_label if os.path.exists(source_label) else None
        w = pv.export_paraview(val_bundle, os.path.join(args.out, "paraview"))
        print("ParaView:", ", ".join(os.path.relpath(p, args.out) for p in w.values()))

    if not args.no_show:
        plt.show()
    else:
        plt.close("all")


if __name__ == "__main__":
    main()
