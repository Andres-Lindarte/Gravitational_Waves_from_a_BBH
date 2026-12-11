"""
run_wavefront_validation.py -- Stage 3: H1/L1 wavefront validation and comparison against GW150914.

The input is the h_sim.npz file written by run_gravitational_wave.py (Stage 2 output).
    - Loading & contract validation of Role 2 3.5PN IMR waveform
  - Conditioning (whitening + 35-350 Hz bandpass filtering) of H1/L1 strain and template
  - Matched-filtering comparison (Match Score, coalescence phase phi_c, time shift Delta_t, residuals)
  - Inter-detector L1 -> H1 time-of-flight delay measurement (~6.9 ms)
  - Diagnostic plotting and delegation to generate_paraview.py (imr_3d_animation only)
Usage
    python run_wavefront_validation.py --input results/h_sim.npz --out results --paraview --no-show

Outputs in --out:
    wavefront_validation_diagnostics.png  (3x2 panel: H1/L1, time-domain, residual, spectrogram)
    paraview/                        (ParaView-ready files via generate_paraview.py)
"""
import argparse
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore", "Wswiglal-redir-stdio")

import matplotlib.pyplot as plt
import numpy as np
from pycbc.catalog import Merger
from scipy import signal

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import utils as utl
import theoretical_expressions as thexp


# ==============================================================================
# 1. ROLE 2 WAVEFORM LOADING & CONTRACT VALIDATION
# ==============================================================================
def load_validated_simulation(npz_path=None):
    """Loads and validates the complete 3.5PN IMR waveform from Role 2."""
    candidates = [npz_path] if npz_path else [os.path.join("results", "h_sim.npz"), "h_sim.npz"]
    found_path = next((p for p in candidates if p and os.path.exists(p)), None)
    if found_path is None:
        raise FileNotFoundError(
            "Stage 2 waveform h_sim.npz not found. Run run_gravitational_wave.py first or pass --input <path>."
        )
    sim = utl.load_h_sim(found_path)
    utl.validate_h_sim(sim)
    return sim, found_path


# ==============================================================================
# 2. DETECTOR CONDITIONING (WHITENING + BANDPASS) & TEMPLATE COMPARISON
# ==============================================================================
def condition_and_fit_detector(raw_strain, sample_times, merger_time, dt, hp_raw, hc_raw, dt_sim, already_tapered):
    """
    Applies identical whitening (via Welch PSD) and 35-350 Hz bandpass filtering to
    both LIGO detector strain and the 3.5PN IMR polarizations, then performs 2-polarization
    matched-filtering optimization.
    """
    trim = int(2.0 / dt)

    # 1. PSD estimation, whitening, and 35-350 Hz bandpass filtering on detector data
    freqs_psd, psd = thexp.estimate_psd_welch(raw_strain, dt, segment_s=4.0)
    whitened_det = thexp.whiten_strain(raw_strain, dt, freqs_psd, psd)
    clean_raw = thexp.bandpass_filter(whitened_det, f_low=35.0, f_high=350.0, dt=dt)[trim:-trim]
    gps_times = sample_times[trim:-trim]

    # Normalize noise floor to unit sigma using off-source data (> 1 s from merger)
    off_source = np.abs(gps_times - merger_time) > 1.0
    noise_std = float(np.std(clean_raw[off_source]))
    clean_strain = clean_raw / noise_std

    # 2. Identical conditioning on h+ and hx templates (resample/pad -> whiten -> bandpass)
    hp_ready = utl.prepare_template_series(hp_raw, dt_sim, dt, len(raw_strain), already_tapered=already_tapered)
    hc_ready = utl.prepare_template_series(hc_raw, dt_sim, dt, len(raw_strain), already_tapered=already_tapered)

    hp_clean = thexp.bandpass_filter(thexp.whiten_strain(hp_ready, dt, freqs_psd, psd), 35.0, 350.0, dt)[trim:-trim] / noise_std
    hc_clean = thexp.bandpass_filter(thexp.whiten_strain(hc_ready, dt, freqs_psd, psd), 35.0, 350.0, dt)[trim:-trim] / noise_std

    # 3. Matched-filtering comparison against GW150914
    fit = thexp.matched_filter_2pol(clean_strain, hp_clean, hc_clean, dt)
    fit["sigma_res"] = float(np.std(fit["residual"]))
    return gps_times, clean_strain, fit


# ==============================================================================
# 3. DIAGNOSTIC FIGURES
# ==============================================================================
def plot_validation_diagnostics(fits, results, f_isco, f_qnm, out_path):
    """Generates the 3x2 comparison figure (data vs template, residual, spectrogram)."""
    fig, axes = plt.subplots(3, 2, figsize=(14, 11), layout="constrained")
    for col, det in enumerate(["H1", "L1"]):
        fit = fits[det]
        clean_strain = results[det]["clean"]
        dt = results[det]["dt"]

        axes[0, col].plot(fit["t_win"], fit["d_win"], color="tab:blue", lw=1.2, label=f"{det} Real")
        axes[0, col].plot(fit["t_win"], fit["h_opt"], color="tab:orange", lw=1.6, ls="--", label="3.5PN IMR Simulation")
        axes[0, col].set_title(f"{det} — Match: {fit['match']:.3f} | φ_c: {np.degrees(fit['phi_c']):.1f}°")
        axes[0, col].set_ylabel("Whitened Strain (σ)")
        axes[0, col].set_xlim(-0.18, 0.05)
        axes[0, col].legend(loc="upper left", fontsize=8)

        axes[1, col].plot(fit["t_win"], fit["residual"], color="tab:purple", lw=1.1)
        axes[1, col].axhspan(-1, 1, color="gray", alpha=0.15, label="Noise ±1σ")
        axes[1, col].axhline(0, color="gray", ls=":", lw=0.8)
        axes[1, col].set_title(f"{det} — Residual (σ_res = {fit['sigma_res']:.2f}σ; ideal noise = 1.0σ)")
        axes[1, col].set_ylabel("Residual (σ)")
        axes[1, col].set_xlabel("Time relative to merger (s)")
        axes[1, col].set_xlim(-0.18, 0.05)
        axes[1, col].legend(loc="upper left", fontsize=8)

        f_spec, t_spec, Sxx = signal.spectrogram(clean_strain, fs=1.0 / dt, nperseg=256, noverlap=244, window="hann")
        t_spec_aligned = t_spec - (fit["peak_det"] * dt)
        amp_spec = np.sqrt(Sxx)
        vmax = np.percentile(amp_spec[(f_spec >= 35) & (f_spec <= 350)], 99.5)
        axes[2, col].pcolormesh(t_spec_aligned, f_spec, amp_spec, shading="gouraud", cmap="magma", vmin=0, vmax=vmax)
        axes[2, col].axhline(f_isco, color="cyan", ls="--", lw=1.0, label=f"ISCO ({f_isco:.0f} Hz)")
        axes[2, col].axhline(f_qnm, color="lime", ls=":", lw=1.1, label=f"Ringdown QNM ({f_qnm:.0f} Hz)")
        axes[2, col].set_title(f"{det} — Time-Frequency Spectrogram (Chirp)")
        axes[2, col].set_ylabel("Frequency (Hz)")
        axes[2, col].set_xlabel("Time relative to merger (s)")
        axes[2, col].set_xlim(-0.18, 0.05)
        axes[2, col].set_ylim(35, 350)
        axes[2, col].legend(loc="upper left", fontsize=8)

    fig.savefig(out_path, dpi=200)


def plot_coincidence_delay(t_coinc_ms, h1_seg, t_l1_ms, l1_seg, delay_ms, merger_time, out_path):
    """Generates H1 vs inverted/shifted L1 coincidence plot."""
    fig = plt.figure(figsize=(10, 4), layout="constrained")
    plt.plot(t_coinc_ms, h1_seg, label="H1 (Hanford)", lw=1.4)
    plt.plot(t_l1_ms, -l1_seg, label="L1 (Livingston, inverted)", lw=1.2, ls=":", alpha=0.8)
    plt.plot(t_l1_ms + delay_ms, -l1_seg, label=f"L1 shifted +{delay_ms:.2f} ms", lw=1.4, ls="--")
    plt.xlim(-40, 40)
    plt.xlabel(f"Time relative to GPS {merger_time} (ms)")
    plt.ylabel("Whitened Strain (σ)")
    plt.title(f"H1 vs. L1 Coincidence — Correlation-measured delay: {delay_ms:.2f} ms")
    plt.legend()
    fig.savefig(out_path, dpi=200)


# ==============================================================================
# 4. MAIN EXECUTION
# ==============================================================================
def main(argv=None):
    parser = argparse.ArgumentParser(description="Role 3: LIGO H1/L1 validation for GW150914")
    parser.add_argument("--input", default=None, help="Path to Stage 2 h_sim.npz (default: results/h_sim.npz)")
    parser.add_argument("--out", default="results", help="Output directory (default: results)")
    parser.add_argument("--paraview", action="store_true", help="Export ParaView-ready files via generate_paraview.py")
    parser.add_argument("--no-show", action="store_true", help="Save figures without opening interactive windows")
    args = parser.parse_args(argv)

    os.makedirs(args.out, exist_ok=True)

    merger = Merger("GW150914")
    sim, source_label = load_validated_simulation(args.input)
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

    results = {}
    fits = {}
    for det in ["H1", "L1"]:
        ts = merger.strain(det)
        dt = float(ts.delta_t)
        gps_times, clean_strain, fit = condition_and_fit_detector(
            raw_strain=ts.numpy(),
            sample_times=ts.sample_times.numpy(),
            merger_time=float(merger.time),
            dt=dt,
            hp_raw=hp_raw,
            hc_raw=hc_raw,
            dt_sim=dt_sim,
            already_tapered=already_tapered,
        )
        fits[det] = fit
        results[det] = {"gps": gps_times, "clean": clean_strain, "dt": dt}
        print(
            f"[{det}] Match Score = {fit['match']:.3f} | "
            f"φ_c = {np.degrees(fit['phi_c']):6.1f}° | "
            f"Δt shift = {fit['dt_shift_ms']:+.2f} ms | "
            f"σ_residual = {fit['sigma_res']:.2f}σ"
        )

    plot_validation_diagnostics(
        fits, results, f_isco, f_qnm, os.path.join(args.out, "wavefront_validation_diagnostics.png")
    )

    # Inter-detector delay measurement (L1 -> H1, expected ~6.9 ms)
    t_h1 = results["H1"]["gps"] - float(merger.time)
    t_l1 = results["L1"]["gps"] - float(merger.time)
    dt = results["H1"]["dt"]
    delay_ms, t_coinc_ms, h1_seg, l1_seg, l1_shifted = utl.measure_cross_correlation_delay(
        t_h1, results["H1"]["clean"], t_l1, -results["L1"]["clean"], dt, window_s=0.05
    )
    print(f"\nMeasured inter-detector delay (L1 -> H1): {delay_ms:.2f} ms (LIGO value ~ 6.9 ms)")

    mask_l1 = (t_l1 >= -0.05) & (t_l1 <= 0.05)
    plot_coincidence_delay(
        t_coinc_ms, h1_seg, t_l1[mask_l1] * 1e3, -l1_seg, delay_ms, merger.time,
        os.path.join(args.out, "wavefront_h1_l1_delay.png"),
    )

    # Save validation bundle and optionally export ONLY imr_3d_animation for ParaView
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
        "L1_coinc_inv": l1_seg,
        "L1_coinc_shifted": l1_shifted,
        "delay_ms": np.float64(delay_ms),
        "f_isco": np.float64(f_isco),
        "f_qnm": np.float64(f_qnm),
        "tau_rd": np.float64(tau_rd),
        "h_sim_path": source_label,
        "meta_json": json.dumps(meta, default=float),
    }
    npz_out = os.path.join(args.out, "wavefront_validation.npz")
    utl.save_validation_bundle(npz_out, val_bundle)
    print(f"Saved validation bundle: {npz_out}")

    if args.paraview:
        import generate_paraview as pv
        pvd_path = pv.export_paraview(source_label, os.path.join(args.out, "paraview"))
        print("ParaView:", os.path.relpath(pvd_path, args.out))

    if not args.no_show:
        plt.show()
    else:
        plt.close("all")


if __name__ == "__main__":
    main()
