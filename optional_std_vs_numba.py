"""
optional_std_vs_numba.py -- Benchmark / validation of the Numba integrator against the standard (solve_ivp) one.

Runs N complete IMR simulations (Stage 1: TaylorT4 3.5PN inspiral + merger + ringdown) with the STANDARD protocol
(scipy solve_ivp, RK45) and N with the NUMBA protocol (numba RK45 kernel), for N different symmetric mass ratios nu
(fixed total mass, only the mass ratio changes, just to vary the problem), and produces ONE figure + CSV + JSON with
everything needed to decide whether Numba can replace solve_ivp:

    SPEED     per-simulation wall time, (a) integration only and (b) complete IMR protocol, and the speed-up;
              cold start (empty Numba cache = compilation) vs warm start, and the break-even number of runs.
    MEMORY    peak Python/NumPy memory per simulation (tracemalloc), integration only and complete protocol.
    ACCURACY  max relative difference in x(t), max |difference| in the orbital phase, difference in the ISCO time,
              and (optionally) the maximum difference of the Stage 2 waveform h+ built from both.
    WORK      accepted steps / RHS evaluations are not measured (identical algorithm); number of samples is compared.

Fairness: the two protocols are interleaved (alternating order), each timing is the minimum of --repeats runs, the
timed pass and the memory pass are separate (tracemalloc slows Python down), the Numba kernel is warmed up before the
timed loop (its first-call cost is reported separately and with a fresh cache in a subprocess).

Usage
    python optional_std_vs_numba.py                       # 30 + 30 simulations
    python optional_std_vs_numba.py --n-sims 50 --dt 0.05 --nu-min 0.1 --nu-max 0.25 --out results/std_vs_numba
Outputs in --out:  std_vs_numba.png, std_vs_numba.csv, std_vs_numba_summary.json
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
import time
import tracemalloc
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import utils as utl
import imr_engine as imr

HERE = os.path.dirname(os.path.abspath(__file__))


# --- Helpers ---
def masses_from_nu(nu, m_tot):
    """m1 >= m2 with m1 + m2 = m_tot and m1 m2 / m_tot^2 = nu."""
    root = np.sqrt(1.0 - 4.0 * nu)
    return float(0.5 * m_tot * (1.0 + root)), float(0.5 * m_tot * (1.0 - root))


def run_integration(mode, t_f, dt, f0, m1, m2):
    """Integration only (what differs between the two protocols): returns t, x, phi, isco."""
    nu, x0, n_out = imr._inspiral_setup(0.0, t_f, dt, f0, m1, m2)
    fn = imr.integrate_inspiral_numba if mode == "numba" else imr.integrate_inspiral_standard
    return fn(0.0, t_f, dt, nu, x0, n_out)


def run_protocol(mode, t_f, dt, f0, m1, m2):
    """Complete Stage 1 IMR protocol: integration + kinematics + merger + ringdown."""
    fn = imr.numba_binary_time_evolution if mode == "numba" else imr.standard_binary_time_evolution
    return imr.extend_to_imr(fn(0.0, t_f, dt, f0, m1, m2, verbose=False))


def best_time(fn, repeats):
    best = np.inf
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def peak_memory_mib(fn):
    tracemalloc.start()
    try:
        fn()
        return tracemalloc.get_traced_memory()[1] / 2**20
    finally:
        tracemalloc.stop()


_COLD_SCRIPT = r"""
import sys, time, json
sys.path.insert(0, {here!r})
t0 = time.perf_counter()
import imr_engine as imr
t1 = time.perf_counter()
imr.numba_binary_time_evolution(0.0, {t_f!r}, {dt!r}, {f0!r}, {m1!r}, {m2!r}, verbose=False)
t2 = time.perf_counter()
imr.numba_binary_time_evolution(0.0, {t_f!r}, {dt!r}, {f0!r}, {m1!r}, {m2!r}, verbose=False)
t3 = time.perf_counter()
print(json.dumps(dict(import_s=t1 - t0, first_call_s=t2 - t1, second_call_s=t3 - t2)))
"""


def numba_startup_costs(t_f, dt, f0, m1, m2):
    """First-call cost of the Numba path in a FRESH interpreter: (a) empty cache = JIT compilation, (b) populated
    cache = loading the compiled code from disk. Uses a private NUMBA_CACHE_DIR so the user's cache is untouched."""
    out = {}
    with tempfile.TemporaryDirectory() as cache:
        env = dict(os.environ, NUMBA_CACHE_DIR=cache)
        code = _COLD_SCRIPT.format(here=HERE, t_f=t_f, dt=dt, f0=f0, m1=m1, m2=m2)
        for label in ("cold", "warm_cache"):
            r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=900)
            if r.returncode != 0:
                raise RuntimeError(f"cold-start subprocess failed:\n{r.stderr[-1500:]}")
            out[label] = json.loads(r.stdout.strip().splitlines()[-1])
    return out


# --- Benchmark ---
def benchmark(a):
    nus = np.linspace(a.nu_max, a.nu_min, a.n_sims)           # descending so the longest inspirals are not all at one end
    rows = []
    # Warm-up of the Numba kernel in this process (compile or load from the on-disk cache): reported, not timed in the loop
    m1w, m2w = masses_from_nu(nus[0], a.mtot)
    t0 = time.perf_counter()
    run_protocol("numba", a.tf, a.dt, a.fgw0, m1w, m2w)
    warmup_s = time.perf_counter() - t0
    run_protocol("std", a.tf, a.dt, a.fgw0, m1w, m2w)

    for i, nu in enumerate(nus):
        m1, m2 = masses_from_nu(nu, a.mtot)
        args = (a.tf, a.dt, a.fgw0, m1, m2)
        order = ("std", "numba") if i % 2 == 0 else ("numba", "std")     # alternate to cancel drift / cache effects
        t_int, t_tot, mem_int, mem_tot = {}, {}, {}, {}
        for mode in order:
            t_int[mode] = best_time(lambda: run_integration(mode, *args), a.repeats)
            t_tot[mode] = best_time(lambda: run_protocol(mode, *args), a.repeats)
        for mode in order:                                              # separate pass: tracemalloc slows everything down
            mem_int[mode] = peak_memory_mib(lambda: run_integration(mode, *args))
            mem_tot[mode] = peak_memory_mib(lambda: run_protocol(mode, *args))
        ts, xs, ps, isco_s = run_integration("std", *args)
        tn, xn, pn, isco_n = run_integration("numba", *args)
        same_len = len(ts) == len(tn)
        row = dict(i=i, nu=float(nu), m1=float(m1), m2=float(m2), n_samples_std=len(ts), n_samples_numba=len(tn),
                   t_int_std=t_int["std"], t_int_numba=t_int["numba"], t_tot_std=t_tot["std"], t_tot_numba=t_tot["numba"],
                   mem_int_std=mem_int["std"], mem_int_numba=mem_int["numba"],
                   mem_tot_std=mem_tot["std"], mem_tot_numba=mem_tot["numba"],
                   max_rel_dx=float(np.max(np.abs(xs / xn - 1))) if same_len else np.nan,
                   max_abs_dphi=float(np.max(np.abs(ps - pn))) if same_len else np.nan,
                   d_t_isco=abs(isco_s[0] - isco_n[0]), d_x_isco=abs(isco_s[1] - isco_n[1]),
                   max_rel_dh=np.nan)
        rows.append(row)
        print(f"[{i + 1:3d}/{a.n_sims}] nu={nu:.4f}  integration: std {row['t_int_std'] * 1e3:7.1f} ms  numba {row['t_int_numba'] * 1e3:6.2f} ms "
              f"(x{row['t_int_std'] / row['t_int_numba']:5.1f})  | IMR total: std {row['t_tot_std'] * 1e3:7.1f}  numba {row['t_tot_numba'] * 1e3:7.1f} ms  "
              f"| max|dx/x|={row['max_rel_dx']:.1e}", flush=True)

    # Optional: the Stage 2 waveform built from both Stage 1 results (spread over the nu range)
    if a.waveform_checks > 0:
        import wave_engine as eng
        idx = np.unique(np.linspace(0, a.n_sims - 1, min(a.waveform_checks, a.n_sims)).astype(int))
        for i in idx:
            m1, m2 = masses_from_nu(rows[i]["nu"], a.mtot)
            hs = eng.compute_stage2(run_protocol("std", a.tf, a.dt, a.fgw0, m1, m2), eng.Stage2Config())
            hn = eng.compute_stage2(run_protocol("numba", a.tf, a.dt, a.fgw0, m1, m2), eng.Stage2Config())
            if len(hs["t"]) == len(hn["t"]):
                rows[i]["max_rel_dh"] = float(np.max(np.abs(hs["h_plus"] - hn["h_plus"])) / np.max(np.abs(hs["h_plus"])))
    cold = None
    if not a.no_cold_start:
        print("Measuring cold start (fresh interpreter, empty Numba cache) ...", flush=True)
        m1c, m2c = masses_from_nu(0.247, a.mtot)
        cold = numba_startup_costs(a.tf, a.dt, a.fgw0, m1c, m2c)
    return rows, warmup_s, cold


def summarize(rows, warmup_s, cold, a):
    g = lambda k: np.array([r[k] for r in rows], float)
    sp_int, sp_tot = g("t_int_std") / g("t_int_numba"), g("t_tot_std") / g("t_tot_numba")
    s = dict(n_sims=len(rows), nu_min=float(g("nu").min()), nu_max=float(g("nu").max()), m_tot_Msun=a.mtot, dt=a.dt, fgw0=a.fgw0,
             numba_version=__import__("numba").__version__, python=sys.version.split()[0], cpu_count=os.cpu_count(),
             std_integration_ms_mean=float(g("t_int_std").mean() * 1e3), numba_integration_ms_mean=float(g("t_int_numba").mean() * 1e3),
             std_total_ms_mean=float(g("t_tot_std").mean() * 1e3), numba_total_ms_mean=float(g("t_tot_numba").mean() * 1e3),
             speedup_integration_median=float(np.median(sp_int)), speedup_integration_min=float(sp_int.min()), speedup_integration_max=float(sp_int.max()),
             speedup_total_median=float(np.median(sp_tot)), speedup_total_min=float(sp_tot.min()), speedup_total_max=float(sp_tot.max()),
             peak_mem_int_std_MiB=float(g("mem_int_std").max()), peak_mem_int_numba_MiB=float(g("mem_int_numba").max()),
             peak_mem_tot_std_MiB=float(g("mem_tot_std").max()), peak_mem_tot_numba_MiB=float(g("mem_tot_numba").max()),
             max_rel_dx=float(np.nanmax(g("max_rel_dx"))), max_abs_dphi_rad=float(np.nanmax(g("max_abs_dphi"))),
             max_d_t_isco=float(g("d_t_isco").max()), max_d_x_isco=float(g("d_x_isco").max()),
             same_number_of_samples=bool(np.all(g("n_samples_std") == g("n_samples_numba"))),
             max_rel_dh_checked=(float(np.nanmax(g("max_rel_dh"))) if np.any(np.isfinite(g("max_rel_dh"))) else None),
             in_process_first_call_s=warmup_s, cold_start=cold)
    saved = g("t_tot_std").mean() - g("t_tot_numba").mean()
    if cold is not None:
        compile_s = cold["cold"]["first_call_s"] - cold["cold"]["second_call_s"]
        load_s = cold["warm_cache"]["first_call_s"] - cold["warm_cache"]["second_call_s"]
        s["compile_cost_s"], s["cache_load_cost_s"] = compile_s, load_s
        s["break_even_runs_cold"] = float(compile_s / saved) if saved > 0 else None
        s["break_even_runs_cached"] = float(load_s / saved) if saved > 0 else None
    return s


def save_tables(rows, summary, out):
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "std_vs_numba.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(out, "std_vs_numba_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)


def make_figure(rows, summary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    g = lambda k: np.array([r[k] for r in rows], float)
    nu = g("nu")
    C_STD, C_NB = "#4C6A92", "#D9822B"
    fig, ax = plt.subplots(2, 3, figsize=(16, 9), layout="constrained")

    a = ax[0, 0]
    a.semilogy(nu, g("t_int_std") * 1e3, "o-", color=C_STD, ms=4, label="solve_ivp (integration)")
    a.semilogy(nu, g("t_int_numba") * 1e3, "o-", color=C_NB, ms=4, label="Numba (integration)")
    a.semilogy(nu, g("t_tot_std") * 1e3, "s--", color=C_STD, ms=3, alpha=0.6, label="solve_ivp (full IMR protocol)")
    a.semilogy(nu, g("t_tot_numba") * 1e3, "s--", color=C_NB, ms=3, alpha=0.6, label="Numba (full IMR protocol)")
    a.set(xlabel=r"symmetric mass ratio $\nu$", ylabel="time per simulation [ms]", title="(a) Speed: warm start, best of repeats")
    a.set_ylim(g("t_int_numba").min() * 1e3 / 2.5, g("t_tot_std").max() * 1e3 * 1.6)
    a.legend(fontsize=7.5, loc="lower left", ncol=2)

    a = ax[0, 1]
    a.plot(nu, g("t_int_std") / g("t_int_numba"), "o-", color=C_NB, ms=4, label="integration only")
    a.plot(nu, g("t_tot_std") / g("t_tot_numba"), "s--", color="tab:green", ms=3, label="full IMR protocol")
    a.axhline(1.0, color="gray", lw=0.8)
    a.set(xlabel=r"$\nu$", ylabel="speed-up (std time / numba time)", title="(b) Speed-up of Numba over solve_ivp")
    a.legend(fontsize=8)

    a = ax[0, 2]
    be = summary.get("break_even_runs_cold")
    n_meas = len(rows)
    n_ext = int(max(n_meas, 1.4 * be)) if be else n_meas
    n = np.arange(1, n_ext + 1)
    m_std, m_nb = g("t_tot_std").mean(), g("t_tot_numba").mean()
    a.plot(n, n * m_std, color=C_STD, label="solve_ivp")
    a.plot(n, n * m_nb, color=C_NB, label="Numba, warm (compiled code cached)")
    if "compile_cost_s" in summary:
        a.plot(n, n * m_nb + summary["compile_cost_s"], color=C_NB, ls="--", label="Numba + first compilation (cold start)")
        if be:
            a.axvline(be, color="gray", ls=":", lw=1)
            a.text(be, a.get_ylim()[1] * 0.45, f" break-even ≈ {be:.0f} runs", fontsize=8, rotation=90, va="center", ha="right")
    if n_ext > n_meas:
        a.axvspan(n_meas, n_ext, color="gray", alpha=0.08, lw=0)
        a.text(n_meas + 4, a.get_ylim()[1] * 0.02, "extrapolated with the measured mean time per run →", fontsize=7.5, va="bottom")
    a.set(xlabel="number of simulations run", ylabel="cumulative time [s]", title="(c) Cumulative cost incl. compilation")
    a.legend(fontsize=8)

    a = ax[1, 0]
    a.plot(nu, g("mem_int_std"), "o-", color=C_STD, ms=4, label="solve_ivp (integration)")
    a.plot(nu, g("mem_int_numba"), "o-", color=C_NB, ms=4, label="Numba (integration)")
    a.plot(nu, g("mem_tot_std"), "s--", color=C_STD, ms=3, alpha=0.6, label="solve_ivp (full protocol)")
    a.plot(nu, g("mem_tot_numba"), "s--", color=C_NB, ms=3, alpha=0.6, label="Numba (full protocol)")
    a.set_ylim(0, max(g("mem_tot_std").max(), g("mem_tot_numba").max(), g("mem_int_std").max()) * 1.35)
    a.set(xlabel=r"$\nu$", ylabel="peak traced memory [MiB]", title="(d) Peak memory per simulation (tracemalloc)")
    a.legend(fontsize=8)

    a = ax[1, 1]
    a.semilogy(nu, np.maximum(g("max_rel_dx"), 1e-18), "o-", color="tab:purple", ms=4, label=r"max $|x_{std}/x_{nb}-1|$")
    a.semilogy(nu, np.maximum(g("max_abs_dphi"), 1e-18), "s-", color="tab:red", ms=3, label=r"max $|\phi_{std}-\phi_{nb}|$ [rad]")
    a.semilogy(nu, np.maximum(g("d_t_isco"), 1e-18), "^-", color="tab:brown", ms=3, label=r"$|t_{ISCO}$ difference$|$ [G m/c³]")
    dh = g("max_rel_dh")
    if np.any(np.isfinite(dh)):
        a.semilogy(nu[np.isfinite(dh)], np.maximum(dh[np.isfinite(dh)], 1e-18), "D", color="k", ms=5, label=r"max $|\Delta h_+|/\max|h_+|$ (Stage 2)")
    a.axhline(1e-9, color="gray", ls=":", lw=1, label="solver rtol = 1e-9")
    a.set(xlabel=r"$\nu$", ylabel="difference", title="(e) Accuracy: Numba vs solve_ivp", ylim=(1e-18, 1e-4))
    a.legend(fontsize=7, loc="upper left")

    a = ax[1, 2]
    a.axis("off")
    s = summary
    lines = [f"{s['n_sims']} + {s['n_sims']} IMR simulations,  ν ∈ [{s['nu_min']:.3f}, {s['nu_max']:.3f}],  m = {s['m_tot_Msun']:g} M☉",
             f"f_gw0 = {s['fgw0']:g} Hz, dt = {s['dt']:g} G m/c³;  Numba {s['numba_version']}, Python {s['python']}, {s['cpu_count']} CPU",
             "",
             f"Integration only (mean):  solve_ivp {s['std_integration_ms_mean']:.1f} ms  →  Numba {s['numba_integration_ms_mean']:.2f} ms",
             f"   speed-up: median {s['speedup_integration_median']:.1f}×  (min {s['speedup_integration_min']:.1f}×, max {s['speedup_integration_max']:.1f}×)",
             f"Full IMR protocol (mean): {s['std_total_ms_mean']:.1f} ms  →  {s['numba_total_ms_mean']:.1f} ms",
             f"   speed-up: median {s['speedup_total_median']:.2f}×  (rest of the protocol is shared NumPy code)",
             f"Peak memory (integration): {s['peak_mem_int_std_MiB']:.2f} → {s['peak_mem_int_numba_MiB']:.2f} MiB",
             f"Peak memory (full protocol): {s['peak_mem_tot_std_MiB']:.2f} → {s['peak_mem_tot_numba_MiB']:.2f} MiB",
             "",
             f"max |Δx/x| = {s['max_rel_dx']:.1e},  max |Δφ| = {s['max_abs_dphi_rad']:.1e} rad",
             f"max |Δt_ISCO| = {s['max_d_t_isco']:.1e} G m/c³;  same sample count: {s['same_number_of_samples']}"]
    if s["max_rel_dh_checked"] is not None:
        lines.append(f"max |Δh+|/max|h+| (Stage 2 check) = {s['max_rel_dh_checked']:.1e}")
    if "compile_cost_s" in s:
        lines += ["", f"Compilation (cold start): {s['compile_cost_s']:.2f} s;  loading from cache: {s['cache_load_cost_s']:.2f} s",
                  f"break-even: {s['break_even_runs_cold']:.0f} runs (cold),  {s['break_even_runs_cached']:.1f} runs (cached)" if s['break_even_runs_cold'] else "break-even: not reached"]
    a.text(0.0, 1.0, "\n".join(lines), va="top", ha="left", family="monospace", fontsize=8.6, transform=a.transAxes)
    a.set_title("(f) Summary", loc="left")
    fig.suptitle("Standard (solve_ivp RK45) vs Numba RK45 — Stage 1 IMR protocol", fontsize=13)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-sims", type=int, default=30, help="simulations PER protocol (default 30 std + 30 numba)")
    ap.add_argument("--nu-min", type=float, default=0.08, help="smallest symmetric mass ratio")
    ap.add_argument("--nu-max", type=float, default=0.25, help="largest symmetric mass ratio (0.25 = equal masses)")
    ap.add_argument("--mtot", type=float, default=70.8, help="total mass [Msun] (fixed; only nu varies)")
    ap.add_argument("--fgw0", type=float, default=20.0, help="initial GW frequency [Hz]")
    ap.add_argument("--dt", type=float, default=0.1, help="output step [G m/c^3]")
    ap.add_argument("--tf", type=float, default=1e5, help="maximum final time [G m/c^3]")
    ap.add_argument("--repeats", type=int, default=3, help="timing repeats per measurement (the minimum is kept)")
    ap.add_argument("--waveform-checks", type=int, default=3, help="number of runs for which Stage 2 h+ is also compared (0 = none)")
    ap.add_argument("--no-cold-start", action="store_true", help="skip the fresh-interpreter compilation measurement")
    ap.add_argument("--out", default=os.path.join("results", "std_vs_numba"), help="output directory")
    a = ap.parse_args(argv)
    if not utl.HAVE_NUMBA:
        raise SystemExit("numba is not installed: pip install numba")
    if a.n_sims < 1 or not (0.0 < a.nu_min <= a.nu_max <= 0.25):
        raise SystemExit("need n-sims >= 1 and 0 < nu-min <= nu-max <= 0.25")

    rows, warmup_s, cold = benchmark(a)
    summary = summarize(rows, warmup_s, cold, a)
    save_tables(rows, summary, a.out)
    make_figure(rows, summary, os.path.join(a.out, "std_vs_numba.png"))
    print(f"\nSpeed-up (integration): median {summary['speedup_integration_median']:.1f}x | full IMR protocol: median {summary['speedup_total_median']:.2f}x"
          f" | max |dx/x| = {summary['max_rel_dx']:.1e}\nSaved to {a.out}")
    return summary


if __name__ == "__main__":
    main()
