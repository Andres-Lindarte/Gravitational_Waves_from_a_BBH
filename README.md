# Binary black-hole coalescence: inspiral → merger → ringdown (GW150914-like)
 
> Versión en español: [README_es.md](README_es.md)
 
## Description
 
A three-stage Python pipeline that simulates the gravitational-wave signal of a quasi-circular, non-spinning binary
black-hole coalescence (default: GW150914-like, m₁ = 39.2 M☉, m₂ = 31.6 M☉), from 20 Hz to the ringdown of the final
Kerr black hole, and compares it with the LIGO H1/L1 data.
 
<!-- ============================ PARAVIEW VIDEO ============================
     Replace this block with the video rendered from results/paraview/imr_3d_animation.pvd, e.g.:
       - a GitHub-hosted video:   https://github.com/<user>/<repo>/assets/<id>/<file>.mp4   (paste the URL on its own line)
       - or a GIF / thumbnail linking to YouTube:  [![IMR animation](docs/video/thumbnail.png)](https://youtu.be/<id>)
     ====================================================================== -->
 
| 🎬 **ParaView animation** — *video to be added here* |
|:--:|
| *(placeholder: render `results/paraview/imr_3d_animation.pvd` in ParaView — File ▸ Open ▸ Apply ▸ ▶, colour by `strain_norm` — and paste the video above)* |
 
## Project overview
 
| Stage | Script(s) | What it does | Output |
|---|---|---|---|
| **1 — Time evolution** | `run_binary_time_evolution.py`, `imr_engine.py`, `theoretical_expressions.py` | Integrates the TaylorT4 3.5PN equations until the Schwarzschild ISCO (with `solve_ivp` **or** a Numba RK45 kernel), then appends a phenomenological merger and a damped Kerr (2,2,0) ringdown | `results/inspiral_output_<mode>_nu<ν>.npz` |
| **2 — Waveform** | `run_gravitational_wave.py`, `wave_engine.py` | Builds h₊(t), hₓ(t) at 4096 Hz: post-Newtonian modes h_ℓm (3PN amplitudes, tail phase) in the inspiral, C¹-smoothed continuation through merger and ringdown; energy balance | `results/h_sim.npz`, `energy_balance.npz`, `diagnostics.png` |
| **3 — Validation** | `run_wavefront_validation.py`, `generate_paraview.py` | Whitens/bandpasses GW150914 strain (H1, L1), matched-filters it with the simulated (h₊, hₓ), measures the H1–L1 delay, exports the ParaView animation | `results/wavefront_*.png`, `wavefront_validation.npz`, `results/paraview/` |
 
Optional tools:
 
* `optional_test_gravit_wave.py` — 30 tests (29 run, 1 skipped without PyCBC) (coefficients, harmonics, integrator, energy balance, IMR continuity, Numba ≡ `solve_ivp`, Stage 3 plumbing…).
* `optional_std_vs_numba.py` — runs *N* IMR simulations with `solve_ivp` and *N* with Numba (different symmetric mass ratios ν) and produces a speed / memory / accuracy figure.
 
Fixed physics choices: **TaylorT4 at 3.5PN** (no other approximant or order is selectable), 3PN amplitudes, non-spinning bodies,
(2,2,0) ringdown only.
 
## Repository structure
 
```
.
├── run_binary_time_evolution.py   # Stage 1 driver (--mode std | numba)
├── imr_engine.py                  # Stage 1 engine: integrators (solve_ivp / Numba RK45), merger bridge, ringdown, IMR assembly
├── theoretical_expressions.py     # Physics: TaylorT4 dx/dt, E(x), F(x), h_lm modes, spin-weighted harmonics, remnant & QNM fits,
│                                  #          PSD / whitening / bandpass / matched filter (Stage 3 maths)
├── utils.py                       # Constants, unit conversions, .npz I/O and contracts (validate_stage1 / validate_h_sim), njit shim
├── run_gravitational_wave.py      # Stage 2 driver
├── wave_engine.py                 # Stage 2 engine: ImrWaveform, energy balance, continuity audit, diagnostics figure
├── run_wavefront_validation.py    # Stage 3 driver (needs pycbc + network for GW150914 data)
├── generate_paraview.py           # ParaView (.pvd/.vtp) exporter, pure NumPy
├── optional_test_gravit_wave.py   # Optional test-suite (python optional_test_gravit_wave.py | pytest)
├── optional_std_vs_numba.py        # Optional benchmark: solve_ivp vs Numba
├── requirements.txt
├── docs/figures/                  # figures used in this README
└── results/                       # generated outputs (git-ignored)
```
 
Data flow: `run_binary_time_evolution.py` → *Stage 1 .npz* → `run_gravitational_wave.py` → *h_sim.npz* →
`run_wavefront_validation.py` / `generate_paraview.py`. Every hand-over is validated by a contract
(`utils.validate_stage1`, `utils.validate_h_sim`).
 
## Requirements & Dependencies
 
* Python ≥ 3.10 (developed with 3.13)
* `numpy`, `scipy`, `matplotlib` — required
* `numba` — optional but recommended (Numba integrator, fast Stage 2 waveform kernel; without it everything runs in pure Python)
* `pycbc` — Stage 3 only (downloads GW150914 strain from GWOSC → network access)
* `pytest` — optional
 
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
 
## Execution & Pipeline Workflow
 
```bash
# Stage 1 — inspiral + merger + ringdown (units G = c = m = 1, t in G·m/c³)
python run_binary_time_evolution.py --fgw0 20 --m1_Msun 39.2 --m2_Msun 31.6 --dt 0.1             # scipy solve_ivp
python run_binary_time_evolution.py --fgw0 20 --m1_Msun 39.2 --m2_Msun 31.6 --dt 0.1 --mode numba # Numba RK45
#   other options: --t0 --tf --no-imr --t-merger 50 --n-tau-rd 15
 
# Stage 2 — h+(t), hx(t)
python run_gravitational_wave.py --input results/inspiral_output_std_nu0.247.npz --out results --DL 410 --iota 0 --plot
 
# Stage 3 — compare with LIGO H1/L1 (needs pycbc + internet) and/or export ParaView files
python run_wavefront_validation.py --input results/h_sim.npz --out results --paraview --no-show
python generate_paraview.py --h-sim results/h_sim.npz --out results/paraview --frames 120     # ParaView only
 
# Optional
python optional_test_gravit_wave.py                      # or: pytest -q optional_test_gravit_wave.py
python optional_std_vs_numba.py --n-sims 30              # 30 std + 30 numba runs  → results/std_vs_numba/
```
 
**Programmatic use**
 
```python
import imr_engine as imr
d_std = imr.standard_binary_time_evolution(0.0, 1e5, 0.1, 20.0, 39.2, 31.6)   # solve_ivp
d_nb  = imr.numba_binary_time_evolution(0.0, 1e5, 0.1, 20.0, 39.2, 31.6)      # same dictionary, integrator = "RK45-numba"
d_imr = imr.extend_to_imr(d_nb)                                                 # + merger and ringdown
```
 
### The two integrators
 
`standard_binary_time_evolution` and `numba_binary_time_evolution` have the same signature and return the same
dictionary. Both share *one* physics function (`theoretical_expressions._xdot_taylort4_core`, an `@njit` function that
Python calls directly from `solve_ivp` and that the Numba kernel inlines). The Numba kernel is a port of SciPy's
`RK45` + `solve_ivp`: same Dormand–Prince coefficients (checked against SciPy by the tests), same error norm and
step-size controller, same tolerances (`rtol=1e-9`, `atol=1e-11`, `first_step=1`), same dense output, and the same terminal
ISCO event (x = 1/6, located on the dense-output polynomial). Results agree to ~10⁻¹³ (see below).
 
Notes: the first Numba call in a fresh environment compiles (~2 s); compiled code is cached on disk (`cache=True`), after
which a new interpreter pays ~0.14 s. Numba's cache does **not** notice changes in a callee defined in another file:
after editing `theoretical_expressions.py`, delete `__pycache__` (or set `NUMBA_CACHE_DIR` to a fresh folder).
 
## Output Visualizations
 
**Stage 2 diagnostics** (`results/diagnostics.png`, `--plot`): waveform with the three stages, chirp, (2,2) amplitude,
zoom on ISCO → merger → ringdown and the inspiral energy balance.
 
![Stage 2 diagnostics](docs/figures/stage2_diagnostics.png)
 
**Standard vs Numba** (`results/std_vs_numba/std_vs_numba.png`): 30 + 30 IMR simulations, ν ∈ [0.08, 0.25], m = 70.8 M☉
(2 CPU cores, Numba 0.68, Python 3.13).
 
![std vs numba](docs/figures/std_vs_numba.png)
 
| Metric (30 + 30 runs) | `solve_ivp` | Numba |
|---|---|---|
| Integration only, mean | 8.7 ms | 0.22 ms (median speed-up 45×, range 22–71×) |
| Full Stage 1 IMR protocol, mean | 10.5 ms | 2.1 ms (median speed-up 5.3×) |
| Peak traced memory, integration / full protocol | 17.2 / 17.2 MiB | 2.6 / 13.3 MiB |
| max \|Δx/x\|, max \|Δφ\|, max \|Δt_ISCO\| | — | 4.6·10⁻¹³, 2.7·10⁻¹² rad, 1.8·10⁻¹⁰ G m/c³ |
| max \|Δh₊\|/max\|h₊\| (Stage 2, 3 runs) | — | 1.4·10⁻¹³ |
| Compilation (cold) / cache load | — | 2.1 s / 0.14 s → break-even ≈ 250 runs (cold), ≈ 17 runs (cached) |
 
How to read it: (i) the two integrators are numerically equivalent far below the solver tolerance; (ii) part of the
integration speed-up comes from the standard path materialising the whole `t_eval` grid up to `--tf`
(10⁶ points for the defaults): for ν = 0.247 the standard path takes 8.1 ms with `--tf 1e5` but 4.7 ms with `--tf 2000`, so the speed-up there is ≈ 36× instead of ≈ 62×; (iii) the full-protocol speed-up is smaller
because kinematic reconstruction and the merger/ringdown are shared NumPy code; (iv) Numba only pays off when many
simulations are run in the same process or with a warm cache. Timings depend on the machine; rerun the script to get yours.
 
**Stage 3 figures** (written by `run_wavefront_validation.py`, not included here because they require real GWOSC data):
`wavefront_validation_diagnostics.png` (H1/L1 data vs template, residual, spectrogram), `wavefront_h1_l1_delay.png`
(H1–L1 coincidence, expected delay ≈ 6.9 ms) and `wavefront_validation.npz`.
 
**ParaView**: `results/paraview/imr_3d_animation.pvd` (+ `frames_imr/*.vtp`): 3-D spacetime ripple mesh driven by h₊, hₓ, orbital trails and the
black holes merging into the remnant. Point data: `strain_norm`, `strain_physical`, `imr_stage`, `component_id`.
 
## Physical Methodology
 
Units G = c = m = 1 (m = m₁ + m₂), ν = m₁m₂/m², δ = (m₁ − m₂)/m, x = (mω)^{2/3}.
 
**1. Inspiral — TaylorT4 3.5PN** [5, 8, 9]. The system dx/dt = (64/5) ν x⁵ [1 + c₁x + c₁.₅x^{3/2} + c₂x² + c₂.₅x^{5/2} + c₃x³ + c₃.₅x^{7/2}],
dφ/dt = x^{3/2} (c₃ contains ln 16x) is integrated from f_gw,0 (x₀ = (π m f)^{2/3}) until the Schwarzschild ISCO x = 1/6
[6], where the PN expansion ceases to be valid. Body positions/velocities come from the 2PN harmonic-coordinate relation r = 1/γ(x) [12]. The tests verify that the
polynomial is exactly the 3.5PN series of −F/E′ built from the energy E(x) (3PN) and flux F(x) (3.5PN) [5, 9].
 
**2. Merger bridge** (phenomenological, `imr_engine.py`). From the ISCO the (2,2) GW frequency follows a cubic Hermite
polynomial from f_ISCO (slope = df/dt at the ISCO, clipped to keep it monotone) to f_QNM (zero slope) over T = 50 G m/c³ (≈ 17 ms for 70.8 M☉); the GW phase is its *exact* integral; the envelope
keeps the Newtonian scaling A ∝ x ∝ f^{2/3}.
 
**3. Ringdown.** Damped (2,2,0) Kerr mode: constant f_QNM, envelope e^{−t/τ}. The final spin uses the fit of Rezzolla et al. [11]
(a_f = √12 ν − 3.871 ν² + 4.028 ν³ → 0.68 for GW150914, 0.687 for equal masses), the radiated fraction 0.0572 ν + 0.545 ν², and the QNM
frequency and quality factor the fits of Berti, Cardoso & Will [10]: f_QNM ≈ 252 Hz, τ ≈ 4.0 ms for GW150914-like masses.
 
**4. Waveform** [5, 9, 12]. Inspiral: h₊ − i hₓ = Σ_ℓm h_ℓm ₋₂Y_ℓm, with 12 modes up to ℓ = 5 and 3PN amplitudes of Blanchet–Faye–Iyer–Sinha, tail-corrected
phase ψ = φ − 3x^{3/2}(1 − νx/2) ln(x/x₀), and the strain scaled by G m/(c² D_L) (default 410 Mpc [3]). After the ISCO the (2,2) mode follows the bridge and
ringdown, joined with small correction terms so that amplitude, GW phase and frequency are C¹ at the ISCO and at the peak
(audited by `check_imr_continuity`, all jumps < 10⁻⁴). t = 0 is the envelope peak; the output grid is exactly 1/4096 s.
 
**5. Energy balance** (inspiral). ε_F = 1 − ∫F dt/ΔE_orb and ε_h (from ḣ_ℓm) are *truncation diagnostics*: TaylorT4 uses the PN
*expansion* of −F/E′, so ε ~ 1 % at 20 Hz growing to ~ 5–9 % at the ISCO — they are not expected to be ~10⁻⁷ as for TaylorT1.
 
**6. Validation against LIGO** [3, 4]. Welch PSD, frequency-domain whitening, 35–350 Hz zero-phase Butterworth band-pass;
the template (h₊, hₓ) gets identical conditioning; the match is maximised analytically over amplitude and phase by Gram–Schmidt on (h₊, hₓ) while scanning the time shift (±50 ms); H1–L1 delay by cross-correlation.
 
**Known limitations / caveats**
 
* The merger+ringdown is a *phenomenological* model, not numerical relativity [1, 7]. With the envelope law A ∝ f^{2/3}, the (2,2) merger+ringdown radiates
  ≈ 9.6 M☉c² for GW150914-like masses (total model 10.8 M☉c²) versus ≈ 3.4 M☉c² allowed by the fit (≈ 3.2× too much; reported in `h_sim.npz` metadata, `E_rad_*`). The amplitude is not energy-consistent after the ISCO; it is adequate for morphology / matched-filter overlap, not for amplitude-accurate science.
* The remnant fit coefficients (spin: −3.871, 4.028; QNM: Berti et al.) should be checked against the original papers [10, 11] before quantitative use
  (another source quotes −3.454, 2.353 for the spin fit; both give a_f = 0.687 for equal masses).
* Non-spinning, quasi-circular, only the (2,2,0) QNM; subdominant modes are faded out through the merger.
* Stage 3 needs the real GW150914 strain (pycbc/GWOSC). It could not be executed in the development sandbox; the tests exercise its code path with a synthetic injection only.
 
## References
 
1. J. Centrella, J. G. Baker, B. J. Kelly, J. R. van Meter, "Black-hole binaries, gravitational waves, and numerical relativity", *Rev. Mod. Phys.* **82**, 3069–3119 (2010).
2. S. W. Hawking, *Historia del tiempo: Del big bang a los agujeros negros* (Crítica, Barcelona, 1988).
3. B. P. Abbott *et al.* (LIGO Scientific Collaboration and Virgo Collaboration), "Observation of Gravitational Waves from a Binary Black Hole Merger", *Phys. Rev. Lett.* **116**, 061102 (2016).
4. B. P. Abbott *et al.* (LIGO Scientific Collaboration and Virgo Collaboration), "Properties of the Binary Black Hole Merger GW150914", *Phys. Rev. Lett.* **116**, 241102 (2016).
5. L. Blanchet, "Post-Newtonian Theory for Gravitational Waves", *Living Rev. Relativ.* **17**, 2 (2014).
6. M. Maggiore, *Gravitational Waves. Volume 1: Theory and Experiments* (Oxford University Press, Oxford, 2007).
7. M. Boyle, D. A. Brown, L. E. Kidder, A. H. Mroué, H. P. Pfeiffer, M. A. Scheel, G. B. Cook, S. A. Teukolsky, "High-accuracy comparison of numerical relativity simulations with post-Newtonian expansions", *Phys. Rev. D* **76**, 124038 (2007).
8. A. Buonanno, B. R. Iyer, E. Ochsner, Y. Pan, B. S. Sathyaprakash, "Comparison of post-Newtonian templates for compact binary inspiral signals in gravitational-wave detectors", *Phys. Rev. D* **80**, 084043 (2009).
9. L. Blanchet, "Gravitational Radiation from Post-Newtonian Sources and Inspiralling Compact Binaries", *Living Reviews in Relativity* **9**, 4 (2006).
10. E. Berti, V. Cardoso, C. M. Will, "On gravitational-wave spectroscopy of massive black holes with the space interferometer LISA", *Physical Review D* **73**, 064030 (2006).
11. L. Rezzolla, E. Barausse, E. N. Dorband, D. Pollney, C. Reisswig, J. Seiler, S. Husa, "Final spin from the coalescence of two black holes", *Physical Review D* **78**, 044002 (2008).
12. L. Blanchet, G. Faye, B. R. Iyer, B. Sinha, "The third post-Newtonian gravitational wave polarisations and associated spherical harmonic modes for inspiralling compact binaries in quasi-circular orbits", *Classical and Quantum Gravity* **25**, 165003 (2008).
 