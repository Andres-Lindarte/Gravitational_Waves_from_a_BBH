# Binary black-hole coalescence: inspiral → merger → ringdown (GW150914-like)
 
## Description
 
A three-stage Python pipeline that simulates the gravitational-wave signal of a quasi-circular, non-spinning binary
black-hole coalescence (default: GW150914-like, m₁ = 39.2 M☉, m₂ = 31.6 M☉), from 20 Hz to the ringdown of the final
Kerr black hole, and compares it with the LIGO H1/L1 data.

Presentation Video: https://drive.google.com/file/d/1ZV8OWEjCjrErGa9ISEWn6xKBtst9k9Jo/view?usp=sharing
 
| 🎬 **ParaView animation** |
|:--:|
| https://github.com/user-attachments/assets/a2a69ec4-daf3-40d2-b806-1b20b6bd8b36 |
 
## Project overview
 
| Stage | Script(s) | What it does | Output |
|---|---|---|---|
| **1 — Time evolution** | `run_binary_time_evolution.py`, `imr_engine.py`, `theoretical_expressions.py` | Integrates the TaylorT4 3.5PN equations until the Schwarzschild ISCO (with `solve_ivp` **or** a Numba RK45 kernel), then appends a phenomenological merger and a damped Kerr (2,2,0) ringdown | `results/inspiral_output_<mode>_nu<ν>.npz` |
| **2 — Waveform** | `run_gravitational_wave.py`, `wave_engine.py` | Builds h₊(t), hₓ(t) at 4096 Hz: post-Newtonian modes h_ℓm (3PN amplitudes, tail phase) in the inspiral, C¹-smoothed continuation through merger and ringdown; energy balance | `results/h_sim.npz`, `energy_balance.npz`, `diagnostics.png` |
| **3 — Validation** | `run_wavefront_validation.py`, `generate_paraview.py` | Whitens/bandpasses GW150914 strain (H1, L1), matched-filters it with the simulated (h₊, hₓ), measures the H1–L1 delay, exports the ParaView animation | `results/wavefront_*.png`, `wavefront_validation.npz`, `results/paraview/` |
 
Optional tools:
 
* `optional_test_gravit_wave.py` — 30 tests (coefficients, harmonics, integrator, energy balance, IMR continuity, Numba ≡ `solve_ivp`, Stage 3 plumbing…).
* `optional_std_vs_numba.py` — runs *N* IMR simulations with `solve_ivp` and *N* with Numba (different symmetric mass ratios ν) and produces a speed / memory / accuracy figure.
 
Fixed physics choices: **TaylorT4 at 3.5PN** (no other approximant or order is selectable), 3PN amplitudes, non-spinning bodies,
(2,2,0) ringdown only.
 
## Repository structure
 
```
.
├── references/                    # All the references for the project (books, papers, etc)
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
├── optional_std_vs_numba.py       # Optional benchmark: solve_ivp vs Numba
├── requirements.txt
└── results/                       # generated outputs
```
 
Data flow: `run_binary_time_evolution.py` → *Stage 1 .npz* → `run_gravitational_wave.py` → *h_sim.npz* →
`run_wavefront_validation.py`. Every hand-over is validated by a contract
(`utils.validate_stage1`, `utils.validate_h_sim`).
 
## Requirements & Dependencies
 
* Python ≥ 3.10
* `numpy`, `scipy`, `matplotlib` — required
* `numba` — optional but recommended (Numba integrator, fast Stage 2 waveform kernel; without it everything runs in pure Python)
* `pycbc` — Stage 3 only (downloads GW150914 strain from GWOSC → network access)
 
Activate your enviroment and install the dependencies: (Adapt the command if needed)
```bash
pip install -r requirements.txt
```
 
## Execution & Pipeline Workflow
 
**Stage 1 (Choose one mode) — inspiral + merger + ringdown (units G = c = m = 1, t in G·m/c³)**
  - Standar (scipy solve_ivp) by default
```bash
python run_binary_time_evolution.py
```
  -  Numba RK45
```bash
python run_binary_time_evolution.py --mode numba
```
Read `run_binary_time_evolution.py` for more options

 
**Stage 2 — h+(t), hx(t)**
```bash
python run_gravitational_wave.py --input results/inspiral_output_nu0.247.npz
```
Read `run_gravitational_wave.py` for more options


**Stage 3 — compare with LIGO H1/L1 (needs pycbc + internet) and/or export ParaView files**
```bash
python run_wavefront_validation.py --input results/h_sim.npz --paraview --no-show
```
Or a individual paraview generation (not needed if --paraview is used in the last excecution)
```bash
python generate_paraview.py --h-sim results/h_sim.npz --out results/paraview --frames 120
```

**Optional**
```bash
python optional_test_gravit_wave.py
```

```bash
python optional_std_vs_numba.py --n-sims 30
```

 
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
 
