# Gravitational_Waves_from_a_BBH
Reproduction of the gravitational waves detected from the event GW150914 (LIGO)
## End-to-End Execution Pipeline (GW150914)

Run the three stages sequentially from the repository root to simulate the binary black-hole coalescence at **TaylorT4 3.5PN + Kerr QNM (IMR)** and validate the waveform against LIGO Hanford (`H1`) and Livingston (`L1`) strain data:

### 1. Role 1 — Orbital Dynamics & IMR Coupling
Integrates the TaylorT4 3.5PN equations of motion (`RK45`) from $20\text{ Hz}$ up to the Schwarzschild ISCO ($x = 1/6$) and attaches the cubic-Hermite merger bridge and $(2,2,0)$ Kerr ringdown.
```bash
python run_binary_time_evolution.py --plot
