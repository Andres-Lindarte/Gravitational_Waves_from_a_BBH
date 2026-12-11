# Coalescencia de agujeros negros binarios: inspiral → fusión → ringdown (tipo GW150914)
 
> English version: [README.md](README.md)
 
## Descripción
 
Pipeline en Python, en tres etapas, que simula la señal de ondas gravitacionales de la coalescencia de un sistema binario de
agujeros negros sin espín en órbita cuasi-circular (por defecto, tipo GW150914: m₁ = 39.2 M☉, m₂ = 31.6 M☉), desde 20 Hz hasta el
ringdown del agujero negro de Kerr final, y la compara con los datos de LIGO H1/L1.
 
<!-- ============================ VIDEO DE PARAVIEW ============================
     Reemplaza este bloque por el video renderizado desde results/paraview/imr_3d_animation.pvd, por ejemplo:
       - video alojado en GitHub:  https://github.com/<usuario>/<repo>/assets/<id>/<archivo>.mp4   (pega la URL sola en una línea)
       - o una miniatura que enlace a YouTube:  [![Animación IMR](docs/video/miniatura.png)](https://youtu.be/<id>)
     ========================================================================== -->
 
| 🎬 **Animación de ParaView** |
|:--:|
| [https://github.com/user-attachments/assets/d73c4884-0452-4f26-9dee-e14acfb51129](https://github.com/Andres-Lindarte/Gravitational_Waves_from_a_BBH/blob/fbfca492cf7e8ab9c172101d3f4455db90afeabc/imrcomplete.mp4) |
 
## Resumen del proyecto
 
| Etapa | Script(s) | Qué hace | Salida |
|---|---|---|---|
| **1 — Evolución temporal** | `run_binary_time_evolution.py`, `imr_engine.py`, `theoretical_expressions.py` | Integra las ecuaciones TaylorT4 3.5PN hasta la ISCO de Schwarzschild (con `solve_ivp` **o** con un kernel RK45 en Numba), y añade una fusión fenomenológica y un ringdown amortiguado de Kerr (2,2,0) | `results/inspiral_output_<modo>_nu<ν>.npz` |
| **2 — Forma de onda** | `run_gravitational_wave.py`, `wave_engine.py` | Construye h₊(t), hₓ(t) a 4096 Hz: modos post-newtonianos h_ℓm (amplitudes 3PN, fase de cola) en el inspiral, continuación suavizada C¹ por la fusión y el ringdown; balance de energía | `results/h_sim.npz`, `energy_balance.npz`, `diagnostics.png` |
| **3 — Validación** | `run_wavefront_validation.py`, `generate_paraview.py` | Blanquea y filtra (pasa-banda) la señal de GW150914 (H1, L1), la compara por filtro adaptado con (h₊, hₓ) simulados, mide el retardo H1–L1 y exporta la animación de ParaView | `results/wavefront_*.png`, `wavefront_validation.npz`, `results/paraview/` |
 
Herramientas opcionales:
 
* `optional_test_gravit_wave.py` — 30 pruebas (coeficientes, armónicos, integrador, balance de energía, continuidad IMR, Numba ≡ `solve_ivp`, mecánica de la Etapa 3…).
* `optional_std_vs_numba.py` — ejecuta *N* simulaciones IMR con `solve_ivp` y *N* con Numba (distintos parámetros de masa simétrica ν) y genera una figura de velocidad / memoria / precisión.
 
Decisiones físicas fijas: **TaylorT4 a 3.5PN** (no se puede elegir otro aproximante ni orden), amplitudes 3PN, cuerpos sin espín,
solo el modo (2,2,0) en el ringdown.
 
## Estructura del repositorio
 
```
.
├── run_binary_time_evolution.py   # Driver de la Etapa 1 (--mode std | numba)
├── imr_engine.py                  # Motor de la Etapa 1: integradores (solve_ivp / RK45 Numba), puente de fusión, ringdown, ensamblado IMR
├── theoretical_expressions.py     # Física: dx/dt de TaylorT4, E(x), F(x), modos h_lm, armónicos esféricos de peso de espín, ajustes del remanente y QNM,
│                                  #         PSD / blanqueo / pasa-banda / filtro adaptado (matemática de la Etapa 3)
├── utils.py                       # Constantes, conversiones de unidades, E/S .npz y contratos (validate_stage1 / validate_h_sim), shim njit
├── run_gravitational_wave.py      # Driver de la Etapa 2
├── wave_engine.py                 # Motor de la Etapa 2: ImrWaveform, balance de energía, auditoría de continuidad, figura de diagnóstico
├── run_wavefront_validation.py    # Driver de la Etapa 3 (necesita pycbc + red para los datos de GW150914)
├── generate_paraview.py           # Exportador a ParaView (.pvd/.vtp), solo NumPy
├── optional_test_gravit_wave.py   # Suite de pruebas opcional (python optional_test_gravit_wave.py | pytest)
├── optional_std_vs_numba.py        # Benchmark opcional: solve_ivp vs Numba
├── requirements.txt
├── docs/figures/                  # figuras usadas en este README
└── results/                       # salidas generadas (ignorar en git)
```
 
Flujo de datos: `run_binary_time_evolution.py` → *.npz de la Etapa 1* → `run_gravitational_wave.py` → *h_sim.npz* →
`run_wavefront_validation.py` / `generate_paraview.py`. Cada traspaso se valida con un contrato
(`utils.validate_stage1`, `utils.validate_h_sim`).
 
## Requisitos y dependencias
 
* Python ≥ 3.10 (desarrollado con 3.13)
* `numpy`, `scipy`, `matplotlib` — obligatorios
* `numba` — opcional pero recomendado (integrador Numba y kernel rápido de la Etapa 2; sin él todo corre en Python puro)
* `pycbc` — solo Etapa 3 (descarga la señal de GW150914 de GWOSC → requiere red)
* `pytest` — opcional
 
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
 
## Ejecución y flujo del pipeline
 
```bash
# Etapa 1 — inspiral + fusión + ringdown (unidades G = c = m = 1, t en G·m/c³)
python run_binary_time_evolution.py --fgw0 20 --m1_Msun 39.2 --m2_Msun 31.6 --dt 0.1              # scipy solve_ivp
python run_binary_time_evolution.py --fgw0 20 --m1_Msun 39.2 --m2_Msun 31.6 --dt 0.1 --mode numba  # RK45 en Numba
#   otras opciones: --t0 --tf --no-imr --t-merger 50 --n-tau-rd 15
 
# Etapa 2 — h+(t), hx(t)
python run_gravitational_wave.py --input results/inspiral_output_std_nu0.247.npz --out results --DL 410 --iota 0 --plot
 
# Etapa 3 — comparar con LIGO H1/L1 (necesita pycbc + internet) y/o exportar a ParaView
python run_wavefront_validation.py --input results/h_sim.npz --out results --paraview --no-show
python generate_paraview.py --h-sim results/h_sim.npz --out results/paraview --frames 120      # solo ParaView
 
# Opcional
python optional_test_gravit_wave.py                      # o: pytest -q optional_test_gravit_wave.py
python optional_std_vs_numba.py --n-sims 30              # 30 corridas std + 30 numba  → results/std_vs_numba/
```
 
**Uso programático**
 
```python
import imr_engine as imr
d_std = imr.standard_binary_time_evolution(0.0, 1e5, 0.1, 20.0, 39.2, 31.6)   # solve_ivp
d_nb  = imr.numba_binary_time_evolution(0.0, 1e5, 0.1, 20.0, 39.2, 31.6)      # mismo diccionario, integrator = "RK45-numba"
d_imr = imr.extend_to_imr(d_nb)                                                 # + fusión y ringdown
```
 
### Los dos integradores
 
`standard_binary_time_evolution` y `numba_binary_time_evolution` tienen la misma firma y devuelven el mismo diccionario.
Ambas comparten *una sola* función de física (`theoretical_expressions._xdot_taylort4_core`, una función `@njit` que Python
llama directamente desde `solve_ivp` y que el kernel de Numba compila en línea). El kernel de Numba es un port de `RK45` + `solve_ivp`
de SciPy: mismos coeficientes de Dormand–Prince (las pruebas los comparan con SciPy), misma norma de error y mismo controlador
de paso, mismas tolerancias (`rtol=1e-9`, `atol=1e-11`, `first_step=1`), misma salida densa y el mismo evento terminal de la ISCO
(x = 1/6, localizado sobre el polinomio de la salida densa). Los resultados coinciden a ~10⁻¹³ (ver abajo).
 
Notas: la primera llamada a Numba en un entorno nuevo compila (~2 s); el código compilado se guarda en disco (`cache=True`), y
luego un intérprete nuevo paga ~0.14 s. La caché de Numba **no** detecta cambios en una función llamada que vive en otro archivo:
tras editar `theoretical_expressions.py`, borra `__pycache__` (o usa un `NUMBA_CACHE_DIR` nuevo).
 
## Visualizaciones de salida
 
**Diagnóstico de la Etapa 2** (`results/diagnostics.png`, `--plot`): forma de onda con las tres fases, chirp, amplitud (2,2),
zoom ISCO → fusión → ringdown y balance de energía del inspiral.
 
![Diagnóstico de la Etapa 2](docs/figures/stage2_diagnostics.png)
 
**Estándar vs Numba** (`results/std_vs_numba/std_vs_numba.png`): 30 + 30 simulaciones IMR, ν ∈ [0.08, 0.25], m = 70.8 M☉
(2 núcleos de CPU, Numba 0.68, Python 3.13).
 
![std vs numba](docs/figures/std_vs_numba.png)
 
| Métrica (30 + 30 corridas) | `solve_ivp` | Numba |
|---|---|---|
| Solo integración, media | 8.7 ms | 0.22 ms (aceleración mediana 45×, rango 22–71×) |
| Protocolo IMR completo de la Etapa 1, media | 10.5 ms | 2.1 ms (aceleración mediana 5.3×) |
| Memoria pico trazada, integración / protocolo completo | 17.2 / 17.2 MiB | 2.6 / 13.3 MiB |
| máx \|Δx/x\|, máx \|Δφ\|, máx \|Δt_ISCO\| | — | 4.6·10⁻¹³, 2.7·10⁻¹² rad, 1.8·10⁻¹⁰ G m/c³ |
| máx \|Δh₊\|/máx\|h₊\| (Etapa 2, 3 corridas) | — | 1.4·10⁻¹³ |
| Compilación (en frío) / carga desde caché | — | 2.1 s / 0.14 s → punto de equilibrio ≈ 250 corridas (frío), ≈ 17 (con caché) |
 
Cómo leerlo: (i) los dos integradores son numéricamente equivalentes, muy por debajo de la tolerancia del solver; (ii) parte de la
aceleración de la integración viene de que la ruta estándar construye toda la malla `t_eval` hasta `--tf`
(10⁶ puntos con los valores por defecto): para ν = 0.247 la ruta estándar tarda 8.1 ms con `--tf 1e5` y 4.7 ms con `--tf 2000`, de modo que ahí la aceleración es ≈ 36× en vez de ≈ 62×;
(iii) la aceleración del protocolo completo es menor porque la reconstrucción cinemática y la fusión/ringdown son código NumPy compartido;
(iv) Numba solo compensa si se ejecutan muchas simulaciones en el mismo proceso o con caché caliente. Los tiempos dependen de la máquina; vuelve a ejecutar el script para obtener los tuyos.
 
**Figuras de la Etapa 3** (las escribe `run_wavefront_validation.py`; no se incluyen porque requieren datos reales de GWOSC):
`wavefront_validation_diagnostics.png` (datos H1/L1 vs plantilla, residuo, espectrograma), `wavefront_h1_l1_delay.png`
(coincidencia H1–L1, retardo esperado ≈ 6.9 ms) y `wavefront_validation.npz`.
 
**ParaView**: `results/paraview/imr_3d_animation.pvd` (+ `frames_imr/*.vtp`): malla 3D de ondulaciones del espacio-tiempo impulsada por h₊, hₓ, estelas orbitales y
los agujeros negros fusionándose en el remanente. Datos por punto: `strain_norm`, `strain_physical`, `imr_stage`, `component_id`.
 
## Metodología física
 
Unidades G = c = m = 1 (m = m₁ + m₂), ν = m₁m₂/m², δ = (m₁ − m₂)/m, x = (mω)^{2/3}.
 
**1. Inspiral — TaylorT4 3.5PN** [5, 8, 9]. Se integra el sistema dx/dt = (64/5) ν x⁵ [1 + c₁x + c₁.₅x^{3/2} + c₂x² + c₂.₅x^{5/2} + c₃x³ + c₃.₅x^{7/2}],
dφ/dt = x^{3/2} (c₃ contiene ln 16x) desde f_gw,0 (x₀ = (π m f)^{2/3}) hasta la ISCO de Schwarzschild x = 1/6
[6], donde el desarrollo PN deja de ser válido. Las posiciones/velocidades de los cuerpos salen de la relación en coordenadas armónicas a 2PN, r = 1/γ(x) [12]. Las pruebas verifican que el
polinomio es exactamente la serie 3.5PN de −F/E′ construida con la energía E(x) (3PN) y el flujo F(x) (3.5PN) [5, 9].
 
**2. Puente de fusión** (fenomenológico, `imr_engine.py`). Desde la ISCO la frecuencia GW del modo (2,2) sigue un polinomio cúbico de Hermite
de f_ISCO (pendiente = df/dt en la ISCO, recortada para mantenerlo monótono) a f_QNM (pendiente nula) durante T = 50 G m/c³ (≈ 17 ms para 70.8 M☉); la fase GW es su integral *exacta*; la envolvente
conserva el escalamiento newtoniano A ∝ x ∝ f^{2/3}.
 
**3. Ringdown.** Modo (2,2,0) de Kerr amortiguado: f_QNM constante, envolvente e^{−t/τ}. El espín final usa el ajuste de Rezzolla et al. [11]
(a_f = √12 ν − 3.871 ν² + 4.028 ν³ → 0.68 para GW150914, 0.687 para masas iguales), la fracción radiada 0.0572 ν + 0.545 ν², y la frecuencia y el factor de calidad del QNM
los ajustes de Berti, Cardoso y Will [10]: f_QNM ≈ 252 Hz, τ ≈ 4.0 ms para masas tipo GW150914.
 
**4. Forma de onda** [5, 9, 12]. Inspiral: h₊ − i hₓ = Σ_ℓm h_ℓm ₋₂Y_ℓm, con 12 modos hasta ℓ = 5 y amplitudes 3PN de Blanchet–Faye–Iyer–Sinha, fase con corrección de cola
ψ = φ − 3x^{3/2}(1 − νx/2) ln(x/x₀), y la deformación escalada por G m/(c² D_L) (por defecto 410 Mpc [3]). Tras la ISCO el modo (2,2) sigue el puente y el
ringdown, unidos con pequeños términos correctores para que amplitud, fase GW y frecuencia sean C¹ en la ISCO y en el pico
(auditado por `check_imr_continuity`, todos los saltos < 10⁻⁴). t = 0 es el pico de la envolvente; la malla de salida es exactamente 1/4096 s.
 
**5. Balance de energía** (inspiral). ε_F = 1 − ∫F dt/ΔE_orb y ε_h (desde ḣ_ℓm) son *diagnósticos de truncamiento*: TaylorT4 usa el
*desarrollo* PN de −F/E′, así que ε ~ 1 % a 20 Hz y crece hasta ~ 5–9 % en la ISCO — no se espera ~10⁻⁷ como en TaylorT1.
 
**6. Validación con LIGO** [3, 4]. PSD de Welch, blanqueo en frecuencia, pasa-banda Butterworth de fase cero de 35–350 Hz;
la plantilla (h₊, hₓ) recibe el mismo acondicionamiento; el *match* se maximiza analíticamente sobre amplitud y fase con Gram–Schmidt sobre (h₊, hₓ) mientras se barre el desfase temporal (±50 ms); el retardo H1–L1 se mide por correlación cruzada.
 
**Limitaciones y advertencias conocidas**
 
* La fusión+ringdown es un modelo *fenomenológico*, no relatividad numérica [1, 7]. Con la ley de envolvente A ∝ f^{2/3}, la fusión+ringdown del modo (2,2) radia
  ≈ 9.6 M☉c² para masas tipo GW150914 (total del modelo 10.8 M☉c²) frente a ≈ 3.4 M☉c² permitidos por el ajuste (≈ 3.2× de más; se reporta en los metadatos de `h_sim.npz`, `E_rad_*`). La amplitud no es consistente en energía tras la ISCO; sirve para morfología / traslape del filtro adaptado, no para ciencia cuantitativa de amplitud.
* Los coeficientes de los ajustes del remanente (espín: −3.871, 4.028; QNM: Berti et al.) deben verificarse contra los artículos originales [10, 11] antes de un uso cuantitativo
  (otra fuente da −3.454, 2.353 para el ajuste del espín; ambas dan a_f = 0.687 para masas iguales).
* Sin espín, órbita cuasi-circular, solo el QNM (2,2,0); los modos subdominantes se desvanecen a lo largo de la fusión.
* La Etapa 3 necesita la señal real de GW150914 (pycbc/GWOSC). No pudo ejecutarse en el entorno de desarrollo; las pruebas ejercitan su código solo con una inyección sintética.
 
## Referencias
 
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
 
