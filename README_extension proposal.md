# Generador Analítico de Ondas Gravitacionales IMR (RK45)

Este módulo (`generate_imr_analytical` junto con `remnant_and_qnm_analytical`) simula la señal gravitacional completa **Inspiral–Merger–Ringdown (IMR)** de un sistema binario de agujeros negros sin espín (parametrizado por defecto para **GW150914**). Combina integración numérica adaptativa (**RK45**) con expresiones analíticas de Relatividad General y produce una serie temporal uniforme a 4096 Hz lista para proyectar en detectores o comparar con datos de LIGO.

---

## Flujo de Ejecución

### 1. Conversión de parámetros al marco del detector
- Recibe las masas en el marco de la fuente (`m1_src_msun`, `m2_src_msun`), el corrimiento al rojo `z` y la distancia de luminosidad `D_mpc`.
- Desplaza las masas al marco del detector multiplicándolas por `(1 + z)` y las convierte a unidades del Sistema Internacional (kg y metros).
- Calcula los invariantes del sistema: masa total `M`, masa reducida `mu`, razón simétrica de masas `eta = mu / M` y la masa en unidades de tiempo geométrico `M_sec = G * M / c^3`.

### 2. Fase Inspiral (chirp) mediante RK45 adaptativo (TaylorT4 1.5PN)
- **Variables de estado:** Integra el vector `[x, phi_orb]`, donde `x = (G * M * omega / c^3)^(2/3)` es el parámetro adimensional invariante de norma y `phi_orb` es la fase orbital.
- **Condición inicial y parada:** Arranca en el valor de `x` equivalente a `f_start = 20 Hz` y define el evento terminal `hit_isco` en `x_isco = 1/6` (última órbita circular estable de Schwarzschild).
- **Sistema de EDO (`derivatives`):** Calcula la pérdida de energía por radiación gravitacional con aproximación **Post-Newtoniana 1.5PN** (incluyendo la corrección 1PN dependiente de `eta` y el término de cola `4 * pi * x^(3/2)`) junto con la velocidad angular orbital `omega = x^(3/2) / M_sec`.
- **Integración (`solve_ivp`):** Ejecuta el método **Dormand-Prince (`RK45`)** con paso adaptativo, tolerancias estrictas (`rtol=1e-10`, `atol=1e-12`) y salida densa (`dense_output=True`). Al llegar a `x = 1/6`, `hit_isco` detiene la integración encontrando el instante exacto `t_isco` mediante búsqueda de raíces; si no lo alcanza dentro de `t_span`, lanza un `RuntimeError`.

### 3. Remuestreo uniforme y condiciones de frontera en la ISCO
- **Malla fija a 4096 Hz:** Como RK45 genera pasos de tamaño variable, construye la rejilla uniforme `t_insp_grid` espaciada cada `dt = 1/4096` s y anclada hacia atrás desde `t_isco`, de modo que la última muestra coincida exactamente con la ISCO.
- **Evaluación continua:** Evalúa `sol.sol(t_insp_grid)` usando el polinomio interpolador interno de orden 4 de RK45 para recuperar `x_arr` y `phi_orb` sin degradar la precisión.
- **Magnitudes físicas:** Calcula la separación radial `r(t)`, la frecuencia gravitacional `f_insp = 2 * f_orb`, la amplitud cuadrupolar `A_insp = (4 * G * mu / (c^2 * D)) * x` y la fase gravitacional `phi_gw = 2 * phi_orb`.
- **Derivada exacta en el borde:** Calcula `df_dt_isco` analíticamente por regla de la cadena a partir de `dx_dt_isco` en lugar de usar diferencias finitas, dejando listas las condiciones de empalme (`f_isco`, `df_dt_isco`, `A_isco`, `phi_isco`).

### 4. Caracterización analítica del remanente (`remnant_and_qnm_analytical`)
- A partir de `M` y `eta`, estima el espín adimensional final `a_f` y la fracción de masa radiada `e_rad_frac` usando ajustes polinomiales para binarias sin espín (Rezzolla et al., 2008).
- Obtiene la masa del agujero negro de Kerr remanente `M_f = M * (1 - e_rad_frac)` y aplica las relaciones cerradas de Berti, Cardoso & Will (2006) para el modo cuasinormal dominante `(l=2, m=2, n=0)`, devolviendo la frecuencia de oscilación `f_qnm` y el tiempo de decaimiento `tau_rd`.

### 5. Fase Merger (puente cúbico de Hermite C1)
- Modela la ventana de fusión de duración `t_merger` (18 ms por defecto) donde la aproximación Post-Newtoniana deja de ser válida.
- Construye `f_m` mediante un **polinomio cúbico de Hermite** en la coordenada normalizada `u` en `(0, 1]` que cumple cuatro condiciones: inicia en `f_isco` con pendiente `df_dt_isco` (acotada con `np.clip` para evitar sobreimpulsos artificiales) y llega a `f_qnm` con pendiente cero. Esto garantiza continuidad tanto en la frecuencia como en su primera derivada (`C1`).
- Escala la amplitud como `A_m = A_isco * (f_m / f_isco)^(2/3)` y prolonga la fase continuamente integrando `2 * pi * f_m * dt` con `np.cumsum`.

### 6. Fase Ringdown y ensamble de polarizaciones
- **Ringdown:** Durante `t_rd` (60 ms por defecto), mantiene la frecuencia constante en `f_qnm`, amortigua la amplitud exponencialmente desde el pico del merger (`A_peak * exp(-t / tau_rd)`) y avanza la fase de forma lineal (`2 * pi * f_qnm * t`) a partir de la última fase del merger.
- **Ensamble IMR:** Concatena los vectores de frecuencia, amplitud y fase de las tres fases y define el vector temporal `t_full` centrado en `t = 0` justo en el pico de fusión (`idx_peak`).
- **Polarizaciones:** Genera la señal en orientación *face-on*:
  - `h_plus(t) = A(t) * cos(phi_gw(t))`
  - `h_cross(t) = A(t) * sin(phi_gw(t))`

---

## Resumen de Entradas y Salidas

| Categoría | Parámetros / Claves | Descripción |
| :--- | :--- | :--- |
| **Entradas físicas** | `m1_src_msun`, `m2_src_msun`, `z`, `D_mpc` | Definen el evento astrofísico (GW150914 por defecto). |
| **Entradas numéricas** | `f_start`, `dt`, `t_merger`, `t_rd` | Controlan la banda inicial, frecuencia de muestreo y duraciones de transición. |
| **Salidas de señal** | `t`, `h_plus`, `h_cross`, `f_gw`, `A_env`, `phi_gw` | Se exportan a `h_sim.npz` para proyección de antena (Rol 2) y *matched filtering* (Rol 3). |
| **Salidas diagnósticas** | `r_insp_km`, `t_insp`, `t_isco`, `f_isco`, `qnm`, `n_rk45_steps` | Permiten verificar continuidad en gráficas y reportar eficiencia numérica y parámetros del remanente. |
