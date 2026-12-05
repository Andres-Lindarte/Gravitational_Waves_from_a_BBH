"""
rol3_paraview.py -- Unified ParaView exporter for Role 3 (Complete IMR + LIGO H1/L1 Wavefront).

Replaces the deprecated Role 2 exporter by generating:
  1. `imr_3d_animation.pvd` + `frames_imr/*.vtp`:
     Full Inspiral -> Merger -> Ringdown (20 Hz -> 252.4 Hz) 3D spacetime quadrupole
     ripple mesh, orbital trails, and coalescing black hole spheres (m1, m2 -> remnant).
  2. `wavefront_h1_l1_animation.pvd` + `frames_wavefront/*.vtp`:
     Animated 3D gravitational wavefront sweeping across the ~3,002 km L1 -> H1 baseline
     (~6.9 ms delay) synchronized with live whitened strain vs. 3.5PN template traces.
  3. `wavefront_validation_curves.vtp` / `.csv` & `wavefront_h1_l1_coincidence.vtp` / `.csv`:
     Aspect-ratio-corrected polylines with IMR stage classification and physical KPI FieldData.

Standalone usage:
    python rol3_paraview.py --input rol3_out/wavefront_validation.npz --h-sim rol2_out/h_sim.npz --out rol3_out/paraview
"""
import argparse
import csv
import os
import numpy as np


# ---------------------------------------------------------------------------
# Low-level VTK XML & CSV writers (pure NumPy, zero external VTK dependencies)
# ---------------------------------------------------------------------------

def _write_csv(path, headers, columns):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        for row in zip(*columns):
            writer.writerow([f"{float(val):.9e}" for val in row])


def _write_pvd(path, frame_entries):
    """Writes a ParaView Data (.pvd) temporal collection."""
    lines = [
        '<?xml version="1.0"?>',
        '<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">',
        "  <Collection>",
    ]
    for t_val, rel_file in frame_entries:
        lines.append(
            f'    <DataSet timestep="{t_val:.6f}" group="" part="0" file="{rel_file}"/>'
        )
    lines.extend([
        "  </Collection>",
        "</VTKFile>",
    ])
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def _build_uv_sphere(center, radius, n_stacks=10, n_slices=16):
    """Generates vertices and quad/tri connectivity for a 3D sphere."""
    cx, cy, cz = center
    pts = []
    for i in range(n_stacks + 1):
        phi = np.pi * i / n_stacks
        sp, cp = np.sin(phi), np.cos(phi)
        for j in range(n_slices):
            theta = 2.0 * np.pi * j / n_slices
            x = cx + radius * sp * np.cos(theta)
            y = cy + radius * sp * np.sin(theta)
            z = cz + radius * cp
            pts.append((x, y, z))

    polys = []
    for i in range(n_stacks):
        for j in range(n_slices):
            jn = (j + 1) % n_slices
            p0 = i * n_slices + j
            p1 = i * n_slices + jn
            p2 = (i + 1) * n_slices + jn
            p3 = (i + 1) * n_slices + j
            polys.append((p0, p1, p2, p3))
    return np.asarray(pts, dtype=float), polys


def _write_vtp_polydata(
    path,
    points,
    lines=None,
    polys=None,
    point_scalars=None,
    primary_scalar="strain_sigma",
    field_scalars=None,
):
    """
    Writes a standalone VTK PolyData (.vtp) XML file supporting Lines, Polys,
    multiple PointData arrays, and FieldData KPIs.
    """
    lines = lines or []
    polys = polys or []
    point_scalars = point_scalars or {}
    field_scalars = field_scalars or {}

    pts_arr = np.asarray(points, dtype=float)
    n_pts = len(pts_arr)
    pts_str = " ".join(f"{x:.6f} {y:.6f} {z:.6f}" for x, y, z in pts_arr)

    xml = [
        '<?xml version="1.0"?>',
        '<VTKFile type="PolyData" version="0.1" byte_order="LittleEndian">',
        "  <PolyData>",
    ]

    if field_scalars:
        xml.append("    <FieldData>")
        for fname, fval in field_scalars.items():
            xml.append(
                f'      <DataArray type="Float64" Name="{fname}" NumberOfTuples="1" format="ascii">'
            )
            xml.append(f"        {float(fval):.9e}")
            xml.append("      </DataArray>")
        xml.append("    </FieldData>")

    xml.append(
        f'    <Piece NumberOfPoints="{n_pts}" NumberOfLines="{len(lines)}" NumberOfPolys="{len(polys)}">'
    )
    xml.extend([
        "      <Points>",
        '        <DataArray type="Float64" NumberOfComponents="3" format="ascii">',
        "          " + pts_str,
        "        </DataArray>",
        "      </Points>",
    ])

    if lines:
        conn_l, off_l, cur = [], [], 0
        for seg in lines:
            conn_l.append(" ".join(str(int(idx)) for idx in seg))
            cur += len(seg)
            off_l.append(str(cur))
        xml.extend([
            "      <Lines>",
            '        <DataArray type="Int32" Name="connectivity" format="ascii">',
            "          " + " ".join(conn_l),
            "        </DataArray>",
            '        <DataArray type="Int32" Name="offsets" format="ascii">',
            "          " + " ".join(off_l),
            "        </DataArray>",
            "      </Lines>",
        ])

    if polys:
        conn_p, off_p, cur = [], [], 0
        for cell in polys:
            conn_p.append(" ".join(str(int(idx)) for idx in cell))
            cur += len(cell)
            off_p.append(str(cur))
        xml.extend([
            "      <Polys>",
            '        <DataArray type="Int32" Name="connectivity" format="ascii">',
            "          " + " ".join(conn_p),
            "        </DataArray>",
            '        <DataArray type="Int32" Name="offsets" format="ascii">',
            "          " + " ".join(off_p),
            "        </DataArray>",
            "      </Polys>",
        ])

    if point_scalars:
        scalar_attr = f' Scalars="{primary_scalar}"' if primary_scalar in point_scalars else ""
        xml.append(f"      <PointData{scalar_attr}>")
        for sname, sarr in point_scalars.items():
            arr = np.asarray(sarr)
            if np.issubdtype(arr.dtype, np.integer):
                vtype = "Int32"
                s_str = " ".join(str(int(v)) for v in arr)
            else:
                vtype = "Float64"
                s_str = " ".join(f"{float(v):.6e}" for v in arr)
            xml.extend([
                f'        <DataArray type="{vtype}" Name="{sname}" format="ascii">',
                "          " + s_str,
                "        </DataArray>",
            ])
        xml.append("      </PointData>")

    xml.extend([
        "    </Piece>",
        "  </PolyData>",
        "</VTKFile>",
    ])
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(xml) + "\n")


# ---------------------------------------------------------------------------
# IMR stage helper
# ---------------------------------------------------------------------------

def _classify_imr_stages(t_arr, f_gw_arr=None):
    """
    Classifies samples into physical IMR regimes:
      0 = Inspiral, 1 = Merger (peak chirp), 2 = Ringdown (post-peak decay).
    """
    n = len(t_arr)
    if f_gw_arr is not None and len(f_gw_arr) == n:
        f = np.asarray(f_gw_arr, dtype=float)
        idx_peak = int(np.argmax(f))
        f_isco_approx = 0.42 * float(f[idx_peak])
        stages = np.zeros(n, dtype=np.int32)
        stages[f >= f_isco_approx] = 1
        if idx_peak + 1 < n:
            stages[idx_peak + 1:] = 2
        return stages

    # Fallback based on normalized coalescence time window
    t_norm = (t_arr - t_arr[0]) / max(float(t_arr[-1] - t_arr[0]), 1e-9)
    stages = np.zeros(n, dtype=np.int32)
    stages[t_norm >= 0.72] = 1
    stages[t_norm >= 0.88] = 2
    return stages


# ---------------------------------------------------------------------------
# 1. Static & Aspect-Corrected Role 3 Curves + KPI FieldData
# ---------------------------------------------------------------------------

def _export_static_validation(bundle, paraview_dir, f_gw_interp=None):
    t_ms = np.asarray(bundle["t_win"], dtype=float) * 1e3
    # Scale X axis so 100 ms corresponds to ~12 visual units (matches ~[-6, 6] sigma Y/Z)
    x_vis = (t_ms - t_ms[0]) * 0.12
    stages = _classify_imr_stages(t_ms, f_gw_interp)

    field_kpis = {}
    for k in (
        "H1_match", "L1_match",
        "H1_phi_c_deg", "L1_phi_c_deg",
        "H1_dt_shift_ms", "L1_dt_shift_ms",
        "H1_sigma_res", "L1_sigma_res",
        "delay_ms", "f_isco", "f_qnm", "tau_rd",
    ):
        if k in bundle:
            field_kpis[k] = float(np.asarray(bundle[k]).ravel()[0])

    # 1A. Matched-filtering comparison curves (H1 & L1 strains, 3.5PN IMR templates, residuals)
    csv_main = os.path.join(paraview_dir, "wavefront_validation_curves.csv")
    _write_csv(
        csv_main,
        [
            "time_ms", "imr_stage",
            "H1_strain", "H1_template", "H1_residual",
            "L1_strain", "L1_template", "L1_residual",
        ],
        [
            t_ms, stages,
            bundle["H1_strain"], bundle["H1_template"], bundle["H1_residual"],
            bundle["L1_strain"], bundle["L1_template"], bundle["L1_residual"],
        ],
    )

    series_specs = [
        (0, 0.0, bundle["H1_strain"]),       # H1 whitened strain
        (1, 0.0, bundle["H1_template"]),     # H1 3.5PN IMR template
        (2, -10.0, bundle["H1_residual"]),   # H1 residual (~1 sigma)
        (3, -24.0, bundle["L1_strain"]),     # L1 whitened strain
        (4, -24.0, bundle["L1_template"]),   # L1 3.5PN IMR template
        (5, -34.0, bundle["L1_residual"]),   # L1 residual (~1 sigma)
    ]

    pts, lines, strain_s, time_s, sid_s, stage_s = [], [], [], [], [], []
    cursor = 0
    for sid, y_off, z_arr in series_specs:
        z_arr = np.asarray(z_arr, dtype=float)
        n = len(x_vis)
        for xv, tm, zv, stg in zip(x_vis, t_ms, z_arr, stages):
            pts.append((xv, y_off, zv))
            strain_s.append(zv)
            time_s.append(tm)
            sid_s.append(sid)
            stage_s.append(int(stg))
        lines.append(list(range(cursor, cursor + n)))
        cursor += n

    vtp_main = os.path.join(paraview_dir, "wavefront_validation_curves.vtp")
    _write_vtp_polydata(
        vtp_main,
        points=pts,
        lines=lines,
        point_scalars={
            "strain_sigma": np.asarray(strain_s, dtype=float),
            "time_ms": np.asarray(time_s, dtype=float),
            "series_id": np.asarray(sid_s, dtype=np.int32),
            "imr_stage": np.asarray(stage_s, dtype=np.int32),
        },
        primary_scalar="strain_sigma",
        field_scalars=field_kpis,
    )

    # 1B. Inter-detector coincidence window (H1 vs inverted L1 and shifted L1)
    t_coinc = np.asarray(bundle["t_coinc_ms"], dtype=float)
    x_coinc = (t_coinc - t_coinc[0]) * 0.45
    csv_delay = os.path.join(paraview_dir, "wavefront_h1_l1_coincidence.csv")
    _write_csv(
        csv_delay,
        ["time_ms", "H1_strain", "L1_inverted", "L1_shifted"],
        [t_coinc, bundle["H1_coinc"], bundle["L1_coinc_inv"], bundle["L1_coinc_shifted"]],
    )

    coinc_specs = [
        (0, 0.0, bundle["H1_coinc"]),
        (1, 0.0, bundle["L1_coinc_inv"]),
        (2, 0.0, bundle["L1_coinc_shifted"]),
    ]
    c_pts, c_lines, c_strain, c_time, c_sid = [], [], [], [], []
    cursor = 0
    for sid, y_off, z_arr in coinc_specs:
        z_arr = np.asarray(z_arr, dtype=float)
        n = len(x_coinc)
        for xv, tm, zv in zip(x_coinc, t_coinc, z_arr):
            c_pts.append((xv, y_off, zv))
            c_strain.append(zv)
            c_time.append(tm)
            c_sid.append(sid)
        c_lines.append(list(range(cursor, cursor + n)))
        cursor += n

    vtp_delay = os.path.join(paraview_dir, "wavefront_h1_l1_coincidence.vtp")
    _write_vtp_polydata(
        vtp_delay,
        points=c_pts,
        lines=c_lines,
        point_scalars={
            "strain_sigma": np.asarray(c_strain, dtype=float),
            "time_ms": np.asarray(c_time, dtype=float),
            "series_id": np.asarray(c_sid, dtype=np.int32),
        },
        primary_scalar="strain_sigma",
        field_scalars=field_kpis,
    )

    return csv_main, vtp_main, csv_delay, vtp_delay


# ---------------------------------------------------------------------------
# 2. Animated 3D LIGO Wavefront Sweep Across L1 -> H1 Baseline (.pvd)
# ---------------------------------------------------------------------------

def _export_wavefront_sweep_animation(bundle, paraview_dir, n_frames=90):
    """
    Exports `wavefront_h1_l1_animation.pvd` showing:
      - 3D baseline between LIGO Livingston (L1) and LIGO Hanford (H1) (~3,002 km)
      - Planar gravitational wavefront sweeping at speed c (hitting L1 first, H1 ~6.9 ms later)
      - Synchronized whitened H1/L1 strain & 3.5PN template traces growing in time
    """
    frames_dir = os.path.join(paraview_dir, "frames_wavefront")
    os.makedirs(frames_dir, exist_ok=True)

    t_s = np.asarray(bundle["t_win"], dtype=float)
    t_ms = t_s * 1e3
    h1_str = np.asarray(bundle["H1_strain"], dtype=float)
    h1_tpl = np.asarray(bundle["H1_template"], dtype=float)
    l1_str = np.asarray(bundle["L1_strain"], dtype=float)
    l1_tpl = np.asarray(bundle["L1_template"], dtype=float)
    delay_ms = float(np.asarray(bundle.get("delay_ms", 6.9)).ravel()[0])

    n_samples = len(t_ms)
    frame_indices = np.unique(np.linspace(1, n_samples - 1, min(n_frames, n_samples - 1), dtype=int))

    # Spatial coordinates for L1 and H1 in visual scene (distance = 18 units representing 3,002 km)
    l1_pos = np.array([-9.0, 12.0, 0.0])
    h1_pos = np.array([9.0, 12.0, 0.0])
    baseline_vec = h1_pos - l1_pos
    baseline_len = np.linalg.norm(baseline_vec)
    prop_dir = baseline_vec / baseline_len

    # Peak coalescence time index (where wavefront crosses midpoint of L1-H1)
    idx_peak = int(np.argmax(np.abs(h1_tpl)))
    t_peak_ms = float(t_ms[idx_peak])

    # Wavefront sweeps across baseline in `delay_ms`
    v_wave = baseline_len / max(abs(delay_ms), 1.0)

    x_trace_full = (t_ms - t_ms[0]) * 0.12 - 15.0  # centered horizontally under baseline

    pvd_entries = []
    for f_idx, s_end in enumerate(frame_indices):
        cur_t_ms = float(t_ms[s_end])
        cur_t_s = float(t_s[s_end])

        # Center of planar wavefront along propagation direction
        dt_from_l1 = (cur_t_ms - (t_peak_ms - 0.5 * delay_ms))
        wf_pos = l1_pos + prop_dir * (dt_from_l1 * v_wave)

        # Build planar wavefront sheet (12x12 grid perpendicular to prop_dir)
        u_perp = np.array([-prop_dir[1], prop_dir[0], 0.0])
        v_perp = np.array([0.0, 0.0, 1.0])
        nu, nv = 12, 12
        uu = np.linspace(-6.5, 6.5, nu)
        vv = np.linspace(-5.5, 5.5, nv)

        pts = []
        polys = []
        lines = []
        scalar_val = []
        elem_type = []  # 0=wavefront plane, 1=L1/H1 detector, 2=H1 trace, 3=L1 trace

        # Wavefront ripple modulation along propagation axis
        wf_amp = float(h1_tpl[s_end]) * 0.35
        for iu, u in enumerate(uu):
            for iv, v in enumerate(vv):
                ripple = wf_amp * np.cos(0.9 * u) * np.exp(-0.04 * (u**2 + v**2))
                p = wf_pos + u * u_perp + v * v_perp + ripple * prop_dir
                pts.append(p)
                scalar_val.append(float(h1_tpl[s_end]))
                elem_type.append(0)

        for iu in range(nu - 1):
            for iv in range(nv - 1):
                p0 = iu * nv + iv
                p1 = (iu + 1) * nv + iv
                p2 = (iu + 1) * nv + (iv + 1)
                p3 = iu * nv + (iv + 1)
                polys.append((p0, p1, p2, p3))

        # L1 & H1 observatory spheres (pulsing when wavefront hits each detector)
        l1_hit = float(l1_tpl[s_end])
        h1_hit = float(h1_tpl[s_end])
        for det_pos, det_strain in ((l1_pos, l1_hit), (h1_pos, h1_hit)):
            r_det = 0.75 + 0.12 * min(abs(det_strain), 6.0)
            s_pts, s_polys = _build_uv_sphere(det_pos, r_det, n_stacks=8, n_slices=12)
            base_idx = len(pts)
            for sp in s_pts:
                pts.append(sp)
                scalar_val.append(det_strain)
                elem_type.append(1)
            for cell in s_polys:
                polys.append(tuple(base_idx + c for c in cell))

        # Baseline connector line L1 -> H1
        b0 = len(pts)
        pts.extend([l1_pos, h1_pos])
        scalar_val.extend([l1_hit, h1_hit])
        elem_type.extend([1, 1])
        lines.append([b0, b0 + 1])

        # Live growing traces for H1 (y = -4) and L1 (y = -16)
        sl = slice(0, s_end + 1)
        for y_off, arr_str, arr_tpl, etype in (
            (-4.0, h1_str[sl], h1_tpl[sl], 2),
            (-16.0, l1_str[sl], l1_tpl[sl], 3),
        ):
            for arr in (arr_str, arr_tpl):
                start_i = len(pts)
                for xv, zv in zip(x_trace_full[sl], arr):
                    pts.append((xv, y_off, zv))
                    scalar_val.append(zv)
                    elem_type.append(etype)
                lines.append(list(range(start_i, len(pts))))

        rel_name = f"frames_wavefront/wf_{f_idx:04d}.vtp"
        _write_vtp_polydata(
            os.path.join(paraview_dir, rel_name),
            points=pts,
            lines=lines,
            polys=polys,
            point_scalars={
                "strain_sigma": np.asarray(scalar_val, dtype=float),
                "element_type": np.asarray(elem_type, dtype=np.int32),
            },
            primary_scalar="strain_sigma",
        )
        pvd_entries.append((cur_t_s, rel_name))

    pvd_path = os.path.join(paraview_dir, "wavefront_h1_l1_animation.pvd")
    _write_pvd(pvd_path, pvd_entries)
    return pvd_path


# ---------------------------------------------------------------------------
# 3. Complete 3D IMR Spacetime Wave & Binary Coalescence Animation (.pvd)
# ---------------------------------------------------------------------------

def _export_full_imr_3d_animation(h_sim_path, paraview_dir, n_frames=120):
    """
    Exports `imr_3d_animation.pvd` from `rol2_out/h_sim.npz` covering the entire
    Inspiral -> Merger -> Ringdown evolution (20 Hz -> 252.4 Hz):
      - 3D quadrupole spacetime ripple surface h_+(x, y, t_ret) & h_x(x, y, t_ret)
      - Reconstructed continuous orbital phase phi(t) and separation r(t) through merger
      - Solid 3D black hole spheres (m1, m2) coalescing into a single Kerr remnant
      - Glowing 3D spiral orbital trails
    """
    if not h_sim_path or not os.path.exists(h_sim_path):
        return None

    with np.load(h_sim_path, allow_pickle=False) as z:
        t = np.asarray(z["t"], dtype=float)
        f_gw = np.asarray(z["f_gw"], dtype=float)
        hp = np.asarray(z["h_plus"], dtype=float)
        hx = np.asarray(z["h_cross"], dtype=float)
        m1 = float(np.asarray(z["m1_Msun"]).ravel()[0]) if "m1_Msun" in z else (
             float(np.asarray(z["m1"]).ravel()[0]) if "m1" in z else 39.2)
        m2 = float(np.asarray(z["m2_Msun"]).ravel()[0]) if "m2_Msun" in z else (
             float(np.asarray(z["m2"]).ravel()[0]) if "m2" in z else 31.6)
    frames_dir = os.path.join(paraview_dir, "frames_imr")
    os.makedirs(frames_dir, exist_ok=True)

    # Reconstruct continuous orbital phase & effective separation across full IMR
    dt = np.diff(t, prepend=t[0])
    omega_orb = np.pi * f_gw  # dominant (2,2) quadrupole mode: f_gw = 2 * f_orb
    phi_orb = np.cumsum(omega_orb * dt)

    G_SI, C_SI, MSUN_SI = 6.67430e-11, 299792458.0, 1.98847e30
    m_tot = m1 + m2
    m_tot_sec = G_SI * m_tot * MSUN_SI / (C_SI ** 3)
    x_pn = (m_tot_sec * omega_orb) ** (2.0 / 3.0)

    # Effective separation r/M: Keplerian/PN inspiral down to ISCO (6M), smooth collapse in merger/ringdown
    r_isco = 6.0
    idx_isco = int(np.searchsorted(x_pn, 1.0 / r_isco))
    r_m = np.empty_like(t)
    r_m[:idx_isco] = 1.0 / np.maximum(x_pn[:idx_isco], 1e-4)
    if idx_isco < len(t):
        tau_merge = max((t[-1] - t[idx_isco]) / 3.5, 1e-4)
        dt_post = t[idx_isco:] - t[idx_isco]
        r_m[idx_isco:] = r_isco * np.exp(-dt_post / tau_merge)

    stages = _classify_imr_stages(t, f_gw)

    # Visual orbital positions in scene units
    r_vis = 0.42 * r_m  # ~5.4 units at 20 Hz -> 2.5 units at ISCO -> 0 at merger
    q1 = m2 / m_tot
    q2 = m1 / m_tot
    x1 = q1 * r_vis * np.cos(phi_orb)
    y1 = q1 * r_vis * np.sin(phi_orb)
    x2 = -q2 * r_vis * np.cos(phi_orb)
    y2 = -q2 * r_vis * np.sin(phi_orb)

    # Polar spacetime mesh (44 radial rings x 72 azimuthal sectors)
    n_rad, n_ang = 44, 72
    r_max = 28.0
    rad_grid = np.linspace(1.2, r_max, n_rad)
    ang_grid = np.linspace(0.0, 2.0 * np.pi, n_ang, endpoint=False)
    RR, TT = np.meshgrid(rad_grid, ang_grid, indexing="ij")
    XX = RR * np.cos(TT)
    YY = RR * np.sin(TT)
    cos2T = np.cos(2.0 * TT)
    sin2T = np.sin(2.0 * TT)

    # Quadrupole wave propagation speed in visual grid units (~3 wave cycles across r_max)
    t_span = max(float(t[-1] - t[0]), 1e-4)
    c_vis = r_max / (0.38 * t_span)
    h_scale = max(float(np.max(np.abs(hp))), float(np.max(np.abs(hx))), 1e-30)

    # Precompute quad connectivity for the spacetime surface
    surf_polys = []
    for ir in range(n_rad - 1):
        for ia in range(n_ang):
            ian = (ia + 1) % n_ang
            p0 = ir * n_ang + ia
            p1 = ir * n_ang + ian
            p2 = (ir + 1) * n_ang + ian
            p3 = (ir + 1) * n_ang + ia
            surf_polys.append((p0, p1, p2, p3))

    frame_indices = np.unique(np.linspace(0, len(t) - 1, min(n_frames, len(t)), dtype=int))
    pvd_entries = []

    for f_idx, idx in enumerate(frame_indices):
        t_cur = float(t[idx])
        stg_cur = int(stages[idx])

        # Retarded time at each mesh radius R
        t_ret = t_cur - RR / c_vis
        hp_ret = np.interp(t_ret, t, hp, left=0.0, right=hp[-1])
        hx_ret = np.interp(t_ret, t, hx, left=0.0, right=hx[-1])

        # Quadrupole outgoing gravitational wave relief + central potential well
        h_quad_phys = (hp_ret * cos2T + hx_ret * sin2T) / np.sqrt(1.0 + RR / 3.5)
        well = -2.2 * np.exp(-((RR / 3.2) ** 2))
        ZZ = 4.2 * (h_quad_phys / h_scale) + well

        pts = list(zip(XX.ravel(), YY.ravel(), ZZ.ravel()))
        polys = list(surf_polys)
        lines = []

        n_surf = len(pts)
        strain_phys_arr = list(h_quad_phys.ravel())
        strain_norm_arr = list((h_quad_phys / h_scale).ravel())
        stage_arr = [stg_cur] * n_surf
        comp_arr = [0] * n_surf  # 0=spacetime mesh, 1=BH1, 2=BH2/remnant, 3=orbital trails

        # Black hole spheres: inspiral shows m1 & m2; once r_m < 1.2M, show single merged remnant
        cur_rm = float(r_m[idx])
        if cur_rm > 1.2:
            bh_list = [
                ((float(x1[idx]), float(y1[idx]), -1.4), 0.72 * (m1 / m_tot) ** 0.35, 1),
                ((float(x2[idx]), float(y2[idx]), -1.4), 0.72 * (m2 / m_tot) ** 0.35, 2),
            ]
        else:
            bh_list = [
                ((0.0, 0.0, -1.4), 0.95, 2),
            ]

        for center, rad_bh, cid in bh_list:
            s_pts, s_polys = _build_uv_sphere(center, rad_bh, n_stacks=10, n_slices=16)
            base_i = len(pts)
            for sp in s_pts:
                pts.append(tuple(sp))
                strain_phys_arr.append(float(hp[idx]))
                strain_norm_arr.append(float(hp[idx] / h_scale))
                stage_arr.append(stg_cur)
                comp_arr.append(cid)
            for cell in s_polys:
                polys.append(tuple(base_i + c for c in cell))

        # Glowing orbital trails (last 220 samples up to `idx`)
        t_start_trail = max(0, idx - 220)
        if idx > t_start_trail + 1 and cur_rm > 0.3:
            sl = slice(t_start_trail, idx + 1)
            for tx, ty in ((x1[sl], y1[sl]), (x2[sl], y2[sl])):
                start_l = len(pts)
                for px, py in zip(tx, ty):
                    pts.append((float(px), float(py), -1.2))
                    strain_phys_arr.append(float(hp[idx]))
                    strain_norm_arr.append(float(hp[idx] / h_scale))
                    stage_arr.append(stg_cur)
                    comp_arr.append(3)
                lines.append(list(range(start_l, len(pts))))

        rel_name = f"frames_imr/imr_{f_idx:04d}.vtp"
        _write_vtp_polydata(
            os.path.join(paraview_dir, rel_name),
            points=pts,
            lines=lines,
            polys=polys,
            point_scalars={
                "strain_norm": np.asarray(strain_norm_arr, dtype=float),
                "strain_physical": np.asarray(strain_phys_arr, dtype=float),
                "imr_stage": np.asarray(stage_arr, dtype=np.int32),
                "component_id": np.asarray(comp_arr, dtype=np.int32),
            },
            primary_scalar="strain_norm",
            field_scalars={
                "time_s": t_cur,
                "f_gw_hz": float(f_gw[idx]),
                "r_over_M": cur_rm,
                "m1_msun": m1,
                "m2_msun": m2,
            },
        )
        pvd_entries.append((t_cur, rel_name))

    pvd_path = os.path.join(paraview_dir, "imr_3d_animation.pvd")
    _write_pvd(pvd_path, pvd_entries)
    return pvd_path


# ---------------------------------------------------------------------------
# Public Entry Point
# ---------------------------------------------------------------------------

def export_paraview(bundle, paraview_dir, h_sim_path=None, n_frames=120):
    """
    Exports complete Role 3 + full IMR 3D visualizations to ParaView (.pvd, .vtp, .csv).
    Compatible with calls from `run_wavefront_validation.py`.
    """
    os.makedirs(paraview_dir, exist_ok=True)

    # Auto-locate Role 2 IMR waveform file if not explicitly passed
    if h_sim_path is None:
        candidate = bundle.get("h_sim_path", os.path.join("rol2_out", "h_sim.npz"))
        if isinstance(candidate, np.ndarray):
            candidate = str(candidate.ravel()[0])
        if os.path.exists(candidate):
            h_sim_path = candidate

    f_gw_interp = None
    if h_sim_path and os.path.exists(h_sim_path):
        with np.load(h_sim_path, allow_pickle=False) as z:
            if "t" in z and "f_gw" in z:
                t_win = np.asarray(bundle["t_win"], dtype=float)
                t_sim = np.asarray(z["t"], dtype=float)
                # Align end of simulation to peak template coalescence time
                idx_pk = int(np.argmax(np.abs(bundle["H1_template"])))
                t_shift = t_win[idx_pk] - t_sim[int(np.argmax(z["f_gw"]))]
                f_gw_interp = np.interp(
                    t_win, t_sim + t_shift, np.asarray(z["f_gw"], dtype=float),
                    left=float(z["f_gw"][0]), right=float(z["f_gw"][-1]),
                )

    csv_main, vtp_main, csv_delay, vtp_delay = _export_static_validation(
        bundle, paraview_dir, f_gw_interp=f_gw_interp
    )
    wf_pvd = _export_wavefront_sweep_animation(bundle, paraview_dir, n_frames=min(n_frames, 90))
    imr_pvd = _export_full_imr_3d_animation(h_sim_path, paraview_dir, n_frames=n_frames)

    out_files = {
        "curves_csv": csv_main,
        "curves_vtp": vtp_main,
        "coincidence_csv": csv_delay,
        "coincidence_vtp": vtp_delay,
        "wavefront_pvd": wf_pvd,
    }
    if imr_pvd:
        out_files["imr_3d_pvd"] = imr_pvd
    return out_files


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Export complete Role 3 + full IMR 3D animations to ParaView (.pvd, .vtp, .csv)"
    )
    parser.add_argument(
        "--input",
        default=os.path.join("rol3_out", "wavefront_validation.npz"),
        help="Path to wavefront_validation.npz",
    )
    parser.add_argument(
        "--h-sim",
        default=os.path.join("rol2_out", "h_sim.npz"),
        help="Path to Role 2 h_sim.npz for complete IMR 3D wave & coalescence animation",
    )
    parser.add_argument(
        "--out",
        default=os.path.join("rol3_out", "paraview"),
        help="Output directory for ParaView files",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=120,
        help="Number of animation frames for the 3D IMR evolution (default: 120)",
    )
    args = parser.parse_args(argv)

    with np.load(args.input, allow_pickle=False) as z:
        bundle = {k: z[k] for k in z.files}

    written = export_paraview(bundle, args.out, h_sim_path=args.h_sim, n_frames=args.frames)
    print("ParaView exported:", ", ".join(os.path.basename(p) for p in written.values()))


if __name__ == "__main__":
    main()
