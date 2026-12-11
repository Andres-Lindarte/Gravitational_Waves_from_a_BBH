"""
generate_paraview.py -- ParaView exporter for Stage 3 (`imr_3d_animation.pvd`).

Generates:
  `imr_3d_animation.pvd` + `frames_imr/*.vtp`:
     Full Inspiral -> Merger -> Ringdown 3D spacetime quadrupole ripple mesh,
     orbital trails, and coalescing black hole spheres (m1, m2 -> remnant).

Standalone usage:
    python generate_paraview.py --h-sim results/h_sim.npz --out results/paraview --frames 120
"""
import argparse
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import utils as utl
import theoretical_expressions as thexp

# ---------------------------------------------------------------------------
# Low-level VTK XML writers (pure NumPy, zero external VTK dependencies)
# ---------------------------------------------------------------------------
def _write_pvd(path, frame_entries):
    """Writes a ParaView Data (.pvd) temporal collection."""
    lines = [
        '<?xml version="1.0"?>',
        '<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">',
        "  <Collection>",
    ]
    for t_val, rel_file in frame_entries:
        lines.append(f'    <DataSet timestep="{t_val:.6f}" group="" part="0" file="{rel_file}"/>')
    lines.extend(["  </Collection>", "</VTKFile>"])
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def _build_uv_sphere(center, radius, n_stacks=10, n_slices=16):
    """Generates vertices and quad connectivity for a 3D UV sphere."""
    cx, cy, cz = center
    pts = []
    for i in range(n_stacks + 1):
        phi = np.pi * i / n_stacks
        sp, cp = np.sin(phi), np.cos(phi)
        for j in range(n_slices):
            theta = 2.0 * np.pi * j / n_slices
            pts.append((cx + radius * sp * np.cos(theta), cy + radius * sp * np.sin(theta), cz + radius * cp))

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
    primary_scalar="strain_norm",
    field_scalars=None,
):
    """Writes a standalone VTK PolyData (.vtp) XML file."""
    lines = lines or []
    polys = polys or []
    point_scalars = point_scalars or {}
    field_scalars = field_scalars or {}

    pts_arr = np.asarray(points, dtype=float)
    pts_str = " ".join(f"{x:.6f} {y:.6f} {z:.6f}" for x, y, z in pts_arr)

    xml = [
        '<?xml version="1.0"?>',
        '<VTKFile type="PolyData" version="0.1" byte_order="LittleEndian">',
        "  <PolyData>",
    ]

    if field_scalars:
        xml.append("    <FieldData>")
        for fname, fval in field_scalars.items():
            xml.append(f'      <DataArray type="Float64" Name="{fname}" NumberOfTuples="1" format="ascii">')
            xml.append(f"        {float(fval):.9e}")
            xml.append("      </DataArray>")
        xml.append("    </FieldData>")

    xml.append(f'    <Piece NumberOfPoints="{len(pts_arr)}" NumberOfLines="{len(lines)}" NumberOfPolys="{len(polys)}">')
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

    xml.extend(["    </Piece>", "  </PolyData>", "</VTKFile>"])
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(xml) + "\n")


# ---------------------------------------------------------------------------
# Complete 3D IMR Spacetime Wave & Binary Coalescence Animation (.pvd)
# ---------------------------------------------------------------------------
def export_paraview(h_sim_path, paraview_dir, n_frames=120):
    """
    Exports ONLY `imr_3d_animation.pvd` + `frames_imr/*.vtp` from `h_sim.npz`.
    """
    if not h_sim_path or not os.path.exists(h_sim_path):
        raise FileNotFoundError(f"Role 2 waveform not found for ParaView export: {h_sim_path}")

    sim = utl.load_h_sim(h_sim_path)
    utl.validate_h_sim(sim)
    meta = sim.get("meta", {})

    t = np.asarray(sim["t"], dtype=float)
    f_gw = np.asarray(sim["f_gw"], dtype=float)
    hp = np.asarray(sim["h_plus"], dtype=float)
    hx = np.asarray(sim["h_cross"], dtype=float)
    m1 = float(meta.get("m1_Msun", sim.get("m1_Msun", 39.2)))
    m2 = float(meta.get("m2_Msun", sim.get("m2_Msun", 31.6)))
    m_tot, _, _ = utl.mass_params(m1, m2)

    os.makedirs(paraview_dir, exist_ok=True)
    frames_dir = os.path.join(paraview_dir, "frames_imr")
    os.makedirs(frames_dir, exist_ok=True)

    # Theoretical orbital phase, separation r/M, and IMR stage classification
    phi_orb, r_m = thexp.effective_imr_separation(t, f_gw, m1, m2)
    stages = thexp.classify_imr_stages(t, f_gw)

    # Visual orbital positions in scene units
    r_vis = 0.42 * r_m
    q1, q2 = m2 / m_tot, m1 / m_tot
    x1, y1 = q1 * r_vis * np.cos(phi_orb), q1 * r_vis * np.sin(phi_orb)
    x2, y2 = -q2 * r_vis * np.cos(phi_orb), -q2 * r_vis * np.sin(phi_orb)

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

    t_span = max(float(t[-1] - t[0]), 1e-4)
    c_vis = r_max / (0.38 * t_span)
    h_scale = max(float(np.max(np.abs(hp))), float(np.max(np.abs(hx))), 1e-30)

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

        # Quadrupole outgoing gravitational wave relief + central potential well
        t_ret = t_cur - RR / c_vis
        hp_ret = np.interp(t_ret, t, hp, left=0.0, right=hp[-1])
        hx_ret = np.interp(t_ret, t, hx, left=0.0, right=hx[-1])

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
        role_arr = [0] * n_surf  # 0=mesh/trail, 1=BH1, 2=BH2, 3=remnant

        # Black hole spheres: inspiral shows m1 & m2; once r_m <= 1.2M, show single merged remnant
        # Tuple format: (center, radius, component_id, body_role)
        cur_rm = float(r_m[idx])
        if cur_rm > 1.2:
            bh_list = [
                ((float(x1[idx]), float(y1[idx]), -1.4), 0.72 * (m1 / m_tot) ** 0.35, 1, 1),
                ((float(x2[idx]), float(y2[idx]), -1.4), 0.72 * (m2 / m_tot) ** 0.35, 2, 2),
            ]
        else:
            bh_list = [((0.0, 0.0, -1.4), 0.95, 2, 3),
            ]

        for center, rad_bh, cid, brole in bh_list:
            s_pts, s_polys = _build_uv_sphere(center, rad_bh, n_stacks=10, n_slices=16)
            base_i = len(pts)
            for sp in s_pts:
                pts.append(tuple(sp))
                strain_phys_arr.append(float(hp[idx]))
                strain_norm_arr.append(float(hp[idx] / h_scale))
                stage_arr.append(stg_cur)
                comp_arr.append(cid)
                role_arr.append(brole)
            for cell in s_polys:
                polys.append(tuple(base_i + c for c in cell))

        # Orbital trails (last 220 samples up to `idx`)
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


def main(argv=None):
    parser = argparse.ArgumentParser(description="Export ONLY `imr_3d_animation.pvd` for ParaView")
    parser.add_argument(
        "--h-sim",
        default=os.path.join("results", "h_sim.npz"),
        help="Path to Stage 2 h_sim.npz (default: results/h_sim.npz)",
    )
    parser.add_argument(
        "--out",
        default=os.path.join("results", "paraview"),
        help="Output directory for ParaView files (default: results/paraview)",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=120,
        help="Number of animation frames for the 3D IMR evolution (default: 120)",
    )
    args = parser.parse_args(argv)

    pvd_path = export_paraview(args.h_sim, args.out, n_frames=args.frames)
    print("ParaView exported:", os.path.basename(pvd_path))


if __name__ == "__main__":
    main()
