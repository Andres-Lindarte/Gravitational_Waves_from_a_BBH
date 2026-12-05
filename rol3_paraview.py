"""
rol3_paraview.py -- ParaView exporter for Role 3 (LIGO H1/L1 wavefront validation).

Reads `rol3_out/wavefront_validation.npz` (or receives the validation dictionary in memory)
and writes ParaView-ready .csv and VTK PolyData (.vtp) files for:
  1. Matched-filtering comparison: H1 & L1 whitened strains, 3.5PN IMR templates, and residuals.
  2. Inter-detector coincidence: H1 vs. inverted L1 and time-shifted L1 (~6.9 ms delay).

Standalone usage:
    python rol3_paraview.py --input rol3_out/wavefront_validation.npz --out rol3_out/paraview
"""
import argparse
import csv
import os
import numpy as np


def _write_csv(path, headers, columns):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        for row in zip(*columns):
            writer.writerow([f"{float(val):.9e}" for val in row])


def _write_vtp_polylines(path, curves):
    """
    Writes a standalone VTK PolyData (.vtp) XML file containing 3D polylines.
    Each item in `curves` is a tuple: (series_id, x_arr, y_offset, z_arr).
    """
    pts = []
    conn = []
    offsets = []
    strain_vals = []
    time_vals = []
    series_ids = []

    cursor = 0
    for sid, x_arr, y_off, z_arr in curves:
        n = len(x_arr)
        for x, z in zip(x_arr, z_arr):
            pts.append(f"{x:.6f} {y_off:.6f} {z:.6f}")
            strain_vals.append(f"{z:.6f}")
            time_vals.append(f"{x:.6f}")
            series_ids.append(str(sid))
        conn.append(" ".join(str(i) for i in range(cursor, cursor + n)))
        cursor += n
        offsets.append(str(cursor))

    xml = [
        '<?xml version="1.0"?>',
        '<VTKFile type="PolyData" version="0.1" byte_order="LittleEndian">',
        "  <PolyData>",
        f'    <Piece NumberOfPoints="{cursor}" NumberOfLines="{len(curves)}">',
        "      <Points>",
        '        <DataArray type="Float64" NumberOfComponents="3" format="ascii">',
        "          " + " ".join(pts),
        "        </DataArray>",
        "      </Points>",
        "      <Lines>",
        '        <DataArray type="Int32" Name="connectivity" format="ascii">',
        "          " + " ".join(conn),
        "        </DataArray>",
        '        <DataArray type="Int32" Name="offsets" format="ascii">',
        "          " + " ".join(offsets),
        "        </DataArray>",
        "      </Lines>",
        '      <PointData Scalars="strain_sigma">',
        '        <DataArray type="Float64" Name="strain_sigma" format="ascii">',
        "          " + " ".join(strain_vals),
        "        </DataArray>",
        '        <DataArray type="Float64" Name="time_ms" format="ascii">',
        "          " + " ".join(time_vals),
        "        </DataArray>",
        '        <DataArray type="Int32" Name="series_id" format="ascii">',
        "          " + " ".join(series_ids),
        "        </DataArray>",
        "      </PointData>",
        "    </Piece>",
        "  </PolyData>",
        "</VTKFile>",
    ]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(xml) + "\n")


def export_paraview(bundle, paraview_dir):
    """Exports ParaView-ready .csv and .vtp files from a Role 3 validation dictionary or .npz."""
    os.makedirs(paraview_dir, exist_ok=True)
    t_ms = np.asarray(bundle["t_win"], dtype=float) * 1e3

    # 1. Matched-filtering curves (H1 & L1 real strain, 3.5PN IMR template, and residual)
    csv_main = os.path.join(paraview_dir, "wavefront_validation_curves.csv")
    _write_csv(
        csv_main,
        ["time_ms", "H1_strain", "H1_template", "H1_residual", "L1_strain", "L1_template", "L1_residual"],
        [
            t_ms,
            bundle["H1_strain"],
            bundle["H1_template"],
            bundle["H1_residual"],
            bundle["L1_strain"],
            bundle["L1_template"],
            bundle["L1_residual"],
        ],
    )

    vtp_main = os.path.join(paraview_dir, "wavefront_validation_curves.vtp")
    _write_vtp_polylines(
        vtp_main,
        [
            (0, t_ms, 0.0, bundle["H1_strain"]),       # H1 real strain
            (1, t_ms, 0.0, bundle["H1_template"]),     # H1 matched 3.5PN template
            (2, t_ms, -12.0, bundle["H1_residual"]),   # H1 residual
            (3, t_ms, -30.0, bundle["L1_strain"]),     # L1 real strain
            (4, t_ms, -30.0, bundle["L1_template"]),   # L1 matched 3.5PN template
            (5, t_ms, -42.0, bundle["L1_residual"]),   # L1 residual
        ],
    )

    # 2. Inter-detector H1 vs. L1 coincidence window
    t_coinc = np.asarray(bundle["t_coinc_ms"], dtype=float)
    csv_delay = os.path.join(paraview_dir, "wavefront_h1_l1_coincidence.csv")
    _write_csv(
        csv_delay,
        ["time_ms", "H1_strain", "L1_inverted", "L1_shifted"],
        [t_coinc, bundle["H1_coinc"], bundle["L1_coinc_inv"], bundle["L1_coinc_shifted"]],
    )

    vtp_delay = os.path.join(paraview_dir, "wavefront_h1_l1_coincidence.vtp")
    _write_vtp_polylines(
        vtp_delay,
        [
            (0, t_coinc, 0.0, bundle["H1_coinc"]),
            (1, t_coinc, 0.0, bundle["L1_coinc_inv"]),
            (2, t_coinc, 0.0, bundle["L1_coinc_shifted"]),
        ],
    )

    return {
        "curves_csv": csv_main,
        "curves_vtp": vtp_main,
        "coincidence_csv": csv_delay,
        "coincidence_vtp": vtp_delay,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Export Role 3 validation results to ParaView (.csv and .vtp)")
    parser.add_argument("--input", default=os.path.join("rol3_out", "wavefront_validation.npz"),
                        help="Path to wavefront_validation.npz")
    parser.add_argument("--out", default=os.path.join("rol3_out", "paraview"),
                        help="Output directory for ParaView files")
    args = parser.parse_args(argv)

    with np.load(args.input, allow_pickle=False) as z:
        bundle = {k: z[k] for k in z.files}

    written = export_paraview(bundle, args.out)
    print("ParaView exported:", ", ".join(os.path.basename(p) for p in written.values()))


if __name__ == "__main__":
    main()
