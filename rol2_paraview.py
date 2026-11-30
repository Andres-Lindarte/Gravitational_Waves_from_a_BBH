"""
rol2_paraview.py -- ParaView exporter (PURE Python + pyevtk; none of this runs inside Numba).

    pip install pyevtk

Files written in `outdir`
-------------------------
  bodies.pvd      + bodies/b_####.vtu     2 points per frame (m1, m2): velocity [c], mass_Msun,
                                          horizon_radius_km (=2Gm/c^2), f_gw_Hz, body_id
  trail_m1.vtu, trail_m2.vtu              full trajectory (polyline): time_s, f_gw_Hz, x_pn
  wavefield.pvd   + wavefield/w_####.vti  2-D ImageData in the orbital plane: rh_plus_km (= R*h+ in km)
                                          and h_plus (dimensionless). ILLUSTRATIVE: only the (2,2) mode,
                                          far field with retardation t - R/c, masked inside the near zone.
  h_of_t.csv                              t_s, h_plus, h_cross, f_gw_Hz, x_pn
  paraview_manifest.json                  units and parameters

NOTE on formats: the high-level pyevtk API writes points/lines as .vtu (not .vtp) and images as .vti;
.pvd is written with VtkGroup. ParaView opens all of them the same way.

Units: POSITIONS IN km (detector frame, G m/c^2 = m_tot * 1.4766 km), .pvd time in SECONDS
(t = 0 at the end of the integration, so times are negative), velocities in units of c.

Subsampling: frames are equally spaced in ORBITAL PHASE, not in time (the chirp accelerates). In ParaView use
"Snap To TimeSteps" in the animation bar. The h_sim.npz for Role 3 is NOT subsampled.

ParaView recipe
  1. File > Open bodies.pvd (Apply). Filters > Glyph: Sphere, Scale Array = horizon_radius_km, factor 1.
  2. Open trail_m1.vtu / trail_m2.vtu: Filters > Tube, color by f_gw_Hz.
  3. Open wavefield.pvd: color by rh_plus_km (the 1/R is already removed); optionally Warp By Scalar.
  4. The orbit (~10^3 km) is ~10x smaller than the wavelength (~10^4 km): use two linked views
     (View > Split) with different zoom, or a bigger Glyph.
"""
import json
import os
from math import pi
import numpy as np

import theorical_expressions as pnc

C_KM_S = 299792.458


def _pyevtk():
    try:
        from pyevtk.hl import pointsToVTK, polyLinesToVTK, imageToVTK
        from pyevtk.vtk import VtkGroup
    except ImportError as exc:
        raise ImportError("pyevtk is missing:  pip install pyevtk") from exc
    return pointsToVTK, polyLinesToVTK, imageToVTK, VtkGroup


def _f32(a):
    return np.ascontiguousarray(a, dtype=np.float32)


def phase_uniform_times(t_s, phi, n):
    """n instants with equally spaced orbital phase (phi must be increasing)."""
    levels = np.linspace(phi[0], phi[-1], n)
    return np.interp(levels, phi, t_s)


def body_state(t_f, out, m1, m2, km_per_code):
    """Positions [km] and velocities [c] of m1 and m2 at times t_f (CM frame), using the same kinematic
    reconstruction as Role 1 (theorical_expressions.cinem_rec: r = m/gamma(x), dr/dt = -gamma' xdot/gamma^2)."""
    xf = np.interp(t_f, out["t"], out["x"])
    pf = np.interp(t_f, out["t"], out["phi"])
    r1, r2, v1, v2 = pnc.cinem_rec(xf, pf, m1, m2)
    return dict(r1=r1 * km_per_code, r2=r2 * km_per_code, v1=v1, v2=v2, x=xf, phi=pf)


def wavefield_frame(t_f, X, Y, out, nu, km_per_code, near_km):
    """(2,2) field in the orbital plane: h+ = (2 G mu x/(c^2 R)) cos[2(psi(t_ret) - Phi)],  t_ret = t - R/c.
    Returns (R*h+ [km], h+ dimensionless), zero outside the signal and inside the near zone.
    Illustrative only: the overall sign convention differs from BFIS08 (which has a leading minus sign)."""
    R = np.hypot(X, Y)
    Phi = np.arctan2(Y, X)
    t_ret = t_f - R / C_KM_S
    ok = (t_ret >= out["t"][0]) & (R >= near_km)
    xr = np.interp(t_ret, out["t"], out["x"])
    psir = np.interp(t_ret, out["t"], out["psi"])
    G_mu_km = nu * km_per_code                       # G mu / c^2 in km
    rh = np.where(ok, 2.0 * G_mu_km * xr * np.cos(2.0 * (psir - Phi)), 0.0)
    h = np.where(ok, rh / np.maximum(R, 1e-9), 0.0)
    return rh, h


def export_paraview(out, outdir, n_frames=600, n_wave_frames=150, wave_n=161,
                    wave_extent_km=None, trail_points=3000):
    """Exports the results of rol2_engine.compute_rol2 to ParaView formats.

    out : dict returned by compute_rol2. Uses: t (s), x, phi, psi, f_gw (Hz), h_plus, h_cross and
          meta (m1_Msun, m2_Msun, nu, km_per_code).
    Returns a dict with the written paths."""
    pointsToVTK, polyLinesToVTK, imageToVTK, VtkGroup = _pyevtk()
    outdir = os.path.abspath(outdir)
    for sub in ("bodies", "wavefield"):
        os.makedirs(os.path.join(outdir, sub), exist_ok=True)

    meta = out["meta"]
    nu, m1, m2 = meta["nu"], meta["m1_Msun"], meta["m2_Msun"]
    km = meta["km_per_code"]
    rs1, rs2 = 2 * m1 * km / (m1 + m2), 2 * m2 * km / (m1 + m2)   # 2 G m_i/c^2 in km
    written = {}

    # ---- bodies (time series .pvd) --------------------------------------------
    t_frames = phase_uniform_times(out["t"], out["phi"], n_frames)
    st = body_state(t_frames, out, m1, m2, km)
    f_fr = np.interp(t_frames, out["t"], out["f_gw"])
    grp = VtkGroup(os.path.join(outdir, "bodies"))
    for k, tf in enumerate(t_frames):
        pos = np.array([st["r1"][k], st["r2"][k]])
        vel = np.array([st["v1"][k], st["v2"][k]])
        path = pointsToVTK(
            os.path.join(outdir, "bodies", f"b_{k:04d}"),
            _f32(pos[:, 0]), _f32(pos[:, 1]), _f32(pos[:, 2]),
            data={"velocity": (_f32(vel[:, 0]), _f32(vel[:, 1]), _f32(vel[:, 2])),
                  "mass_Msun": _f32([m1, m2]),
                  "horizon_radius_km": _f32([rs1, rs2]),
                  "f_gw_Hz": _f32([f_fr[k], f_fr[k]]),
                  "body_id": _f32([0, 1])})
        grp.addFile(filepath=path, sim_time=float(tf))
    grp.save()
    written["bodies_pvd"] = os.path.join(outdir, "bodies.pvd")

    # ---- full trajectories -----------------------------------------------------
    idx = np.unique(np.linspace(0, len(out["t"]) - 1, min(trail_points, len(out["t"]))).astype(int))
    tt = out["t"][idx]
    s_all = body_state(tt, out, m1, m2, km)
    for name, key in (("trail_m1", "r1"), ("trail_m2", "r2")):
        p = s_all[key]
        written[name] = polyLinesToVTK(
            os.path.join(outdir, name),
            _f32(p[:, 0]), _f32(p[:, 1]), _f32(p[:, 2]),
            pointsPerLine=np.array([len(idx)], dtype=np.int32),
            pointData={"time_s": _f32(tt), "f_gw_Hz": _f32(out["f_gw"][idx]), "x_pn": _f32(out["x"][idx])})

    # ---- wave field in the orbital plane (.vti + .pvd) ---------------------------
    f0 = float(out["f_gw"][0])
    lam0 = C_KM_S / f0
    near_km = lam0 / (2 * pi)
    L = wave_extent_km if wave_extent_km is not None else 2.5 * lam0
    xs = np.linspace(-L, L, wave_n)
    dxg = xs[1] - xs[0]
    XX, YY = np.meshgrid(xs, xs, indexing="ij")
    tw = phase_uniform_times(out["t"], out["phi"], n_wave_frames)
    gw = VtkGroup(os.path.join(outdir, "wavefield"))
    for k, tf in enumerate(tw):
        rh, h = wavefield_frame(tf, XX, YY, out, nu, km, near_km)
        path = imageToVTK(
            os.path.join(outdir, "wavefield", f"w_{k:04d}"),
            origin=(-L, -L, 0.0), spacing=(dxg, dxg, 1.0),
            pointData={"rh_plus_km": np.asfortranarray(rh[:, :, None], dtype=np.float32),
                       "h_plus": np.asfortranarray(h[:, :, None], dtype=np.float32)})
        gw.addFile(filepath=path, sim_time=float(tf))
    gw.save()
    written["wavefield_pvd"] = os.path.join(outdir, "wavefield.pvd")

    # ---- table and manifest --------------------------------------------------------
    csv_path = os.path.join(outdir, "h_of_t.csv")
    np.savetxt(csv_path,
               np.column_stack([out["t"], out["h_plus"], out["h_cross"], out["f_gw"], out["x"]]),
               delimiter=",", header="t_s,h_plus,h_cross,f_gw_Hz,x_pn", comments="")
    written["csv"] = csv_path
    manifest = dict(units=dict(position="km", time="s (t=0 at the end of the integration, ISCO)", velocity="c",
                               wavefield="orbital plane, (2,2) mode, illustrative far field"),
                    n_body_frames=int(n_frames), n_wave_frames=int(n_wave_frames),
                    near_zone_mask_km=near_km, wave_extent_km=L, meta={k: v for k, v in meta.items()})
    with open(os.path.join(outdir, "paraview_manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2, default=float)
    return written
