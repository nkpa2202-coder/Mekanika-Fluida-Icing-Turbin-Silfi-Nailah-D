"""Simulasi dan Analisis Pengaruh Ketebalan Icing terhadap Distribusi Tekanan dan Karakteristik Aerodinamika Airfoil NACA 0012 Berbasis Virtual Pressure Sensors

Alur: geometri NACA0012 tertutup (clean/iced) -> Hess-Smith source panel + satu
sirkulasi global + kondisi Kutta -> Cp -> Thwaites -> virtual pressure taps
(atas+bawah) -> deteksi Monte Carlo (sweep tebal es, noise, AoA, U).

FITUR UTAMA IMPLEMENTASI
1. Solver ditulis ulang dengan satu konvensi tunggal (normal luar, panel CCW).
   Suku loncatan self-panel (source: +1/2 normal; vortex: +1/2 tangensial)
   dipakai SAMA di syarat tak-tembus, kondisi Kutta, dan kecepatan permukaan.
   Konvensi loncatan dijaga konsisten pada seluruh tahapan perhitungan.
2. Grid cosine + trailing edge tertutup (koefisien 0.1036), panel tidak berulang.
3. Validasi otomatis: Cl dari Cp vs Cl dari sirkulasi vs teori, Cd d'Alembert ~ 0,
   Cl(0 deg) ~ 0 -> hasil PASS/FAIL tertulis di validation_solver.csv.
4. Studi konvergensi jumlah panel (convergence_study.csv).
5. Sweep tebal es 0 - 5 mm termasuk rentang kecil (kurva deteksi tidak jenuh),
   kontrol 0 mm, ambang dikalibrasi dari 20.000 sampel noise, false alarm
   empiris dari sampel independen, interval kepercayaan Wilson untuk Pd.
6. Tebal es minimum terdeteksi (Pd >= 0.95) per AoA dan per level noise.
7. Indikator separasi Thwaites hanya dilaporkan SESUDAH puncak Ue (lokasi pertama),
   bukan jumlah titik lambda <= -0.09 yang menyesatkan.
8. Opsi noise konstan dalam Pa (NOISE_MODE="pressure") agar kecepatan U berpengaruh.
9. Opsi geometri es eksternal (ICED_UPPER_CSV) untuk bentuk es dari LEWICE/eksperimen.

BATASAN (wajib dicantumkan di paper)
- Panel method = aliran potensial inviscid 2D. Tidak ada viskositas, transisi,
  separasi nyata, roughness, runback, atau pertumbuhan es. Cp tidak bergantung U.
- Bump Gaussian = idealisasi geometri, bukan bentuk es hasil pengukuran.
- Thwaites = indikator lapisan batas laminar mulai dari leading edge (bukan dari
  titik stagnasi), bukan prediksi separasi untuk airfoil beres.
- Sensor dan noise sintetis. Validasi akhir butuh CFD viscous / terowongan angin.

Dependensi: numpy, pandas, matplotlib (openpyxl opsional untuk file .xlsx).
Jalankan: python simulasi-icing-airfoil-python.py [--quick]
"""
from __future__ import annotations
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

# ============================= KONFIGURASI =============================
OUT = Path("results")
FIG = OUT / "figures"

RHO, MU, P_INF, CHORD = 1.225, 1.81e-5, 101325.0, 0.30
NU = MU / RHO
T_OVER_C = 0.12
AOA_LIST = [4.0, 9.0, 13.0]
U_LIST = [8.0, 10.0, 12.0]
U_REF = 10.0                                   # untuk tabel tekanan (Pa) dan sweep noise
AOA_REF = 9.0
ICE_MM_LIST = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 3.0, 5.0]
ICE_BL_MM = 3.0                                # tebal es untuk analisis boundary layer
ICE_POSITION, ICE_WIDTH = 0.05, 0.025          # x/c dan lebar Gaussian
ICED_UPPER_CSV = None                          # contoh: "iced_geometry.csv" (kolom x_over_c,y_over_c)

N_SURFACE_POINTS = 480                         # titik per sisi -> 2N-2 panel (lihat convergence_study.csv)
CONVERGENCE_N = [60, 120, 240, 480, 960]
N_SENSORS_PER_SIDE = 8
SENSOR_X = np.linspace(0.025, 0.95, N_SENSORS_PER_SIDE)
NOISE_MODE = "cp"                              # "cp": sigma Cp tetap | "pressure": sigma tetap dalam Pa
SENSOR_NOISE_CP = 0.005
SENSOR_NOISE_PA = 0.3                          # dipakai jika NOISE_MODE == "pressure"
NOISE_SWEEP_CP = [0.002, 0.005, 0.01, 0.02]
N_MC = 2000
N_NOISE_CAL = 20000
FALSE_ALARM_QUANTILE = 0.99
DETECT_TARGET = 0.95
RANDOM_SEED = 42

if "--quick" in sys.argv:                      # uji cepat
    N_SURFACE_POINTS, CONVERGENCE_N = 120, [60, 120, 240]
    N_MC, N_NOISE_CAL = 500, 5000


# ============================= GEOMETRI ================================
def naca0012_half_thickness(x):
    x = np.clip(np.asarray(x, float), 0.0, 1.0)
    return 5 * T_OVER_C * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2
                           + 0.2843 * x**3 - 0.1036 * x**4)   # 0.1036 -> TE tertutup


def load_iced_upper(path):
    df = pd.read_csv(path)
    cols = {str(c).strip().lower(): c for c in df.columns}
    xc = next((cols[k] for k in ("x_over_c", "x/c", "x") if k in cols), None)
    yc = next((cols[k] for k in ("y_over_c", "y/c", "y") if k in cols), None)
    if xc is None or yc is None:
        raise ValueError("CSV es harus punya kolom x_over_c dan y_over_c.")
    d = df[[xc, yc]].apply(pd.to_numeric, errors="coerce").dropna()
    d.columns = ["x", "y"]
    d = d.sort_values("x").drop_duplicates("x")
    if len(d) < 10 or d.x.min() < -0.01 or d.x.max() > 1.01:
        raise ValueError("Geometri es: minimal 10 titik dengan x/c dalam 0..1.")
    return d


def build_contour(n_surf, ice_mm=0.0, external=None):
    """Kontur CCW tertutup: sisi atas TE->LE, sisi bawah LE->TE (tanpa titik ganda)."""
    xc = 0.5 * (1 - np.cos(np.linspace(0, np.pi, n_surf)))
    yt = naca0012_half_thickness(xc)
    if external is not None:
        yu = np.interp(xc, external.x, external.y)
        yu[0], yu[-1] = yt[0], yt[-1]
    else:
        yu = yt + (ice_mm / 1000.0 / CHORD) * np.exp(-((xc - ICE_POSITION) / ICE_WIDTH) ** 2)
    upper = np.column_stack([xc[::-1], yu[::-1]])
    lower = np.column_stack([xc[1:-1], -yt[1:-1]])
    pts = np.vstack([upper, lower])
    return pts, xc, yt, yu, n_surf - 1


# ============================= PANEL METHOD ============================
def solve_geometry(pts, n_upper):
    """Hess-Smith. Koordinat dalam x/c (chord = 1). Dua RHS (U=(1,0) dan (0,1))
    -> Cp untuk AoA berapa pun lewat superposisi."""
    p1, p2 = pts, np.roll(pts, -1, axis=0)
    d = p2 - p1
    L = np.hypot(d[:, 0], d[:, 1])
    if np.any(L < 1e-10):
        raise ValueError("Panel dengan panjang hampir nol.")
    t = d / L[:, None]
    nrm = np.column_stack([t[:, 1], -t[:, 0]])          # normal luar (kontur CCW)
    c = 0.5 * (p1 + p2)
    n = len(L)
    rel = c[:, None, :] - p1[None, :, :]
    xl = np.einsum("ijk,jk->ij", rel, t)
    yl = np.einsum("ijk,jk->ij", rel, nrm)
    r1sq = np.maximum(xl**2 + yl**2, 1e-24)
    r2sq = np.maximum((xl - L[None, :]) ** 2 + yl**2, 1e-24)
    ul = 0.25 / np.pi * np.log(r1sq / r2sq)             # komponen sepanjang panel
    vl = (np.arctan2(yl, xl - L[None, :]) - np.arctan2(yl, xl)) / (2 * np.pi)
    idx = np.arange(n)
    ul[idx, idx], vl[idx, idx] = 0.0, 0.5               # limit sisi luar: +1/2 normal
    Vs = ul[:, :, None] * t[None] + vl[:, :, None] * nrm[None]
    Vv = np.stack([-Vs[:, :, 1], Vs[:, :, 0]], axis=2)  # vortex = rotasi +90 deg (self: +1/2 t)
    Ns = np.einsum("ijk,ik->ij", Vs, nrm)
    Nv = np.einsum("ijk,ik->i", Vv, nrm)
    Ts = np.einsum("ijk,ik->ij", Vs, t)
    Tv = np.einsum("ijk,ik->i", Vv, t)
    A = np.zeros((n + 1, n + 1))
    A[:n, :n], A[:n, n] = Ns, Nv
    A[n, :n], A[n, n] = Ts[0] + Ts[-1], Tv[0] + Tv[-1]  # Kutta: vt panel TE atas + bawah = 0
    E = np.array([[1.0, 0.0], [0.0, 1.0]])
    rhs = np.zeros((n + 1, 2))
    for k in range(2):
        rhs[:n, k] = -(nrm @ E[k])
        rhs[n, k] = -(E[k] @ (t[0] + t[-1]))
    try:
        sol = np.linalg.solve(A, rhs)
    except np.linalg.LinAlgError:
        sol = np.linalg.lstsq(A, rhs, rcond=1e-12)[0]
    sigma, gamma = sol[:n], sol[n]
    vt = np.stack([t @ E[k] + Ts @ sigma[:, k] + Tv * gamma[k] for k in range(2)], axis=1)
    resid = max(np.max(np.abs(Ns @ sigma[:, k] + Nv * gamma[k] + nrm @ E[k])) for k in range(2))
    return {"c": c, "L": L, "t": t, "n": nrm, "vt": vt, "gamma": gamma,
            "perimeter": float(L.sum()), "n_upper": n_upper, "n_panel": n, "resid": float(resid)}


def cp_at(sol, aoa_deg):
    a = np.deg2rad(aoa_deg)
    vt = sol["vt"][:, 0] * np.cos(a) + sol["vt"][:, 1] * np.sin(a)    # per satuan U
    gamma = sol["gamma"][0] * np.cos(a) + sol["gamma"][1] * np.sin(a)
    return 1.0 - vt**2, vt, float(gamma)


def forces(sol, cp, aoa_deg):
    a = np.deg2rad(aoa_deg)
    fx, fy = (-(cp * sol["L"])[:, None] * sol["n"]).sum(axis=0)
    return fy * np.cos(a) - fx * np.sin(a), fx * np.cos(a) + fy * np.sin(a)   # Cl, Cd


def surface_cp(sol, cp):
    nu, x = sol["n_upper"], sol["c"][:, 0]
    return x[:nu][::-1], cp[:nu][::-1], x[nu:], cp[nu:]              # x/c naik


def sensor_vector(sol, cp):
    xu, cu, xl, cl = surface_cp(sol, cp)
    return np.concatenate([np.interp(SENSOR_X, xu, cu), np.interp(SENSOR_X, xl, cl)])


# ============================= BOUNDARY LAYER ==========================
def thwaites(s_m, ue, nu):
    integ = np.concatenate([[0.0], np.cumsum(0.5 * (ue[1:]**5 + ue[:-1]**5) * np.diff(s_m))])
    theta2 = 0.45 * nu * integ / ue**6
    lam = theta2 / nu * np.gradient(ue, s_m)
    return np.sqrt(np.maximum(theta2, 0.0)), lam


def upper_boundary_layer(sol, vt, u_inf):
    nu_ = sol["n_upper"]
    L = sol["L"][:nu_][::-1]
    x = sol["c"][:nu_, 0][::-1]
    s = (np.cumsum(L) - 0.5 * L) * CHORD                              # panjang busur dari LE (m)
    ue = np.maximum(np.abs(vt[:nu_][::-1]) * u_inf, 0.02 * u_inf)
    theta, lam = thwaites(s, ue, NU)
    ipk = int(np.argmax(ue))
    hit = np.where(lam[ipk:] <= -0.09)[0]
    x_sep = float(x[ipk + hit[0]]) if hit.size else np.nan            # lokasi pertama setelah puncak Ue
    df = pd.DataFrame({"x_over_c": x, "s_m": s, "Ue_ms": ue, "theta_m": theta,
                       "lambda_thwaites": lam, "lambda_le_minus0p09": lam <= -0.09})
    return df, x_sep


# ============================= DETEKSI =================================
def rms_diff(a, b):
    return np.sqrt(np.mean((a - b) ** 2, axis=-1))


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    ctr = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(max(ctr - half, 0.0)), float(min(ctr + half, 1.0))


_thr_cache: dict = {}


def calibrate_threshold(k_sensors, sigma, rng):
    key = (k_sensors, round(float(sigma), 12))
    if key not in _thr_cache:
        a = rng.normal(0, sigma, (N_NOISE_CAL, k_sensors))
        b = rng.normal(0, sigma, (N_NOISE_CAL, k_sensors))
        _thr_cache[key] = float(np.quantile(rms_diff(a, b), FALSE_ALARM_QUANTILE))
    return _thr_cache[key]


def mc_detection(v_clean, v_ice, sigma, rng):
    k = len(v_clean)
    thr = calibrate_threshold(k, sigma, rng)
    noise = lambda: rng.normal(0, sigma, (N_MC, k))
    far = float(np.mean(rms_diff(v_clean + noise(), v_clean + noise()) > thr))   # sampel independen
    hits = int(np.sum(rms_diff(v_clean + noise(), v_ice + noise()) > thr))
    lo, hi = wilson(hits, N_MC)
    return {"threshold_rms": thr, "false_alarm_empirical": far, "detection_probability": hits / N_MC,
            "pd_ci95_low": lo, "pd_ci95_high": hi}


def sigma_for(u_inf):
    return SENSOR_NOISE_CP if NOISE_MODE == "cp" else SENSOR_NOISE_PA / (0.5 * RHO * u_inf**2)


def min_detectable(df):
    """df: kolom ice_mm, detection_probability (urut naik). Mengembalikan (terkecil teruji, interpolasi)."""
    d = df[df.ice_mm > 0].sort_values("ice_mm")
    ok = d[d.detection_probability >= DETECT_TARGET]
    if ok.empty:
        return np.nan, np.nan
    first = ok.iloc[0]
    prev = d[d.ice_mm < first.ice_mm]
    if prev.empty:
        return float(first.ice_mm), float(first.ice_mm)
    p = prev.iloc[-1]
    f = (DETECT_TARGET - p.detection_probability) / max(first.detection_probability - p.detection_probability, 1e-12)
    return float(first.ice_mm), float(p.ice_mm + f * (first.ice_mm - p.ice_mm))


# ============================= VALIDASI & KONVERGENSI ==================
def validate_solver():
    pts, _, _, _, nu = build_contour(N_SURFACE_POINTS, 0.0)
    sol = solve_geometry(pts, nu)
    rows = []
    for a in [0.0, 2.0, 4.0, 9.0, 13.0]:
        cp, _, g = cp_at(sol, a)
        cl, cd = forces(sol, cp, a)
        cl_g = 2.0 * abs(g) * sol["perimeter"]
        cl_th = 2 * np.pi * (1 + 0.77 * T_OVER_C) * np.deg2rad(a)
        if a == 0.0:
            ok = abs(cl) < 2e-3 and abs(cd) < 2e-3
        else:
            ok = (abs(cl - cl_g) / cl_g < 0.03 and abs(cd) < 0.02
                  and abs(cl - cl_th) / cl_th < 0.10 and cp.max() > 0.97)
        rows.append({"aoa_deg": a, "Cl_from_Cp": cl, "Cl_from_circulation": cl_g,
                     "Cl_thin_airfoil_approx": cl_th, "Cd_dAlembert": cd, "Cp_max": cp.max(),
                     "Cp_min": cp.min(), "no_penetration_resid": sol["resid"],
                     "n_panel": sol["n_panel"], "PASS": bool(ok)})
    return pd.DataFrame(rows)


def convergence_study():
    rows = []
    for n in CONVERGENCE_N:
        pts, *_ , nu = build_contour(n, 0.0)
        s0 = solve_geometry(pts, nu)
        cp0, _, g0 = cp_at(s0, AOA_REF)
        v0 = sensor_vector(s0, cp0)
        cl, cd = forces(s0, cp0, AOA_REF)
        row = {"n_surface_points": n, "n_panel": s0["n_panel"], "Cl_from_Cp": cl,
               "Cl_from_circulation": 2 * abs(g0) * s0["perimeter"], "Cd_dAlembert": cd,
               "Cp_min_upper": float(surface_cp(s0, cp0)[1].min())}
        for mm in (0.5, 1.0, 3.0):
            p1, *_ , nu1 = build_contour(n, mm)
            s1 = solve_geometry(p1, nu1)
            row[f"rms_dCp_{mm:g}mm"] = float(rms_diff(sensor_vector(s1, cp_at(s1, AOA_REF)[0]), v0))
        rows.append(row)
    df = pd.DataFrame(rows)
    for col in [c for c in df.columns if c.startswith(("Cl_from", "rms_dCp"))]:
        df[col + "_rel_change_vs_finest_%"] = 100 * (df[col] - df[col].iloc[-1]) / df[col].iloc[-1]
    return df


# ============================= UTILITAS PLOT ===========================
def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=220)


# ============================= EKSEKUSI ================================
def main():
    OUT.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    rng = np.random.default_rng(RANDOM_SEED)

    print("== Validasi solver ==")
    val = validate_solver()
    print(val[["aoa_deg", "Cl_from_Cp", "Cl_from_circulation", "Cl_thin_airfoil_approx",
               "Cd_dAlembert", "PASS"]].round(4).to_string(index=False))
    val.to_csv(OUT / "validation_solver.csv", index=False)
    if not val.PASS.all():
        print("PERINGATAN: validasi solver GAGAL; hasil deteksi tidak boleh dipakai.")

    print("== Studi konvergensi ==")
    conv = convergence_study()
    conv.to_csv(OUT / "convergence_study.csv", index=False)
    print(conv[["n_panel", "Cl_from_Cp", "Cp_min_upper", "rms_dCp_0.5mm", "rms_dCp_3mm"]].round(4).to_string(index=False))

    external = load_iced_upper(ICED_UPPER_CSV) if ICED_UPPER_CSV else None
    cases = [{"label": f"{mm:g}mm", "ice_mm": mm, "ext": None} for mm in ICE_MM_LIST]
    if external is not None:
        cases.append({"label": "external", "ice_mm": np.nan, "ext": external})

    sols, geom = {}, {}
    for cs in cases:
        pts, xc, yt, yu, nu = build_contour(N_SURFACE_POINTS, cs["ice_mm"] if cs["ext"] is None else 0.0, cs["ext"])
        sols[cs["label"]] = solve_geometry(pts, nu)
        geom[cs["label"]] = (pts, xc, yt, yu)
    clean = sols["0mm"]

    pressure_rows, bl_rows, sensor_rows, det_rows, sweep_rows, diag_rows = [], [], [], [], [], []
    for aoa in AOA_LIST:
        cp_c, vt_c, g_c = cp_at(clean, aoa)
        v_clean = sensor_vector(clean, cp_c)
        cl_c, cd_c = forces(clean, cp_c, aoa)
        for cs in cases:
            lab, mm = cs["label"], cs["ice_mm"]
            sol = sols[lab]
            cp_i, vt_i, g_i = cp_at(sol, aoa)
            v_ice = sensor_vector(sol, cp_i)
            cl_i, cd_i = forces(sol, cp_i, aoa)
            rms_ref = float(rms_diff(v_ice, v_clean))
            diag_rows.append({"aoa_deg": aoa, "ice": lab, "ice_mm": mm, "n_panel": sol["n_panel"],
                              "Cl_clean": cl_c, "Cl_iced": cl_i, "delta_Cl": cl_i - cl_c,
                              "Cd_clean_dAlembert": cd_c, "Cd_iced_dAlembert": cd_i,
                              "no_penetration_resid": sol["resid"], "rms_dCp_sensors_noise_free": rms_ref})
            # tabel Cp (tidak bergantung U) + tekanan pada U_REF
            qref = 0.5 * RHO * U_REF**2
            for side, (xa, ca, xb, cb) in (("upper", surface_cp(sol, cp_i)[:2] + surface_cp(clean, cp_c)[:2]),
                                           ("lower", surface_cp(sol, cp_i)[2:] + surface_cp(clean, cp_c)[2:])):
                cc = np.interp(xa, xb, cb)
                pressure_rows.append(pd.DataFrame({
                    "aoa_deg": aoa, "ice": lab, "ice_mm": mm, "surface": side, "x_over_c": xa,
                    "Cp_clean": cc, "Cp_iced": ca, "delta_Cp": ca - cc,
                    f"p_clean_Pa_U{U_REF:g}": P_INF + cc * qref, f"p_iced_Pa_U{U_REF:g}": P_INF + ca * qref}))
            # deteksi per kecepatan
            for u in U_LIST:
                sg = sigma_for(u)
                det = mc_detection(v_clean, v_ice, sg, rng)
                det_rows.append({"case_id": f"AOA{aoa:g}_U{u:g}_ICE{lab}", "aoa_deg": aoa, "U_inf_ms": u,
                                 "Re_chord": RHO * u * CHORD / MU, "ice": lab, "ice_mm": mm,
                                 "sigma_Cp": sg, "rms_dCp_noise_free": rms_ref,
                                 "snr_rms_over_threshold": rms_ref / det["threshold_rms"], **det,
                                 "status_noise_free": "ANOMALY" if rms_ref > det["threshold_rms"] else "NORMAL"})
            # sweep noise pada U_REF
            for sg in NOISE_SWEEP_CP:
                det = mc_detection(v_clean, v_ice, sg, rng)
                sweep_rows.append({"aoa_deg": aoa, "ice": lab, "ice_mm": mm, "sigma_Cp": sg,
                                   "rms_dCp_noise_free": rms_ref, **det})
            # contoh pembacaan sensor (satu realisasi) untuk es ICE_BL_MM
            if mm == ICE_BL_MM:
                sg = sigma_for(U_REF)
                ma, mb = v_clean + rng.normal(0, sg, v_clean.size), v_ice + rng.normal(0, sg, v_ice.size)
                for k in range(v_clean.size):
                    sensor_rows.append({"aoa_deg": aoa, "ice_mm": mm, "sensor_id": k + 1,
                                        "surface": "upper" if k < N_SENSORS_PER_SIDE else "lower",
                                        "x_over_c": SENSOR_X[k % N_SENSORS_PER_SIDE],
                                        "Cp_clean_true": v_clean[k], "Cp_iced_true": v_ice[k],
                                        "Cp_clean_measured": ma[k], "Cp_iced_measured": mb[k],
                                        "delta_Cp_measured": mb[k] - ma[k], "sigma_Cp": sg})
                # boundary layer clean vs iced
                for u in U_LIST:
                    bc, xs_c = upper_boundary_layer(clean, vt_c, u)
                    bi, xs_i = upper_boundary_layer(sol, vt_i, u)
                    for tag, b in (("clean", bc), ("iced", bi)):
                        b = b.copy()
                        b.insert(0, "condition", tag)
                        b.insert(0, "U_inf_ms", u)
                        b.insert(0, "aoa_deg", aoa)
                        bl_rows.append(b)
                    diag_rows[-1].update({f"x_sep_laminar_clean_U{u:g}": xs_c, f"x_sep_laminar_iced_U{u:g}": xs_i})

    pressure = pd.concat(pressure_rows, ignore_index=True)
    boundary = pd.concat(bl_rows, ignore_index=True)
    sensors, detect = pd.DataFrame(sensor_rows), pd.DataFrame(det_rows)
    sweep, diag = pd.DataFrame(sweep_rows), pd.DataFrame(diag_rows)

    mdi = []
    for (aoa, sg), g in sweep[sweep.ice != "external"].groupby(["aoa_deg", "sigma_Cp"]):
        lo, interp = min_detectable(g)
        mdi.append({"aoa_deg": aoa, "sigma_Cp": sg, "target_Pd": DETECT_TARGET,
                    "min_tested_ice_mm": lo, "min_ice_mm_interpolated": interp})
    mdi = pd.DataFrame(mdi)

    geometry = pd.DataFrame({"x_over_c": geom["0mm"][1], "y_clean_upper": geom["0mm"][2]})
    for lab, (_, _, _, yu) in geom.items():
        if lab != "0mm":
            geometry[f"y_iced_upper_{lab}"] = yu
    params = {"model": "Hess-Smith 2D inviscid panel (konvensi tunggal, validasi otomatis) + Thwaites + virtual taps",
              "n_surface_points": N_SURFACE_POINTS, "n_panel": clean["n_panel"], "rho": RHO, "mu": MU,
              "chord_m": CHORD, "aoa_list": AOA_LIST, "u_list": U_LIST, "ice_mm_list": ICE_MM_LIST,
              "ice_position_xc": ICE_POSITION, "ice_width_xc": ICE_WIDTH, "noise_mode": NOISE_MODE,
              "sensor_noise_cp": SENSOR_NOISE_CP, "sensor_noise_pa": SENSOR_NOISE_PA,
              "noise_sweep_cp": NOISE_SWEEP_CP, "sensors_total": 2 * N_SENSORS_PER_SIDE, "mc_trials": N_MC,
              "noise_calibration_samples": N_NOISE_CAL, "false_alarm_quantile": FALSE_ALARM_QUANTILE,
              "detect_target_pd": DETECT_TARGET, "seed": RANDOM_SEED,
              "solver_validation_all_pass": bool(val.PASS.all()),
              "note_Cp_independent_of_U": "Aliran potensial: Cp tidak bergantung U; U hanya masuk di Pa, Re, Thwaites.",
              "limitations": ["Inviscid 2D; tanpa viskositas, transisi, separasi nyata, roughness.",
                              "Bentuk es idealisasi Gaussian kecuali ICED_UPPER_CSV diberikan.",
                              "Thwaites laminar mulai dari LE; indikator saja.",
                              "Sensor dan noise sintetis; butuh validasi CFD/eksperimen."]}

    tables = {"geometry": geometry, "pressure_distribution": pressure, "boundary_layer": boundary,
              "virtual_sensors": sensors, "detection_summary": detect, "detection_noise_sweep": sweep,
              "minimum_detectable_ice": mdi, "case_diagnostics": diag,
              "validation_solver": val, "convergence_study": conv}
    for name, df in tables.items():
        df.to_csv(OUT / f"{name}.csv", index=False)
    (OUT / "simulation_manifest.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    try:
        with pd.ExcelWriter(OUT / "hasil_simulasi.xlsx", engine="openpyxl") as w:
            for name, df in tables.items():
                if name in ("pressure_distribution", "boundary_layer"):
                    df = df[df.aoa_deg == AOA_REF] if "aoa_deg" in df else df     # batasi ukuran sheet
                df.to_excel(w, sheet_name=name[:31], index=False)
            pd.DataFrame({"parameter": list(params), "value": [json.dumps(v) if isinstance(v, (list, dict)) else v
                                                                for v in params.values()]}).to_excel(
                w, sheet_name="parameters", index=False)
    except Exception as exc:
        print(f"Peringatan: Excel tidak dibuat ({exc}); CSV tetap tersedia.")

    # ------------------------------ GRAFIK ------------------------------
    p0, p3 = geom["0mm"][0], geom.get("3mm", geom["0mm"])[0]
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, lim in zip(axs, (None, (0, 0.2))):
        ax.plot(p0[:, 0], p0[:, 1], label="Clean NACA0012")
        ax.plot(p3[:, 0], p3[:, 1], "--", label="Iced 3 mm (idealisasi)")
        ax.set_xlabel("x/c"); ax.set_ylabel("y/c"); ax.grid(True); ax.legend(fontsize=8)
        if lim:
            ax.set_xlim(*lim); ax.set_ylim(-0.02, 0.1); ax.set_title("Zoom leading edge")
        else:
            ax.axis("equal"); ax.set_title("Geometri tertutup")
    save(fig, "01_geometry.png")

    s3 = sols.get("3mm", clean)
    cp_c, _, _ = cp_at(clean, AOA_REF)
    cp_i, _, _ = cp_at(s3, AOA_REF)
    xu, cu, xl, cl_ = surface_cp(clean, cp_c)
    xu2, cu2, xl2, cl2 = surface_cp(s3, cp_i)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(xu, cu, label="Clean atas"); ax.plot(xu2, cu2, "--", label="Iced 3 mm atas")
    ax.plot(xl, cl_, label="Clean bawah"); ax.plot(xl2, cl2, "--", label="Iced 3 mm bawah")
    ax.invert_yaxis(); ax.set_xlabel("x/c"); ax.set_ylabel("Cp"); ax.grid(True); ax.legend(fontsize=8)
    ax.set_title(f"Cp panel method, AoA {AOA_REF:g} deg")
    save(fig, "02_Cp.png")

    prim = sweep[(sweep.sigma_Cp == SENSOR_NOISE_CP) & (sweep.ice != "external")]
    for col, ylab, fname in (("detection_probability", "Probabilitas deteksi Pd", "03_Pd_vs_ice.png"),
                             ("rms_dCp_noise_free", "RMS dCp sensor (tanpa noise)", "04_rms_vs_ice.png")):
        fig, ax = plt.subplots(figsize=(8, 5))
        for aoa, g in prim.groupby("aoa_deg"):
            g = g[g.ice_mm > 0].sort_values("ice_mm")
            ax.semilogx(g.ice_mm, g[col], "o-", label=f"AoA {aoa:g}")
            if col == "detection_probability":
                ax.fill_between(g.ice_mm, g.pd_ci95_low, g.pd_ci95_high, alpha=0.15)
        if col == "detection_probability":
            ax.axhline(DETECT_TARGET, color="k", ls="--", lw=1)
        else:
            ax.set_yscale("log"); ax.axhline(prim.threshold_rms.iloc[0], color="k", ls="--", label="threshold")
        ax.set_xlabel("Tebal es (mm)"); ax.set_ylabel(ylab); ax.grid(True, which="both"); ax.legend()
        save(fig, fname)

    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    axs[0].semilogx(conv.n_panel, conv.Cl_from_Cp, "o-", label="Cl dari Cp")
    axs[0].semilogx(conv.n_panel, conv.Cl_from_circulation, "s--", label="Cl dari sirkulasi")
    axs[0].set_xlabel("Jumlah panel"); axs[0].set_ylabel(f"Cl (AoA {AOA_REF:g})"); axs[0].grid(True); axs[0].legend()
    for mm in (0.5, 1.0, 3.0):
        axs[1].semilogx(conv.n_panel, conv[f"rms_dCp_{mm:g}mm"], "o-", label=f"es {mm:g} mm")
    axs[1].set_xlabel("Jumlah panel"); axs[1].set_ylabel("RMS dCp sensor"); axs[1].grid(True); axs[1].legend()
    save(fig, "05_convergence.png")

    if not sensors.empty:
        sub = sensors[sensors.aoa_deg == AOA_REF]
        fig, ax = plt.subplots(figsize=(9, 5))
        for surf, mk in (("upper", "o"), ("lower", "s")):
            g = sub[sub.surface == surf]
            ax.plot(g.x_over_c, g.Cp_clean_measured, mk + "-", label=f"Clean {surf}")
            ax.plot(g.x_over_c, g.Cp_iced_measured, mk + "--", label=f"Iced {surf}")
        ax.invert_yaxis(); ax.set_xlabel("x/c tap"); ax.set_ylabel("Cp terukur"); ax.grid(True); ax.legend(fontsize=8)
        ax.set_title("Virtual pressure taps (satu realisasi noise)")
        save(fig, "06_virtual_taps.png")

    bsub = boundary[(boundary.aoa_deg == AOA_REF) & (boundary.U_inf_ms == U_REF)]
    fig, ax = plt.subplots(figsize=(8, 5))
    for cond, g in bsub.groupby("condition"):
        ax.plot(g.x_over_c, g.theta_m * 1000, label=cond)
    ax.set_xlabel("x/c"); ax.set_ylabel("theta (mm)"); ax.grid(True); ax.legend()
    ax.set_title("Thwaites momentum thickness (indikator laminar)")
    save(fig, "07_thwaites_theta.png")

    # ------------------------------ RINGKASAN ---------------------------
    print("\n== Deteksi (U = %g m/s, sigma_Cp = %g) ==" % (U_REF, sigma_for(U_REF)))
    show = detect[(detect.U_inf_ms == U_REF) & (detect.ice != "external")]
    print(show.pivot_table(index="ice_mm", columns="aoa_deg", values="detection_probability").round(3).to_string())
    print("\n== Tebal es minimum terdeteksi (Pd >= %.2f), interpolasi, mm ==" % DETECT_TARGET)
    print(mdi.pivot_table(index="sigma_Cp", columns="aoa_deg", values="min_ice_mm_interpolated").round(3).to_string())
    print("\nHasil tersimpan di:", OUT.resolve())
    plt.show()


if __name__ == "__main__":
    main()
