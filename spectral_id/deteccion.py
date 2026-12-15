from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import find_peaks, peak_widths, savgol_filter

from spectral_id.datos import (SPECTROMETERS, OFFSET_DESCARGA_MS, SpecData, get_dump_text, parse_dump,
                               load_spec, timing_table)
from spectral_id.datos import ADC_CEILING

from .parametros import DET


@dataclass
class DetParams:
    baseline_window_px: int = DET["baseline_window_px"]
    k_height: float = DET["k_height"]
    k_prominence: float = DET["k_prominence"]
    min_distance_px: int = DET["min_distance_px"]
    shoulders: bool = DET["shoulders"]
    k_shoulder: float = DET["k_shoulder"]
    shoulder_excl_px: int = DET["shoulder_excl_px"]
    sat_level: float = DET["sat_level"]
    centro: str = DET["centro"]
    cabezas: bool = DET["cabezas"]
    snr_cabezas: float = DET["snr_cabezas"]
    max_cabezas: int = DET["max_cabezas"]
    dbic_cabeza: float = DET["dbic_cabeza"]
    ancho_min_rel: float = DET["ancho_min_rel"]
    ancho_max_rel: float = DET["ancho_max_rel"]
    suma_frames: bool = DET["suma_frames"]
    chi_red_max_cabezas: float = DET["chi_red_max_cabezas"]
    frac_min_cabeza: float = DET["frac_min_cabeza"]
    error_forma: float = DET["error_forma"]
    rel_min_linea_2px: float = float("nan")
    ruido_factor: float = 1.0
    esp_modelo: str = ""


def robust_sigma(x) -> float:
    a = np.asarray(x, dtype=float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return 1.0
    s = 1.4826 * np.median(np.abs(a - np.median(a)))
    return float(s) if s > 1e-12 else float(np.std(a) or 1.0)


def baseline(y: np.ndarray, p: DetParams) -> np.ndarray:
    w = max(5, int(p.baseline_window_px) | 1)
    b = median_filter(y, size=w, mode="nearest")
    return uniform_filter1d(b, max(3, w // 4), mode="nearest")


def local_sigma(r: np.ndarray, window_px: int, factor: float = 1.0) -> np.ndarray:
    d = np.diff(r)
    ad = np.abs(d - np.median(d))
    w = max(5, int(window_px) | 1)
    s = 1.4826 * median_filter(ad, size=w, mode="reflect") / np.sqrt(2.0)
    s = np.r_[s, s[-1]]
    g = robust_sigma(d) / np.sqrt(2.0)
    return factor * np.maximum(uniform_filter1d(s, max(3, w // 4), mode="reflect"), 0.5 * g)


from .parametros import (
    SNR_MIN_FORMA, ESP_RELOJ_PLASMA, SOLAPE_PLASMA, ANCHO_IMPULSO_REL, VENTANA_FINAL_MS, REL_MIN_LINEA_2PX, PD_MIN_MS, PD_RECORTE_MS, ANCHO_EXTRA, RUIDO_FACTOR)


def classify_shape(izq: float, der: float, der2: float, fwhm_px: float, snr: float, saturado: bool,
                   tipo: str, ancho_inst_px: float = float("nan"), rel_min_linea_2px: float = float("nan")) -> str:
    if tipo == "hombro":
        return "hombro"
    if saturado:
        return "saturado"
    if not all(np.isfinite(v) for v in (izq, der, der2, fwhm_px)) or snr < SNR_MIN_FORMA:
        return "ambiguo"
    tol = 0.05 + 2.0 / snr
    if abs(izq) < tol and der < 0.3 + 2.0 / snr and der2 < tol and fwhm_px < 1.7:
        return "impulso"
    if der < tol + 0.1 and izq > 0.3 and der2 < tol and fwhm_px < 2.0:
        if np.isfinite(rel_min_linea_2px) and np.isfinite(ancho_inst_px) and ancho_inst_px > 0 \
                and fwhm_px / ancho_inst_px >= rel_min_linea_2px:
            return "ambiguo"
        return "impulso"
    if izq > tol and der > tol and fwhm_px >= 1.7:
        return "línea"
    return "ambiguo"


def _g4(x, a, m, s, b):
    return a * np.exp(-0.5 * ((x - m) / s) ** 2) + b


def _centro_gauss5(r: np.ndarray, px: int, px0: float, fwhm_px: float) -> Optional[float]:
    from scipy.optimize import curve_fit
    x = np.arange(px - 2, px + 3, dtype=float)
    s0 = (fwhm_px / 2.3548) if np.isfinite(fwhm_px) and fwhm_px > 0 else 0.9
    import warnings
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            q, _ = curve_fit(_g4, x, r[px - 2:px + 3], p0=[r[px], px0, min(max(s0, 0.5), 3.0), 0.0], maxfev=400)
    except Exception:
        return None
    if not (np.isfinite(q[1]) and abs(q[1] - px) <= 1.0 and 0.3 <= abs(q[2]) <= 5.0 and q[0] > 0):
        return None
    return float(q[1])


def _forma(x, c, ancho_px, w_rel, perfil=None):
    if perfil is None:
        s = ancho_px * w_rel / 2.3548
        return np.exp(-0.5 * ((x - c) / s) ** 2)
    o, v, fw = perfil
    esc = ancho_px / fw * w_rel
    return np.interp((x - c) / esc, o, v, left=0.0, right=0.0)


def _formas(x, centros, ancho_px, w_rel, perfil=None):
    d = x[:, None] - np.asarray(centros, dtype=float)[None, :]
    if perfil is None:
        s = ancho_px * w_rel / 2.3548
        return np.exp(-0.5 * (d / s) ** 2)
    o, v, fw = perfil
    esc = ancho_px / fw * w_rel
    return np.interp(d / esc, o, v, left=0.0, right=0.0)


def _modelo_cabezas(x, r, sig, centros, ancho_px, w_rel, perfil=None, errores: bool = True):
    from scipy.optimize import nnls
    G = _formas(x, centros, ancho_px, w_rel, perfil)
    xc = (x - x.mean()) / max(len(x), 1)
    M = np.column_stack([G, np.ones_like(x), -np.ones_like(x), xc, -xc]) / sig[:, None]
    a, _ = nnls(M, r / sig)
    chi = float(np.sum((r / sig - M @ a) ** 2))
    if not errores:
        return chi, a[:len(centros)], None
    Mg = np.column_stack([G, np.ones_like(x), xc]) / sig[:, None]
    try:
        cov = np.linalg.pinv(Mg.T @ Mg)
        e = np.sqrt(np.clip(np.diag(cov)[:len(centros)], 0, None))
    except Exception:
        e = np.full(len(centros), np.inf)
    return chi, a[:len(centros)], e


def _ajustar_cabezas(x, r, sig, centros0, ancho_px, p, perfil=None):
    from scipy.optimize import minimize
    n = len(centros0)
    lo, hi = float(x.min()), float(x.max())

    from scipy.optimize import nnls
    xc = (x - x.mean()) / max(len(x), 1)
    B = np.column_stack([np.ones_like(x), -np.ones_like(x), xc, -xc]) / sig[:, None]
    rs = r / sig

    def f(v):
        c = np.clip(v[:n], lo, hi)
        w = np.clip(v[n], p.ancho_min_rel, p.ancho_max_rel)
        M = np.concatenate([_formas(x, c, ancho_px, w, perfil) / sig[:, None], B], axis=1)
        a, _ = nnls(M, rs)
        return float(np.sum((rs - M @ a) ** 2))
    v0 = np.r_[centros0, 1.0]
    res = minimize(f, v0, method="Nelder-Mead", options=dict(xatol=0.02, fatol=0.05, maxiter=300 * (n + 1)))
    c = np.clip(res.x[:n], lo, hi); w = float(np.clip(res.x[n], p.ancho_min_rel, p.ancho_max_rel))
    chi, a, e = _modelo_cabezas(x, r, sig, c, ancho_px, w, perfil)
    return chi, c, w, a, e


def cabezas_por_ajuste(r: np.ndarray, sig_loc: np.ndarray, sat: np.ndarray, maximos: np.ndarray, otros_px,
                       ancho_px: np.ndarray, p: DetParams, impulsos=(), perfil_fn=None) -> List[Dict]:
    from scipy.optimize import nnls
    nuevas: List[Dict] = []
    sig_eff = np.sqrt(sig_loc ** 2 + (p.error_forma * np.maximum(r, 0)) ** 2)
    for q in impulsos:
        sig_eff[max(0, int(q) - 1):int(q) + 2] = 1e12
    fuertes = [int(px) for px in maximos if r[px] >= p.snr_cabezas * sig_loc[px] and not sat[max(0, px - 2):px + 3].any()]
    hechos = set()
    for px in fuertes:
        if px in hechos:
            continue
        W = float(ancho_px[px])
        a0, b0 = int(max(0, px - 2.5 * W - 1)), int(min(len(r) - 1, px + 2.5 * W + 1))
        for q in fuertes:
            if a0 - 2.5 * W <= q <= b0 + 2.5 * W:
                a0, b0 = int(max(0, min(a0, q - 2.5 * W - 1))), int(min(len(r) - 1, max(b0, q + 2.5 * W + 1)))
                hechos.add(q)
        if sat[a0:b0 + 1].any() or b0 - a0 < 6:
            continue
        x = np.arange(a0, b0 + 1, dtype=float)
        rr, ss = r[a0:b0 + 1], np.maximum(sig_eff[a0:b0 + 1], 1e-9)
        sdet = np.maximum(sig_loc[a0:b0 + 1], 1e-9)
        ini = sorted({float(q) for q in list(maximos) + list(otros_px) if a0 <= q <= b0})
        if not ini:
            continue
        perfil = perfil_fn(px) if perfil_fn is not None else None
        chi, c, w, amp, e = _ajustar_cabezas(x, rr, ss, np.array(ini), W, p, perfil)
        npar = lambda n: 2 * n + 1 + 2
        while len(c) < p.max_cabezas:
            G = np.column_stack([_forma(x, ci, W, w, perfil) for ci in c])
            xc = (x - x.mean()) / len(x)
            M = np.column_stack([G, np.ones_like(x), -np.ones_like(x), xc, -xc])
            aa, _ = nnls(M / ss[:, None], rr / ss)
            res_ = rr - M @ aa
            mf = np.array([np.sum(res_ * _forma(x, x0, W, w, perfil) / ss ** 2) for x0 in x])
            lejos = np.array([np.min(np.abs(c - x0)) >= 0.5 * W for x0 in x])
            if not lejos.any():
                break
            x_new = float(x[np.argmax(np.where(lejos, mf, -np.inf))])
            chi2, c2, w2, amp2, e2 = _ajustar_cabezas(x, rr, ss, np.r_[c, x_new], W, p, perfil)
            k = int(np.argmin(np.abs(c2 - x_new)))
            altura_ok = (amp2[k] >= p.k_height * float(np.interp(c2[k], x, sdet)) and amp2[k] >= 4 * e2[k]
                         and amp2[k] >= p.frac_min_cabeza * float(np.max(amp2)))
            separadas = np.min(np.abs(np.delete(c2, k) - c2[k])) >= 0.5 * W if len(c2) > 1 else True
            dbic = (chi + npar(len(c)) * np.log(len(x))) - (chi2 + npar(len(c2)) * np.log(len(x)))
            if dbic >= p.dbic_cabeza and altura_ok and separadas:
                chi, c, w, amp, e = chi2, c2, w2, amp2, e2
            else:
                break
        gl = len(x) - (2 * len(c) + 1 + 2)
        if gl < 3 or chi / gl > p.chi_red_max_cabezas:
            continue
        for ci, ai, ei in zip(c, amp, e):
            if np.min(np.abs(np.asarray(ini) - ci)) < 0.5 * W:
                continue
            if ai < p.k_height * float(np.interp(ci, x, sdet)) or ai < 4 * ei or ai < p.frac_min_cabeza * float(np.max(amp)):
                continue
            nuevas.append(dict(px=float(ci), amplitud=float(ai), err=float(ei), fwhm_px=float(W * w),
                               sig=float(np.interp(ci, x, sdet))))
    return nuevas


def detect_frame(y: np.ndarray, p: DetParams, ancho_px: Optional[np.ndarray] = None,
                 perfil_fn=None) -> Tuple[List[Dict], np.ndarray, float]:
    y = np.asarray(y, dtype=float)
    base = baseline(y, p)
    r = y - base
    sig_loc = local_sigma(r, p.baseline_window_px, p.ruido_factor)
    sigma = float(np.median(sig_loc))
    sat = y >= p.sat_level - 0.5

    pk, props = find_peaks(r, height=p.k_height * sig_loc, prominence=0.0,
                           distance=max(1, p.min_distance_px))
    keep = props["prominences"] >= p.k_prominence * sig_loc[pk]
    pk = pk[keep]
    props = {k: v[keep] for k, v in props.items()}
    rows: List[Dict] = []
    if pk.size:
        w = peak_widths(r, pk, rel_height=0.5)[0]
    for i, px in enumerate(pk):
        n_sat = 0
        if sat[px]:
            lo = px
            while lo > 0 and sat[lo - 1]:
                lo -= 1
            hi = px
            while hi < len(y) - 1 and sat[hi + 1]:
                hi += 1
            n_sat = hi - lo + 1
            px_sub = 0.5 * (lo + hi)
        elif 0 < px < len(y) - 1:
            a, b0, c = r[px - 1], r[px], r[px + 1]
            den = a - 2 * b0 + c
            px_sub = px + (float(np.clip(0.5 * (a - c) / den, -0.5, 0.5)) if den < 0 else 0.0)
            px_par = px_sub
            if p.centro == "gauss5" and 2 <= px < len(y) - 2:
                g5 = _centro_gauss5(r, px, px_par, float(w[i]))
                if g5 is not None:
                    px_sub = g5
        else:
            px_sub = float(px)
        if n_sat > 0 or not (0 < px < len(y) - 1):
            px_par = px_sub
        nb = [r[j] for j in (px - 1, px + 1) if 0 <= j < len(r)]
        amp = max(float(r[px]), 1e-9)
        izq = float(r[px - 1] / amp) if px > 0 else np.nan
        der = float(r[px + 1] / amp) if px < len(r) - 1 else np.nan
        der2 = float(r[px + 2] / amp) if px < len(r) - 2 else np.nan
        snr_px = float(r[px] / sig_loc[px])
        rows.append(dict(vecino_izq=izq, vecino_der=der,
            forma=classify_shape(izq, der, der2, float(w[i]), snr_px, n_sat > 0, "máximo",
                                 float(ancho_px[px]) if ancho_px is not None else np.nan, p.rel_min_linea_2px),
            tipo="máximo", pixel=int(px), pixel_sub=float(px_sub), pixel_sub_parabola=float(px_par),
            cuentas=float(y[px]), base=float(base[px]), amplitud=float(r[px]),
            snr=float(r[px] / sig_loc[px]), prominencia_sigma=float(props["prominences"][i] / sig_loc[px]),
            fwhm_px=float(w[i]), saturado=bool(n_sat > 0), n_px_sat=int(n_sat),
            ancho_1px=bool(all(v < 2.0 * sig_loc[px] for v in nb)),
            ruido_local=float(sig_loc[px]),
        ))

    if p.esp_modelo:
        from . import ancho_extra as _ae
        for rw in rows:
            if rw["forma"] == "impulso":
                d = _ae.impulso_o_linea(r, rw["pixel"], float(sig_loc[rw["pixel"]]), p.esp_modelo)
                if d.get("ok") and d["decision"] != "impulso":
                    rw["forma"] = "línea" if d["decision"] == "línea" else "ambiguo"

    if p.shoulders and len(y) >= 7:
        d2 = savgol_filter(r, window_length=5, polyorder=3, deriv=2)
        d2s = robust_sigma(d2)
        cand, _ = find_peaks(-d2, height=p.k_shoulder * d2s, distance=2)
        pk_set = np.asarray(pk)
        for px in cand:
            if sat[max(0, px - 2):px + 3].any():
                continue
            if pk_set.size and np.min(np.abs(pk_set - px)) <= p.shoulder_excl_px:
                continue
            if r[px] < p.k_height * sig_loc[px]:
                continue
            rows.append(dict(vecino_izq=np.nan, vecino_der=np.nan, forma="hombro",
                tipo="hombro", pixel=int(px), pixel_sub=float(px), pixel_sub_parabola=float(px),
                cuentas=float(y[px]), base=float(base[px]), amplitud=float(r[px]),
                snr=float(r[px] / sig_loc[px]), prominencia_sigma=np.nan, fwhm_px=np.nan,
                saturado=False, n_px_sat=0, ancho_1px=False, ruido_local=float(sig_loc[px]),
            ))
    if p.cabezas and ancho_px is not None and pk.size:
        otros = [rw["pixel_sub"] for rw in rows if rw["tipo"] == "hombro"]
        imp = [rw["pixel"] for rw in rows if rw["forma"] == "impulso"]
        no_imp = np.array([rw["pixel"] for rw in rows if rw["tipo"] == "máximo" and rw["forma"] != "impulso"], int)
        for h in cabezas_por_ajuste(r, sig_loc, sat, no_imp, otros, np.asarray(ancho_px, float), p, imp, perfil_fn):
            px = int(round(h["px"]))
            if not (0 <= px < len(y)):
                continue
            rows.append(dict(vecino_izq=np.nan, vecino_der=np.nan, forma="cabeza",
                tipo="cabeza", pixel=px, pixel_sub=float(h["px"]), pixel_sub_parabola=float(h["px"]),
                cuentas=float(y[px]), base=float(base[px]), amplitud=float(h["amplitud"]),
                snr=float(h["amplitud"] / h["sig"]), prominencia_sigma=np.nan, fwhm_px=float(h["fwhm_px"]),
                saturado=False, n_px_sat=0, ancho_1px=False, ruido_local=float(h["sig"]),
            ))
    rows.sort(key=lambda d: d["pixel_sub"])
    return rows, base, sigma


def peaks_for_spec(sd: SpecData, shot: int, p: DetParams, intervalo=None) -> pd.DataFrame:
    if sd.spectra is None:
        return pd.DataFrame()
    cal = sd.calib
    px_axis = np.arange(sd.spectra.shape[1], dtype=float)
    out = []
    from dataclasses import replace
    from . import datos as _datos
    if sd.spec == "Halpha":
        p = replace(p, ancho_max_rel=3.0)
    if sd.spec in RUIDO_FACTOR:
        p = replace(p, ruido_factor=RUIDO_FACTOR[sd.spec])
    if sd.spec in REL_MIN_LINEA_2PX:
        p = replace(p, rel_min_linea_2px=REL_MIN_LINEA_2PX[sd.spec])
    from . import ancho_extra as _ae
    if _ae.disponible(sd.spec) and ANCHO_EXTRA.get("impulsos", True):
        p = replace(p, esp_modelo=sd.spec)
    ancho_px = _datos.instrument_fwhm_px_local(sd, px_axis) if (p.cabezas or sd.spec in REL_MIN_LINEA_2PX) else None
    perfil_fn = (lambda q: _datos.perfil_instrumento(sd, q)) if p.cabezas else None
    for f in range(sd.spectra.shape[0]):
        t = sd.timing.iloc[f]
        if bool(t.get("fuera_de_descarga", False)):
            continue
        rows, _b, sigma = detect_frame(sd.spectra[f], p, ancho_px, perfil_fn)
        for k, row in enumerate(rows):
            pxs = row["pixel_sub"]
            nm = float(np.interp(pxs, px_axis, sd.wl))
            disp = float(np.interp(pxs, px_axis[1:], np.diff(sd.wl)))
            dentro = (cal is None) or (cal.regla.px_min is None) or (cal.regla.px_min <= pxs <= cal.regla.px_max)
            out.append(dict(
                shot=shot, espectrometro=sd.spec, frame=f,
                t_ini_ms=t.t_ini_ms, t_centro_ms=t.t_centro_ms, t_fin_ms=t.t_fin_ms,
                t_desc_ini_ms=t.t_desc_ini_ms, t_desc_centro_ms=t.t_desc_centro_ms, t_desc_fin_ms=t.t_desc_fin_ms,
                ms_sin_medir_antes=float(t.ms_sin_medir_antes),
                peak_n=k + 1, peak_id=f"{sd.spec}-f{f:02d}-p{k + 1:02d}",
                nm=nm, nm_parabola=float(np.interp(row["pixel_sub_parabola"], px_axis, sd.wl)),
                nm_h5=float(np.interp(pxs, px_axis, sd.wl_h5)),
                fwhm_nm=(row["fwhm_px"] * abs(disp)) if np.isfinite(row["fwhm_px"]) else np.nan,
                sigma_cal_nm=(cal.regla.rms_nm if cal else None),
                dentro_rango_cal=bool(dentro),
                ruido_frame=sigma, **row,
            ))
    if p.cabezas and out:
        maxs = np.array([o["pixel_sub"] for o in out if o["tipo"] == "máximo" and o["forma"] != "impulso"], float)
        if maxs.size:
            out = [o for o in out if o["tipo"] != "cabeza"
                   or np.min(np.abs(maxs - o["pixel_sub"])) >= 0.5 * float(ancho_px[int(round(o["pixel_sub"]))])]
    if p.suma_frames:
        out += peaks_en_la_suma(sd, shot, p, out, ancho_px, perfil_fn, px_axis, intervalo)
    cols = ["shot", "espectrometro", "frame", "t_ini_ms", "t_centro_ms", "t_fin_ms",
            "t_desc_ini_ms", "t_desc_centro_ms", "t_desc_fin_ms", "ms_sin_medir_antes",
            "peak_n", "peak_id", "tipo", "forma", "vecino_izq", "vecino_der", "pixel", "pixel_sub", "pixel_sub_parabola", "nm", "nm_parabola", "nm_h5", "cuentas", "base", "amplitud",
            "ruido_local", "ruido_frame", "snr", "prominencia_sigma", "fwhm_px", "fwhm_nm", "saturado", "n_px_sat",
            "ancho_1px", "dentro_rango_cal", "sigma_cal_nm", "snr_suma"]
    df = pd.DataFrame(out)
    if "snr_suma" not in df:
        df["snr_suma"] = np.nan
    return df[cols] if not df.empty else pd.DataFrame(columns=cols)


def _plasma_por_luz(S: np.ndarray) -> np.ndarray:
    if len(S) < 4:
        return np.zeros(len(S), bool)
    S = np.asarray(S, float)
    luz = S.sum(1)
    o = np.sort(luz)[:3]
    base = o.mean()
    y = S[int(np.argmin(luz))]
    ruido_px = 1.4826 * np.median(np.abs(np.diff(y) - np.median(np.diff(y)))) / np.sqrt(2)
    ruido = max(np.sqrt(S.shape[1]) * ruido_px, np.std(o) / 10, 1e-9)
    return (luz > base + 0.05 * (luz.max() - base)) & (luz > base + 10 * ruido)


def _bloque_principal(pl: np.ndarray, luz: np.ndarray) -> np.ndarray:
    if not pl.any():
        return pl
    luz = np.asarray(luz, float)
    c = luz - np.sort(luz)[:3].mean()
    fuerte = c >= 0.2 * c.max()
    idx = np.where(pl)[0]
    f0 = int(idx[np.argmax(luz[idx])])
    lo = hi = f0
    for paso in (-1, 1):
        j = f0
        while True:
            sig = [j + paso * d for d in (1, 2, 3) if 0 <= j + paso * d < len(pl)]
            if sig and pl[sig[0]]:
                j = sig[0]
            elif len(sig) >= 2 and pl[sig[1]] and fuerte[sig[1]]:
                j = sig[1]
            elif len(sig) >= 3 and pl[sig[2]] and fuerte[sig[2]]:
                j = sig[2]
            else:
                break
        lo, hi = (j, hi) if paso < 0 else (lo, j)
    out = np.zeros_like(pl)
    out[lo:hi + 1] = pl[lo:hi + 1]
    return out


def _intervalo_por_luz(sd) -> Optional[tuple]:
    pl = _plasma_por_luz(np.asarray(sd.spectra, float))
    if "fuera_de_descarga" in sd.timing:
        pl &= ~sd.timing.fuera_de_descarga.to_numpy(bool)
    pl = _bloque_principal(pl, np.asarray(sd.spectra, float).sum(1))
    if not pl.any():
        return None
    return float(sd.timing.t_ini_ms.to_numpy()[pl].min()), float(sd.timing.t_fin_ms.to_numpy()[pl].max())


def intervalo_plasma_y_fuente(data: Dict) -> tuple:
    sd = data.get(ESP_RELOJ_PLASMA) if data else None
    if sd is None or sd.spectra is None or sd.timing is None or len(sd.spectra) < 4:
        return None, ""
    L = _intervalo_por_luz(sd)
    pdm = (sd.dump or {}).get("plasma_detection_ms")
    off = float(sd.timing.attrs.get("offset_descarga_ms", 0.0))
    if pdm is not None and pdm[1] - pdm[0] >= PD_MIN_MS:
        t0, t1 = pdm[0] - off, pdm[1] - off
        if L is not None and t1 - L[1] >= PD_RECORTE_MS:
            S = np.asarray(sd.spectra, float); c = S.sum(1); c = c - np.sort(c)[:3].mean()
            a = sd.timing.t_ini_ms.to_numpy(float); b = sd.timing.t_fin_ms.to_numpy(float)
            m = (a >= L[1]) & (b <= t1)
            if m.any() and (c[m] < 0.1 * c.max()).all():
                return (t0, L[1]), "PlasmaDetection recortado"
        return (t0, t1), "PlasmaDetection"
    return L, ("luz del IRVISUV" if L is not None else "")


def intervalo_plasma(data: Dict) -> Optional[tuple]:
    return intervalo_plasma_y_fuente(data)[0]


def frames_con_plasma(S: np.ndarray, sd=None, intervalo=None) -> np.ndarray:
    S = np.asarray(S)
    if len(S) < 4:
        return np.zeros(len(S), bool)
    if sd is None or intervalo is None or sd.timing is None:
        pl = _plasma_por_luz(S)
        if sd is not None and sd.spec == ESP_RELOJ_PLASMA:
            pl = _bloque_principal(pl, S.sum(1))
    else:
        t0, t1 = intervalo
        a = sd.timing.t_ini_ms.to_numpy(float); b = sd.timing.t_fin_ms.to_numpy(float)
        dur = np.where(b > a, b - a, np.nan)
        sol = np.clip(np.minimum(b, t1) - np.maximum(a, t0), 0, None) / dur
        pl = np.nan_to_num(sol) >= SOLAPE_PLASMA
    if sd is not None and sd.timing is not None and "fuera_de_descarga" in sd.timing:
        pl = pl & ~sd.timing.fuera_de_descarga.to_numpy(bool)
    return pl


def frames_del_final(data: Dict, esp: str) -> np.ndarray:
    sd = data.get(esp)
    iv = intervalo_plasma(data)
    if sd is None or sd.timing is None or iv is None:
        return np.zeros(0 if sd is None or sd.spectra is None else len(sd.spectra), bool)
    a = sd.timing.t_ini_ms.to_numpy(float); b = sd.timing.t_fin_ms.to_numpy(float)
    return (b > iv[1] - VENTANA_FINAL_MS[0]) & (a < iv[1] + VENTANA_FINAL_MS[1])


def plasma_de(data: Dict, esp: str) -> np.ndarray:
    sd = data[esp]
    return frames_con_plasma(np.asarray(sd.spectra), sd, intervalo_plasma(data))


def salto_par_impar(S: np.ndarray) -> float:
    S = np.asarray(S, float)
    if len(S) < 4:
        return float("nan")
    m = np.median(S, 1)
    return float(np.median(m[1::2]) - np.median(m[0::2]))


def peaks_en_la_suma(sd: SpecData, shot: int, p: DetParams, filas_frames: List[Dict], ancho_px, perfil_fn,
                     px_axis, intervalo=None) -> List[Dict]:
    S = np.asarray(sd.spectra, float)
    pl = frames_con_plasma(S, sd, intervalo)
    if pl.sum() < 3:
        return []
    det = pd.DataFrame(filas_frames)
    Sl = S.copy()
    if not det.empty:
        for r_ in det[(det.espectrometro == sd.spec) & (det.forma == "impulso")].itertuples():
            j = int(r_.pixel)
            vec = np.r_[Sl[r_.frame, max(0, j - 4):max(0, j - 1)], Sl[r_.frame, j + 2:j + 5]]
            Sl[r_.frame, max(0, j - 1):j + 2] = np.median(vec) if len(vec) else Sl[r_.frame, j]
    ysum = Sl[pl].sum(0)
    rows, _b, _s = detect_frame(ysum, p, ancho_px, perfil_fn)
    resid = {}
    for f in np.where(pl)[0]:
        b_ = baseline(Sl[f], p); r_ = Sl[f] - b_
        resid[f] = (r_, local_sigma(r_, p.baseline_window_px, p.ruido_factor))
    nuevas = []
    for row in rows:
        if row["forma"] in ("impulso", "saturado") or row["tipo"] == "hombro":
            continue
        c = row["pixel_sub"]
        if not det.empty:
            cerca = det[(det.espectrometro == sd.spec) & ((det.pixel_sub - c).abs() <= 1.5) & (det.forma != "impulso")]
            if cerca.frame.nunique() >= 2:
                continue
            frames_ya = set(cerca.frame)
        else:
            frames_ya = set()
        i = int(round(c))
        aporte = np.array([resid[f][0][i] for f in resid]); sn_f = np.array([resid[f][0][i] / resid[f][1][i] for f in resid])
        if (sn_f >= 1).sum() < 3 or (aporte.sum() > 0 and aporte.max() > 0.5 * aporte.sum()) or aporte.sum() <= 0:
            continue
        n = len(nuevas)
        for f in np.where(pl)[0]:
            if f in frames_ya:
                continue
            y = S[f]
            base = baseline(y, p); r, sl = resid[f]
            t = sd.timing.iloc[f]
            nm = float(np.interp(c, px_axis, sd.wl))
            disp = float(np.interp(c, px_axis[1:], np.diff(sd.wl)))
            cal = sd.calib
            dentro = (cal is None) or (cal.regla.px_min is None) or (cal.regla.px_min <= c <= cal.regla.px_max)
            amp = float(r[i])
            nuevas.append(dict(
                shot=shot, espectrometro=sd.spec, frame=int(f),
                t_ini_ms=t.t_ini_ms, t_centro_ms=t.t_centro_ms, t_fin_ms=t.t_fin_ms,
                t_desc_ini_ms=t.t_desc_ini_ms, t_desc_centro_ms=t.t_desc_centro_ms, t_desc_fin_ms=t.t_desc_fin_ms,
                ms_sin_medir_antes=float(t.ms_sin_medir_antes),
                peak_n=900 + n, peak_id=f"{sd.spec}-f{int(f):02d}-s{n + 1:02d}",
                nm=nm, nm_parabola=nm, nm_h5=float(np.interp(c, px_axis, sd.wl_h5)),
                fwhm_nm=(row["fwhm_px"] * abs(disp)) if np.isfinite(row["fwhm_px"]) else np.nan,
                sigma_cal_nm=(cal.regla.rms_nm if cal else None), dentro_rango_cal=bool(dentro),
                ruido_frame=float(np.median(sl)),
                vecino_izq=np.nan, vecino_der=np.nan, forma="persistente", tipo="suma", pixel=i, pixel_sub=float(c),
                pixel_sub_parabola=float(c), cuentas=float(y[i]), base=float(base[i]), amplitud=amp,
                snr=float(amp / sl[i]), prominencia_sigma=float(row.get("prominencia_sigma", np.nan)),
                fwhm_px=float(row["fwhm_px"]) if np.isfinite(row["fwhm_px"]) else np.nan,
                saturado=False, n_px_sat=0, ancho_1px=False, ruido_local=float(sl[i]),
                snr_suma=float(row["snr"]),
            ))
    return nuevas


def run_shot(base_dir, shot: int, cal_csv=None, specs=None, params: Optional[DetParams] = None,
             auto_download=True, fallback_ms=2.0, global_offset_ms=0.0, offset_descarga_ms=OFFSET_DESCARGA_MS):
    params = params or DetParams()
    specs = specs or SPECTROMETERS
    dump_all = parse_dump(get_dump_text(base_dir, shot, auto_download))
    data = {s: load_spec(base_dir, shot, s, cal_csv, dump_all, auto_download, fallback_ms, global_offset_ms,
                         offset_descarga_ms)
            for s in specs}
    if ESP_RELOJ_PLASMA in data and data[ESP_RELOJ_PLASMA].dump is not None:
        from .datos import plasma_detection
        data[ESP_RELOJ_PLASMA].dump = dict(data[ESP_RELOJ_PLASMA].dump,
                                           plasma_detection_ms=plasma_detection(base_dir, shot, auto_download))
    iv = intervalo_plasma(data)
    tables = [peaks_for_spec(sd, shot, params, iv) for sd in data.values()]
    tables = [t for t in tables if not t.empty]
    df = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
    return df, data, dump_all


def link_traces(df: pd.DataFrame, max_dpx: float = 1.5, max_gap: int = 1,
                usar_impulsos: bool = False) -> pd.DataFrame:
    out = df.copy()
    out["traza_id"] = ""
    for spec, g in out.groupby("espectrometro"):
        abiertas: List[Dict] = []
        n = 0
        for f in sorted(g.frame.unique()):
            cand = g[g.frame == f]
            libres = [t for t in abiertas if f - t["last_frame"] <= max_gap + 1]
            pares = []
            for idx, r in cand.iterrows():
                if r.forma == "impulso" and not usar_impulsos:
                    continue
                for t in libres:
                    d = abs(r.pixel_sub - t["px"])
                    if d <= max_dpx:
                        pares.append((d, idx, t["id"]))
            usados_idx, usados_t = set(), set()
            for _d, idx, tid in sorted(pares):
                if idx in usados_idx or tid in usados_t:
                    continue
                usados_idx.add(idx); usados_t.add(tid)
                out.at[idx, "traza_id"] = tid
                t = next(t for t in abiertas if t["id"] == tid)
                t["px"] = 0.7 * t["px"] + 0.3 * out.at[idx, "pixel_sub"]
                t["last_frame"] = f
            for idx, r in cand.iterrows():
                if idx in usados_idx:
                    continue
                n += 1
                tid = f"{spec}-T{n:03d}"
                out.at[idx, "traza_id"] = tid
                if not (r.forma == "impulso" and not usar_impulsos):
                    abiertas.append(dict(id=tid, last_frame=f, px=float(r.pixel_sub)))
    return out


def traces_table(dfl: pd.DataFrame) -> pd.DataFrame:
    if dfl.empty:
        return pd.DataFrame()
    rows = []
    for tid, g in dfl.groupby("traza_id"):
        fc = g.forma.value_counts()
        n_lin, n_imp = int(fc.get("línea", 0)), int(fc.get("impulso", 0))
        clase = "línea" if n_lin else ("artefacto probable" if n_imp == len(g) else "sin decidir")
        rows.append(dict(
            traza_id=tid, espectrometro=g.espectrometro.iloc[0], n_frames=g.frame.nunique(),
            frame_ini=int(g.frame.min()), frame_fin=int(g.frame.max()),
            t_desc_ini_ms=float(g.t_desc_ini_ms.min()), t_desc_fin_ms=float(g.t_desc_fin_ms.max()),
            pixel_medio=float(g.pixel_sub.mean()), pixel_std=float(g.pixel_sub.std(ddof=0)),
            nm_medio=float(np.average(g.nm, weights=g.snr.clip(lower=1))), nm_std=float(g.nm.std(ddof=0)),
            snr_max=float(g.snr.max()), n_linea=n_lin, n_impulso=n_imp,
            n_ambiguo=int(fc.get("ambiguo", 0)), n_saturado=int(fc.get("saturado", 0)),
            n_hombro=int(fc.get("hombro", 0)), n_cabeza=int(fc.get("cabeza", 0)),
            n_persistente=int(fc.get("persistente", 0)), snr_suma=float(g.snr_suma.max()) if "snr_suma" in g else np.nan,
            clase_traza=clase,
            peaks=", ".join(g.sort_values("frame").peak_id),
        ))
    return pd.DataFrame(rows).sort_values(["espectrometro", "nm_medio"]).reset_index(drop=True)


def posibles_impulsos(A: pd.DataFrame, candidatos: pd.DataFrame, peaks: pd.DataFrame, data: Dict, res=None) -> pd.DataFrame:
    from .datos import instrument_fwhm_px_local
    A = A.copy()
    if A.empty or peaks is None or peaks.empty:
        for c in ("ancho_px", "ancho_inst_px", "ancho_rel", "frames_vistos"):
            A[c] = np.nan
        A["posible_impulso"] = False
        A["frame_final"] = False
        A["nota_impulso"] = ""
        return A
    P = peaks[peaks.forma != "impulso"]
    nfr = peaks[peaks.tipo != "suma"].groupby("traza_id").frame.nunique()
    trz = {r.candidato: [t.strip() for t in str(r.trazas).split(",") if t.strip()] for r in candidatos.itertuples()}
    cols = {k: [] for k in ("ancho_px", "ancho_inst_px", "ancho_rel", "frames_vistos")}
    pocos = []
    extrap = []
    for c in A.candidato:
        tr = trz.get(c, [])
        Q = P[P.traza_id.isin(tr)]
        if "fwhm_px" in Q:
            Q = Q[Q.fwhm_px.notna()]
        best = (np.nan, np.nan, np.nan, "")
        px_best = np.nan
        for q in Q.itertuples():
            sd = data.get(q.espectrometro)
            if sd is None:
                continue
            fi = float(instrument_fwhm_px_local(sd, q.pixel_sub))
            rel = q.fwhm_px / fi if fi > 0 else np.nan
            if np.isfinite(rel) and not (rel <= best[2]):
                best = (float(q.fwhm_px), fi, float(rel), q.espectrometro)
                px_best = float(q.pixel_sub)
        cols["ancho_px"].append(best[0]); cols["ancho_inst_px"].append(best[1]); cols["ancho_rel"].append(best[2])
        sdb = data.get(best[3]) if best[3] else None
        pocos.append(sdb is not None and sdb.spectra is not None and len(sdb.spectra) < 4)
        from .datos import ancho_local_extrapolado
        extrap.append(bool(sdb is not None and np.isfinite(px_best) and ancho_local_extrapolado(sdb, px_best)))
        v = [int(nfr[t]) for t in tr if t in nfr.index]
        cols["frames_vistos"].append(max(v) if v else 0)
    for k, v in cols.items():
        A[k] = v
    A["posible_impulso"] = (A.frames_vistos <= 1) & (A.ancho_rel < ANCHO_IMPULSO_REL)
    A["frames_con_luz"] = np.nan
    if res is not None:
        from .consultas import evolucion_traza_err, ventana_integracion
        IMP = peaks[peaks.forma == "impulso"]
        for i in np.where(A.posible_impulso.to_numpy(bool))[0]:
            n = 0
            for t in trz.get(A.candidato.iloc[i], []):
                try:
                    _t, I, sat, sg, e_ = evolucion_traza_err(res, t)
                    _e2, i0, i1, _x = ventana_integracion(res, t)
                except Exception:
                    continue
                ok = (~np.asarray(sat, bool)) & (np.asarray(sg, float) > 0)
                q = IMP[(IMP.espectrometro == e_) & (IMP.pixel >= i0 - 1) & (IMP.pixel <= i1 + 1)]
                ok[q.frame.unique().astype(int)] = False
                n = max(n, int((ok & (np.asarray(I, float) >= 5 * np.asarray(sg, float))).sum()))
            A.iloc[i, A.columns.get_loc("frames_con_luz")] = n
            if n >= 2:
                A.iloc[i, A.columns.get_loc("posible_impulso")] = False
    fin = {e: frames_del_final(data, e) for e in data}
    ff = []
    for c in A.candidato:
        Q = peaks[peaks.traza_id.isin(trz.get(c, [])) & (peaks.tipo != "suma")]
        ff.append(bool(len(Q)) and all(len(fin.get(e, [])) > int(f) and fin[e][int(f)]
                                       for e, f in zip(Q.espectrometro, Q.frame)))
    A["frame_final"] = ff
    A["nota_impulso"] = [
        ("puede ser un impulso: 1 solo frame (su luz no aparece en otros)"
         + (" (ese espectrómetro tiene solo 2 frames largos: aquí cuenta sobre todo el ancho)" if pk else "")
         + f", ancho {r.ancho_px:.1f} px = {r.ancho_rel:.2f} × el instrumento "
         f"({r.ancho_inst_px:.1f} px; una línea real casi nunca mide < {ANCHO_IMPULSO_REL} ×)"
         + (" · OJO: cae en el frame del FINAL de la descarga, donde hay destellos reales (pared, ruptura): puede ser "
            "luz real del final" if r.frame_final else "")
         + (" · el ancho del instrumento aquí es extrapolado (sin líneas de lámpara): menos seguro" if ex else ""))
        if r.posible_impulso else ""
        for r, pk, ex in zip(A.itertuples(), pocos, extrap)]
    return A


def asegurar_posibles_impulsos(res) -> None:
    if "frames_con_luz" not in res.asignaciones or "frame_final" not in res.asignaciones:
        res.asignaciones = posibles_impulsos(res.asignaciones, res.cruce["candidatos"], res.peaks, res.data, res)


def texto_ancho(r) -> str:
    if not np.isfinite(getattr(r, "ancho_px", np.nan)):
        return "ancho: no medido"
    return f"ancho {r.ancho_px:.1f} px = {r.ancho_rel:.2f} × el instrumento ({r.ancho_inst_px:.1f} px)"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Peaks crudos por frame y espectrómetro (sin asignación).")
    ap.add_argument("--shot", type=int, required=True)
    ap.add_argument("--base", default=".", help="carpeta con shot_NNNNN/*.h5")
    ap.add_argument("--cal", default=str(__import__("spectral_id.rutas", fromlist=["CAL_CSV"]).CAL_CSV))
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-download", action="store_true")
    a = ap.parse_args()
    df, data, _ = run_shot(a.base, a.shot, a.cal, auto_download=not a.no_download)
    print(timing_table(data).to_string(index=False))
    out = a.out or f"peaks_crudos_{a.shot}.csv"
    df = link_traces(df)
    df.to_csv(out, index=False)
    tr = traces_table(df)
    tr.to_csv(out.replace(".csv", "_trazas.csv"), index=False)
    print(f"\n{len(df)} peaks → {out}   ·   {len(tr)} trazas → {out.replace('.csv', '_trazas.csv')}")
    print(df.groupby(["espectrometro", "forma"]).size().unstack(fill_value=0).to_string())
    print(tr.groupby(["espectrometro", "clase_traza"]).size().unstack(fill_value=0).to_string())
    print(df.groupby(["espectrometro", "frame"]).size().unstack(0).fillna(0).astype(int).to_string())
