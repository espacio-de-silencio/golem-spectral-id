from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd

from spectral_id import datos, deteccion, eje
from spectral_id.tara import referencia, sigma_centro

HUB = datos.HUB


from .parametros import CRUCE


@dataclass
class CruceParams:
    k_tol: float = CRUCE["k_tol"]
    f_res: float = CRUCE["f_res"]
    ancla_snr_min: float = CRUCE["ancla_snr_min"]
    ancla_snr_min_otro: float = CRUCE["ancla_snr_min_otro"]
    ancla_busqueda_nm: float = CRUCE["ancla_busqueda_nm"]
    snr_esperado_min: float = CRUCE["snr_esperado_min"]
    snr_forzado_max: float = CRUCE["snr_forzado_max"]
    corr_min_frames: int = CRUCE["corr_min_frames"]
    corr_confirma: float = CRUCE["corr_confirma"]
    corr_traza_min_frames: int = CRUCE["corr_traza_min_frames"]
    borde_px: int = CRUCE["borde_px"]
    ancla_otro_min_frames: int = CRUCE["ancla_otro_min_frames"]
    min_anclas_sensibilidad: int = CRUCE["min_anclas_sensibilidad"]
    impulso_ancho_rel: float = CRUCE["impulso_ancho_rel"]
    impulso_ancho_snr_min: float = CRUCE["impulso_ancho_snr_min"]


instrument_fwhm_nm = datos.instrument_fwhm_nm
nm_to_px = datos.nm_to_px


def residuals(sd: datos.SpecData, p: deteccion.DetParams):
    R, SIG = [], []
    for y in sd.spectra:
        b = deteccion.baseline(y, p)
        r = y - b
        R.append(r)
        SIG.append(deteccion.local_sigma(r, p.baseline_window_px, deteccion.RUIDO_FACTOR.get(sd.spec, 1.0)))
    return np.asarray(R), np.asarray(SIG)


def forced(R: np.ndarray, SIG: np.ndarray, px: float, frame: Optional[int] = None):
    if not np.isfinite(px):
        return (np.nan, np.nan) if frame is not None else (None, None)
    i = int(round(px))
    lo, hi = max(i - 1, 0), min(i + 2, R.shape[1])
    if frame is not None:
        a = float(R[frame, lo:hi].max())
        return a, a / float(SIG[frame, i])
    a = R[:, lo:hi].max(axis=1)
    return a, a / SIG[:, i]


from .parametros import (
    COVERS_FRAC_FWHM, FRAMES_LARGOS_MAX)


def covers(sd: datos.SpecData, lam: float, p) -> bool:
    px = nm_to_px(sd, lam)
    if not np.isfinite(px):
        return False
    c = sd.calib
    if c and c.regla.px_min is not None and c.regla.px_max is not None:
        return c.regla.px_min <= px <= c.regla.px_max
    return p.borde_px <= px <= len(sd.wl) - 1 - p.borde_px


def ubica(sd: datos.SpecData, lam: float, p) -> bool:
    px = nm_to_px(sd, lam)
    if not np.isfinite(px) or not (p.borde_px <= px <= len(sd.wl) - 1 - p.borde_px):
        return False
    c = sd.calib
    if c is None or c.regla.lam_min is None or c.regla.lam_max is None or c.regla.lam_min <= lam <= c.regla.lam_max:
        return True
    se = float(c.regla.sigma_extrapolacion(lam, sd.wl, sd.wl_h5)[0]) if sd.wl_h5 is not None else np.inf
    return se <= COVERS_FRAC_FWHM * instrument_fwhm_nm(sd)


def referencia_sin_shot(spec: str, shot: int) -> Optional[float]:
    r = referencia(spec, shot)
    return None if r is None else float(r["sesgo_nm"])


def _overlap(a, b) -> bool:
    return max(a.t_desc_ini_ms, b.t_desc_ini_ms) < min(a.t_desc_fin_ms, b.t_desc_fin_ms)


def _sirve_de_ancla(t, p: CruceParams, lado_hub: bool = True) -> bool:
    if t.clase_traza == "artefacto probable":
        return False
    if t.n_linea > 0:
        return True
    if t.snr_max >= p.ancla_snr_min and (lado_hub or t.n_frames >= p.ancla_otro_min_frames):
        return True
    return (not lado_hub) and t.n_frames >= 2 and t.snr_max >= p.ancla_snr_min_otro


def measure_offsets(tr: pd.DataFrame, data: Dict[str, datos.SpecData], shot: int, curves: Dict[str, np.ndarray],
                    p: CruceParams, frames_traza=None) -> pd.DataFrame:
    rows = []
    hub_tr = tr[(tr.espectrometro == HUB)]
    b_hub = referencia_sin_shot(HUB, shot)
    for s in data:
        if s == HUB or data[s].spectra is None:
            continue
        pares = []
        for a in tr[tr.espectrometro == s].itertuples():
            if not _sirve_de_ancla(a, p, lado_hub=False):
                continue
            cand = [h for h in hub_tr.itertuples() if _sirve_de_ancla(h, p) and _overlap(a, h)
                    and abs(a.nm_medio - h.nm_medio) < p.ancla_busqueda_nm]
            if not cand:
                continue
            h = min(cand, key=lambda h: abs(a.nm_medio - h.nm_medio))
            amp_a, amp_h = _max_en_traza(curves, frames_traza, a.traza_id)[1], _max_en_traza(curves, frames_traza, h.traza_id)[1]
            pares.append(dict(nm=a.nm_medio, d=a.nm_medio - h.nm_medio, k=amp_a / max(amp_h, 1e-9),
                              ancla=f"{a.traza_id}↔{h.traza_id}"))
        pares = pd.DataFrame(pares)
        b_s = referencia_sin_shot(s, shot)
        pred = (b_s - b_hub) if (b_s is not None and b_hub is not None) else np.nan
        if len(pares) >= 1:
            keep = pares
            for _ in range(3):
                med = keep.d.median()
                mad = 1.4826 * np.median(np.abs(keep.d - med))
                keep = pares[np.abs(pares.d - med) <= max(3 * mad, 0.1)]
            delta = float(keep.d.median())
            if len(keep) > 1:
                sig = max(1.2533 * float(keep.d.std(ddof=1)) / np.sqrt(len(keep)), 0.005)
            else:
                sig = 0.05
            fuente = f"medido ({len(keep)} ancla{'s' if len(keep) > 1 else ''})"
            k_sens = float(np.median(keep.k)) if len(keep) >= p.min_anclas_sensibilidad else np.nan
            anclas = ", ".join(f"{r.ancla} ({r.d:+.3f})" for r in keep.itertuples())
        else:
            delta = float(pred) if np.isfinite(pred) else 0.0
            sig = 0.05 if np.isfinite(pred) else 0.2
            fuente = "referencias sin el shot (sin anclas)" if np.isfinite(pred) else "sin anclas ni referencia: 0 ± 0.2 nm"
            k_sens = np.nan
            anclas = ", ".join(pares.ancla) if len(pares) else ""
        rows.append(dict(espectrometro=s, delta_nm=delta, sigma_delta_nm=sig, fuente=fuente,
                         prediccion_epocas_nm=pred, diferencia_nm=(delta - pred) if np.isfinite(pred) else np.nan,
                         sensibilidad_vs_hub=k_sens, anclas=anclas))
    rows.append(dict(espectrometro=HUB, delta_nm=0.0, sigma_delta_nm=0.0, fuente="referencia",
                     prediccion_epocas_nm=0.0, diferencia_nm=np.nan, sensibilidad_vs_hub=1.0, anclas=""))
    return pd.DataFrame(rows)


def trace_curves(tr: pd.DataFrame, RS) -> Dict[str, np.ndarray]:
    out = {}
    for t in tr.itertuples():
        R, SIG = RS[t.espectrometro]
        a, _ = forced(R, SIG, t.pixel_medio)
        out[t.traza_id] = a
    return out


def frames_de_trazas(df) -> dict:
    if df is None or df.empty or "traza_id" not in df:
        return {}
    return df[df.forma != "impulso"].groupby("traza_id").frame.apply(lambda s: sorted({int(x) for x in s})).to_dict()


def _max_en_traza(curves, frames_traza, t):
    cu = np.asarray(curves[t], float)
    fr = [f for f in (frames_traza or {}).get(t, ()) if 0 <= f < len(cu)]
    if not fr:
        f = int(np.argmax(cu))
        return f, float(cu[f])
    f = max(fr, key=lambda k: cu[k])
    return int(f), float(cu[f])


def _min_frames_rapidos(G: pd.DataFrame, data) -> int:
    rap = G[G.espectrometro.map(lambda s: data[s].spectra is not None and data[s].spectra.shape[0] > FRAMES_LARGOS_MAX)]
    return int(rap.n_frames.min()) if len(rap) else 0


def curve_corr(a: str, b: str, tr_idx, data, curves, p: CruceParams) -> float:
    ta, tb = tr_idx.loc[a], tr_idx.loc[b]
    tma, tmb = data[ta.espectrometro].timing, data[tb.espectrometro].timing
    if len(tma) <= FRAMES_LARGOS_MAX or len(tmb) <= FRAMES_LARGOS_MAX:
        return np.nan
    t0 = min(ta.t_desc_ini_ms, tb.t_desc_ini_ms) - 2.0
    t1 = max(ta.t_desc_fin_ms, tb.t_desc_fin_ms) + 2.0
    m = (tma.t_desc_centro_ms >= t0) & (tma.t_desc_centro_ms <= t1)
    m &= (datos.medido_en(tma, tma.t_desc_centro_ms, solo_hora_segura=True)
          & datos.medido_en(tmb, tma.t_desc_centro_ms, solo_hora_segura=True))
    if m.sum() < p.corr_min_frames:
        return np.nan
    xa = curves[a][m.values]
    okb = datos.medido_en(tmb, tmb.t_desc_centro_ms, solo_hora_segura=True)
    xb = np.interp(tma.t_desc_centro_ms[m], tmb.t_desc_centro_ms[okb], np.asarray(curves[b])[okb])
    if np.std(xa) == 0 or np.std(xb) == 0:
        return np.nan
    return float(np.corrcoef(xa, xb)[0, 1])


def marcar_impulsos_angostos(tr: pd.DataFrame, df: pd.DataFrame, data: Dict[str, datos.SpecData],
                             p: "CruceParams", RS=None) -> pd.DataFrame:
    if tr.empty or p.impulso_ancho_rel <= 0 or "fwhm_px" not in df:
        return tr
    fw = df.groupby("traza_id").fwhm_px.median()
    tr = tr.copy()
    ins = {}
    for s, sd in data.items():
        if sd.spectra is None or sd.wl is None:
            continue
        disp = float(np.median(np.abs(np.diff(np.asarray(sd.wl, dtype=float)))))
        ins[s] = instrument_fwhm_nm(sd) / disp if disp > 0 else np.nan
    rel = tr.traza_id.map(fw) / tr.espectrometro.map(ins)
    m = ((tr.n_frames == 1) & (tr.n_linea == 0) & (rel < p.impulso_ancho_rel) & (tr.snr_max >= p.impulso_ancho_snr_min)
         & (tr.clase_traza != "artefacto probable"))
    tr["ancho_rel_instrumento"] = rel
    from . import ancho_extra
    modelo = {s for s in tr.espectrometro.unique() if ancho_extra.disponible(s)} if RS is not None else set()
    if modelo:
        m_mod = ((tr.n_frames == 1) & (tr.n_linea == 0) & (tr.snr_max >= p.impulso_ancho_snr_min)
                 & (tr.clase_traza != "artefacto probable") & tr.espectrometro.isin(modelo))
        m = m & ~tr.espectrometro.isin(modelo)
        filas = df[df.traza_id.isin(tr.traza_id[m_mod]) & (df.tipo != "suma")]
        for t in tr.index[m_mod]:
            q = filas[filas.traza_id == tr.at[t, "traza_id"]]
            if q.empty:
                continue
            q = q.loc[q.snr.idxmax()]; R, SIG = RS[q.espectrometro]
            d = ancho_extra.impulso_o_linea(R[int(q.frame)], int(q.pixel), float(SIG[int(q.frame), int(q.pixel)]), q.espectrometro)
            if d.get("ok") and d["decision"] == "impulso":
                tr.loc[t, "clase_traza"] = "artefacto probable"
                tr.loc[t, "motivo_artefacto"] = "1 frame y calza con carga en 1–2 píxeles, no con la forma del instrumento"
    tr.loc[m, "clase_traza"] = "artefacto probable"
    tr.loc[m, "motivo_artefacto"] = "1 frame y más angosto que el instrumento"
    return tr


def sigmas_de_las_trazas(tr: pd.DataFrame, data, specs, res, D, p: CruceParams) -> pd.DataFrame:
    tr["nm_hub"] = tr.nm_medio - tr.espectrometro.map(D.delta_nm)
    fw = tr.espectrometro.map(res)
    sc = np.full(len(tr), np.nan)
    for s_ in tr.espectrometro.unique():
        m_ = (tr.espectrometro == s_).values
        v_ = sigma_centro(s_, tr.snr_max.values[m_], float(res[s_]))
        sc[m_] = v_ if v_ is not None else (fw.values[m_] / tr.snr_max.clip(lower=1).values[m_])
    tr["sigma_nm"] = np.maximum(sc, (tr.nm_std.fillna(0) / np.sqrt(tr.n_frames)).values)
    s_lin = {s: float(data[s].calib.regla.sigma_linea or 0.0) if data[s].calib is not None else 0.0 for s in specs}
    tr["sigma_resol"] = np.sqrt(tr.sigma_nm ** 2 + tr.espectrometro.map(s_lin) ** 2 + (p.f_res * fw) ** 2)
    tr["sigma_tot"] = np.sqrt(tr.sigma_resol ** 2 + tr.espectrometro.map(D.sigma_delta_nm) ** 2)
    return tr


def unir_trazas(act: pd.DataFrame, df: pd.DataFrame, data, curves, res, p: CruceParams):
    idx = act.set_index("traza_id")

    parent = {t: t for t in act.traza_id}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    edges, rel = [], []
    A = act.to_dict("records")
    for i in range(len(A)):
        for j in range(i + 1, len(A)):
            a, b = A[i], A[j]
            if a["espectrometro"] == b["espectrometro"]:
                continue
            if not (max(a["t_desc_ini_ms"], b["t_desc_ini_ms"]) < min(a["t_desc_fin_ms"], b["t_desc_fin_ms"])):
                continue
            dl = a["nm_hub"] - b["nm_hub"]
            tol = p.k_tol * np.hypot(a["sigma_tot"], b["sigma_tot"])
            if abs(dl) <= tol:
                r = curve_corr(a["traza_id"], b["traza_id"], idx, data, curves, p)
                pa = []
                for x, y in ((a, b), (b, a)):
                    sd_y = data[y["espectrometro"]]
                    frs = df[(df.espectrometro == y["espectrometro"]) & (df.forma != "impulso")
                             & (df.t_desc_centro_ms >= x["t_desc_ini_ms"]) & (df.t_desc_centro_ms <= x["t_desc_fin_ms"])]
                    cobertura = float(np.nanmax(sd_y.wl) - np.nanmin(sd_y.wl))
                    pa.append(min(1.0, len(frs) * 2 * tol / cobertura))
                edges.append(dict(a=a["traza_id"], b=b["traza_id"], dl_nm=dl, tol_nm=tol, r_curvas=r,
                                  min_frames=int(min(a["n_frames"], b["n_frames"])),
                                  p_azar=float(min(pa))))
                parent[find(a["traza_id"])] = find(b["traza_id"])
            else:
                lo_res = max(res[a["espectrometro"]], res[b["espectrometro"]])
                if abs(dl) <= lo_res / 2:
                    ancha, angosta = (a, b) if res[a["espectrometro"]] >= res[b["espectrometro"]] else (b, a)
                    rel.append(dict(traza_angosta=angosta["traza_id"], nm_angosta=angosta["nm_medio"],
                                    contenida_en=ancha["traza_id"], nm_ancha=ancha["nm_medio"],
                                    dl_nm=abs(dl), medio_fwhm_ancho_nm=lo_res / 2))
    act["grupo"] = [find(t) for t in act.traza_id]
    return act, pd.DataFrame(edges), rel


def ausencias_del_grupo(G, gid, lam_hub, vistos, specs, data, D, RS, curves, p: CruceParams, frames_traza=None):
    filas = []
    contrad, sin_ev = [], []
    cubren = []
    for c in specs:
        lam_c = lam_hub + D.delta_nm.get(c, 0.0)
        if not covers(data[c], lam_c, p):
            continue
        cubren.append(c)
        if c in vistos:
            continue
        R, SIG = RS[c]
        px = nm_to_px(data[c], lam_c)
        best = None
        for m in G.itertuples():
            k_c, k_m = D.sensibilidad_vs_hub.get(c, np.nan), D.sensibilidad_vs_hub.get(m.espectrometro, np.nan)
            if not (np.isfinite(k_c) and np.isfinite(k_m)):
                continue
            f_m, amp_m = _max_en_traza(curves, frames_traza, m.traza_id)
            t_m = data[m.espectrometro].timing.t_desc_centro_ms.iloc[f_m]
            f_c = datos.frame_at_time(data[c].timing.assign(t_ini_ms=data[c].timing.t_desc_ini_ms,
                                                         t_fin_ms=data[c].timing.t_desc_fin_ms,
                                                         t_centro_ms=data[c].timing.t_desc_centro_ms), t_m)
            _a_obs, snr_obs = forced(R, SIG, px, f_c)
            snr_exp = amp_m * k_c / k_m / float(SIG[f_c, int(round(px))])
            if best is None or snr_exp > best["snr_esperado"]:
                best = dict(candidato=gid, espectrometro=c, frame=f_c, nm_esperada=lam_c,
                            snr_esperado=snr_exp, snr_medido=snr_obs, desde=m.traza_id)
        if best is None:
            sin_ev.append(c)
            filas.append(dict(candidato=gid, espectrometro=c, frame=np.nan, nm_esperada=lam_c, snr_esperado=np.nan,
                            snr_medido=np.nan, desde="", veredicto="sin evidencia (sensibilidad desconocida)"))
            continue
        if best["snr_esperado"] >= p.snr_esperado_min and best["snr_medido"] < p.snr_forzado_max:
            best["veredicto"] = "contradice"
            contrad.append(c)
        elif best["snr_esperado"] < p.snr_esperado_min:
            best["veredicto"] = "sin evidencia (se esperaba señal débil)"
            sin_ev.append(c)
        else:
            best["veredicto"] = "hay señal bajo el umbral de detección"
        filas.append(best)
    return contrad, sin_ev, cubren, filas


def categoria_del_grupo(G, vistos, corr, contrad, n_frames, n_lin, data, p: CruceParams) -> str:
    if len(vistos) >= 2:
        if np.isfinite(corr) and corr >= p.corr_confirma:
            cat = "confirmada (varios espectrómetros)"
        elif not np.isfinite(corr) and _min_frames_rapidos(G, data) >= 2:
            cat = "confirmada (varios espectrómetros, sin curva)"
        else:
            cat = "coincidencia débil (las curvas no la respaldan)"
        if contrad:
            cat += " · con contradicción"
    elif contrad:
        cat = "contradicha"
    elif n_frames >= 2 and n_lin > 0:
        cat = "probable (persiste, forma de línea)"
    elif n_frames >= 2:
        cat = "posible (persiste, forma no decidida)"
    elif n_lin > 0:
        cat = "posible (1 frame, forma de línea)"
    else:
        cat = "dudosa (1 frame, forma no decidida)"
    return cat


def candidato_del_grupo(n: int, G: pd.DataFrame, E: pd.DataFrame, specs, data, D, RS, curves, res, shot: int,
                        p: CruceParams, frames_traza=None):
    gid = f"C{n:03d}"
    vistos = sorted(G.espectrometro.unique(), key=lambda s: res[s])
    mejor = G.assign(_suelta=(G.n_frames == 1) & (G.n_linea == 0)).sort_values(["_suelta", "sigma_nm"]).iloc[0]
    lam_hub = float(np.average(G.nm_hub, weights=1 / G.sigma_tot ** 2))
    e = E[E.a.isin(G.traza_id) & E.b.isin(G.traza_id)] if not E.empty else E
    corr_todas = float(e.r_curvas.median()) if not e.empty and e.r_curvas.notna().any() else np.nan
    corr = corr_todas
    if not e.empty:
        ep = e[(e.min_frames >= p.corr_traza_min_frames) & e.r_curvas.notna()]
        if not ep.empty:
            corr = float(ep.r_curvas.median())
    resid = float((e.dl_nm.abs() / e.tol_nm).max()) if not e.empty else np.nan
    p_azar = float(e.p_azar.max()) if not e.empty else np.nan
    n_frames = int(G.n_frames.max())
    n_lin = int(G.n_linea.sum())
    contrad, sin_ev, cubren, filas_aus = ausencias_del_grupo(G, gid, lam_hub, vistos, specs, data, D, RS, curves, p,
                                                             frames_traza)
    cat = categoria_del_grupo(G, vistos, corr, contrad, n_frames, n_lin, data, p)
    epo = referencia_sin_shot(mejor.espectrometro, shot)
    fila = (dict(
        candidato=gid, categoria=cat, n_espectrometros=len(vistos), espectrometros=", ".join(vistos),
        cubren=", ".join(cubren), contradicen=", ".join(contrad), sin_evidencia=", ".join(sin_ev),
        nm_mejor=float(mejor.nm_medio), espectrometro_mejor=mejor.espectrometro,
        nm_mejor_corr_epoca=(float(mejor.nm_medio) - epo) if epo is not None else np.nan,
        nm_en_ref_IRVISUV=lam_hub, n_frames_max=n_frames, n_peaks_linea=n_lin,
        t_desc_ini_ms=float(G.t_desc_ini_ms.min()), t_desc_fin_ms=float(G.t_desc_fin_ms.max()),
        snr_max=float(G.snr_max.max()), corr_curvas=corr, corr_curvas_todas=corr_todas, residuo_sobre_tol=resid, p_azar=p_azar,
        sigma_nm_mejor=float(mejor.sigma_nm),
        trazas=", ".join(G.sort_values("espectrometro").traza_id)))
    return fila, filas_aus


def cross_match(df: pd.DataFrame, tr: pd.DataFrame, data: Dict[str, datos.SpecData], shot: int,
                det: Optional[deteccion.DetParams] = None, p: Optional[CruceParams] = None):
    det = det or deteccion.DetParams()
    p = p or CruceParams()
    specs = [s for s in data if data[s].spectra is not None]
    RS = {s: residuals(data[s], det) for s in specs}
    tr = tr[tr.espectrometro.isin(specs)].copy()
    tr = marcar_impulsos_angostos(tr, df, data, p, RS)
    curves = trace_curves(tr, RS)
    frames_traza = frames_de_trazas(df)
    off = measure_offsets(tr, data, shot, curves, p, frames_traza)
    D = off.set_index("espectrometro")
    res = {s: instrument_fwhm_nm(data[s]) for s in specs}
    tr = sigmas_de_las_trazas(tr, data, specs, res, D, p)
    act = tr[tr.clase_traza != "artefacto probable"].reset_index(drop=True)
    act, E, rel = unir_trazas(act, df, data, curves, res, p)
    cands, aus, gid_map = [], [], {}
    for n, (_g, G) in enumerate(sorted(act.groupby("grupo"), key=lambda kv: kv[1].nm_hub.mean()), start=1):
        fila, filas_aus = candidato_del_grupo(n, G, E, specs, data, D, RS, curves, res, shot, p, frames_traza)
        gid_map.update({t: fila["candidato"] for t in G.traza_id})
        cands.append(fila)
        aus.extend(filas_aus)
    cand = pd.DataFrame(cands)
    tr["candidato"] = tr.traza_id.map(gid_map).fillna("")
    R_ = pd.DataFrame(rel)
    if not R_.empty:
        R_["candidato_angosta"] = R_.traza_angosta.map(gid_map)
        R_["candidato_ancho"] = R_.contenida_en.map(gid_map)
        R_ = R_[R_.candidato_angosta != R_.candidato_ancho]
    return dict(desfases=off, candidatos=cand, relaciones=R_, ausencias=pd.DataFrame(aus), trazas=tr,
                aristas=E, curvas=curves, residuales=RS)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Paso 2c: cruce de trazas entre espectrómetros (sin asignación).")
    ap.add_argument("--shot", type=int, required=True)
    ap.add_argument("--base", default=".", help="carpeta con shot_NNNNN/")
    from spectral_id.rutas import CAL_CSV
    ap.add_argument("--cal", default=str(CAL_CSV))
    ap.add_argument("--no-download", action="store_true")
    a = ap.parse_args()
    df, data, _ = deteccion.run_shot(a.base, a.shot, a.cal, auto_download=not a.no_download)
    df = deteccion.link_traces(df)
    R = cross_match(df, deteccion.traces_table(df), data, a.shot)
    for k in ("desfases", "candidatos", "ausencias", "relaciones", "trazas"):
        R[k].to_csv(f"{k}_{a.shot}.csv", index=False)
    pd.set_option("display.width", 200)
    print(R["desfases"].drop(columns="anclas").round(3).to_string(index=False))
    print(R["candidatos"].categoria.value_counts().to_string())
    print(f"\n→ desfases_/candidatos_/ausencias_/relaciones_/trazas_{a.shot}.csv")
