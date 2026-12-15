from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from . import deteccion
from .gas import iones_del_gas
from .parametros import DET


@dataclass
class FasesParams:
    azul_nm: tuple = (400.0, 520.0)
    rojo_nm: tuple = (580.0, 720.0)
    plasma_frac: float = 0.05
    transicion_min: float = 1.5
    snr_min: float = 5.0
    cambio_igual: float = 1.5
    despues_luz_min: float = 0.2
    banda_min_nm: float = 30.0
    snr_rojo_min: float = 10.0


def _sesgo(res, esp):
    from .consultas import sesgo_de
    return sesgo_de(res, esp)


def color_por_frame(res, esp: str = "IRVISUV", p: Optional[FasesParams] = None) -> pd.DataFrame:
    p = p or FasesParams()
    sd = res.data.get(esp)
    if sd is None or sd.spectra is None or sd.timing is None:
        return pd.DataFrame()
    dp = deteccion.DetParams(**DET)
    wl = np.asarray(sd.wl, float) - _sesgo(res, esp)
    az = (wl > p.azul_nm[0]) & (wl < p.azul_nm[1])
    ro = (wl > p.rojo_nm[0]) & (wl < p.rojo_nm[1])
    cubre = lambda m: float(wl[m].max() - wl[m].min()) if m.any() else 0.0
    if cubre(az) < p.banda_min_nm or cubre(ro) < p.banda_min_nm:
        C = pd.DataFrame()
        C.attrs["motivo"] = (f"{esp} no cubre las dos bandas (azul {p.azul_nm[0]:.0f}–{p.azul_nm[1]:.0f} nm: "
                             f"{cubre(az):.0f} nm; roja {p.rojo_nm[0]:.0f}–{p.rojo_nm[1]:.0f} nm: {cubre(ro):.0f} nm)")
        return C
    bandas = (f"bandas usadas: azul {wl[az].min():.0f}–{wl[az].max():.0f} nm, roja {wl[ro].min():.0f}–{wl[ro].max():.0f} nm")
    tm = sd.timing
    filas = []
    for k in range(sd.spectra.shape[0]):
        y = np.asarray(sd.spectra[k], float)
        r = y - deteccion.baseline(y, dp)
        ruido = 1.4826 * float(np.median(np.abs(r - np.median(r))))
        filas.append(dict(sigma_azul=ruido * np.sqrt(az.sum()), sigma_rojo=ruido * np.sqrt(ro.sum()), frame=k, t_ini_ms=float(tm.t_desc_ini_ms.iloc[k]), t_fin_ms=float(tm.t_desc_fin_ms.iloc[k]),
                          t_ms=float(tm.t_desc_centro_ms.iloc[k]),
                          hora_incierta_ms=float(tm.hora_incierta_ms.iloc[k]) if "hora_incierta_ms" in tm else 0.0,
                          fuera=bool(tm.fuera_de_descarga.iloc[k]) if "fuera_de_descarga" in tm else False,
                          azul=float(r[az].sum()) if az.any() else np.nan, rojo=float(r[ro].sum()) if ro.any() else np.nan,
                          saturados=int((y[az | ro] >= dp.sat_level).sum())))
    C = pd.DataFrame(filas)
    luz = (C.azul.clip(lower=0) + C.rojo.clip(lower=0))
    pl_unica = deteccion.plasma_de(res.data, esp) if len(C) >= 4 else np.ones(len(C), bool)
    C["plasma"] = ((luz >= p.plasma_frac * luz.max()) & ~C.fuera & (C.rojo >= p.snr_rojo_min * C.sigma_rojo)
                   & pl_unica if luz.max() > 0 else False)
    C["azul_sobre_rojo"] = np.where(C.plasma & (C.rojo > 0), C.azul / C.rojo, np.nan)
    C["azul_sobre_rojo_err"] = np.abs(C.azul_sobre_rojo) * np.sqrt((C.sigma_azul / C.azul.abs().clip(lower=1e-9)) ** 2
                                                                   + (C.sigma_rojo / C.rojo.abs().clip(lower=1e-9)) ** 2)
    C["azul_sobre_rojo_err"] = np.where(C.azul.abs() < 3 * C.sigma_azul, C.sigma_azul / C.rojo.abs().clip(lower=1e-9),
                                        C.azul_sobre_rojo_err)
    C["luz_rel"] = luz / luz.max() if luz.max() > 0 else np.nan
    C["que_pasa"] = ""
    C.attrs["bandas"] = bandas
    return C


def proponer_frames(C: pd.DataFrame, p: Optional[FasesParams] = None):
    p = p or FasesParams()
    P = C[C.plasma & C.azul_sobre_rojo.notna()]
    if P.empty:
        return None, None, False, "no hay frames con plasma en este espectrómetro"
    if len(P) == 1:
        k = int(P.frame.iloc[0])
        return k, k, False, (f"un solo frame con plasma (frame {k}, de {C.t_fin_ms[k] - C.t_ini_ms[k]:.0f} ms): no se "
                             f"pueden separar antes y después; azul/rojo {float(C.azul_sobre_rojo[k]):.2f}")
    ka = int(P.frame.iloc[0])
    Pd = P[P.luz_rel >= p.despues_luz_min]
    kd = int((Pd if len(Pd) else P).pipe(lambda X: X.loc[X.azul_sobre_rojo.idxmax(), "frame"]))
    ra, rd = float(C.azul_sobre_rojo[ka]), float(C.azul_sobre_rojo[kd])
    hay = kd != ka and ra > 0 and rd / ra >= p.transicion_min
    txt = (f"azul/rojo pasa de {ra:.2f} (frame {ka}) a {rd:.2f} (frame {kd}): ×{rd / ra:.1f}" if ra > 0 else
           f"azul/rojo máximo {rd:.2f} (frame {kd})")
    return ka, kd, hay, txt


BARRIDO_EMTRAIC = ((46996, 350, 0.114), (47002, 500, 0.230), (46999, 600, 0.282), (46994, 700, 0.327))
UMBRAL_EMTRAIC = 0.25


def comparar_con_emtraic(res, esp, rd) -> str:
    if esp != "IRVISUV" or "He" not in str(res.gas or "") or "H" in str(res.gas or "").replace("He", ""):
        return ""
    ref = " · ".join(f"{u} V {v:.2f}" for _, u, v in BARRIDO_EMTRAIC)
    lado = "CON" if rd >= UMBRAL_EMTRAIC else "SIN"
    return (f"azul/rojo máx {rd:.2f}: parecido a los shots {lado} transición del barrido EMTRAIC (He, IRVISUV: {ref};"
            f" transición sobre ~550 V ≈ {UMBRAL_EMTRAIC}; el cociente sube gradual, no es un umbral nítido)")


UMBRAL_DUDOSA = 0.18
SUBE_MIN = 1.8
IONES_O = (("O II", (441.6, 434.9)), ("O III", (559.2,)), ("O V", (650.0, 646.6)))
NOMBRE_NIVEL = {0: "sin O", 1: "O II", 2: "O III", 3: "O V"}
COLOR_NIVEL = {0: "#bdbdbd", 1: "#fdd49e", 2: "#fc8d59", 3: "#b30000"}


def modo_de(res) -> str:
    return "He" if "He" in str(res.gas or "") else "H"


def categoria_he(ra, rd, esp) -> str:
    if esp != "IRVISUV" or not np.isfinite(rd):
        return ""
    if rd >= UMBRAL_EMTRAIC and np.isfinite(ra) and ra > 0 and rd / ra >= SUBE_MIN:
        return "con transición"
    return "dudosa" if rd >= UMBRAL_DUDOSA else "sin transición"


def etiquetas(modo, categoria) -> tuple:
    if modo == "H":
        return "comienzo", "mayor temperatura"
    if categoria == "con transición":
        return "antes de la transición", "después de la transición"
    if categoria == "dudosa":
        return "antes", "después (transición dudosa)"
    if categoria == "sin transición":
        return "comienzo", "máximo azul/rojo (sin transición de color)"
    return "antes", "después"


def escalera_oxigeno(res, esp, C):
    from .consultas import evolucion_traza_err
    sd = res.data[esp]
    tm = sd.timing
    tc = ((tm.t_desc_ini_ms + tm.t_desc_fin_ms) / 2).to_numpy(float)
    niv = np.zeros(len(tm), int)
    luz_ov = np.zeros(len(tm))
    A = res.asignaciones
    Cc = res.cruce.get("candidatos")
    tr_de = ({c.candidato: [t.strip() for t in str(c.trazas).split(",") if t.strip()] for c in Cc.itertuples()}
             if isinstance(Cc, pd.DataFrame) else {})
    P = res.peaks[(res.peaks.tipo != "suma") & (res.peaks.forma != "impulso")]
    for nivel, (ion, lams) in enumerate(IONES_O, start=1):
        cands = []
        for r in A.itertuples():
            nom = str(_identificado(r)[1] or r.mejor or "").replace("*", "")
            if (nom.startswith(ion + " ") and any(abs(r.lam_obs - l) < 0.4 for l in lams) and r.n_frames >= 2):
                cands.append(r)
        for r in cands:
            for x in P[P.traza_id.isin(tr_de.get(r.candidato, [r.traza_rep]))].itertuples():
                t2 = res.data[x.espectrometro].timing
                k = int(np.argmin(np.abs(tc - (t2.t_desc_ini_ms.iloc[x.frame] + t2.t_desc_fin_ms.iloc[x.frame]) / 2)))
                niv[k] = max(niv[k], nivel)
        if ion == "O V" and cands:
            r = max(cands, key=lambda q: q.snr_max)
            if isinstance(r.traza_rep, str):
                t_, I_, *_ = evolucion_traza_err(res, r.traza_rep)
                luz_ov = np.interp(tc, np.asarray(t_, float), np.clip(np.asarray(I_, float), 0, None))
    pl = C.plasma.to_numpy(bool) if "plasma" in C else np.ones(len(tm), bool)
    m = luz_ov[pl].max() if pl.any() else 0
    return niv, (luz_ov / m if m > 0 else luz_ov)


def proponer_frames_h(C: pd.DataFrame, niv, luz_ov):
    P = C[C.plasma]
    if P.empty:
        return None, None, "no hay frames con plasma en este espectrómetro"
    rmax = P.rojo.max()
    ka = int(next((r.frame for r in P.itertuples() if r.rojo >= 0.3 * rmax), P.frame.iloc[0]))
    ks = P.frame.to_numpy(int)
    nmax = int(niv[ks].max())
    if nmax == 3:
        kd = int(ks[np.argmax(luz_ov[ks])])
    else:
        cand = ks[niv[ks] == nmax]
        kd = int(cand[np.argmax(C.luz_rel.to_numpy(float)[cand])])
    txt = (f"plasma de H: el ion de oxígeno más alto que se alcanza es {NOMBRE_NIVEL[nmax]}"
           + (" (plasma caliente)" if nmax == 3 else " (no llega a O V)")
           + f" · comienzo frame {ka}, mayor temperatura frame {kd}")
    return ka, kd, txt


def describir_frames(C: pd.DataFrame, ka, kd, modo: str = "He", etq=("antes", "después"), niv=None) -> pd.DataFrame:
    C = C.copy()
    P = C[C.plasma]
    k_ult = int(P.frame.iloc[-1]) if len(P) else -1
    for i, r in C.iterrows():
        k = int(r.frame)
        if r.fuera:
            q = "fuera de la descarga (no se usa)"
        elif not r.plasma:
            q = "sin plasma" if (ka is None or k < ka) else "plasma apagado"
        elif k == ka and k == kd:
            q = f"{etq[0].upper()} y {etq[1].upper()} (un solo frame con plasma)"
        elif modo == "H":
            ion = NOMBRE_NIVEL[int(niv[k])] if niv is not None else ""
            q = (f"{etq[0].upper()}: domina el hidrógeno" if k == ka else f"{etq[1].upper()}: máximo de O V" if k == kd
                 and niv is not None and niv[k] == 3 else f"{etq[1].upper()}" if k == kd else "apagándose" if k == k_ult else "")
            q = (q + " · " if q else "") + f"ion de O más alto: {ion}"
        elif k == ka:
            q = f"{etq[0].upper()}: domina el gas (rojo)"
        elif k == kd:
            q = f"{etq[1].upper()}: máximo de las impurezas (azul)"
        elif ka is not None and kd is not None and ka < k < kd:
            q = "cambiando"
        elif k == k_ult:
            q = "apagándose"
        else:
            q = "después del máximo azul"
        if r.saturados:
            q += f" · {int(r.saturados)} px saturados (la luz medida es una cota baja)"
        if r.hora_incierta_ms > 0:
            q += f" · hora incierta (hasta {r.hora_incierta_ms:.2f} ms antes)"
        C.at[i, "que_pasa"] = q
    return C


def _serie(res, cand, esp):
    from .consultas import evolucion_traza_err, traza_en
    tid = traza_en(res, cand, esp)
    if tid is None:
        return None
    t, I, sat, sig, _ = evolucion_traza_err(res, tid)
    return np.asarray(I, float), np.asarray(sig, float), np.asarray(sat, bool)


from .resultado import identificado as _identificado


def referencia(res, esp, ka, kd, p: Optional[FasesParams] = None):
    p = p or FasesParams()
    iones = set(iones_del_gas(res.gas or ""))
    A = res.asignaciones
    mejor, valor = None, -np.inf
    for r in A.itertuples():
        if _identificado(r)[0] not in iones or r.nivel not in ("línea", "ion"):
            continue
        s = _serie(res, r.candidato, esp)
        if s is None:
            continue
        I, sg, sat = s
        if sat[ka] or sat[kd] or I[ka] / sg[ka] < p.snr_min or I[kd] / sg[kd] < p.snr_min:
            continue
        v = min(I[ka], I[kd])
        if v > valor:
            mejor, valor = r.candidato, v
    return mejor


def lineas_antes_despues(res, esp, ka, kd, ref, p: Optional[FasesParams] = None) -> pd.DataFrame:
    p = p or FasesParams()
    from .consultas import traza_en
    A = res.asignaciones
    sr = _serie(res, ref, esp) if ref else None
    filas = []
    for r in A.itertuples():
        s = _serie(res, r.candidato, esp)
        if s is None:
            continue
        I, sg, sat = s
        tid = traza_en(res, r.candidato, esp)
        Pd = res.peaks[(res.peaks.traza_id == tid) & (res.peaks.tipo != "suma") & (res.peaks.forma != "impulso")]
        det = {int(k): float(v) for k, v in Pd.groupby("frame").snr.max().items()}

        def por(k, I=I, sg=sg, sat=sat, det=det):
            if sat[k]:
                return ""
            d_ = k in det
            i_ = bool(sg[k] > 0 and I[k] / sg[k] >= p.snr_min)
            return "las dos" if d_ and i_ else "detección" if d_ else "integral" if i_ else ""
        por_a, por_d = por(ka), por(kd)
        pa, pd_ = bool(por_a), bool(por_d)
        if not (pa or pd_ or sat[ka] or sat[kd]):
            continue
        crece = np.nan
        if sr is not None and pa and pd_:
            crece = (I[kd] / sr[0][kd]) / (I[ka] / sr[0][ka])
        if sat[ka] or sat[kd]:
            cambio = "saturada (no se compara)"
        elif pd_ and not pa:
            cambio = "solo después"
        elif pa and not pd_:
            cambio = "solo antes"
        elif not np.isfinite(crece):
            cambio = "—"
        elif crece >= p.cambio_igual:
            cambio = "crece"
        elif crece <= 1 / p.cambio_igual:
            cambio = "baja"
        else:
            cambio = "igual"
        rel_d = float(I[kd] / sr[0][kd]) if sr is not None and sr[0][kd] > 0 else float(I[kd])
        ion_i, txt_i, corto_i = _identificado(r)
        filas.append(dict(candidato=r.candidato, lam=float(r.lam_obs), brillo_despues=rel_d, mejor=r.mejor if isinstance(r.mejor, str) else "",
                          ion=ion_i, identificado=txt_i, nombre_corto=corto_i, nivel=r.nivel,
                          es_referencia=r.candidato == ref, antes=pa, despues=pd_,
                          I_antes=float(I[ka]), I_despues=float(I[kd]), snr_antes=float(I[ka] / sg[ka]) if sg[ka] else np.nan,
                          snr_despues=float(I[kd] / sg[kd]) if sg[kd] else np.nan, saturada=bool(sat[ka] or sat[kd]),
                          crece_x=crece, cambio=cambio, por_antes=por_a, por_despues=por_d,
                          snr_det_antes=det.get(ka, np.nan), snr_det_despues=det.get(kd, np.nan)))
    L = pd.DataFrame(filas)
    return L.sort_values("lam").reset_index(drop=True) if not L.empty else L


def resumen_por_ion(L: pd.DataFrame) -> pd.DataFrame:
    if L.empty:
        return pd.DataFrame()
    G = L[L.ion != ""].groupby("ion")
    R = pd.DataFrame({"lineas": G.size(),
                      "solo_despues": G.cambio.apply(lambda c: int((c == "solo después").sum())),
                      "solo_antes": G.cambio.apply(lambda c: int((c == "solo antes").sum())),
                      "crece_mediana_x": G.crece_x.median(),
                      "longitudes_nm": G.lam.apply(lambda s: ", ".join(f"{v:.1f}" for v in sorted(s)))})
    R["_o"] = R.solo_despues * 100 + R.crece_mediana_x.fillna(0)
    return R.sort_values(["_o", "lineas"], ascending=False).drop(columns="_o").reset_index()


def espectros(res, esp, ka, kd, ref):
    sd = res.data[esp]
    dp = deteccion.DetParams(**DET)
    wl = np.asarray(sd.wl, float) - _sesgo(res, esp)
    out = []
    sr = _serie(res, ref, esp) if ref else None
    for k in (ka, kd):
        y = np.asarray(sd.spectra[k], float)
        r = y - deteccion.baseline(y, dp)
        esc = float(sr[0][k]) if sr is not None and sr[0][k] > 0 else float(np.nanmax(r)) or 1.0
        out.append(r / esc)
    sat = [np.asarray(sd.spectra[k]) >= dp.sat_level for k in (ka, kd)]
    return wl, out[0], out[1], sat


def analizar(res, esp: str = "IRVISUV", ka=None, kd=None, p: Optional[FasesParams] = None):
    p = p or FasesParams()
    C = color_por_frame(res, esp, p)
    if C.empty:
        return dict(ok=False, texto=C.attrs.get("motivo", f"{esp}: sin datos en este shot"))
    modo = modo_de(res)
    niv, luz_ov = escalera_oxigeno(res, esp, C) if modo == "H" else (None, None)
    if modo == "H":
        pa, pd_, txt = proponer_frames_h(C, niv, luz_ov); hay = False
    else:
        pa, pd_, hay, txt = proponer_frames(C, p)
    auto = ka is None and kd is None
    ka = pa if ka is None else int(ka)
    kd = pd_ if kd is None else int(kd)
    if ka is None or kd is None or (auto and ka == kd):
        return dict(ok=False, C=describir_frames(C, ka, kd, modo, etiquetas(modo, ""), niv), texto=txt, modo=modo)
    if not auto:
        ra, rd = C.azul_sobre_rojo[ka], C.azul_sobre_rojo[kd]
        txt = (f"frames elegidos a mano: antes {ka}, después {kd} · azul/rojo {ra:.2f} → {rd:.2f}"
               if np.isfinite(ra) and np.isfinite(rd) and ra > 0 else f"frames elegidos a mano: antes {ka}, después {kd}")
    P_ = C[C.plasma]
    cat = categoria_he(float(C.azul_sobre_rojo[pa]) if pa is not None else np.nan,
                       float(P_.azul_sobre_rojo.max()) if len(P_) else np.nan, esp) if modo == "He" else ""
    etq = etiquetas(modo, cat)
    C = describir_frames(C, ka, kd, modo, etq, niv)
    ref = referencia(res, esp, ka, kd, p)
    L = lineas_antes_despues(res, esp, ka, kd, ref, p)
    R = resumen_por_ion(L)
    A = res.asignaciones.set_index("candidato")
    nref = (f"{A.loc[ref, 'mejor']} ({A.loc[ref, 'lam_obs']:.1f} nm)" if ref else
            "ninguna (ninguna línea del gas sin saturar en los dos frames: «crece ×» no se calcula)")
    cmp_ = comparar_con_emtraic(res, esp, float(C.azul_sobre_rojo.max()))
    return dict(ok=True, esp=esp, C=C, L=L, R=R, ka=ka, kd=kd, crecen_impurezas=hay, texto=txt, ref=ref,
                nombre_ref=nref, emtraic=cmp_, modo=modo, categoria=cat, etiquetas=etq, nivel_o=niv, luz_ov=luz_ov)


def texto_resumen(F) -> str:
    if not F.get("ok"):
        return F.get("texto", "")
    L, R = F["L"], F["R"]
    cab = (["SHOT DE H: no hay transición de color (Hα domina la banda roja). Se muestra cuándo se calentó el plasma: "
            "ion de oxígeno más alto por frame (O II → O III → O V). Termómetro cualitativo: no da T_e."]
           if F.get("modo") == "H" else
           [f"SHOT DE He · {F['categoria'].upper()} (azul/rojo máx. {np.nanmax(F['C'].azul_sobre_rojo):.2f}; con transición ≥ "
            f"{UMBRAL_EMTRAIC} y ×{SUBE_MIN}; dudosa ≥ {UMBRAL_DUDOSA}). Regla práctica del barrido EMTRAIC, no una prueba: "
            "la transición se confirma con la cámara rápida o las sondas."] if F.get("categoria") else [])
    s = cab + [f"{F['esp']} · {F['texto']}", F["C"].attrs.get("bandas", "")] + ([F["emtraic"]] if F.get("emtraic") else []) + [
         f"referencia (gas de trabajo): {F['nombre_ref']}",
         f"líneas: {len(L)} · solo después {int((L.cambio == 'solo después').sum())} · crecen {int((L.cambio == 'crece').sum())}"
         f" · igual {int((L.cambio == 'igual').sum())} · bajan {int((L.cambio == 'baja').sum())} · solo antes "
         f"{int((L.cambio == 'solo antes').sum())} · saturadas {int(L.saturada.sum())}"]
    if not R.empty:
        s.append("por ion: " + " · ".join(
            f"{r.ion} {int(r.lineas)}" + (f" (×{r.crece_mediana_x:.1f})" if np.isfinite(r.crece_mediana_x) else "")
            + (f" [{int(r.solo_despues)} solo después]" if r.solo_despues else "") for r in R.head(12).itertuples()))
    return "\n".join(s)


COLOR_REF = "0.15"
COLOR_GAS = "0.5"
COLOR_OTRA = "#24476b"
COLOR_SIN = "0.6"
SEP_PX = 11.0


COLOR_IMPULSO = "#d63384"


def _items_rotulos(L, colores, gas_i, wl, ya, yd, ytop, B=None, C_=None, imp=None):
    items = []
    for r in L.itertuples():
        i = int(np.argmin(abs(wl - r.lam)))
        y = float(np.nanmax(np.r_[ya[max(0, i - 3):i + 4], yd[max(0, i - 3):i + 4]]))
        corto = getattr(r, "nombre_corto", None)
        if corto is None:
            corto = " ".join(str(r.mejor).split()[:2]) if r.mejor else ""
        if r.candidato in colores and not r.es_referencia:
            pri, col, txt = 0, colores[r.candidato], f"{corto} {r.lam:.1f}"
        elif r.es_referencia:
            pri, col, txt = 1, COLOR_REF, f"{corto} {r.lam:.1f} (ref.)"
        elif r.ion in gas_i:
            pri, col, txt = 2, COLOR_GAS, f"{corto} {r.lam:.1f}"
        elif r.ion:
            pri, col, txt = 3, COLOR_OTRA, f"{corto} {r.lam:.1f}"
        else:
            pri, col, txt = 4, COLOR_SIN, (f"{corto}? {r.lam:.1f}" if corto else f"? {r.lam:.1f}")
        b = (B or {}).get(r.candidato, {})
        comp = (C_ or {}).get(r.candidato, {})
        if b.get("es_bulto") or comp.get("estado") == "ok":
            from .bultos import rotulo
            from .composicion import resumen_corto
            rc = resumen_corto(comp)
            n_est = (int(comp["iones"].nivel.isin(["confirmado", "probable"]).sum()) if comp.get("estado") == "ok" else 0)
            if b.get("es_bulto"):
                txt = f"bulto {r.lam:.1f}: {rc}" if rc and rc != "?" else rotulo(b, r.lam)
            elif n_est >= 2:
                txt = f"mezcla {r.lam:.1f}: {rc}"
        ni = (imp or {}).get(r.candidato, "")
        col_marca = col
        if ni:
            col, txt = COLOR_IMPULSO, txt + " ⚠"
        cr = f" (×{r.crece_x:.1f} respecto de la referencia)" if np.isfinite(r.crece_x) else ""
        _dt = lambda s_: f", detectado SNR {s_:.1f}" if np.isfinite(s_) else ""
        _id = getattr(r, "identificado", "") or ""
        tip = ((f"{_id} (nivel {r.nivel}) · mejor hipótesis: {r.mejor or '—'}" if _id and _id != r.mejor
                else f"{r.mejor or 'sin asignación'} · nivel: {r.nivel}") + f" · observada {r.lam:.2f} nm\n"
               f"antes: {'sí' if r.antes else 'no'} (I/σ {r.snr_antes:.0f}{_dt(r.snr_det_antes)}) · "
               f"después: {'sí' if r.despues else 'no'} (I/σ {r.snr_despues:.0f}{_dt(r.snr_det_despues)})\n{r.cambio}{cr} · después = {r.brillo_despues:.2f} × la referencia"
               + (f"\n⚠ {ni}" if ni else "")
               + ("\n(curva en el gráfico de arriba)" if pri == 0 else "") + ("\n(es la referencia del gas)" if pri == 1 else "")
               + (f"\nBULTO ({b.get('clase_ancho', '')}): {b['ancho_nm']:.2f} nm = {b['veces']:.1f} × el instrumento; dentro podría haber: "
                  + ", ".join(f"{c.ion} {c.wl:.2f}" for c in b["componentes"].head(4).itertuples())
                  if b.get("es_bulto") and not b["componentes"].empty else "")
               + (("\n" + comp.get("texto", "")) if comp.get("estado") == "ok" else "")
               + (("\nuna línea por cabeza: " if b.get("metodo") == "cabezas" else "\nel espectrómetro más fino ve: ")
                  + " · ".join((f"{q.ion} {q.wl_linea:.2f}" if q.ion else "?") + f" (en {q.lam:.2f}"
                               + (f", {q.origen}" if b.get("metodo") == "fino" else "") + ")"
                               for q in b["lineas"].sort_values("lam").itertuples())
                  if b.get("es_bulto") and b.get("metodo") in ("cabezas", "fino") else ""))
        items.append(dict(candidato=r.candidato, lam=float(r.lam), y=min(y, ytop * 0.92), texto=txt, color=col,
                          color_marca=col_marca,
                          bulto=bool(b.get("es_bulto")), estructura=comp.get("estado") == "ok" and not b.get("es_bulto"),
                          prioridad=pri, brillo=float(r.brillo_despues), usada_arriba=pri == 0, tip=tip))
    items.sort(key=lambda it: (min(it["prioridad"], 2) if it["prioridad"] < 4 else 4, -it["brillo"]))
    return items


def _colocar_rotulos(ax):
    for t in getattr(ax, "_fases_textos", []):
        try:
            t.remove()
        except Exception:
            pass
    x0, x1 = ax.get_xlim()
    ppn = ax.bbox.width / max(x1 - x0, 1e-9)
    sep = SEP_PX / max(ppn, 1e-9)
    puestos, textos = [], []
    for it in getattr(ax, "_fases_items", []):
        if not (x0 <= it["lam"] <= x1) or any(abs(it["lam"] - q) < sep for q in puestos):
            continue
        puestos.append(it["lam"])
        textos.append(ax.annotate(it["texto"], (it["lam"], it["y"]), xytext=(0, 5), textcoords="offset points",
                                  fontsize=6.5, ha="center", va="bottom", rotation=90, color=it["color"],
                                  fontweight="bold" if it["prioridad"] <= 1 else "normal",
                                  fontstyle="italic" if it["prioridad"] == 4 else "normal", annotation_clip=True))
    ax._fases_textos = textos
    n_oc = sum(1 for it in getattr(ax, "_fases_items", []) if x0 <= it["lam"] <= x1) - len(textos)
    if getattr(ax, "_fases_aviso", None) is not None:
        try:
            ax._fases_aviso.remove()
        except Exception:
            pass
    ax._fases_aviso = (ax.text(0.995, 0.97, f"{n_oc} nombres ocultos: acercar con la lupa", transform=ax.transAxes,
                               ha="right", va="top", fontsize=7, color="0.4") if n_oc > 0 else None)


COLOR_ELEMENTO = {"He": "#7f7f7f", "H": "#6a3d9a", "N": "#1f77b4", "O": "#d62728", "C": "#2ca02c", "Cl": "#ff7f0e"}


def _elemento(ion: str) -> str:
    return str(ion or "").replace("*", "").split()[0] if ion else ""


def _rotulos_panel(ax, wl, y, L, cual, ytop, gas_i, max_n=16):
    if L.empty:
        return []
    M = L[L[cual] & (L.nombre_corto.astype(str) != "")].copy() if "nombre_corto" in L else L.iloc[:0]
    if M.empty:
        return []
    M["y"] = [float(np.nanmax(y[max(0, i - 3):i + 4])) for i in (np.argmin(np.abs(wl - l)) for l in M.lam)]
    M = M[(M.lam >= ax.get_xlim()[0]) & (M.lam <= ax.get_xlim()[1])].sort_values("y", ascending=False).head(max_n)
    M = M.sort_values("lam")
    grupos = []
    for r in M.itertuples():
        if grupos and r.ion and r.ion == grupos[-1][0].ion and r.lam - grupos[-1][-1].lam < 5:
            grupos[-1].append(r)
        else:
            grupos.append([r])
    usados, puntos = [], []
    for g in grupos:
        a = max(g, key=lambda q: q.y)
        txt = (str(a.nombre_corto) + (f" {a.lam:.1f}" if len(g) == 1 else f" ×{len(g)}"))
        yy = min(a.y, ytop * 0.9)
        if a.y > ytop:
            txt = "↑ " + txt
        niv = sum(1 for u in usados if abs(u - a.lam) < (ax.get_xlim()[1] - ax.get_xlim()[0]) / 28)
        usados.append(a.lam)
        col = COLOR_ELEMENTO.get(_elemento(a.ion), "#24476b") if a.ion else "0.5"
        ax.annotate(txt, (a.lam, yy), xytext=(0, 4 + 11 * niv), textcoords="offset points", ha="center", va="bottom",
                    fontsize=8, color=col, fontweight="bold" if a.ion in gas_i else "normal",
                    arrowprops=dict(arrowstyle="-", color="0.75", lw=0.5) if niv else None, annotation_clip=True)
        for q in g:
            cr = f" · ×{q.crece_x:.1f} respecto de la referencia" if np.isfinite(q.crece_x) else ""
            puntos.append((q.lam, min(q.y, ytop * 0.9), f"{q.identificado or q.mejor} (nivel {q.nivel}) · {q.lam:.2f} nm\n"
                           f"{q.cambio}{cr}", q.candidato))
    return puntos


def dibujar(fig, res, F, ip=None):
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, Normalize
    from matplotlib.patches import Patch
    fig.clear()
    if not F.get("ok"):
        ax = fig.add_subplot(111); ax.text(0.5, 0.5, F.get("texto", ""), ha="center", va="center", wrap=True); ax.axis("off")
        return None
    esp, C, L, ka, kd, ref = F["esp"], F["C"], F["L"], F["ka"], F["kd"], F["ref"]
    modo, etq = F.get("modo", "He"), F.get("etiquetas", ("antes", "después"))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.0, 1.35, 1.35], hspace=0.45)
    ax0 = fig.add_subplot(gs[0]); axa = fig.add_subplot(gs[1]); axd = fig.add_subplot(gs[2], sharex=axa, sharey=axa)
    P = C[C.plasma]
    if ip is not None and len(ip):
        a2 = ax0.twinx()
        a2.fill_between(ip.time_ms, 0, ip.Ip, color="0.9", zorder=0, lw=0)
        a2.set_ylabel("Ip [kA]", color="0.55", fontsize=8); a2.tick_params(axis="y", colors="0.55", labelsize=7)
        ax0.set_zorder(a2.get_zorder() + 1); ax0.patch.set_visible(False)
    if modo == "H":
        niv, lov = F["nivel_o"], F["luz_ov"]
        alt = {int(r.frame): max(float(lov[int(r.frame)]), 0.04) for r in P.itertuples()}
        col = {k: COLOR_NIVEL[int(niv[k])] for k in alt}
        ax0.set_ylabel("luz de O V\n(rel. a su máx.)", fontsize=8); ax0.set_ylim(0, 1.4)
        ax0.legend(handles=[Patch(color=c, label=NOMBRE_NIVEL[n]) for n, c in COLOR_NIVEL.items()], title="ion de O más alto",
                   ncol=4, fontsize=7, title_fontsize=7, loc="upper left")
        titulo = f"Shot de H · ¿cuándo se calentó el plasma? · ion de oxígeno más alto en cada frame ({esp}; todos los espectrómetros)"
    else:
        cm = LinearSegmentedColormap.from_list("rojo_azul", ["#c62828", "#9e9e9e", "#1565c0"])
        fija = esp == "IRVISUV"
        nrm = TwoSlopeNorm(vmin=0, vcenter=UMBRAL_EMTRAIC, vmax=0.4) if fija else Normalize(0, max(P.azul_sobre_rojo.max(), 1e-9))
        alt = {int(r.frame): float(r.azul_sobre_rojo) for r in P.itertuples() if np.isfinite(r.azul_sobre_rojo)}
        col = {k: cm(nrm(min(v, 0.4) if fija else v)) for k, v in alt.items()}
        top = max(0.42 if fija else 0, max(alt.values(), default=0.1) * 1.3)
        ax0.set_ylim(0, top); ax0.set_ylabel("azul / rojo", fontsize=8)
        if fija:
            ax0.axhline(UMBRAL_EMTRAIC, color="0.4", ls=":", lw=0.8)
            ax0.text(0.995, UMBRAL_EMTRAIC, f" {UMBRAL_EMTRAIC} (EMTRAIC)", transform=ax0.get_yaxis_transform(), fontsize=7,
                     color="0.4", va="bottom", ha="right")
        cat = F.get("categoria") or ""
        titulo = (f"Shot de He · color del plasma en cada frame ({esp}: luz {C.attrs.get('bandas', '').replace('bandas usadas: ', '')})"
                  + (f" · {cat.upper()}" if cat else " · escala relativa (los umbrales valen solo en el IRVISUV)"))
    for k, h in alt.items():
        r = C.loc[C.frame == k].iloc[0]
        w = (r.t_fin_ms - r.t_ini_ms) * 0.9
        ax0.bar((r.t_ini_ms + r.t_fin_ms) / 2, h, width=w, color=col[k], edgecolor="k" if k in (ka, kd) else "none", lw=2)
        if k in (ka, kd):
            ax0.text((r.t_ini_ms + r.t_fin_ms) / 2, h + ax0.get_ylim()[1] * 0.03, (etq[0] if k == ka else etq[1]).split(" (")[0].upper(),
                     ha="center", va="bottom", fontsize=8, fontweight="bold", color="#444" if k == ka else ("#b30000" if modo == "H" else "#1565c0"))
    if len(P):
        ax0.set_xlim(P.t_ini_ms.min() - 1.5, P.t_fin_ms.max() + 1.5)
    ax0.set_xlabel("tiempo [ms]", fontsize=8); ax0.tick_params(labelsize=7)
    ax0.set_title(titulo, fontsize=9, loc="left")
    wl, ya, yd, sat = espectros(res, esp, ka, kd, ref)
    lo, hi = (max(wl.min(), 380.0), min(wl.max(), 720.0)) if esp == "IRVISUV" else (wl.min(), wl.max())
    gas_i = set(iones_del_gas(res.gas or ""))
    zona = (wl >= lo) & (wl <= hi)
    imp = L[(~L.ion.isin(gas_i)) & (L.lam >= lo) & (L.lam <= hi)] if not L.empty else L
    alto = lambda l: float(np.nanmax(np.r_[ya[max(0, np.argmin(np.abs(wl - l)) - 2):np.argmin(np.abs(wl - l)) + 3],
                                           yd[max(0, np.argmin(np.abs(wl - l)) - 2):np.argmin(np.abs(wl - l)) + 3]]))
    alto_imp = max([alto(l) for l in imp.lam] or [0.0])
    alto_todo = float(np.nanmax(np.r_[ya[zona], yd[zona]])) if zona.any() else 1.0
    ytop = float(np.clip(alto_imp * 1.8, 0.15 * alto_todo, 1.15 * alto_todo)) if alto_imp > 0 else 1.15 * alto_todo
    ytop = max(ytop, 1e-9)
    puntos = {}
    for ax, y, k, nombre, colr, cual in ((axa, ya, ka, etq[0], "#c62828" if modo == "He" else "#555555", "antes"),
                                          (axd, yd, kd, etq[1], "#1565c0" if modo == "He" else "#b30000", "despues")):
        ax.plot(wl, y, color=colr, lw=0.9)
        s_ = sat[0] if cual == "antes" else sat[1]
        if s_.any():
            ax.plot(wl[s_], np.full(s_.sum(), ytop * 0.02), "|", color="k", ms=6)
        ax.set_xlim(lo, hi); ax.set_ylim(-0.04 * ytop, ytop)
        r = C.loc[C.frame == k].iloc[0]
        extra = (f" · azul/rojo {r.azul_sobre_rojo:.2f}" if modo == "He" and np.isfinite(r.azul_sobre_rojo) else
                 f" · ion de O más alto: {NOMBRE_NIVEL[int(F['nivel_o'][k])]}" if modo == "H" else "")
        ax.text(0.005, 0.95, f"{nombre.upper()} · frame {k} ({r.t_ini_ms:.1f}–{r.t_fin_ms:.1f} ms){extra}",
                transform=ax.transAxes, fontsize=9, fontweight="bold", color=colr, va="top")
        ax.set_ylabel("/ " + (str(F.get("nombre_ref", "")).split(" (")[0] if ref else "máximo"), fontsize=8)
        ax.tick_params(labelsize=7); ax.grid(True, ls=":", lw=0.4)
        puntos[cual] = _rotulos_panel(ax, wl, y, L, cual, ytop, gas_i)
    axa.tick_params(labelbottom=False); axd.set_xlabel("λ [nm]", fontsize=8)
    els = sorted({_elemento(i) for i in L.ion if i} & set(COLOR_ELEMENTO)) if not L.empty else []
    if els:
        fig.legend(handles=[Patch(color=COLOR_ELEMENTO[e], label=e) for e in els], title="color de los rótulos = elemento",
                   ncol=len(els), fontsize=7, title_fontsize=7, loc="lower center", frameon=False)
    fig.subplots_adjust(left=0.07, right=0.93, top=0.95, bottom=0.13)
    return dict(puntos_a=puntos.get("antes", []), puntos_d=puntos.get("despues", []),
                puntos=puntos.get("despues", []), colores={})
