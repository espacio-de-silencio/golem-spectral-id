from __future__ import annotations


import numpy as np
import pandas as pd

from . import datos, deteccion, rutas
from . import tara as an
from .parametros import DET
from .resultado import _EXPLICA_FUERA
from .suma import EXPLICA as _SUMA
_RUIDO = ("POSIBLE RUIDO DEL DETECTOR: lo ve un solo espectrómetro, en un solo frame, con un SNR que ese espectrómetro "
          "alcanza solo por ruido en frames SIN plasma más de ~0.1 veces por frame (A92: Halpha < 6σ, IR e IRVISUV < 5σ, "
          "UV < 4.5σ). No es un rayo X (esos son más angostos que el instrumento); puede ser una línea débil real, pero "
          "con un solo frame no se puede distinguir del ruido.")
_CLASE_1F = {
    "ruido": _RUIDO,
    "rayo X": ("PROBABLE RAYO X: lo ve un solo espectrómetro en un solo frame, y en ese mismo instante otro espectrómetro "
               "tiene impulsos por la forma. Los rayos X de los electrones desbocados (runaways) pegan en todos los "
               "detectores a la vez; no es luz que pasó por la óptica (A93)."),
    "línea real": ("POSIBLE LÍNEA REAL (1 frame): un solo frame y un solo espectrómetro, pero con un SNR que ese "
                   "espectrómetro casi nunca alcanza por ruido, y sin impulsos en otros detectores en ese instante. En "
                   "118 shots nuevos, el 70 % de estos cae sobre una línea vista en otros shots (A93)."),
}
from .resultado import (DECIDIDOS, ResultadoCompleto, es_hallazgo, explicar_estado,
                        _EXPLICA_2C)

ESP_PANEL = "IRVISUV"


def lineas_para_panel(res: ResultadoCompleto, incluir_no_decididas: bool = True, esp: str = ESP_PANEL):
    A = res.asignaciones
    if A.empty:
        return [], [], []
    A = A[[traza_en(res, c, esp) is not None for c in A.candidato]]
    hall = np.array([es_hallazgo(r) for r in A.itertuples()], dtype=bool) if len(A) else np.zeros(0, bool)
    o = np.where(A.estado_corto.isin(DECIDIDOS), 0, np.where(A.estado_corto == "compatible", 1, np.where(hall, 2, 9)))
    keep = (o == 0) | (incluir_no_decididas & (o < 9))
    A = A.assign(_o=o)[keep].sort_values(["_o", "snr_max"], ascending=[True, False])
    return list(A.rotulo), [float(x) for x in A.lam_obs], [float(x) for x in A.snr_max]


def sesgo_de(res: ResultadoCompleto, esp: str) -> float:
    if res.sesgos is None or res.sesgos.empty:
        return 0.0
    f = res.sesgos[res.sesgos.espectrometro == esp]
    if not len(f):
        return 0.0
    return float(f.sesgo_nm.iloc[0])


def eje_corregido(res: ResultadoCompleto, esp: str):
    from .lambda_final import eje_con_tara
    return eje_con_tara(res.data.get(esp), sesgo_de(res, esp))


def ventana_integracion(res: ResultadoCompleto, traza_id: str, semiancho_fwhm: float = 1.0):
    T = res.trazas.set_index("traza_id").loc[traza_id]
    sd = res.data[T.espectrometro]
    P = res.peaks[res.peaks.traza_id == traza_id]
    fw = float(P.fwhm_px.median()) if P.fwhm_px.notna().any() else 2.0
    hw = max(1.5, semiancho_fwhm * fw)
    px0 = float(T.pixel_medio)
    i0, i1 = max(int(np.floor(px0 - hw)), 0), min(int(np.ceil(px0 + hw)) + 1, sd.spectra.shape[1])
    return T.espectrometro, i0, i1, px0


def integrar_frame(res: ResultadoCompleto, esp: str, k: int, i0: int, i1: int):
    sd = res.data[esp]
    p = deteccion.DetParams(**DET)
    y = sd.spectra[k]
    b = deteccion.baseline(y, p)
    v = float((y[i0:i1] - b[i0:i1]).sum())
    RS = res.cruce.get("residuales", {})
    sig = (float(np.sqrt(np.sum(np.asarray(RS[esp][1][k, i0:i1], float) ** 2))) if esp in RS
           else float(np.std(y - b) * np.sqrt(i1 - i0)))
    return v, b, bool((y[i0:i1] >= p.sat_level).any()), sig


def evolucion_traza_err(res: ResultadoCompleto, traza_id: str, semiancho_fwhm: float = 1.0):
    esp, i0, i1, _ = ventana_integracion(res, traza_id, semiancho_fwhm)
    sd = res.data[esp]
    val, sat, sig = [], [], []
    for k in range(sd.spectra.shape[0]):
        v, _b, s_, e_ = integrar_frame(res, esp, k, i0, i1)
        val.append(v); sat.append(s_); sig.append(e_)
    return sd.timing.t_desc_centro_ms.to_numpy(), np.asarray(val), np.asarray(sat), np.asarray(sig), esp


def traza_en(res: ResultadoCompleto, candidato: str, esp: str):
    C = res.cruce["candidatos"].set_index("candidato")
    if candidato not in C.index:
        return None
    ids = [t.strip() for t in str(C.loc[candidato, "trazas"]).split(",") if t.strip()]
    T = res.trazas[res.trazas.traza_id.isin(ids) & (res.trazas.espectrometro == esp)]
    return None if T.empty else str(T.sort_values("snr_max").traza_id.iloc[-1])


def tabla_por_frame(res: ResultadoCompleto, candidato: str) -> pd.DataFrame:
    C = res.cruce["candidatos"].set_index("candidato")
    if candidato not in C.index:
        return pd.DataFrame()
    filas = []
    for tid in [t.strip() for t in str(C.loc[candidato, "trazas"]).split(",") if t.strip()]:
        try:
            esp, i0, i1, px0 = ventana_integracion(res, tid)
        except KeyError:
            continue
        sd = res.data[esp]
        P = res.peaks[res.peaks.traza_id == tid].set_index("frame")
        wl = np.asarray(sd.wl, dtype=float) - sesgo_de(res, esp)
        for k in range(sd.spectra.shape[0]):
            v, _b, sat, sg = integrar_frame(res, esp, k, i0, i1)
            t = sd.timing.iloc[k]
            f = dict(frame=k, espectrometro=esp, traza=tid, t_ini_ms=float(t.t_desc_ini_ms),
                     t_fin_ms=float(t.t_desc_fin_ms), intensidad=v, sigma=sg, saturado=sat,
                     ventana_nm=f"{wl[i0]:.2f}–{wl[i1 - 1]:.2f}", detectado=k in P.index)
            if k in P.index:
                q = P.loc[k] if isinstance(P.loc[k], pd.Series) else P.loc[k].iloc[0]
                f.update(nm=float(q.nm) - sesgo_de(res, esp), snr=float(q.snr), forma=q.forma, fwhm_px=float(q.fwhm_px),
                         cuentas=float(q.cuentas))
            filas.append(f)
    return pd.DataFrame(filas)


def calidad_calibracion(res: ResultadoCompleto) -> pd.DataFrame:
    BT = res.sesgos if isinstance(res.sesgos, pd.DataFrame) else pd.DataFrame()
    rows = []
    for s, sd in res.data.items():
        cal = sd.calib
        T = sd.dump.get("temperature_C") if isinstance(sd.dump, dict) else None
        b = BT[BT.espectrometro == s].iloc[0] if (not BT.empty and (BT.espectrometro == s).any()) else None
        avisos = []
        if s in (getattr(res, "lamparas", None) or []):
            conocido = datos.shots_lampara_conocidos().get(int(res.shot))
            avisos.append(f"miraba una LÁMPARA{' de ' + conocido if conocido else ''} (luz constante en todas las "
                          "fotos): sus líneas no son del plasma y no se usaron como anclas")
        if b is not None:
            comp = str(b.get("comprobada", "") or "")
            niv = str(b.get("nivel", "") or "")
            nivel = ("comprobada" if comp.startswith("sí") and "concuerda" in comp else
                     "anclas del shot" if niv == "anclas del shot" and not comp.startswith("NO") else
                     "sin comprobar" if comp.startswith("NO") or niv in ("vía IRVISUV", "sin tara") else niv)
            sesgo, sigma, fuente = float(b.sesgo_nm), float(b.sigma_nm), str(b.fuente)
            metodo = str(b.get("metodo", "") or "")
            if str(b.get("aviso", "") or ""):
                avisos.append(str(b.aviso))
        else:
            r = an.referencia(s, res.shot)
            if r is not None:
                nivel, sesgo, sigma, fuente = r["nivel"], r["sesgo_nm"], r["sigma_nm"], r["fuente"]
            else:
                nivel, sesgo, sigma, fuente = "sin comprobar", 0.0, 0.10, "sin anclas ni referencia"
            metodo = "gas desconocido: " + fuente
        if cal is not None and cal.termica.activa:
            if T is None:
                avisos.append("sin temperatura en el dump: no se aplicó la corrección térmica")
            elif cal.termica.fuera_de_rango(T):
                avisos.append(f"temperatura {T:.1f} °C fuera del rango comprobado ({cal.termica.T_min:.1f}–{cal.termica.T_max:.1f} °C): "
                              f"la corrección térmica es una extrapolación")
            if (T is not None and cal.termica.activa and cal.termica.lam_min is not None
                    and cal.termica.T_ref is not None and abs(float(T) - cal.termica.T_ref) >= 2.0 and sd.wl is not None):
                fuera = [float(np.nanmin(sd.wl)) < cal.termica.lam_min, float(np.nanmax(sd.wl)) > cal.termica.lam_max]
                if any(fuera):
                    avisos.append(f"a {T:.1f} °C (≥ 2 °C de la referencia) la corrección térmica fuera de "
                                  f"{cal.termica.lam_min:.0f}–{cal.termica.lam_max:.0f} nm es una extrapolación sin comprobar")
        rows.append(dict(espectrometro=s, nivel=nivel, metodo=metodo, sesgo_nm=sesgo, sigma_nm=sigma,
                         temp_C=(round(float(T), 1) if T is not None else np.nan), fuente=fuente, aviso="; ".join(avisos)))
    return pd.DataFrame(rows)


def detalle(res: ResultadoCompleto, candidato: str) -> dict:
    from .deteccion import asegurar_posibles_impulsos
    asegurar_posibles_impulsos(res)
    A = res.asignaciones.set_index("candidato")
    a = A.loc[candidato]
    C = res.cruce["candidatos"].set_index("candidato")
    c = C.loc[candidato] if candidato in C.index else pd.Series(dtype=object)
    H = res.hipotesis[res.hipotesis.candidato == candidato].copy()
    col_p = "puntaje_shot" if "puntaje_shot" in H.columns and H.puntaje_shot.notna().any() else "puntaje"
    orden = {"respaldada": 0, "compatible": 1, "descartada": 2}
    if not H.empty:
        H = H.assign(_o=H.estado.map(orden)).sort_values(["_o", col_p]).drop(columns="_o")
    margen = np.nan
    Hc = H[H.estado != "descartada"]
    if len(Hc) >= 1:
        otros = Hc[Hc.ion != Hc.ion.iloc[0]]
        if len(otros):
            margen = float(otros[col_p].iloc[0] - Hc[col_p].iloc[0])
    cols_h = ["ion", "wl_lab", "estado", col_p, "delta_nm", "delta_sigma", "p_azar", "nivel_golem",
              "prueba_plausibilidad", "prueba_hermanas", "hermanas_presentes", "hermanas_contradicen",
              "hermanas_evaluadas", "lineas_guia_faltan", "Ek_eV", "A_fuente", "transicion"]
    H = H[[x for x in cols_h if x in H.columns]].rename(columns={col_p: "puntaje"})
    He = res.hermanas[res.hermanas.candidato == candidato] if not res.hermanas.empty else pd.DataFrame()
    trazas = [t.strip() for t in str(c.get("trazas", "")).split(",") if t.strip()]
    cat = str(c.get("categoria", a.get("categoria_2c", "")))
    exp2c = next((v for k, v in _EXPLICA_2C.items() if cat.startswith(k)), "")
    from .deteccion import texto_ancho
    return dict(
        ancho=texto_ancho(a), nota_impulso=str(a.get("nota_impulso", "") or ""),
        nivel_explicado=explicar_nivel(res, candidato),
        candidato=candidato, rotulo=a.rotulo, estado=a.estado, explicacion=(explicar_estado(a.estado) + (" " + _EXPLICA_FUERA if "FUERA DEL RANGO CALIBRADO" in str(a.get("avisos", "")) else "")
                     + (" " + _SUMA[str(a.get("solo_suma", ""))] if str(a.get("solo_suma", "")) in _SUMA else "")
                     + (" " + _CLASE_1F.get(str(a.get("clase_1frame", "") or ""), ""))).strip(),
        mejor=a.mejor, lam_obs=float(a.lam_obs), sigma_nm=float(a.sigma_nm) if "sigma_nm" in a else np.nan,
        ventana_nm=float(a.ventana_nm) if "ventana_nm" in a else np.nan, margen_otro_ion=margen,
        avisos=a.get("avisos", ""), categoria_2c=cat, explicacion_2c=exp2c,
        espectrometros=str(c.get("espectrometros", "")), cubren=str(c.get("cubren", "")),
        contradicen=str(c.get("contradicen", "") if pd.notna(c.get("contradicen", np.nan)) else ""),
        corr_curvas=c.get("corr_curvas", np.nan), n_frames=c.get("n_frames_max", np.nan),
        t_ini=c.get("t_desc_ini_ms", np.nan), t_fin=c.get("t_desc_fin_ms", np.nan), snr_max=float(a.snr_max),
        hipotesis=H, hermanas=He, trazas=trazas, por_frame=tabla_por_frame(res, candidato),
        bulto=_texto_bulto(res, candidato), composicion=_texto_composicion(res, candidato),
        por_que=_por_que_seguro(res, candidato))


def _por_que_seguro(res, candidato) -> str:
    try:
        return por_que(res, candidato)
    except Exception as e:
        return f"(no se pudo armar el «por qué»: {e})"


def _texto_composicion(res, candidato) -> str:
    try:
        from . import composicion
        return composicion.analizar(res, candidato).get("texto", "")
    except Exception as e:
        return f"(no se pudo calcular la composición: {e})"


def _texto_bulto(res, candidato) -> str:
    try:
        from . import bultos
        return bultos.analizar_candidato(res, candidato).get("texto", "")
    except Exception as e:
        return f"(no se pudo analizar el ancho: {e})"


def _motivo_descarte(h) -> str:
    if str(h.prueba_plausibilidad) == "falla":
        return "no plausible"
    if str(h.prueba_hermanas) == "falla":
        return "faltan sus hermanas"
    if isinstance(h.lineas_guia_faltan, str) and h.lineas_guia_faltan.strip():
        if "huella del" in h.lineas_guia_faltan:
            return "su ion no deja huella en el shot (faltan sus líneas más fuertes)"
        if "prueba física" in h.lineas_guia_faltan:
            return "descartada por una prueba física (ver «faltan líneas guía»)"
        return "faltan sus líneas guía"
    return "otra prueba"


def explicar_nivel(res, candidato) -> str:
    from .identificacion import AsigParams, _empatadas
    p = AsigParams()
    A = res.asignaciones.set_index("candidato")
    if candidato not in A.index:
        return ""
    a = A.loc[candidato]
    H = res.hipotesis
    Hc = H[(H.candidato == candidato) & (H.estado != "descartada")] if H is not None else None
    Hd = H[(H.candidato == candidato) & (H.estado == "descartada")] if H is not None else None
    L = []
    nivel = str(a.nivel)
    est = str(a.estado)
    if Hc is None or Hc.empty:
        L.append(f"NIVEL: {nivel} — no quedó ninguna hipótesis compatible.")
    else:
        E, ev0, solo_corr = _empatadas(Hc, p)
        iones_e = list(dict.fromkeys(E.ion))
        mejor_ion = iones_e[0]
        evo = ev0.groupby(Hc.ion).min().sort_values()
        otros = evo.drop(index=[i for i in iones_e if i in evo.index])
        dif = lambda i: float(evo[i] - evo.iloc[0])
        idx_corr = sorted(solo_corr)
        ic = ([i for i in dict.fromkeys(Hc.loc[idx_corr].ion) if i not in set(Hc.loc[E.index.difference(idx_corr)].ion)]
              if solo_corr else [])
        if est.startswith(("asignada", "probable", "ambigua")):
            L.append(f"NIVEL: línea {a.mejor} — decidida (estado «{est.split(' ')[0]}»; ver ESTADO).")
        elif len(iones_e) == 1:
            sig = (f"el siguiente ion compatible ({otros.index[0]}) queda {dif(otros.index[0]):.2f} atrás"
                   if len(otros) else "no hay otro ion compatible")
            L.append(f"NIVEL: ion {mejor_ion} — un solo ion queda adelante: {sig}, y el empate llega hasta "
                     f"{p.margen_evidencia:.1f} (≈ {10 ** p.margen_evidencia:.0f} veces menos probable). "
                     + (f"Su línea: {float(E.wl_lab.iloc[0]):.3f} nm." if len(E) == 1 else
                        f"No se sabe cuál de sus {len(E)} líneas empatadas es "
                        f"({float(E.wl_lab.min()):.2f}–{float(E.wl_lab.max()):.2f} nm)."))
            if len(otros) and dif(otros.index[0]) < p.margen_evidencia + 0.2:
                L.append(f"  ⚠ al límite: {otros.index[0]} queda a solo {dif(otros.index[0]):.2f} (el corte es "
                         f"{p.margen_evidencia:.1f}).")
        else:
            emp = " · ".join(f"{i} ({dif(i):+.2f}" + ("; empata con la λ corrida dentro de su error" if i in ic else "")
                             + ")" for i in iones_e if i in evo.index)
            que = "grupo" if len(iones_e) <= 3 else "sin identificar"
            L.append(f"NIVEL: {que} — empatan {len(iones_e)} iones (diferencia con el mejor ≤ "
                     f"{p.margen_evidencia:.1f}): {emp}" + (" · con más de 3 iones no se nombra ninguno" if len(iones_e) > 3 else "."))
        if ic and len(iones_e) == 1:
            L.append(f"  (empata solo si la λ se corre dentro de su error: {', '.join(ic)})")
        if len(otros) and not est.startswith(("asignada", "probable", "ambigua")):
            resto = " · ".join(f"{i} ({dif(i):+.2f})" for i in otros.index[:5])
            L.append(f"  otros compatibles, más atrás: {resto}")
    if Hd is not None and len(Hd):
        g = {}
        for h in Hd.itertuples():
            g.setdefault(_motivo_descarte(h), []).append(h.ion)
        txt = " · ".join(f"{m}: {', '.join(dict.fromkeys(v))}" for m, v in g.items())
        n_ = len(dict.fromkeys(Hd.ion))
        L.append(f"  descartados ({n_} {'ion' if n_ == 1 else 'iones'}) — {txt}")
    if nivel not in L[0].split("—")[0]:
        L.append(f"  (el nivel final «{nivel}» lo ajustó después la revisión de bultos/mezclas)")
    return "\n".join(L)


def por_que(res: ResultadoCompleto, candidato: str, radio_esperables_nm: float = 1.0) -> str:
    A = res.asignaciones.set_index("candidato")
    if candidato not in A.index:
        return ""
    a = A.loc[candidato]
    lam = float(a.lam_obs); sig = float(a.sigma_nm) if "sigma_nm" in a and pd.notna(a.sigma_nm) else np.nan
    C = res.cruce["candidatos"].set_index("candidato")
    c = C.loc[candidato] if candidato in C.index else pd.Series(dtype=object)
    L = [f"POR QUÉ — {candidato} · λ {lam:.3f} nm"]
    L.append(f"1 · DÓNDE: centro medido {lam:.3f} ± {sig:.3f} nm (σ del centro; el ancho de la línea es otra cosa) · visto en "
             f"{c.get('espectrometros', '—')} · SNR máx {float(a.snr_max):.0f} · {c.get('n_frames_max', '—')} frames")
    try:
        from . import bultos
        b = bultos.analizar_candidato(res, candidato)
        ae = b.get("ancho_extra", {})
        if ae.get("ok"):
            L.append(f"2 · ANCHO ({b.get('esp')}): ancho extra {ae['e']:.1f} ± {ae['err']:.1f} px sobre el instrumento "
                     f"({ae['W']:.2f} px en ese píxel; forma {'del plasma' if ae['forma'] == 'plasma' else 'de lámpara'}; "
                     f"{ae.get('n_vecinas', 0)} línea(s) vecina(s) modeladas aparte; SNR {ae['snr']:.0f}) → "
                     + ("MÁS ANCHA que el instrumento: bulto (mezcla o ensanchada)." if b.get("es_bulto")
                        else ("compatible con UNA línea (o líneas a < ~1 px, que el espectrómetro no separa)."
                              if not ae["significativo"] else "algo más ancha, pero dentro de lo que explica la "
                              "incertidumbre del instrumento (6.5 %): no es bulto.")))
        elif "ancho_extra" in b:
            L.append(f"2 · ANCHO ({b.get('esp')}): NO SE PUDO MEDIR con el modelo"
                     + (" (pico saturado)" if ae.get("saturado") else "") + "; no es «no ancho», es «sin dato».")
        elif b.get("esp"):
            v = b.get("veces", np.nan)
            L.append(f"2 · ANCHO ({b.get('esp')}): regla vieja (sin modelo del instrumento en este espectrómetro): "
                     f"{'—' if not np.isfinite(v) else f'{v:.2f} ×'} el instrumento → "
                     f"{'bulto' if b.get('es_bulto') else 'no bulto'} (umbral 1.5 ×; depende de dónde cae el centro).")
    except Exception as e:
        L.append(f"2 · ANCHO: (no se pudo analizar: {e})")
    H = res.hipotesis[res.hipotesis.candidato == candidato] if res.hipotesis is not None else pd.DataFrame()
    ventana = float(a.ventana_nm) if "ventana_nm" in a and pd.notna(a.ventana_nm) else np.nan
    if H.empty:
        L.append(f"3 · CATÁLOGO: ninguna línea del catálogo cae en la ventana (± {ventana:.2f} nm).")
    else:
        L.append(f"3 · LÍNEAS DEL CATÁLOGO QUE CALZAN CON LA POSICIÓN (ventana ± {ventana:.2f} nm):")
        orden = {"respaldada": 0, "compatible": 1, "descartada": 2}
        for h in H.assign(_o=H.estado.map(orden)).sort_values(["_o", "delta_sigma"], key=lambda s: s.abs() if s.name == "delta_sigma" else s).itertuples():
            pr = []
            if h.estado == "descartada":
                mot = _motivo_descarte(h)
                if mot == "otra prueba":
                    ct = getattr(h, "coherencia_temporal", None)
                    mot = f"otra prueba (coherencia temporal: {ct})" if isinstance(ct, str) and ct else "puntaje de evidencia bajo"
                pr.append(f"DESCARTADA POR: {mot}")
            if str(getattr(h, "prueba_plausibilidad", "")) == "falla" and h.estado != "descartada":
                pr.append("no plausible (energía / ionización)")
            ph = str(getattr(h, "prueba_hermanas", ""))
            if not (h.estado == "descartada" and ph == "falla"):
                pr.append({"pasa": "sus hermanas se ven", "falla": "faltan sus hermanas",
                           "no evaluable": "hermanas NO evaluables (la prueba no se pudo hacer)"}.get(ph, f"hermanas: {ph}"))
            ng = str(getattr(h, "nivel_golem", ""))
            pr.append({"A": "en la lista GOLEM", "B": "ion visto en GOLEM", "C": "FUERA de la lista GOLEM (*)"}.get(ng, ng))
            zs = f"{h.delta_sigma:+.1f} σ" if np.isfinite(pd.to_numeric(h.delta_sigma, errors="coerce")) else "mezcla"
            L.append(f"   {h.ion:6s} {h.wl_lab:9.3f}  Δ {h.delta_nm:+.3f} nm ({zs}) → {h.estado:10s} · " + "; ".join(pr))
    try:
        G = pd.read_csv(rutas.TABLAS / "lineas" / "lineas_golem_oficial.csv")
        cerca = G[(G.wl_nm - lam).abs() <= radio_esperables_nm].copy()
        ya = set(zip(H.ion, H.wl_lab.round(2), strict=True)) if not H.empty else set()
        cerca = cerca[[(i, round(w, 2)) not in ya for i, w in zip(cerca.ion, cerca.wl_nm, strict=True)]]
        esp_m = str(c.get("espectrometro_mejor", ""))
        fw = (float(datos.instrument_fwhm_nm_local(res.data[esp_m], lam)) if esp_m in res.data
              and getattr(res.data[esp_m], "spectra", None) is not None else np.nan)
        if len(cerca):
            cerca["d"] = cerca.wl_nm - lam
            cerca = cerca.reindex(cerca.d.abs().sort_values().index)
            dentro_v = np.isfinite(ventana) & (cerca.d.abs() <= ventana)
            def _comp(g):
                if H.empty:
                    return None
                if "multiplete" in H:
                    from .bultos import _catalogo
                    Lc = _catalogo()
                    ks = set(Lc[(Lc.ion == g.ion) & ((Lc.wl - g.wl_nm).abs() <= 0.002)].multiplete)
                    x = H[H.multiplete.isin(ks)]
                    if len(x):
                        return x.iloc[0]
                if not np.isfinite(fw):
                    return None
                x = H[(H.ion == g.ion) & ((H.wl_lab - g.wl_nm).abs() <= 0.5 * fw)]
                return None if x.empty else x.iloc[(x.wl_lab - g.wl_nm).abs().argsort()].iloc[0]
            fuera = cerca[~dentro_v]; dentro = cerca[dentro_v]
            if len(fuera):
                L.append(f"4 · LÍNEAS ESPERABLES EN GOLEM CERCA PERO FUERA DE LA VENTANA (± {radio_esperables_nm:.1f} nm):")
                for g in fuera.itertuples():
                    L.append(f"   {g.ion:6s} {g.wl_nm:9.3f}  a {g.d:+.3f} nm"
                             + (f" = {g.d / sig:+.1f} σ del centro" if np.isfinite(sig) and sig > 0 else ""))
            if len(dentro):
                L.append("4b · LÍNEAS ESPERABLES DENTRO DE LA VENTANA QUE NO SON UNA HIPÓTESIS PROPIA:")
                for g in dentro.itertuples():
                    h_ = _comp(g)
                    if h_ is not None:
                        L.append(f"   {g.ion:6s} {g.wl_nm:9.3f}  a {g.d:+.3f} nm → ya mirada: es una componente de la "
                                 f"hipótesis {h_.ion} {h_.wl_lab:.3f} ({h_.estado}; el espectrómetro no las separa y se "
                                 f"comparan por su centro)")
                    else:
                        L.append(f"   {g.ion:6s} {g.wl_nm:9.3f}  a {g.d:+.3f} nm → NO quedó como hipótesis: con su "
                                 f"corrimiento propio y su σ, su centro esperado cae fuera de la ventana de esa hipótesis")
            cerca = fuera
        else:
            L.append(f"4 · No hay líneas de la lista GOLEM a ± {radio_esperables_nm:.1f} nm, fuera de las ya miradas.")
    except Exception:
        cerca = pd.DataFrame()
    fia = str(a.get("fiabilidad", "") or "")
    L.append(f"5 · NIVEL: {a.nivel} «{a.identificacion}»" + (f" — POCO FIABLE: {a.get('motivo_fiabilidad', '')}" if fia else ""))
    es_ = str(a.get("estructura", "") or "")
    if es_ and es_ != "nan":
        L.append(f"   ESTRUCTURA: {es_}")
    ss_ = str(a.get("solo_suma", "") or "")
    if ss_ in _SUMA:
        L.append(f"   {_SUMA[ss_]}")
    jz = str(a.get("juez_ion", "") or "")
    if jz and jz != "nan":
        L.append(f"   UN SOLO ION (ajuste del pico con el espectro de cada ion): {jz}")
    no_ev = sorted(set(H[H.prueba_hermanas.astype(str) == "no evaluable"].ion)) if not H.empty and "prueba_hermanas" in H else []
    if no_ev:
        L.append(f"6 · PRUEBAS QUE NO SE PUDIERON HACER: hermanas de {', '.join(no_ev)} → quedan por falta de prueba, "
                 f"no porque se hayan confirmado.")
    if fia:
        ion_ = " ".join(str(a.identificacion).split()[:2]).rstrip("*")
        L.append("7 · EXPLICACIONES POSIBLES (ninguna probada):")
        L.append(f"   a) Hay {ion_} de verdad: poco probable, es un ion fuera de lo esperable (A32: sin huella de metales).")
        if len(cerca):
            g = cerca.reindex(cerca.d.abs().sort_values().index).iloc[0]
            S = res.sesgos[res.sesgos.espectrometro == str(c.get("espectrometro_mejor", ""))] if isinstance(res.sesgos, pd.DataFrame) else pd.DataFrame()
            fuente = str(S.fuente.iloc[0]) if len(S) else "—"
            L.append(f"   b) Es {g.ion} {g.wl_nm:.3f} con la λ corrida {-g.d:+.3f} nm: requiere un error del eje de ese tamaño "
                     f"aquí (corrección del shot: {fuente}; si las anclas están lejos de esta λ, el error crece).")
            Dd = res.asignaciones[(res.asignaciones.nivel == "línea") & ((res.asignaciones.lam_obs - lam).abs() <= 30)]
            dd = []
            for q in Dd.itertuples():
                try:
                    dd.append((str(q.mejor), float(q.lam_obs) - float(str(q.mejor).split()[-1])))
                except ValueError:
                    pass
            if dd:
                med = float(np.median([x for _, x in dd]))
                L.append(f"      comprobación: líneas decididas a ± 30 nm ({', '.join(f'{n} {x:+.3f}' for n, x in dd[:4])}) están "
                         f"corridas {med:+.3f} nm en mediana → " + ("APOYA la explicación b." if np.sign(med) == np.sign(-g.d) and abs(med) >= 0.5 * abs(g.d)
                                                                     else "NO la apoya (corrimiento de otro tamaño o sentido)."))
            else:
                L.append("      comprobación: no hay líneas decididas a ± 30 nm para ver si el eje está corrido aquí.")
        else:
            L.append("   b) Es una línea esperable con la λ corrida: no hay ninguna de la lista GOLEM a ± 1 nm.")
        L.append("   c) Es una línea que el catálogo no tiene, o dos líneas más juntas que lo que el espectrómetro separa.")
    return "\n".join(L)
