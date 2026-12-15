from __future__ import annotations

import numpy as np
import pandas as pd

from .resultado import ResultadoCompleto
from .consultas import calidad_calibracion
from . import datos

def tabla_por_frame_texto(T: pd.DataFrame, marcar_frame=None) -> str:
    if T.empty:
        return "  (sin trazas)"
    L = ["  frame  tiempo [ms]     espectróm.  ventana integrada [nm]    intensidad ± σ   I/σ   peak detectado en ese frame (λ corregida)",
         "  " + "─" * 104]
    for r in T.sort_values(["frame", "espectrometro"]).itertuples():
        det = (f"sí: λ {r.nm:.3f} · SNR {r.snr:6.1f} · {r.forma:8s} · FWHM {r.fwhm_px:.1f} px"
               if r.detectado else "no (solo se suma lo que hay en la ventana)")
        m = "▶" if marcar_frame is not None and r.frame == marcar_frame else " "
        L.append(f"{m} {r.frame:4d}  {r.t_ini_ms:6.1f}–{r.t_fin_ms:6.1f}  {r.espectrometro:9s}  {r.ventana_nm:22s}  "
                 f"{r.intensidad:9.0f} ± {r.sigma:5.0f}{' ○' if r.saturado else '  '} {r.intensidad / r.sigma:5.1f}  {det}")
    return "\n".join(L)


def resumen(res: ResultadoCompleto) -> str:
    A = res.asignaciones
    cuenta = A.estado_corto.value_counts().to_dict() if not A.empty else {}
    Q = calidad_calibracion(res)
    s = Q[["espectrometro", "nivel", "metodo", "sesgo_nm", "sigma_nm", "temp_C", "fuente"]].round(3).to_string(index=False) if not Q.empty else ""
    av = [f"  ⚠ {r.espectrometro}: {r.aviso}" for r in Q.itertuples() if r.aviso]
    av += [f"  ⚠ {r.espectrometro}: calibración SIN COMPROBAR en este shot (sesgo usado {r.sesgo_nm:+.3f} ± {r.sigma_nm:.2f} nm, sin respaldo): "
           f"tomar sus identificaciones con cautela" for r in Q.itertuples() if r.nivel == "sin comprobar"]
    return (f"spectral_id completo · shot {res.shot} · gas usado: {res.gas or '(no leído)'}\n"
            f"  espectrómetros sin H5: {', '.join(res.faltan) or 'ninguno'}\n"
            + "".join(f"    ⚠ {f}: {m}\n" for f, m in datos.errores_descarga(res.shot).items())
            + f"  {len(res.peaks)} peaks · {len(res.trazas)} trazas · {len(A)} candidatos\n"
            f"  estados: " + ", ".join(f"{k} {v}" for k, v in cuenta.items()) + "\n"
            + ("  qué se sabe de cada candidato: " + ", ".join(f"{k} {v}" for k, v in A.nivel.value_counts().items()) + "\n"
               if "nivel" in A else "")
            + f"  calibración de λ en este shot (nivel = cuánto se pudo comprobar):\n{s}\n"
            + ("  avisos de calibración:\n" + "\n".join(av) if av else "  avisos de calibración: ninguno")
            + "\n" + avisos_de_tiempo(res))


def avisos_de_tiempo(res: ResultadoCompleto) -> str:
    from . import datos
    av = []
    for e, sd in res.data.items():
        if sd.timing is None:
            continue
        if sd.timing.attrs.get("aviso_reloj"):
            av.append(f"  ⚠ {e}: {sd.timing.attrs['aviso_reloj']}.")
        txt = datos.texto_sin_medir(sd.timing)
        if txt:
            av.append(f"  ⚠ {e}: saltos de {txt}. Ese tiempo quedó sin medir, O el frame siguiente se midió antes y llegó "
                      f"tarde al PC (auditoría A11: pasan las dos cosas y no se distinguen). Hora incierta: "
                      f"{datos.texto_hora_incierta(sd.timing)}. El gráfico lo marca en gris y el cruce no usa esos frames.")
        if "fuera_de_descarga" in sd.timing and sd.timing.fuera_de_descarga.any():
            n = int(sd.timing.fuera_de_descarga.sum())
            av.append(f"  ⚠ {e}: {n} frame(s) tomados fuera de la descarga ({sd.timing.attrs.get('fuente_tiempo', '')}): no se usan")
    from .deteccion import intervalo_plasma_y_fuente, plasma_de, salto_par_impar, ESP_RELOJ_PLASMA
    iv, fuente = intervalo_plasma_y_fuente(res.data)
    if iv:
        de = {"PlasmaDetection": "según PlasmaDetection de GOLEM",
              "PlasmaDetection recortado": f"según PlasmaDetection de GOLEM, recortado donde el {ESP_RELOJ_PLASMA} ya no "
                                           f"ve luz",
              "luz del IRVISUV": f"cuando el {ESP_RELOJ_PLASMA} ve luz del plasma (no hay PlasmaDetection o no sirve)"}
        av.append(f"  frames con plasma: los que caen ≥ 50 % entre {iv[0]:.1f} y {iv[1]:.1f} ms ({de.get(fuente, fuente)}; "
                  f"no se usa la luz total de cada espectrómetro: ver el salto par/impar)")
        for e, sd in res.data.items():
            if sd.spectra is None or len(sd.spectra) < 4:
                continue
            k = [int(i) for i in np.where(plasma_de(res.data, e))[0]]
            d = salto_par_impar(sd.spectra)
            av.append(f"    {e}: frames {k[0]}–{k[-1] if k else ''}" if k else f"    {e}: ningún frame")
            if abs(d) >= 1:
                av[-1] += f" · fondo de los frames impares {d:+.0f} cuentas/píxel respecto de los pares (salto par/impar)"
    cab = f"  tiempo (±{datos.INCERTIDUMBRE_TIEMPO_MS} ms respecto del reloj de GOLEM)"
    return cab + (":\n" + "\n".join(av) if av else ": todos los espectrómetros midieron sin huecos")


def detalle_texto(d: dict, max_hip: int = 8) -> str:
    f = lambda x, n=3: ("—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{n}f}")
    L = [f"{d['rotulo']}", ""]
    if d.get("nota_impulso"):
        L += [f"⚠ {d['nota_impulso'].upper()[:1]}{d['nota_impulso'][1:]}. La identificación de abajo se deja tal cual.", ""]
    if d.get("por_que"):
        L += d["por_que"].splitlines() + [""]
    L += [f"ESTADO: {d['estado']}", f"  {d['explicacion']}"]
    if d.get("nivel_explicado"):
        L += d["nivel_explicado"].splitlines()
    if d.get("composicion"):
        L += ["", d["composicion"]]
    if d.get("bulto"):
        L += ["", d["bulto"], ""]
    if np.isfinite(d["margen_otro_ion"]):
        L.append(f"  Margen de puntaje sobre la mejor hipótesis de otro ion: {d['margen_otro_ion']:.2f} "
                 f"(se pide ≥ 2 para «probable»).")
    if d["avisos"] and str(d["avisos"]) != "nan":
        L.append(f"  Avisos: {d['avisos']}")
    L += ["", f"OBSERVACIÓN: λ = {f(d['lam_obs'])} nm (corregida por el sesgo del shot) · σ = {f(d['sigma_nm'])} nm · "
              f"ventana de búsqueda ± {f(d['ventana_nm'])} nm · SNR máx {d['snr_max']:.0f} · "
              f"{f(d['n_frames'], 0)} frames · {f(d['t_ini'], 1)}–{f(d['t_fin'], 1)} ms (±0.5 ms)"
              + (f" · {d['ancho']}" if d.get("ancho") else ""),
          "", f"CRUCE ENTRE ESPECTRÓMETROS: {d['categoria_2c']}",
          f"  ({d['explicacion_2c']})" if d["explicacion_2c"] else "",
          f"  visto en: {d['espectrometros'] or '—'} · cubren esa λ: {d['cubren'] or '—'}"
          + (f" · NO lo ven: {d['contradicen']}" if d["contradicen"] and d["contradicen"] != "nan" else ""),
          f"  correlación de las curvas temporales entre espectrómetros: {f(d['corr_curvas'], 2)}", ""]
    H = d["hipotesis"]
    L.append(f"HIPÓTESIS ({len(H)}; se muestran {min(len(H), max_hip)}; puntaje menor = más evidencia):")
    for r in H.head(max_hip).itertuples():
        her = ""
        _n = lambda v: int(v) if pd.notna(v) else 0
        if _n(getattr(r, "hermanas_evaluadas", 0)):
            her = (f" · hermanas: {_n(r.hermanas_presentes)} presentes, {_n(r.hermanas_contradicen)} contradicen "
                   f"de {_n(r.hermanas_evaluadas)}")
        L.append(f"  {r.ion:7s} {r.wl_lab:9.3f}  {r.estado:11s} puntaje {f(r.puntaje, 2):>6s} · Δλ {f(r.delta_nm)} nm "
                 f"({f(r.delta_sigma, 1)} σ) · azar {f(r.p_azar, 3)} · lista GOLEM {r.nivel_golem or '—'} · "
                 f"plausibilidad {r.prueba_plausibilidad} · multiplete {r.prueba_hermanas}{her}"
                 + (f" · FALTAN LÍNEAS GUÍA: {r.lineas_guia_faltan}" if str(getattr(r, "lineas_guia_faltan", "") or "")
                    not in ("", "nan") else ""))
    He = d["hermanas"]
    if not He.empty:
        top = ([(f"{r.ion} {r.wl_lab:.3f}", getattr(r, "multiplete", None)) for r in H.head(3).itertuples()]
               if not H.empty else [])
        for hip, mk in top:
            g0 = He[He.multiplete == mk] if (mk is not None and "multiplete" in He) else He[He.hipotesis == hip]
            g, gg = g0[g0.relacion != "línea guía"], g0[g0.relacion == "línea guía"]
            if not g.empty:
                L += ["", f"HERMANAS DE {hip} (líneas del mismo multiplete que deberían verse):"]
            for r in g.head(12).itertuples():
                L.append(f"  {r.hermana:14s} {str(r.relacion)[:22]:22s} en {r.espectrometro:7s} frame {r.frame}: "
                         f"SNR esperado {f(r.snr_esperado, 0)} (mín. {f(r.snr_esperado_min_2sigma, 0)}) · "
                         f"medido {f(r.snr_medido, 1)} → {r.veredicto}")
            if not gg.empty:
                L += ["", f"LÍNEAS GUÍA DE {hip} (las más intensas del ion; contradicen si se exige SNR ≥ umbral y no se ven):"]
            for r in gg.itertuples():
                L.append(f"  {r.hermana:14s} g·A ×{f(r.gA_relativa, 0)} en {r.espectrometro:7s} frame {r.frame}: "
                         f"SNR esperado mín. {f(r.snr_esperado_min_2sigma, 0)} (umbral {f(getattr(r, 'umbral_guia', np.nan), 0)}) · "
                         f"medido {f(r.snr_medido, 1)} → {r.veredicto}")
    if d.get("por_frame") is not None:
        L += ["", "POR FRAME (cada punto del gráfico de abajo es una fila de esta tabla; ○ = saturado):",
              tabla_por_frame_texto(d["por_frame"], d.get("marcar_frame"))]
    return "\n".join(x for x in L if x is not None)
