from __future__ import annotations

import numpy as np
import pandas as pd

from . import bultos, composicion, datos
from .gas import iones_del_gas
from .resultado import identificado

COL = dict(linea="#1b6e2e", ion="#1f5fa8", grupo="#d9822b", gas="0.55", sin="0.45", mezcla="#7b3fa0",
           impulso="#c23b3b", suelto="0.35", debil="k", posimp="#d63384",
           pocofiable="#8c6d1f")
MARCA = {"máximo": "v", "hombro": "v", "cabeza": "D", "suma": "D", "impulso": "x", "débil": "o"}
_CACHE = {}


def rotulos_candidatos(res) -> dict:
    k = id(res)
    if k in _CACHE and _CACHE[k].get("__res__") is res:
        return _CACHE[k]
    from .deteccion import asegurar_posibles_impulsos
    asegurar_posibles_impulsos(res)
    A = res.asignaciones.set_index("candidato")
    gas = set(iones_del_gas(res.gas or ""))
    out = {}
    for c, a in A.iterrows():
        ion_i, txt_i, _corto = identificado(a)
        partes = str(a.mejor).split() if isinstance(a.mejor, str) else []
        ion = ion_i if a.nivel in ("línea", "ion") else (" ".join(partes[:2]) if len(partes) >= 3 else "")
        lam_l = partes[-1] if len(partes) >= 3 else ""
        try:
            kk = composicion.analizar(res, c)
        except Exception:
            kk = {}
        b = bultos.analizar_candidato(res, c)
        ok = kk.get("estado") == "ok"
        n_est = int(kk["iones"].nivel.isin(["confirmado", "probable"]).sum()) if ok else 0
        rc = composicion.resumen_corto(kk) if ok else ""
        d = dict(ancho_bulto=b["ancho_nm"] if b.get("es_bulto") else None, nivel=str(a.nivel),
                 comp_texto=kk.get("texto", "") if kk.get("aplica") else "", comp_corto=rc,
                 clase_ancho=b.get("clase_ancho", "") if b.get("es_bulto") else "")
        if b.get("es_bulto") or n_est >= 2:
            d.update(texto=f"{'bulto' if b.get('es_bulto') else 'mezcla'}: {rc or '?'}", color=COL["mezcla"], estilo="bold")
        elif a.nivel == "sin identificar" or not ion:
            d.update(texto=f"? {a.lam_obs:.2f}", color=COL["sin"], estilo="italic")
        elif ion in gas and a.nivel in ("línea", "ion"):
            d.update(texto=f"{ion} {lam_l}", color=COL["gas"], estilo="normal")
        elif a.nivel == "línea":
            d.update(texto=f"{ion} {lam_l}", color=COL["linea"], estilo="bold")
        elif str(a.get("fiabilidad", "")) == "poco fiable":
            d.update(texto=f"{txt_i or ion} ({a.nivel} poco fiable)", color=COL["pocofiable"], estilo="italic")
        elif a.nivel == "ion":
            d.update(texto=f"{txt_i or ion} (ion)", color=COL["ion"], estilo="normal")
        else:
            d.update(texto=f"{(txt_i or ion).replace(' / ', '/')} (grupo)", color=COL["grupo"], estilo="normal")
        d["nota_impulso"] = str(a.get("nota_impulso", "") or "")
        if bool(a.get("posible_impulso", False)):
            d.update(color=COL["posimp"], texto=d["texto"] + " ⚠")
        out[c] = d
    out["__res__"] = res
    _CACHE[k] = out
    if len(_CACHE) > 6:
        _CACHE.pop(next(iter(_CACHE)))
    return out


def listo(res) -> bool:
    return id(res) in _CACHE and _CACHE[id(res)].get("__res__") is res


def traza_a_candidato(res) -> dict:
    m = {}
    for r in res.cruce["candidatos"].itertuples():
        for t in str(r.trazas).split(","):
            if t.strip():
                m[t.strip()] = r.candidato
    return m


def no_detectados(y_crudo, m, px_det, p):
    from scipy.signal import find_peaks
    from . import deteccion as d
    base = d.baseline(y_crudo, p); r = y_crudo - base; sl = d.local_sigma(r, p.baseline_window_px)
    pk, pr = find_peaks(r, prominence=0)
    out = []
    for j, px in enumerate(pk):
        if not m[px]:
            continue
        h = r[px] / sl[px]; pro = pr["prominences"][j] / sl[px]
        if 2.5 <= h < p.k_height and pro >= p.k_prominence and (not len(px_det) or np.min(np.abs(np.asarray(px_det) - px)) > 2):
            out.append((int(px), float(h)))
    return out


def tabla_frame(res, esp, k, con_debiles=True) -> pd.DataFrame:
    from .deteccion import DetParams
    sd = res.data[esp]
    if sd is None or sd.spectra is None or not (0 <= k < len(sd.spectra)):
        return pd.DataFrame()
    tara = bultos._tara(res, esp)
    wl = np.asarray(composicion.eje_con_tara(sd, tara), float)
    P = res.peaks[(res.peaks.espectrometro == esp) & (res.peaks.frame == k)].copy()
    P["lam"] = P.nm - tara
    T2C = traza_a_candidato(res)
    R = rotulos_candidatos(res)
    Pall = res.peaks[res.peaks.espectrometro == esp]
    nfr = Pall.groupby("traza_id").frame.nunique().to_dict()
    filas = []
    for r in P.sort_values("lam").itertuples():
        tipo = "impulso" if r.forma == "impulso" else str(r.tipo)
        c = T2C.get(r.traza_id) if tipo != "impulso" else None
        fi = float(datos.instrument_fwhm_px_local(sd, r.pixel_sub))
        fw = float(getattr(r, "fwhm_px", np.nan))
        fila = dict(lam=float(r.lam), snr=float(r.snr), tipo=tipo, candidato=c or "", pixel=float(r.pixel_sub),
                    ancho_px=fw, ancho_inst_px=fi, ancho_rel=fw / fi if fi > 0 else np.nan,
                    snr_suma=float(getattr(r, "snr_suma", np.nan)) if hasattr(r, "snr_suma") else np.nan,
                    saturado=bool((r.n_px_sat or 0) > 0), ancho_bulto=None, estructura="", motivo="")
        if tipo == "impulso":
            fila.update(que_es="impulso (no es luz que pasó por la óptica)", nivel="", color=COL["impulso"], estilo="normal",
                        texto="impulso")
            rep = impulso_que_es_linea(esp, float(r.lam), fi * float(np.nanmedian(np.abs(np.diff(wl)))))
            if rep:
                fila.update(que_es=f"¿LÍNEA REAL DELGADA marcada como impulso? {rep}", texto="impulso ¿línea?",
                            motivo=rep)
        elif c is None or c not in R:
            mot = ("fuera del rango calibrado" if getattr(r, "dentro_rango_cal", True) is False
                   else "de 1 solo frame" if nfr.get(r.traza_id, 1) <= 1 else "")
            fila.update(que_es="sin candidato", nivel="", color=COL["suelto"], estilo="normal", motivo=mot,
                        texto="· sin candidato" + (f" ({mot})" if mot else ""))
        else:
            d = R[c]
            fila.update(que_es=d["texto"], nivel=d["nivel"], color=d["color"], estilo=d["estilo"],
                        ancho_bulto=d["ancho_bulto"], texto=d["texto"])
            if d["comp_corto"] and d["comp_corto"] != "?" and not d["texto"].startswith(("bulto", "mezcla")):
                fila["estructura"] = f"composición: {d['comp_corto']}"
            elif d["texto"].startswith(("bulto", "mezcla")):
                fila["estructura"] = (d["clase_ancho"] or "estructura")
        if tipo == "cabeza":
            fila["texto"] += " [cabeza]"
        elif tipo == "suma":
            fila["texto"] += f" [suma {fila['snr_suma']:.0f}σ]"
        filas.append(fila)
    F = pd.DataFrame(filas)
    if con_debiles:
        p = DetParams()
        S = np.asarray(sd.spectra, float)
        m = np.isfinite(wl)
        deb = [dict(lam=float(wl[px]), snr=h, tipo="débil", candidato="", pixel=float(px), snr_suma=np.nan, saturado=False,
                    ancho_px=np.nan, ancho_inst_px=np.nan, ancho_rel=np.nan,
                    ancho_bulto=None, estructura="", motivo=f"altura {h:.1f}σ < {p.k_height:.0f}σ (umbral de la detección)",
                    que_es="no detectado", nivel="", color=COL["debil"], estilo="normal", texto=f"débil {h:.1f}σ (< {p.k_height:.0f}σ)")
               for px, h in no_detectados(S[k], m, P.pixel_sub.to_numpy(float), p)]
        if deb:
            F = pd.concat([F, pd.DataFrame(deb)], ignore_index=True).sort_values("lam").reset_index(drop=True)
    if F.empty:
        return F
    fw = np.array([datos.instrument_fwhm_nm_local(sd, l) for l in F.lam])
    vec = []
    for i, r in F.iterrows():
        cerca = F[(F.index != i) & ((F.lam - r.lam).abs() <= fw[i]) & (F.tipo != "impulso")]
        vec.append(" · ".join(f"{q.lam:.2f} ({q.texto.split(' [')[0]})" for q in cerca.itertuples()))
    F["vecinos"] = vec
    F["marca"] = F.tipo.map(MARCA).fillna("v")
    F["categoria"] = [categoria(r) for r in F.itertuples()]
    F["tooltip"] = [tooltip(r, R) for r in F.itertuples()]
    return F


CATEGORIAS = ["decididos", "ion", "grupo", "mezcla / bulto", "gas de trabajo", "sin identificar", "sin candidato",
              "puede ser impulso", "impulsos", "débiles (< 4σ)"]


def categoria(r) -> str:
    if r.tipo == "impulso":
        return "impulsos"
    if r.tipo == "débil":
        return "débiles (< 4σ)"
    if not r.candidato:
        return "sin candidato"
    if r.color == COL["posimp"]:
        return "puede ser impulso"
    if r.color == COL["mezcla"]:
        return "mezcla / bulto"
    if r.color == COL["gas"]:
        return "gas de trabajo"
    return {"línea": "decididos", "ion": "ion", "grupo": "grupo"}.get(r.nivel, "sin identificar")


_IMP_LIN = None


def impulso_que_es_linea(esp: str, lam: float, tol_nm: float) -> str:
    global _IMP_LIN
    if _IMP_LIN is None:
        from .rutas import IMPULSOS_LINEAS_CSV
        try:
            _IMP_LIN = pd.read_csv(IMPULSOS_LINEAS_CSV)
        except Exception:
            _IMP_LIN = pd.DataFrame(columns=["esp", "lam", "veces", "shots", "nota"])
    T = _IMP_LIN[(_IMP_LIN.esp == esp) & ((_IMP_LIN.lam - lam).abs() <= max(tol_nm, 0.05))]
    if T.empty:
        return ""
    t = T.iloc[0]
    nota = f" ({t.nota})" if isinstance(t.nota, str) and t.nota else ""
    return f"en {t.lam:.2f} nm esta forma salió en {int(t.shots)} shots{nota} (A28)"


def info_frame(res, esp, k) -> dict:
    from .deteccion import plasma_de, frames_del_final
    sd = res.data[esp]
    S = np.asarray(sd.spectra, float)
    tm = sd.timing
    t0, t1 = float(tm.t_desc_ini_ms.iloc[k]), float(tm.t_desc_fin_ms.iloc[k])
    hi = float(tm.hora_incierta_ms.iloc[k]) if "hora_incierta_ms" in tm else 0.0
    pl = plasma_de(res.data, esp)
    fin = frames_del_final(res.data, esp)
    return dict(t_ini=t0, t_fin=t1, hora_incierta=hi, plasma=(bool(pl[k]) if len(S) >= 4 else None),
                plasma_todos=pl if len(S) >= 4 else None, final=bool(len(fin) > k and fin[k]))


def tooltip(r, R) -> str:
    s = [f"{r.texto}", f"λ {r.lam:.3f} nm · SNR {r.snr:.1f} · {r.tipo}" + (" · SATURADO" if r.saturado else "")
         + (f" · ancho {r.ancho_px:.1f} px = {r.ancho_rel:.2f} × el instrumento ({r.ancho_inst_px:.1f} px)"
            if np.isfinite(r.ancho_rel) else "")]
    ni = R.get(r.candidato, {}).get("nota_impulso", "") if r.candidato else ""
    if ni:
        s.insert(1, f"⚠ {ni}")
    if r.motivo:
        s.append(f"motivo: {r.motivo}")
    if r.vecinos:
        s.append(f"vecinos (≤ 1 ancho del instrumento): {r.vecinos}")
    if r.candidato:
        s.append(f"candidato {r.candidato} · nivel {r.nivel}")
        ct = R.get(r.candidato, {}).get("comp_texto", "")
        if ct:
            s += ct.splitlines()[:8]
    return "\n".join(s)


def colocar(ax, items, sep_px=9, max_escalon=4, tam=6.5):
    arts = []
    x0, x1 = ax.get_xlim()
    if x1 <= x0:
        return arts
    ppn = ax.bbox.width / (x1 - x0)
    puestos = []
    for lam, y, txt, col, est in sorted(items, key=lambda t: t[0]):
        if not (x0 <= lam <= x1):
            continue
        xp = (lam - x0) * ppn
        nivel = 0
        while any(abs(xp - q) < sep_px and n == nivel for q, n in puestos) and nivel < max_escalon:
            nivel += 1
        puestos.append((xp, nivel))
        arts.append(ax.annotate(txt, (lam, y), xytext=(0, 6 + nivel * 42), textcoords="offset points", rotation=90,
                                ha="center", va="bottom", fontsize=tam, color=col,
                                fontweight="bold" if est == "bold" else "normal",
                                fontstyle="italic" if est == "italic" else "normal", annotation_clip=True, clip_on=True,
                                arrowprops=dict(arrowstyle="-", color=col, lw=0.4, alpha=0.6) if nivel else None))
    return arts


def ylim_con_recorte(y, m):
    from scipy.signal import find_peaks
    yv = y[m]
    if not len(yv):
        return 1.0, None
    base = float(np.nanmedian(yv))
    pk, _ = find_peaks(np.nan_to_num(yv - base))
    alt = np.sort((yv - base)[pk])[::-1] if len(pk) else np.array([float(np.nanmax(yv) - base)])
    top = base + float(alt[0]) * 1.12
    if len(alt) >= 2 and alt[0] > 3 * max(alt[1], 1e-9):
        top_r = base + float(alt[1]) * 1.8
        j = int(np.where(m)[0][pk[np.argmax((yv - base)[pk])]])
        return top_r, (j, (alt[0]) / max(top_r - base, 1e-9))
    return top, None


def pdf(res, esp, ruta, frames=None, ancho_tramo=130.0):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.lines import Line2D
    sd = res.data[esp]
    tara = bultos._tara(res, esp)
    wl = np.asarray(composicion.eje_con_tara(sd, tara), float)
    S = np.asarray(sd.spectra, float)
    P = res.peaks[res.peaks.espectrometro == esp]
    T2C = traza_a_candidato(res)
    lams = np.sort((P[(P.forma != "impulso") & P.traza_id.isin(list(T2C))].nm - tara).to_numpy(float))
    T = []
    if len(lams):
        ini = lams[0] - 5
        for a, b in zip(lams[:-1], lams[1:], strict=True):
            if b - ini > ancho_tramo or b - a > 60:
                T.append((ini, a + 5)); ini = b - 5
        T.append((ini, lams[-1] + 5))
    T = [(max(wl.min(), a), min(wl.max(), b)) for a, b in T] or [(wl.min(), wl.max())]
    from .deteccion import plasma_de
    pl = plasma_de(res.data, esp)
    dark = S[~pl].mean(0) if (~pl).sum() and len(S) >= 4 else np.zeros(S.shape[1])
    frames = sorted(P.frame.unique()) if frames is None else frames
    with PdfPages(ruta) as doc:
        for k in frames:
            F = tabla_frame(res, esp, k)
            fig = Figure(figsize=(16.5, 3.4 * len(T) + 1.2)); FigureCanvasAgg(fig)
            axs = fig.subplots(len(T), 1, squeeze=False)
            y = S[k] - dark
            for (lo, hi), ax in zip(T, axs[:, 0], strict=True):
                m = (wl >= lo) & (wl <= hi)
                top, rec = ylim_con_recorte(y, m)
                ax.plot(wl[m], y[m], color="#2a6fbb", lw=0.9)
                if rec:
                    ax.annotate(f"↑ ×{rec[1]:.0f}", (wl[rec[0]], top * 0.98), fontsize=7, ha="left", va="top")
                items = []
                for r in F[(F.lam >= lo) & (F.lam <= hi)].itertuples():
                    i = int(np.argmin(np.abs(wl - r.lam)))
                    yy = min(float(y[max(0, i - 1):i + 2].max()), top * 0.9)
                    mk = r.marca
                    ax.plot(r.lam, yy, mk, color=r.color, ms=4.5, mfc="none" if r.tipo in ("suma", "débil") else r.color)
                    if r.saturado:
                        ax.plot(r.lam, 0, "|", color="k", ms=10)
                    if r.ancho_bulto:
                        ax.plot([r.lam - r.ancho_bulto / 2, r.lam + r.ancho_bulto / 2], [yy * 0.5] * 2, "-", color=COL["mezcla"],
                                lw=3, alpha=0.4, solid_capstyle="butt")
                    items.append((r.lam, yy, r.texto, r.color, r.estilo))
                ax.set_xlim(lo, hi); ax.set_ylim(-0.05 * top, top * 2.1)
                ax.set_ylabel("cuentas − fondo", fontsize=8); ax.tick_params(labelsize=7)
                fig.canvas.draw()
                colocar(ax, items, tam=6.3)
            axs[-1, 0].set_xlabel(f"λ [nm] (eje con la tara del shot: {tara:+.3f} nm)")
            fi = info_frame(res, esp, k)
            inc = f" · HORA INCIERTA (hasta {fi['hora_incierta']:.1f} ms antes)" if fi["hora_incierta"] > 0 else ""
            inc += " · FINAL DE LA DESCARGA" if fi.get("final") else ""
            t = f"{fi['t_ini']:.1f}–{fi['t_fin']:.1f} ms"
            nimp = int((F.tipo == "impulso").sum()) if len(F) else 0
            plz = {True: "con plasma", False: "sin plasma", None: "plasma: no se decide (< 4 frames)"}[fi["plasma"]]
            fig.suptitle(f"shot {res.shot} · {esp} · FRAME {k} · {t}{inc} · {plz} · "
                         f"{int((F.tipo != 'débil').sum()) if len(F) else 0} peaks ({nimp} impulsos)", fontsize=11, fontweight="bold")
            h = [Line2D([], [], color=COL[c_], marker="v", ls="", label=l_) for c_, l_ in (
                ("linea", "línea (decidida)"), ("ion", "ion"), ("grupo", "grupo"), ("pocofiable", "ion/grupo poco fiable"), ("gas", "gas de trabajo"),
                ("sin", "? sin identificar"), ("mezcla", "mezcla / bulto: composición"), ("posimp", "⚠ puede ser impulso"),
                ("impulso", "impulso"),
                ("suelto", "· sin candidato"))] + [
                Line2D([], [], color="k", marker="D", ls="", ms=4, label="◆ cabeza por ajuste"),
                Line2D([], [], color="k", marker="D", mfc="none", ls="", ms=5, label="◇ persistente (suma de frames)"),
                Line2D([], [], color="k", marker="o", mfc="none", ls="", label="○ débil: no pasa el umbral")]
            fig.legend(handles=h, loc="upper center", ncol=7, fontsize=8, bbox_to_anchor=(0.5, 0.985 - 0.9 / fig.get_figheight()))
            fig.tight_layout(rect=(0, 0, 1, 0.985 - 1.4 / fig.get_figheight()))
            doc.savefig(fig)
    return ruta
