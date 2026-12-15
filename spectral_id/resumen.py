from __future__ import annotations

import numpy as np
import pandas as pd

from .resultado import identificado

MIN_FRAMES = 2
MAX_LINEAS = 12


def clase_rx(r) -> str:
    def g(k, d=""):
        v = getattr(r, k, d)
        return "" if v is None or str(v) in ("nan", "None") else v
    c = str(g("clase_1frame") or "")
    if bool(g("posible_impulso", False)) or c == "rayo X":
        return "rayo X"
    if not c and bool(g("posible_ruido", False)):
        c = "ruido"
    return c if c in ("ruido", "línea real") else ""


def estructura_confirmada(r) -> str:
    e = str(getattr(r, "estructura", "") or "")
    if e in ("nan", "None") or not e:
        return ""
    if e.startswith("par 646.6"):
        return "probable O V"
    if "CONFIRMADO" in e and e.startswith("bulto"):
        return "bulto O III (confirmado)"
    return ""


def motivo_fuera(r, incluir_ambiguas: bool = False) -> str:
    if estructura_confirmada(r) and int(r.n_frames) >= MIN_FRAMES and not clase_rx(r):
        return ""
    est = str(r.estado_corto)
    ok = ("asignada", "probable") + (("ambigua",) if incluir_ambiguas else ())
    if est not in ok:
        return est
    if str(getattr(r, "fiabilidad", "") or "") == "poco fiable":
        return "poco fiable"
    k = clase_rx(r)
    if k:
        return {"rayo X": "probable rayo X", "ruido": "posible ruido", "línea real": "1 frame"}[k]
    if int(r.n_frames) < MIN_FRAMES:
        return "1 frame"
    ss = str(getattr(r, "solo_suma", "") or "")
    if ss and ss not in ("nan", "None"):
        return "solo en la suma"
    return ""


def lineas_resumen(res, incluir_ambiguas: bool = False, max_lineas: int = MAX_LINEAS):
    A = res.asignaciones
    cols = ["candidato", "linea", "lam_obs", "estado_corto", "espectrometros", "n_frames", "snr_max", "traza_rep",
            "esp_rep"]
    if A is None or A.empty:
        return pd.DataFrame(columns=cols), {}
    mot = [motivo_fuera(r, incluir_ambiguas) for r in A.itertuples()]
    A = A.assign(_motivo=mot)
    conteo = A[A._motivo != ""]._motivo.value_counts().to_dict()
    S = A[A._motivo == ""].copy()
    if S.empty:
        return pd.DataFrame(columns=cols), conteo
    S["linea"] = [identificado(r)[1] or str(getattr(r, "rotulo", "")).split("[")[0].strip() for r in S.itertuples()]
    est = [estructura_confirmada(r) for r in S.itertuples()]
    S["linea"] = [(f"{str(r.mejor).replace('*', '')} ({e})" if e == "probable O V" else
                   f"{e} (369–377 nm)" if e.startswith("bulto O III") else e if e else r.linea) for r, e in zip(S.itertuples(), est)]
    S["estado_corto"] = [f"estructura: {e}" if e else r.estado_corto for r, e in zip(S.itertuples(), est)]
    S = S.sort_values("snr_max", ascending=False)
    n0 = len(S)
    S = S.drop_duplicates("linea", keep="first")
    if n0 > len(S):
        conteo["repetida (misma línea)"] = n0 - len(S)
    if len(S) > max_lineas:
        conteo["fuera del máximo mostrado"] = len(S) - max_lineas
        S = S.head(max_lineas)
    tr = res.trazas.set_index("traza_id").espectrometro
    S["esp_rep"] = [tr.get(t, "") if isinstance(t, str) else "" for t in S.traza_rep]
    return S[cols].reset_index(drop=True), conteo


def texto_conteo(n_total: int, n_mostradas: int, conteo: dict) -> str:
    orden = ["compatible", "sin asignar", "mezcla", "ambigua", "poco fiable", "probable rayo X", "posible ruido", "1 frame", "solo en la suma",
             "repetida (misma línea)", "fuera del máximo mostrado"]
    partes = [f"{conteo[k]} {k}" for k in orden if conteo.get(k)]
    return (f"{n_mostradas} líneas confiables de {n_total} candidatos. Fuera del resumen: "
            + (", ".join(partes) if partes else "nada") + " (todo está en «Candidatos»).")


UMBRAL_VISIBLE = 0.3
FRAC_MESETA = 0.85


def fases_ip(res, ip=None):
    from .deteccion import intervalo_plasma_y_fuente
    iv, fuente = intervalo_plasma_y_fuente(res.data)
    if iv is None:
        return None, None, None, None, ""
    sd = res.data.get("IRVISUV")
    off = float(sd.timing.attrs.get("offset_descarga_ms", 0.0)) if sd is not None and sd.timing is not None else 0.0
    t0, t1 = float(iv[0]) + off, float(iv[1]) + off
    if ip is None or len(ip) == 0:
        return t0, t1, None, None, fuente
    t = np.asarray(ip.time_ms, float); I = np.asarray(ip.Ip, float)
    n = max(1, int(round(0.5 / max(np.median(np.diff(t)), 1e-6))))
    Is = np.convolve(I, np.ones(n) / n, "same")
    m = (t >= t0) & (t <= t1)
    if not m.any() or Is[m].max() <= 0:
        return t0, t1, None, None, fuente
    sobre = t[m][Is[m] >= FRAC_MESETA * Is[m].max()]
    return t0, t1, float(sobre.min()), float(sobre.max()), fuente


def tiempos(res, S: pd.DataFrame, ip=None) -> pd.DataFrame:
    from .consultas import evolucion_traza_err
    t0, t1, ts, tm_, _f = fases_ip(res, ip)
    out = []
    for r in S.itertuples():
        d = dict(tau_aparece=np.nan, tau_max=np.nan, tau_apaga=np.nan, t_max_ms=np.nan, sube_x=np.nan)
        if t0 is not None and isinstance(r.traza_rep, str) and r.traza_rep:
            try:
                t, I, *_ = evolucion_traza_err(res, r.traza_rep)
                t = np.asarray(t, float); I = np.asarray(I, float)
                m = (t >= t0 - 1) & (t <= t1 + 1) & np.isfinite(I)
                if m.sum() >= 2 and np.nanmax(I[m]) > 0:
                    k = np.where(m)[0]; n = I / np.nanmax(I[m]); tau = (t - t0) / (t1 - t0)
                    vis = k[n[k] >= UMBRAL_VISIBLE]; kmax = k[np.nanargmax(I[k])]
                    d.update(tau_aparece=float(tau[vis.min()]), tau_max=float(tau[kmax]), tau_apaga=float(tau[vis.max()]),
                             t_max_ms=float(t[kmax]))
                    if ts is not None:
                        a = I[(t >= t0) & (t < ts)]; b = I[(t >= ts) & (t <= tm_)]
                        if len(a) and len(b):
                            ma, mb = float(np.nanmean(a)), float(np.nanmean(b))
                            d["sube_x"] = (mb / ma) if ma > 0.05 * np.nanmax(I[m]) else np.inf
            except Exception:
                pass
        out.append(d)
    return pd.concat([S.reset_index(drop=True), pd.DataFrame(out)], axis=1)
