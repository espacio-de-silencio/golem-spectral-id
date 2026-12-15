from __future__ import annotations

import numpy as np
import pandas as pd

from . import datos, rutas
from . import lista_golem

from .parametros import (
    ANCHO_BULTO, MAX_COMPONENTES, TOL_EXTRA_NM, FINO_FACTOR, SNR_FINO, SNR_FINO_DEBIL, SNR_ANCHO, T_I_MAX_EV,
    DERIVA_MEZCLA)
_CAT = {}


def _catalogo():
    if "c" not in _CAT:
        from .identificacion import AsigParams, preparar_catalogo
        db = pd.read_csv(rutas.DB_CSV)
        _CAT["c"] = preparar_catalogo(db, AsigParams()).lines
    return _CAT["c"]


def _vistos(A: pd.DataFrame) -> set:
    nf = A.n_frames if "n_frames" in A else pd.Series(2, index=A.index)
    ip = A.iones_posibles if "iones_posibles" in A else A.mejor
    fb = A.fiabilidad if "fiabilidad" in A else pd.Series("", index=A.index)
    out = set()
    for m, n, f, i, fi in zip(A.mejor, A.nivel, nf, ip, fb, strict=True):
        if f < 2 or str(fi) == "poco fiable":
            continue
        if n == "línea" and isinstance(m, str):
            out.add(" ".join(m.split()[:2]))
        elif n == "ion" and isinstance(i, str) and i:
            out.add(" ".join(i.split()[:2]))
    return out


def _iones_del_shot(res) -> set:
    return _vistos(res.asignaciones)


def ancho_candidato(res, cand, esp=None):
    C = res.cruce["candidatos"].set_index("candidato")
    if cand not in C.index:
        return None
    esp = esp or C.loc[cand, "espectrometro_mejor"]
    trazas = [t.strip() for t in str(C.loc[cand, "trazas"]).split(",") if t.strip()]
    P = res.peaks
    t_esp = [t for t in trazas if t.startswith(f"{esp}-")]
    if not t_esp or esp not in res.data:
        return None
    q = P[P.traza_id.isin(t_esp)]
    q = q[(q.n_px_sat.fillna(0) == 0) & np.isfinite(q.fwhm_px)] if "n_px_sat" in q else q[np.isfinite(q.fwhm_px)]
    if q.empty:
        return esp, np.nan, float(datos.instrument_fwhm_nm(res.data[esp])), {}
    q_todos = q
    q = q[q.snr >= SNR_ANCHO]
    w_px = float(np.median(q.fwhm_px)) if len(q) else np.nan
    q = q if len(q) else q_todos
    sd = res.data[esp]
    wl = np.asarray(sd.wl, float)
    px_f = float(np.nanmedian(q.pixel)) if len(q) else len(wl) / 2
    px = int(np.clip(px_f, 1, len(wl) - 2))
    disp = abs(wl[px + 1] - wl[px - 1]) / 2
    w_inst = float(datos.instrument_fwhm_px_local(sd, px_f)) * disp
    otros = {}
    for t in trazas:
        e = t.split("-")[0]
        if e != esp and e in res.data:
            g = P[P.traza_id == t]
            if len(g):
                lam_e = float(np.nanmedian(g.nm)) - _tara(res, e)
                otros[e] = (lam_e, float(datos.instrument_fwhm_nm_local(res.data[e], lam_e)), int(len(g)),
                            float(g.snr.max()))
    return esp, w_px * disp, w_inst, otros


def _agrupar(x, gap):
    x = np.sort(np.asarray(x, float))
    if not len(x):
        return []
    g, out = [x[0]], []
    for v in x[1:]:
        if v - g[-1] < gap:
            g.append(v)
        else:
            out.append(g); g = [v]
    out.append(g)
    return out


def mejor_linea(lam, tol, vistos):
    L = _catalogo()
    W = L[(L.wl - lam).abs() <= tol]
    if W.empty:
        return None
    filas = []
    for _, g in W.groupby("multiplete"):
        r = g.sort_values("gA", ascending=False).iloc[0]
        nv, _o = lista_golem.nivel(r.ion, float(r.wl), 0.15)
        filas.append(dict(ion=r.ion, wl=float(r.wl), gA=float(g.gA.sum()), A=nv == "A", visto=r.ion in vistos))
    F = pd.DataFrame(filas)
    F["_o"] = (~F.A).astype(int) * 2 + (~F.visto).astype(int)
    m = F.sort_values(["_o", "gA"], ascending=[True, False]).iloc[0]
    return dict(ion=m.ion, wl=float(m.wl), estado="identificada" if (m.A or m.visto) else "solo implausibles")


def _tara(res, esp) -> float:
    S = getattr(res, "sesgos", None)
    if S is None or "espectrometro" not in S:
        return 0.0
    v = S.loc[S.espectrometro == esp, "sesgo_nm"]
    return float(v.iloc[0]) if len(v) and np.isfinite(v.iloc[0]) else 0.0


def _ventana(b):
    return b["lam"] - b["ancho_nm"] / 2 - b["ancho_inst_nm"] / 2, b["lam"] + b["ancho_nm"] / 2 + b["ancho_inst_nm"] / 2


def cabezas(res, cand, b, vistos) -> pd.DataFrame:
    esp, inst = b["esp"], b["ancho_inst_nm"]
    lo, hi = _ventana(b)
    C = res.cruce["candidatos"].set_index("candidato")
    tr = [t.strip() for t in str(C.loc[cand, "trazas"]).split(",") if t.strip().startswith(f"{esp}-")]
    P = res.peaks
    frames = P[P.traza_id.isin(tr)].frame.unique()
    t = _tara(res, esp)
    q = P[(P.espectrometro == esp) & P.frame.isin(frames) & (P.nm - t).between(lo, hi) & (P.forma != "impulso")
          & P.tipo.isin(["máximo", "hombro", "cabeza"])]
    need = min(2, len(frames))
    cab = [(float(np.median(g)), len(g)) for g in _agrupar(q.nm - t, inst / 2) if len(g) >= need] or [(b["lam"], 0)]
    filas = []
    for lam_h, n in cab:
        m = mejor_linea(lam_h, inst / 2 + TOL_EXTRA_NM, vistos)
        filas.append(dict(lam=lam_h, frames=n, origen=esp, snr=np.nan, ion=m["ion"] if m else "",
                          wl_linea=m["wl"] if m else np.nan, estado=m["estado"] if m else "sin línea"))
    return pd.DataFrame(filas)


def peaks_finos(res, b, vistos) -> pd.DataFrame:
    lo, hi = _ventana(b)
    P = res.peaks
    cubren = {}
    for e, sd in res.data.items():
        if e == b["esp"] or getattr(sd, "spectra", None) is None:
            continue
        fi = float(datos.instrument_fwhm_nm_local(sd, b["lam"]))
        wl = np.asarray(sd.wl, float)
        if fi * FINO_FACTOR <= b["ancho_inst_nm"] and wl.min() < lo and wl.max() > hi:
            cubren[e] = fi
    fmin = min(cubren.values()) if cubren else np.nan
    filas = []
    for e, fi in cubren.items():
        if fi > 1.2 * fmin:
            continue
        t = _tara(res, e)
        pf = P[(P.espectrometro == e) & (P.nm - t).between(lo, hi) & (P.forma != "impulso") & (P.snr >= SNR_FINO_DEBIL)]
        pf = pf.assign(nm=pf.nm - t)
        for g in _agrupar(pf.nm, fi / 2):
            x = pf[pf.nm.between(min(g) - 1e-9, max(g) + 1e-9)]
            snr, nfr = float(x.snr.max()), int(x.frame.nunique())
            if snr < SNR_FINO and nfr < 2:
                continue
            lam_p = float(np.median(g))
            m = mejor_linea(lam_p, fi / 2 + TOL_EXTRA_NM, vistos)
            filas.append(dict(lam=lam_p, frames=nfr, origen=e, snr=snr, ion=m["ion"] if m else "",
                              wl_linea=m["wl"] if m else np.nan, estado=m["estado"] if m else "sin línea"))
    return pd.DataFrame(filas)


_MEMO: dict = {}
_MEMO_DUENO: dict = {}


def analizar_candidato(res, cand, esp=None) -> dict:
    i = id(res)
    if _MEMO_DUENO.get(i) is not res or _MEMO_DUENO.get(("A", i)) is not res.asignaciones:
        for k in [k for k in _MEMO if k[0] == i]:
            _MEMO.pop(k, None)
        _MEMO_DUENO[i] = res; _MEMO_DUENO[("A", i)] = res.asignaciones
        if len(_MEMO_DUENO) > 16:
            for k in list(_MEMO_DUENO)[:2]:
                _MEMO_DUENO.pop(k, None)
    k = (i, cand, esp)
    if k not in _MEMO:
        _MEMO[k] = _analizar_candidato_sin_memoria(res, cand, esp)
    return dict(_MEMO[k])


def _analizar_candidato_sin_memoria(res, cand, esp=None) -> dict:
    A = res.asignaciones.set_index("candidato")
    a = ancho_candidato(res, cand, esp)
    if a is None or cand not in A.index:
        return dict(es_bulto=False, texto="")
    esp, w, w_inst, otros = a
    lam = float(A.loc[cand, "lam_obs"])
    veces = w / w_inst if w_inst > 0 and np.isfinite(w) else np.nan
    out = dict(candidato=cand, lam=lam, esp=esp, ancho_nm=w, ancho_inst_nm=w_inst, veces=veces,
               ancho_inst_global_nm=float(datos.instrument_fwhm_nm(res.data[esp])),
               es_bulto=bool(np.isfinite(veces) and veces >= ANCHO_BULTO), otros_esp=otros,
               ancho_no_medible=not np.isfinite(w))
    from . import ancho_extra
    if ancho_extra.disponible(esp):
        try:
            ae = ancho_extra.medir_en_res(res, esp, lam)
        except Exception:
            ae = dict(ok=False)
        out["ancho_extra"] = ae
        if ae.get("ok"):
            out["es_bulto"] = bool(ae["mas_alla"])
            out["regla_bulto"] = "ancho extra (A38)"
    if not out["es_bulto"]:
        out["componentes"] = pd.DataFrame(); out["texto"] = ""
        return out
    L = _catalogo()
    W = L[(L.wl >= lam - w / 2) & (L.wl <= lam + w / 2)].copy()
    vistos = _iones_del_shot(res)
    filas = []
    for _mult, g in W.groupby("multiplete"):
        g = g.sort_values("gA", ascending=False)
        r = g.iloc[0]
        nv, oficial = lista_golem.nivel(r.ion, float(r.wl), 0.15)
        filas.append(dict(ion=r.ion, wl=float(r.wl), n_componentes=len(g), gA=float(g.gA.sum()), nivel_golem=nv,
                          linea_golem=oficial, ion_visto=r.ion in vistos, dist_nm=float(r.wl - lam)))
    Cmp = pd.DataFrame(filas)
    if not Cmp.empty:
        Cmp["_o"] = Cmp.nivel_golem.map({"A": 0, "B": 1, "C": 2}) * 2 + (~Cmp.ion_visto).astype(int)
        Cmp = Cmp.sort_values(["_o", "gA"], ascending=[True, False]).drop(columns="_o").reset_index(drop=True)
    out["componentes"] = Cmp
    try:
        H = cabezas(res, cand, out, vistos)
        out["n_cabezas"] = len(H)
        if len(H) >= 2:
            out["metodo"], out["lineas"] = "cabezas", H
        else:
            Fn = peaks_finos(res, out, vistos)
            out["metodo"], out["lineas"] = ("fino", Fn) if len(Fn) else ("lista", pd.DataFrame())
    except Exception:
        out["n_cabezas"], out["metodo"], out["lineas"] = 1, "lista", pd.DataFrame()
    try:
        out.update(clasificar_ancho(res, cand, out))
    except Exception:
        out.update(clase_ancho="mezcla probable", motivo_ancho="", T_i_eV=np.nan)
    out["texto"] = texto(out)
    return out


def deriva_centro(res, cand, esp):
    C = res.cruce["candidatos"].set_index("candidato")
    tr = [t.strip() for t in str(C.loc[cand, "trazas"]).split(",") if t.strip().startswith(f"{esp}-")]
    P = res.peaks
    q = P[P.traza_id.isin(tr) & (P.snr >= 8) & (P.n_px_sat.fillna(0) == 0) & np.isfinite(P.fwhm_px)]
    q = q.sort_values("snr", ascending=False).drop_duplicates("frame")
    if len(q) < 3:
        return np.nan, len(q)
    wl = np.asarray(res.data[esp].wl, float)
    disp = np.interp(q.pixel.to_numpy(float), np.arange(len(wl), dtype=float), np.abs(np.gradient(wl)))
    c = q.nm.to_numpy(float)
    sc = 0.5 * q.fwhm_px.to_numpy(float) * disp / q.snr.to_numpy(float)
    m = np.sum(c / sc ** 2) / np.sum(1 / sc ** 2)
    return float(np.sum(((c - m) / sc) ** 2) / (len(c) - 1)), len(q)


def clasificar_ancho(res, cand, b) -> dict:
    lam, w, wi = b["lam"], b["ancho_nm"], b["ancho_inst_nm"]
    extra = np.sqrt(max(w ** 2 - wi ** 2, 0.0))
    Cm = b.get("componentes", pd.DataFrame())
    ion = ""
    if len(Cm):
        pl = Cm[(Cm.nivel_golem == "A") | Cm.ion_visto]
        ion = (pl if len(pl) else Cm).ion.iloc[0]
    M = MASA_ION.get(ion.split()[0], np.nan) if ion else np.nan
    T = float(M * (extra / (lam * 7.16e-7)) ** 2 / 11604) if np.isfinite(M) else np.nan
    pruebas = []
    if b.get("n_cabezas", 1) >= 2:
        pruebas.append(f"{b['n_cabezas']} cabezas")
    Ln = b.get("lineas", pd.DataFrame())
    if b.get("metodo") == "fino" and len(Ln) >= 2:
        pruebas.append(f"el {'/'.join(dict.fromkeys(Ln.origen))} ve {len(Ln)} líneas")
    dc, nf = deriva_centro(res, cand, b["esp"])
    if np.isfinite(dc) and dc >= DERIVA_MEZCLA:
        pruebas.append(f"el centro se corre entre frames (χ²_red {dc:.1f}, {nf} frames)")
    if pruebas:
        clase, motivo = "mezcla confirmada", " · ".join(pruebas)
    elif np.isfinite(T) and T <= T_I_MAX_EV:
        clase, motivo = "ensanchada", f"UNA línea de {ion} con T_i ≈ {T:.0f} eV lo explica (Doppler)"
    else:
        clase = "mezcla probable"
        motivo = (f"para ser UNA línea ensanchada ({ion}) haría falta T_i ≈ {T:.0f} eV (en GOLEM los iones están a "
                  f"pocos eV: A19)" if np.isfinite(T) else "sin ion plausible para estimar un ensanchamiento")
    if clase != "ensanchada" and len(Cm):
        pl = Cm[(Cm.nivel_golem == "A") | Cm.ion_visto]
        if len(pl) and pl.ion.nunique() == 1:
            motivo += f" · todas las líneas plausibles son de {pl.ion.iloc[0]}: mezcla de UN solo ion (multiplete)"
    return dict(clase_ancho=clase, motivo_ancho=motivo, T_i_eV=T, ion_ancho=ion, deriva_centro=dc)


MASA_ION = {"H": 1.008, "He": 4.003, "Li": 6.94, "B": 10.81, "C": 12.01, "N": 14.01, "O": 16.0, "F": 19.0, "Ne": 20.18,
            "Al": 26.98, "Si": 28.09, "Cl": 35.45, "Ar": 39.95, "Ti": 47.87, "Cr": 52.0, "Mn": 54.94, "Fe": 55.85,
            "Ni": 58.69, "Cu": 63.55, "Mo": 95.95, "W": 183.84}


def rotulo(b, lam) -> str:
    Ln = b.get("lineas", pd.DataFrame())
    if b.get("metodo") in ("cabezas", "fino") and len(Ln):
        partes = [f"{r.ion} {r.wl_linea:.1f}" + ("" if r.estado == "identificada" else "?") if r.ion else "?"
                  for r in Ln.sort_values("lam").itertuples()]
        quien = "" if b["metodo"] == "cabezas" else " (" + "/".join(dict.fromkeys(Ln.origen)) + " ve)"
        return f"bulto {lam:.1f}{quien}: " + " + ".join(list(dict.fromkeys(partes))[:3])
    C = b.get("componentes", pd.DataFrame())
    ions = list(dict.fromkeys(C.ion)) if len(C) else []
    return f"bulto {lam:.1f}: " + ("/".join(ions[:3]) + "?" if ions else "?")


def texto(b) -> str:
    if not b.get("es_bulto"):
        return ""
    s = [f"BULTO: mide {b['ancho_nm']:.2f} nm en {b['esp']} = {b['veces']:.1f} × el instrumento EN ESA ZONA "
         f"({b['ancho_inst_nm']:.2f} nm; el valor único del espectrómetro es {b.get('ancho_inst_global_nm', np.nan):.2f}) → "
         f"casi seguro varias líneas juntas; la asignación de arriba busca cerca del CENTRO y puede no ser ninguna de ellas."]
    if b.get("clase_ancho"):
        s.append(f"  ¿mezcla o ensanchada? → {b['clase_ancho'].upper()}: {b.get('motivo_ancho', '')}")
    C = b["componentes"]
    if C.empty:
        s.append("  dentro del bulto no hay líneas del catálogo")
    else:
        s.append(f"  posibles componentes dentro de ±{b['ancho_nm'] / 2:.2f} nm ({len(C)} en total; orden: lista GOLEM, ion "
                 f"ya visto en el shot, gA):")
        for r in C.head(MAX_COMPONENTES).itertuples():
            et = []
            if r.nivel_golem == "A":
                et.append(f"lista GOLEM ({r.linea_golem})")
            elif r.nivel_golem == "B":
                et.append("ion de la lista GOLEM")
            if r.ion_visto:
                et.append("ion visto en el shot")
            if r.n_componentes > 1:
                et.append(f"{r.n_componentes} componentes juntas")
            s.append(f"    {r.ion:6s} {r.wl:8.3f} ({r.dist_nm:+.2f} nm)  " + " · ".join(et))
    Ln = b.get("lineas", pd.DataFrame())
    if b.get("metodo") == "cabezas":
        s.append(f"  UNA LÍNEA POR CABEZA ({len(Ln)} cabezas en {b['esp']}; en 38 shots este método explicó 86 % de lo que "
                 f"ve el espectrómetro fino, frente a 32 % buscando cerca del centro):")
    elif b.get("metodo") == "fino":
        s.append(f"  {b['esp']} no muestra cabezas separadas (bulto amorfo); el espectrómetro más fino ve dentro "
                 f"{len(Ln)} peak(s), y a cada uno se le busca una línea (SIN CONFIRMAR: donde dos espectrómetros finos "
                 f"miran lo mismo —borde del UV con el VIS— coincidieron solo 2 de 9, A13):")
    for r in Ln.sort_values("lam").itertuples() if len(Ln) else []:
        fr = f"{r.frames} frame" + ("s" if r.frames != 1 else "")
        donde = (f"cabeza en {r.lam:.2f} ({fr})" if b.get("metodo") == "cabezas"
                 else f"{r.origen} en {r.lam:.2f} (SNR {r.snr:.0f}, {fr}{'; débil' if r.snr < SNR_FINO else ''})")
        lin = (f"{r.ion} {r.wl_linea:.2f}" + ("" if r.estado == "identificada" else "  (solo iones raros: dudosa)")
               if r.ion else "sin línea del catálogo cerca")
        s.append(f"    {donde} → {lin}")
    for e, (nm, wi, n, snr) in b.get("otros_esp", {}).items():
        if wi < b["ancho_inst_nm"]:
            s.append(f"  {e} (más fino: {wi:.2f} nm) pone el centro en {nm:.2f} nm ({nm - b['lam']:+.2f}; {n} peaks, SNR máx "
                     f"{snr:.0f})" + (" — señal débil" if snr < 8 else ""))
    return "\n".join(s)


def tabla(res) -> pd.DataFrame:
    filas = []
    for c in res.asignaciones.candidato:
        b = analizar_candidato(res, c)
        if b.get("es_bulto"):
            C = b["componentes"]
            Ln = b.get("lineas", pd.DataFrame())
            filas.append(dict(candidato=c, lam=b["lam"], esp=b["esp"], ancho_nm=b["ancho_nm"], veces=b["veces"],
                              n_cabezas=b.get("n_cabezas", 1), metodo=b.get("metodo", "lista"),
                              clase_ancho=b.get("clase_ancho", ""), T_i_eV=b.get("T_i_eV", np.nan),
                              lineas=" + ".join(f"{r.ion} {r.wl_linea:.2f}" if r.ion else "?"
                                                for r in Ln.sort_values("lam").itertuples()) if len(Ln) else "",
                              posibles=", ".join(f"{r.ion} {r.wl:.2f}" for r in C.head(MAX_COMPONENTES).itertuples())))
    return pd.DataFrame(filas)


def revisar_nivel(asig: pd.DataFrame, R: dict, df: pd.DataFrame, data: dict, sesgos=None) -> tuple:
    from types import SimpleNamespace
    A = asig.copy()
    m = A.estado.astype(str).str.startswith("mezcla o banda") & (A.nivel == "ion")
    if not m.any():
        return A, 0
    S = (pd.DataFrame([dict(espectrometro=e, sesgo_nm=v[0]) for e, v in sesgos.items() if v and v[0] is not None])
         if sesgos else None)
    ns = SimpleNamespace(cruce=R, peaks=df, data=data, asignaciones=A, sesgos=S)
    n = 0
    for i in A.index[m]:
        c = A.at[i, "candidato"]
        ion_c = " ".join(str(A.at[i, "mejor"]).split()[:2])
        vistos = _vistos(A.drop(index=i))
        b = analizar_candidato(ns, c)
        Cm = b.get("componentes", pd.DataFrame())
        if not b.get("es_bulto") or Cm.empty:
            continue
        pl = Cm[(Cm.nivel_golem == "A") | Cm.ion.isin(vistos)]
        otros_iones = [x for x in dict.fromkeys(pl.ion) if x != ion_c]
        if otros_iones:
            A.at[i, "nivel"] = "grupo"
            nota = (f"nivel «ion» → «grupo»: bulto de {b['veces']:.1f} × el instrumento con líneas plausibles de "
                    f"otros iones ({', '.join(otros_iones[:4])})")
            av = A.at[i, "avisos"] if "avisos" in A and isinstance(A.at[i, "avisos"], str) else ""
            if "avisos" in A:
                A.at[i, "avisos"] = (av + "; " if av else "") + nota
            n += 1
    return A, n
