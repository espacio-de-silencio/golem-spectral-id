from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from . import bultos, datos, lista_golem
from .gas import iones_del_gas
from .lambda_final import eje_con_tara

from .parametros import (
    MARGEN_NM, INFLAR_ERROR, CORR_NO_SEPARABLES, FINO_FACTOR, FORMA, FACTOR_ANCHO_PERFIL,
    FACTOR_MEDIDO_NO_ADOPTADO)
METALES = {"Cr", "Fe", "Mo", "W", "Cu", "Ni", "Mn", "Ti", "Al", "Co", "Zn"}
IONES_EXTRA = set()
_CACHE = {}
_DUENO = {}


def _vigente(res):
    i = id(res)
    if _DUENO.get(i) is not res:
        for k in [k for k in _CACHE if i in (k if isinstance(k, tuple) else (k,))]:
            _CACHE.pop(k, None)
        _DUENO[i] = res
        if len(_DUENO) > 8:
            _DUENO.pop(next(iter(_DUENO)))


def _frames_plasma(res, esp):
    from .deteccion import plasma_de
    return plasma_de(res.data, esp)


def espectro(res, esp):
    _vigente(res)
    k = (id(res), esp)
    if k not in _CACHE:
        sd = res.data[esp]
        S = np.asarray(sd.spectra, float)
        from .deteccion import DetParams
        sat = (S >= 0.98 * DetParams().sat_level).any(0)
        if len(S) < 4:
            y = S.sum(0)
        else:
            pl = _frames_plasma(res, esp)
            if not pl.any():
                pl = np.ones(len(S), bool)
            dark = S[~pl].mean(0) if (~pl).sum() else np.percentile(S, 5, axis=0)
            y = (S[pl] - dark).sum(0)
        _CACHE[k] = (eje_con_tara(sd, bultos._tara(res, esp)), y, sat)
        if len(_CACHE) > 40:
            _CACHE.pop(next(iter(_CACHE)))
    return _CACHE[k]


def unidades(lo_c, hi_c, lo_v, hi_v, gas):
    L = bultos._catalogo()
    C = L[(L.wl >= lo_c) & (L.wl <= hi_c)]
    ref = L[(L.wl >= lo_c - 10) & (L.wl <= hi_c + 10)].groupby("ion").gA.max()
    mults = []
    for r in C.itertuples():
        nv, _ = lista_golem.nivel(r.ion, float(r.wl), 0.15)
        gA = float(np.nan_to_num(r.gA, nan=0.0))
        if nv == "A" or r.ion in gas or ((nv == "B" or r.ion in IONES_EXTRA) and r.ion.split()[0] not in METALES
                                         and gA >= 0.3 * float(np.nan_to_num(ref.get(r.ion, 0)))):
            if r.multiplete not in mults:
                mults.append(r.multiplete)
    V = L[(L.wl >= lo_v) & (L.wl <= hi_v)]
    out = []
    for m in mults:
        g = V[V.multiplete == m]
        if g.empty:
            continue
        w = np.nan_to_num(g.gA.to_numpy(float), nan=0.0)
        w = w / w.sum() if w.sum() > 0 else np.ones(len(g)) / len(g)
        f = g.iloc[int(np.argmax(w))]
        out.append(dict(ion=f.ion, lineas=list(zip(g.wl.astype(float), w, strict=True)), nombre=f"{f.ion} {f.wl:.2f}"
                        + (f" (+{len(g) - 1})" if len(g) > 1 else ""), lam=float(f.wl)))
    return out


def estorbos(res, esp, lo, hi, lo_c, hi_c, fw):
    P = res.peaks
    t = bultos._tara(res, esp)
    q = P[(P.espectrometro == esp) & (P.snr >= 5) & (P.forma != "impulso")]
    x = np.sort((q.nm - t).to_numpy(float))
    x = x[(x >= lo) & (x <= hi) & ((x < lo_c - fw / 2) | (x > hi_c + fw / 2))]
    pos = []
    for v in x:
        if not pos or v - pos[-1][-1] >= fw / 2:
            pos.append([v])
        else:
            pos[-1].append(v)
    return [float(np.median(g)) for g in pos]


def forma_linea(sd, wl, fw, forma=None):
    forma = forma or FORMA
    s = fw / 2.3548
    campana = lambda x, l: np.exp(-0.5 * ((x - l) / s) ** 2)
    if forma != "instrumento" or sd is None or sd.spec not in FACTOR_ANCHO_PERFIL:
        return campana, "campana"
    k_ancho = FACTOR_ANCHO_PERFIL[sd.spec]
    wl = np.asarray(wl, float)
    px = np.arange(len(wl), dtype=float)
    if wl[-1] < wl[0]:
        wl, px = wl[::-1], px[::-1]
    disp = abs(float(np.median(np.diff(wl))))

    def f(x, l):
        lpx = float(np.interp(l, wl, px))
        P = datos.perfil_instrumento(sd, lpx)
        if P is None:
            return campana(x, l)
        o, v, fwp = P
        esc = (fw / disp) * k_ancho / fwp
        d = (np.interp(x, wl, px) - lpx) / esc
        return np.interp(d, o, v, left=0.0, right=0.0)
    return f, "instrumento"


def repartir(wl, y, lo, hi, core, U, fw, extra, forma=None):
    m = (wl >= lo) & (wl <= hi)
    x, yy = wl[m], y[m]
    if len(x) < len(U) + len(extra) + 5:
        return None
    s = fw / 2.3548
    fz = forma or (lambda x_, l: np.exp(-0.5 * ((x_ - l) / s) ** 2))
    G = np.column_stack([sum(p * fz(x, l) for l, p in u["lineas"]) for u in U])
    E = np.column_stack([fz(x, l) for l in extra]) if extra else np.zeros((len(x), 0))
    xc = x - x.mean()
    M = np.column_stack([G, E, np.ones_like(x), -np.ones_like(x), xc, -xc])
    coef, _ = nnls(M, yy)
    r = yy - M @ coef
    gl = len(x) - (len(U) + E.shape[1] + 2)
    if gl < 2:
        return None
    sig = np.sqrt(np.sum(r ** 2) / gl)
    if not sig > 0:
        return None
    Mg = np.column_stack([G, E, np.ones_like(x), xc])
    cov = (np.linalg.pinv(Mg.T @ Mg) * sig ** 2)[:len(U), :len(U)] * INFLAR_ERROR ** 2
    a = coef[:len(U)]
    nb = len(U) + E.shape[1]
    fondo = M[:, nb:] @ coef[nb:]
    lineas = G @ a
    mc = (x >= core[0]) & (x <= core[1])
    luz_mod = float(lineas[mc].sum())
    alas = ~mc
    sig_ext = float(np.sqrt(np.mean(r[alas] ** 2))) if alas.sum() >= 8 else sig
    mejor_exc = (0.0, np.nan, 0.0)
    for x0 in np.arange(core[0], core[1] + 1e-9, fw / 10):
        g = fz(x, x0)
        gg = float(g @ g)
        if gg <= 0:
            continue
        A = float(r @ g) / gg
        sn = A / (sig_ext / np.sqrt(gg))
        if sn > mejor_exc[0]:
            mejor_exc = (sn, float(x0), A * float(g[mc].sum()))
    return dict(a=a, cov=cov, chi_red=float(np.sum(r ** 2) / gl / sig_ext ** 2) if sig_ext > 0 else np.nan, sig=sig,
                sig_ext=sig_ext, luz=luz_mod, exceso_sn=mejor_exc[0], exceso_lam=mejor_exc[1], exceso_luz=mejor_exc[2],
                sobra=mejor_exc[2], e_sobra=mejor_exc[2] / mejor_exc[0] if mejor_exc[0] > 0 else np.inf,
                n_px=int(mc.sum()), x=x, y=yy, modelo=M @ coef, fondo=fondo, G=G)


def por_ion(R, U):
    iones = list(dict.fromkeys(u["ion"] for u in U))
    a, cov = R["a"], R["cov"]
    tot = a.sum()
    J = np.array([[1.0 if u["ion"] == i else 0.0 for u in U] for i in iones])
    A_i = J @ a
    C_i = J @ cov @ J.T
    if tot <= 0:
        return pd.DataFrame(dict(ion=iones, f=0.0, ef=np.nan, sn=0.0)), np.eye(len(iones))
    one = np.ones(len(U)); var_tot = float(one @ cov @ one); cov_it = J @ cov @ one
    f = A_i / tot
    var_f = (np.diag(C_i) - 2 * f * cov_it + f ** 2 * var_tot) / tot ** 2
    e = np.sqrt(np.clip(np.diag(C_i), 0, None))
    corr = C_i / np.outer(np.where(e > 0, e, 1), np.where(e > 0, e, 1))
    return (pd.DataFrame(dict(ion=iones, f=f, ef=np.sqrt(np.clip(var_f, 0, None)),
                              sn=np.where(e > 0, A_i / np.where(e > 0, e, 1), 0.0))), corr)


def _grupos_no_separables(I, corr):
    n = len(I)
    padre = list(range(n))

    def raiz(i):
        while padre[i] != i:
            i = padre[i]
        return i
    for i in range(n):
        for j in range(i + 1, n):
            if corr[i, j] <= CORR_NO_SEPARABLES and (I.f.iloc[i] + I.f.iloc[j]) >= 0.05:
                padre[raiz(i)] = raiz(j)
    g = {}
    for i in range(n):
        g.setdefault(raiz(i), []).append(i)
    return [v for v in g.values() if len(v) > 1]


def _fino(res, esp, lo, hi, fw):
    best = None
    for e, sd in res.data.items():
        if e == esp or getattr(sd, "spectra", None) is None:
            continue
        wl = np.asarray(sd.wl, float)
        if not (wl.min() < lo and wl.max() > hi):
            continue
        fi = float(datos.instrument_fwhm_nm_local(sd, (lo + hi) / 2))
        if fi * FINO_FACTOR <= fw and (best is None or fi < best[1]):
            best = (e, fi)
    return best


def es_estructura(res, cand) -> tuple:
    b = bultos.analizar_candidato(res, cand)
    if b.get("es_bulto"):
        return True, "bulto", b
    A = res.asignaciones.set_index("candidato")
    if cand not in A.index:
        return False, "", b
    C = res.cruce["candidatos"].set_index("candidato")
    esp = C.loc[cand, "espectrometro_mejor"] if cand in C.index else None
    if esp not in res.data:
        return False, "", b
    lam = float(A.loc[cand, "lam_obs"])
    fw = float(datos.instrument_fwhm_nm_local(res.data[esp], lam))
    U = unidades(lam - 0.6 * fw, lam + 0.6 * fw, lam - 0.6 * fw, lam + 0.6 * fw, set(iones_del_gas(res.gas or "")))
    if len(U) >= 2:
        return True, "varias líneas posibles", b
    for c2, esp2, lam2, w2 in _anchos_del_shot(res):
        if c2 != cand and esp2 == esp and abs(lam - lam2) <= w2 / 2:
            b2 = bultos.analizar_candidato(res, c2)
            if b2.get("es_bulto") and b2["esp"] == esp and abs(lam - b2["lam"]) <= b2["ancho_nm"] / 2:
                return True, f"parte del bulto {c2}", b2
    return False, "", b


def _anchos_del_shot(res) -> list:
    _vigente(res)
    k = ("anchos", id(res))
    if k not in _CACHE:
        A = res.asignaciones.set_index("candidato")
        L = []
        for c in res.asignaciones.candidato:
            a = bultos.ancho_candidato(res, c)
            if a is None or c not in A.index:
                continue
            L.append((c, a[0], float(A.loc[c, "lam_obs"]), a[1]))
        _CACHE[k] = L
    return _CACHE[k]


def _bultos_del_shot(res) -> dict:
    _vigente(res)
    k = ("bultos", id(res))
    if k not in _CACHE:
        d = {}
        for c in res.asignaciones.candidato:
            bb = bultos.analizar_candidato(res, c)
            if bb.get("es_bulto"):
                d[c] = bb
        _CACHE[k] = d
    return _CACHE[k]


def analizar(res, cand, usar_fino: bool = True, forma=None) -> dict:
    aplica, motivo, b = es_estructura(res, cand)
    if not aplica:
        return dict(aplica=False, texto="")
    A = res.asignaciones.set_index("candidato")
    C = res.cruce["candidatos"].set_index("candidato")
    esp = b.get("esp") or C.loc[cand, "espectrometro_mejor"]
    sd = res.data[esp]
    lam = float(b["lam"]) if motivo.startswith("parte del bulto") else float(A.loc[cand, "lam_obs"])
    fw = float(datos.instrument_fwhm_nm_local(sd, lam))
    w = b.get("ancho_nm", np.nan) if b.get("es_bulto") else fw
    medio = max(w / 2, fw) if np.isfinite(w) else fw
    core = (lam - medio, lam + medio)
    lo, hi = core[0] - MARGEN_NM, core[1] + MARGEN_NM
    gas = set(iones_del_gas(res.gas or ""))
    U = unidades(core[0], core[1], lo, hi, gas)
    out = dict(aplica=True, motivo=motivo, candidato=cand, esp=esp, lam=lam, nucleo=core, unidades=U)
    wl, y, sat = espectro(res, esp)
    if sat[(wl >= core[0]) & (wl <= core[1])].any():
        out.update(estado="saturado", texto=f"COMPOSICIÓN ({motivo}): no se puede repartir: hay píxeles saturados en {esp}.")
        return out
    if not U:
        out.update(estado="sin candidatos", texto=f"COMPOSICIÓN ({motivo}): ninguna línea de la lista GOLEM, del gas ni de "
                                                    f"sus iones cae en {core[0]:.2f}–{core[1]:.2f} nm.")
        return out
    ex = estorbos(res, esp, lo, hi, core[0], core[1], fw)
    fz, nom_forma = forma_linea(sd, wl, fw, forma)
    out["forma"] = nom_forma
    R = repartir(wl, y, lo, hi, core, U, fw, ex, fz)
    if R is None or R["a"].sum() <= 0:
        out.update(estado="sin luz", texto=f"COMPOSICIÓN ({motivo}): las líneas candidatas no explican luz en {esp} "
                                             f"(señal insuficiente).")
        return out
    I, corr = por_ion(R, U)
    conf, conf_fino = {}, set()
    fi = _fino(res, esp, lo, hi, fw) if usar_fino else None
    if fi:
        wlf, yf, satf = espectro(res, fi[0])
        if not satf[(wlf >= core[0]) & (wlf <= core[1])].any():
            fzf, _ = forma_linea(res.data[fi[0]], wlf, fi[1], forma)
            Rf = repartir(wlf, yf, lo, hi, core, U, fi[1], estorbos(res, fi[0], lo, hi, core[0], core[1], fi[1]), fzf)
            if Rf is not None and Rf["a"].sum() > 0:
                If, _ = por_ion(Rf, U)
                for r in If.itertuples():
                    if r.sn >= 3 and r.f >= 0.05:
                        conf.setdefault(r.ion, []).append(f"el {fi[0]} lo ve ({r.f * 100:.0f} %)")
                        conf_fino.add(r.ion)
                out["fino"] = fi[0]; out["iones_fino"] = If
    if b.get("metodo") == "cabezas":
        for q in b["lineas"].itertuples():
            if q.estado == "identificada" and q.ion:
                conf.setdefault(q.ion, []).append(f"una cabeza en {q.lam:.2f}")
    niv, por = [], []
    for r in I.itertuples():
        if r.sn >= 3 and r.f >= 0.10:
            n = "confirmado" if r.ion in conf else "probable"
        elif r.sn >= 1 and r.ion in conf_fino:
            n = "confirmado"
        elif r.sn >= 1 and r.ion in conf:
            n = "probable"
        elif r.sn >= 1 or (r.sn >= 3 and r.f < 0.10):
            n = "posible"
        elif np.isfinite(r.ef) and r.f + 2 * r.ef < 0.05:
            n = "descartado"
        else:
            n = "posible"
        niv.append(n); por.append(" · ".join(dict.fromkeys(conf.get(r.ion, []))))
    I = I.assign(nivel=niv, prueba=por)
    I["_o"] = I.nivel.map({"confirmado": 0, "probable": 1, "posible": 2, "descartado": 3})
    I = I.sort_values(["_o", "f"], ascending=[True, False]).drop(columns="_o").reset_index(drop=True)
    I0, _ = por_ion(R, U)
    establecido = set(I[I.nivel.isin(["confirmado", "probable"])].ion)
    grupos = [[I0.ion.iloc[k] for k in g] for g in _grupos_no_separables(I0, corr)]
    grupos = [g for g in grupos if not (set(g) & establecido)]
    f_sobra = R["sobra"] / (R["luz"] + max(R["sobra"], 0)) if R["luz"] + max(R["sobra"], 0) > 0 else 0.0
    falta = bool(f_sobra >= 0.10 and R["exceso_sn"] >= 4)
    out["exceso_lam"] = R["exceso_lam"]; out["exceso_sn"] = R["exceso_sn"]
    if falta:
        Lc = bultos._catalogo()
        W = Lc[(Lc.wl - R["exceso_lam"]).abs() <= fw / 2]
        cand_f = []
        vist = bultos._vistos(res.asignaciones)
        for _, g in W.groupby("multiplete"):
            r = g.sort_values("gA", ascending=False).iloc[0]
            cand_f.append((r.ion in vist, float(np.nan_to_num(g.gA.sum())), f"{r.ion} {r.wl:.2f}"))
        cand_f.sort(key=lambda t: (not t[0], -t[1]))
        out["faltantes"] = [t[2] + (" (ion visto en el shot)" if t[0] else "") for t in cand_f[:5]]
    out.update(estado="ok", iones=I, no_separables=grupos, sobra_frac=float(f_sobra), falta_algo=falta, fw=fw,
               chi_red=R["chi_red"], ajuste=R)
    out["texto"] = texto(out)
    return out


def texto(c) -> str:
    if not c.get("aplica"):
        return ""
    if c.get("estado") != "ok":
        return c.get("texto", "")
    I = c["iones"]
    fo = ("forma real del instrumento" if c.get("forma") == "instrumento" else "forma de campana")
    s = [f"COMPOSICIÓN ({c['motivo']}, {c['esp']}, núcleo {c['nucleo'][0]:.2f}–{c['nucleo'][1]:.2f} nm): reparto de la luz entre "
         f"las líneas plausibles (multipletes atados por gA; {fo})."]
    for n in ("confirmado", "probable", "posible"):
        X = I[I.nivel == n]
        if len(X):
            s.append(f"  {n.upper():11s} " + " · ".join(
                f"{r.ion} {r.f * 100:.0f} ± {r.ef * 100:.0f} %" + (f" [{r.prueba}]" if r.prueba else "") for r in X.itertuples()))
    X = I[I.nivel == "descartado"]
    if len(X):
        s.append("  DESCARTADO (< 5 %): " + ", ".join(X.ion))
    for g in c.get("no_separables", []):
        f = I[I.ion.isin(g)].f.sum()
        s.append(f"  NO SEPARABLES: {' o '.join(g)} — juntos {f * 100:.0f} % (el instrumento no decide cuánto es de cada uno)")
    if c.get("falta_algo"):
        s.append(f"  ¿ES TODO? NO: cerca de {c['exceso_lam']:.2f} nm hay {c['sobra_frac'] * 100:.0f} % de la luz ({c['exceso_sn']:.0f}σ) que "
                 f"ninguna línea de la lista explica (falta una línea, o un ion fuera de la lista GOLEM)")
        if c.get("faltantes"):
            s.append("     podría ser (catálogo completo, a ≤ ½ ancho): " + " · ".join(c["faltantes"]))
        s.append("     (aviso: si el exceso cae sobre un multiplete de la lista, puede ser que sus líneas no brillen en la "
                 "proporción teórica de gA, p. ej. el triplete de O I en 777 nm)")
    else:
        s.append(f"  ¿ES TODO? Las líneas de la lista explican la luz (sin exceso ≥ 4σ). Límite: una línea a menos de ~½ ancho "
                 f"del instrumento ({c.get('fw', 0) / 2:.2f} nm) de las candidatas no se puede excluir: su luz se la llevan ellas.")
    return "\n".join(s)


def resumen_corto(c) -> str:
    if not c.get("aplica") or c.get("estado") != "ok":
        return ""
    I = c["iones"]
    X = I[I.nivel.isin(["confirmado", "probable"])]
    t = " + ".join(f"{r.ion} {r.f * 100:.0f}" for r in X.itertuples())
    return (t + " %" if t else "?") + (" + ?" if c.get("falta_algo") else "")


def tabla(res) -> pd.DataFrame:
    filas = []
    for cnd in res.asignaciones.candidato:
        try:
            c = analizar(res, cnd)
        except Exception:
            continue
        if not c.get("aplica"):
            continue
        fila = dict(candidato=cnd, lam=c["lam"], esp=c["esp"], motivo=c["motivo"], estado=c.get("estado", ""))
        if c.get("estado") == "ok":
            I = c["iones"]
            for n in ("confirmado", "probable", "posible"):
                fila[n] = ", ".join(f"{r.ion} {r.f * 100:.0f}%" for r in I[I.nivel == n].itertuples())
            fila["no_separables"] = " | ".join(" o ".join(g) for g in c["no_separables"])
            fila["luz_sin_explicar_pct"] = round(max(c["sobra_frac"], 0) * 100, 1)
            fila["falta_algo"] = c["falta_algo"]
        filas.append(fila)
    return pd.DataFrame(filas)
