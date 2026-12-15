from __future__ import annotations

import itertools
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.optimize import nnls

DEC = ("asignada", "probable", "ambigua")
BULTO = (369.0, 376.6)
BULTO_AJUSTE = (366.0, 379.0)
PAR_H = (646.61, 650.02)
PAR_TOL = 0.25
PAR_TOL_HALPHA = 0.08
PAR_MIN_FRAMES = 2
O5_UV = [(278.05, 278.40), (278.60, 278.80)]
O5_UV_TXT = ("posible O V 278.101 / 278.699 (con O II 278.30 al lado): en este shot sale O V 650; el pico del UV sale solo "
             "en shots con O V (7 de 7) y covaría con el 650 (ρ 0.78). Su centro (~278.2) cae entre O V 278.10 y O II "
             "278.30, por eso es un rótulo y no una decisión (A99)")

RASGOS = [
    (703.12, 0.20, "rasgo real sin identificar 703.1 nm (¿O IV?): solo en shots de H, crece hacia el final de la descarga; no es "
                   "Ar I (faltan 696.5, 750.4, 763.5 y 811.5) y O III 703.14 es demasiado débil (A94). ¿O IV 703.234? sin confirmar (A99): NIST no la observó "
                   "(solo calculada), falta su compañera 705.36 y el rasgo sube antes que O IV y O V"),
    (559.48, 0.15, "rasgo real sin identificar 559.5 nm: en ~3 de 4 shots de H, sigue al oxígeno; O III 559.24 queda a "
                   "0.24 nm, demasiado lejos para la calibración (A94)"),
]
IONES_BULTO = ["H I", "He I", "C I", "C II", "C III", "N I", "N II", "N III", "O I", "O II", "O III", "Cl II"]
D_BIC, DESPLAZ_NULO, TE = 10.0, 1.3, (2, 5, 10, 20)


_DB = {}


def _db() -> pd.DataFrame:
    if "d" not in _DB:
        from . import rutas
        _DB["d"] = pd.read_csv(rutas.DB_CSV)
    return _DB["d"]


def _hay_H(A, gas) -> bool:
    if "H" in str(gas).replace("He", ""):
        return True
    m = A.mejor.astype(str).str.match(r"H I (656|486)") & A.estado.astype(str).str.startswith(DEC)
    return bool(m.any())


def _ajuste(cols, x, z, sig):
    xc = x - x.mean()
    M = np.column_stack(cols + [np.ones_like(x), -np.ones_like(x), xc, -xc])
    c, _ = nnls(M, z)
    chi = float(np.sum(((z - M @ c) / sig) ** 2))
    return chi + (len(cols) + 2) * np.log(len(x)), c[:len(cols)]


def _region(ns, desplazar=0.0):
    from . import composicion as co
    sd = ns.data.get("IRVISUV")
    if sd is None or sd.spectra is None:
        return None
    wl, y, sat = co.espectro(ns, "IRVISUV")
    lo, hi = BULTO_AJUSTE
    m = (wl >= lo) & (wl <= hi)
    if m.sum() < 8 or np.asarray(sat)[m].any():
        return None
    x, z = wl[m], y[m]
    fw = float(co.datos.instrument_fwhm_nm_local(sd, (lo + hi) / 2))
    fz, _ = co.forma_linea(sd, wl, fw)
    fl = ((wl > lo - 6) & (wl < lo)) | ((wl > hi) & (wl < hi + 6))
    r = np.abs(np.diff(y[fl]))
    sig = float(np.median(r) / 0.6745 / np.sqrt(2)) if len(r) > 6 else float(np.std(z))
    if not sig > 0:
        return None
    DB = _db()
    DB = DB[DB.gA.notna() & (DB.gA > 0) & DB.Ek_eV.notna() & DB.ion.isin(IONES_BULTO)
            & ~DB.prohibida.fillna(False).astype(bool)]
    T = {}
    for ion in IONES_BULTO:
        L = DB[(DB.ion == ion) & (DB.wl + desplazar).between(lo - 1.5, hi + 1.5)]
        if L.empty:
            continue
        best = None
        for Te in TE:
            w = L.gA.to_numpy() * np.exp(-L.Ek_eV.to_numpy() / Te)
            t = sum(wi * fz(x, li + desplazar) for wi, li in zip(w, L.wl.to_numpy()))
            if np.max(t) <= 0:
                continue
            t = t / t.max()
            b, c = _ajuste([t], x, z, sig)
            if c[0] > 0 and (best is None or b < best[0]):
                best = (b, t)
        if best:
            T[ion] = best[1]
    b0, _ = _ajuste([], x, z, sig)
    mod = {(): b0}
    for i in T:
        mod[(i,)], _ = _ajuste([T[i]], x, z, sig)
    for i, j in itertools.combinations(T, 2):
        mod[(i, j)], _ = _ajuste([T[i], T[j]], x, z, sig)
    mejor = min(mod, key=mod.get)
    dec = [k for k in mejor if min(v for kk, v in mod.items() if k not in kk) - mod[mejor] > D_BIC]
    return dec, mod[mejor], b0


def bulto_o3(ns) -> tuple:
    real, nulo = _region(ns), _region(ns, DESPLAZ_NULO)
    if real is None or nulo is None:
        return False, "sin ajuste (zona saturada o sin datos)"
    gana = (real[2] - real[1]) - (nulo[2] - nulo[1])
    ok = ("O III" in real[0]) and gana > D_BIC and ("O III" not in nulo[0])
    txt = (f"ajuste 366–379 nm: decide {', '.join(real[0]) or 'nada'}; catálogo real − corrido ΔBIC {gana:.0f}; "
           f"con el corrido decide {', '.join(nulo[0]) or 'nada'}")
    return ok, txt


def revisar(A: pd.DataFrame, R: dict, df, data: dict, sesgos=None, gas: str = "") -> tuple:
    if A.empty:
        return A, 0
    A = A.copy()
    A["estructura"] = ""
    if not _hay_H(A, gas):
        return A, 0
    n = 0
    esp = A.espectrometros.astype(str)
    for L in PAR_H:
        tol = esp.str.contains("Halpha").map({True: PAR_TOL_HALPHA, False: PAR_TOL})
        m = ((A.lam_obs - L).abs() <= tol) & (A.n_frames.fillna(0) >= PAR_MIN_FRAMES)
        A.loc[m, "estructura"] = ("par 646.6/650.0 nm: probable O V (oxígeno 4 veces ionizado, tipo berilio) 650.024 "
                                  "(2p3p ³D₃–2p3d ³F₄) y 646.614. Evidencia (otra sesión, A96–A97): posición 650.02 ± 0.01 "
                                  "una vez descontado el desfase común con C II en el Halpha; una sola línea angosta, algo "
                                  "más ancha que C II (ion más caliente); aparece solo en la fase más caliente y sigue a la "
                                  "T_e y al C III; covaría con O V 278.1 (ρ 0.78). Descartados: el doblete de O II, otros "
                                  "iones calientes de NIST, el segundo orden. El mismo par se usa de rutina en los tokamaks "
                                  "Aditya/ADITYA-U. Que no se vean O V 493.0 / 559.8 en el VIS no va en contra (A99): el nivel "
                                  "de 559.8 decae casi todo (99.98 %) por la línea de 19.29 nm, 493.0 no tiene transición "
                                  "asignada en NIST, y el VIS apenas ve el propio 650 (2.7σ contra 25σ en el Halpha). "
                                  "O V entra en la segunda pasada solo en shots calientes (A98–A99).")
        n += int(m.sum())
    from .ga_calculado import shot_caliente
    if shot_caliente(A):
        for (a, b) in O5_UV:
            m = A.lam_obs.between(a, b) & (A.n_frames.fillna(0) >= 2) & (A.estructura == "")
            A.loc[m, "estructura"] = O5_UV_TXT
            n += int(m.sum())
    for L, tol, txt in (RASGOS if "H" in str(gas).replace("He", "") else ()):
        m = ((A.lam_obs - L).abs() <= tol) & (A.estructura == "")
        A.loc[m, "estructura"] = txt
        n += int(m.sum())
    mb = A.lam_obs.between(*BULTO) & esp.str.contains("IRVISUV")
    if mb.any():
        S = (pd.DataFrame([dict(espectrometro=e, sesgo_nm=v[0]) for e, v in sesgos.items() if v and v[0] is not None])
             if sesgos else None)
        ns = SimpleNamespace(cruce=R, peaks=df, data=data, asignaciones=A.copy(), sesgos=S, gas=gas)
        try:
            ok, txt = bulto_o3(ns)
        except Exception as e:
            ok, txt = False, f"sin ajuste ({type(e).__name__})"
        A.loc[mb, "estructura"] = ((f"bulto 369–376.6 nm: O III CONFIRMADO en este shot ({txt}); el O II no se puede "
                                    f"afirmar con este método (A76)") if ok else
                                   (f"zona del bulto de O III (369–376.6 nm; A71–A79), no confirmado en este shot ({txt})"))
        n += int(mb.sum())
    return A, n


def corto(texto: str) -> str:
    t = str(texto or "")
    if t.startswith("par 646.6"):
        return "probable O V (par 646.6/650.0; plasma caliente)"
    if t.startswith("posible O V 278"):
        return "posible O V 278 (shot caliente; con O II al lado)"
    if t.startswith("rasgo real sin identificar"):
        return t.split(":")[0].replace("rasgo real sin identificar", "rasgo real sin identificar,") + " (se repite entre shots)"
    if "CONFIRMADO" in t:
        return "bulto O III"
    if t.startswith("zona del bulto"):
        return "zona del bulto O III"
    return ""
