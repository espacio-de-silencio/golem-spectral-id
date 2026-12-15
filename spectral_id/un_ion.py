from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.optimize import nnls

D_TODOS, D_OTRO, D_NULO = 9.0, 9.0, 25.0
SNR_MIN, FRAMES_MIN = 8.0, 2
DEC = ("asignada", "probable", "ambigua")


def juez(res, cand) -> dict:
    from . import composicion as co
    c = co.analizar(res, cand)
    if not c.get("aplica") or c.get("estado") != "ok":
        return dict(decide="", por=c.get("estado", "no aplica"))
    U = c["unidades"]
    iones = list(dict.fromkeys(u["ion"] for u in U))
    esp, core, fw = c["esp"], c["nucleo"], c["fw"]
    sd = res.data[esp]
    lo, hi = core[0] - co.MARGEN_NM, core[1] + co.MARGEN_NM
    wl, y, _ = co.espectro(res, esp)
    ex = co.estorbos(res, esp, lo, hi, core[0], core[1], fw)
    fz, _ = co.forma_linea(sd, wl, fw)
    Rt = c["ajuste"]
    s2 = Rt["sig_ext"] ** 2
    if not s2 > 0:
        return dict(decide="", por="sin ruido medible")
    chi_t = float(np.sum((Rt["y"] - Rt["modelo"]) ** 2) / s2)
    m = (wl >= lo) & (wl <= hi)
    x, yy = wl[m], y[m]
    xc = x - x.mean()
    E = np.column_stack([fz(x, l) for l in ex]) if ex else np.zeros((len(x), 0))
    M0 = np.column_stack([E, np.ones_like(x), -np.ones_like(x), xc, -xc])
    c0, _ = nnls(M0, yy)
    chi_0 = float(np.sum((yy - M0 @ c0) ** 2) / s2)
    F = []
    for i in iones:
        Ui = [u for u in U if u["ion"] == i]
        Ri = co.repartir(wl, y, lo, hi, core, Ui, fw, ex, fz)
        if Ri is None:
            continue
        chi_i = float(np.sum((Ri["y"] - Ri["modelo"]) ** 2) / s2)
        F.append(dict(ion=i, chi=chi_i, z2=max(chi_0 - chi_i, 0.0),
                      linea=max(((l, p) for u in Ui for l, p in u["lineas"]), key=lambda t: t[1])[0],
                      unidades=", ".join(u["nombre"] for u in Ui)))
    if not F:
        return dict(decide="", por="sin ajuste")
    F = pd.DataFrame(F).sort_values("chi").reset_index(drop=True)
    b = F.iloc[0]
    d2 = (F.iloc[1].chi - b.chi) if len(F) > 1 else np.inf
    info = dict(ranking=" > ".join(f"{r.ion}({r.chi - chi_t:+.0f})" for r in F.head(3).itertuples()),
                linea=f"{b.ion} {b.linea:.3f}", unidades=b.unidades, d_otro=d2, z=float(np.sqrt(b.z2)))
    if b.chi - chi_t > D_TODOS:
        return dict(decide="", por=f"{b.ion} solo no explica todo", **info)
    if d2 < D_OTRO:
        return dict(decide="", por=f"empate {b.ion}/{F.iloc[1].ion}", **info)
    if b.z2 < D_NULO:
        return dict(decide="", por="débil", **info)
    if c.get("falta_algo"):
        return dict(decide="", por="falta algo", **info)
    if b.ion == "H I" and b.linea < 420:
        return dict(decide="", por="Hδ/Hε bajo el ruido (balmer.py)", **info)
    return dict(decide=b.ion, por="decide", **info)


def revisar(A: pd.DataFrame, R: dict, df: pd.DataFrame, data: dict, sesgos=None, gas: str = "") -> tuple:
    from . import composicion as co
    if A.empty:
        return A, 0
    A = A.copy()
    S = (pd.DataFrame([dict(espectrometro=e, sesgo_nm=v[0]) for e, v in sesgos.items() if v and v[0] is not None])
         if sesgos else None)
    ns = SimpleNamespace(cruce=R, peaks=df, data=data, asignaciones=A.copy(), sesgos=S, gas=gas)
    est = A.estado.astype(str)
    decidido = est.str.startswith(DEC)
    sin_mult = est.str.startswith("probable (sin prueba de multiplete")
    mezcla = A["mezcla"].fillna("").astype(str).ne("") if "mezcla" in A else pd.Series(False, index=A.index)
    elig = ((~decidido | sin_mult) & ~mezcla & (A.snr_max >= SNR_MIN) & (A.n_frames >= FRAMES_MIN))
    if "juez_ion" not in A:
        A["juez_ion"] = ""
    n = 0
    for i in A.index[elig]:
        try:
            j = juez(ns, A.at[i, "candidato"])
        except Exception as e:
            j = dict(decide="", por=f"error: {type(e).__name__}")
        ion = j.get("decide", "")
        if not ion:
            continue
        ion_app = " ".join(str(A.at[i, "mejor"]).split()[:2])
        if decidido[i] and ion == ion_app:
            continue
        nota = (f"un solo ion explica el pico: {ion} ({j['unidades']}); ranking Δχ² {j['ranking']}; "
                f"el 2.º queda a Δχ² {j['d_otro']:.0f}; señal {j['z']:.0f}σ")
        if decidido[i]:
            A.at[i, "estado"] = f"compatible (la composición dice {ion}, no {ion_app}: {j['unidades']})"
        else:
            A.at[i, "estado"] = f"compatible (un solo ion explica el pico: {ion})"
        A.at[i, "nivel"] = "ion"
        A.at[i, "identificacion"] = f"{ion} (un solo ion explica el pico)"
        A.at[i, "iones_posibles"] = ion
        if "fiabilidad" in A:
            A.at[i, "fiabilidad"] = ""
            A.at[i, "motivo_fiabilidad"] = ""
        A.at[i, "juez_ion"] = nota
        n += 1
    co._CACHE.clear()
    return A, n
