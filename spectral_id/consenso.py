from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

SNR_SEMILLA, K_SHOTS = 10.0, 2
DEC = ("asignada", "probable", "ambigua")
BASE_PUC = Path(__file__).resolve().parents[1] / "GOLEM-PUC_shots-2025(All).csv"


def sesiones_puc(ruta=BASE_PUC) -> dict:
    d = pd.read_csv(ruta, header=None, skiprows=5)
    ses, out = None, {}
    for r in d.itertuples(index=False):
        if isinstance(r[0], str) and re.match(r"S\d", r[0].strip()):
            ses = r[0].strip().split("\n")[0]
        try:
            s = int(float(r[1]))
        except (TypeError, ValueError):
            continue
        g = str(r[2]).strip()
        if ses and g and not g.startswith("No") and "calib" not in g:
            out[s] = ses
    return out


def _clave(ion, wl):
    return f"{ion} {wl:.3f}"


def _decididos(A):
    return A.estado.astype(str).str.startswith(DEC)


def semillas(R: dict, excluir=None) -> dict:
    S = {}
    for s, r in R.items():
        A = r.asignaciones
        est = A.estado.astype(str)
        ok = (_decididos(A) & (A.nivel == "línea") & (A.snr_max >= SNR_SEMILLA)
              & (A.get("fiabilidad", pd.Series("", index=A.index)).astype(str) != "poco fiable")
              & ~est.str.contains("consenso de sesión") & ~est.str.contains("sin prueba de multiplete"))
        for c, m in zip(A.candidato[ok], A.mejor[ok].astype(str)):
            if excluir and (s, c) == excluir:
                continue
            S.setdefault(m, set()).add(s)
    return S


def _vivas(r):
    H = r.hipotesis
    H = H[H.estado != "descartada"]
    return H.assign(clave=[_clave(i, w) for i, w in zip(H.ion, H.wl_lab)])


def proponer(s, cand, Hv, S, k=K_SHOTS):
    viv = set(Hv[Hv.candidato == cand].clave)
    apoyos = {c: len(S[c] - {s}) for c in viv if c in S and len(S[c] - {s}) >= 1}
    fuertes = [c for c, n in apoyos.items() if n >= k]
    if len(fuertes) == 1 and len(apoyos) == 1:
        return fuertes[0], "consenso"
    if fuertes:
        return None, "ambiguo (dos semillas)"
    return None, ("apoyo insuficiente" if apoyos else "sin semilla")


def aplicar(R: dict, k=K_SHOTS) -> pd.DataFrame:
    S = semillas(R)
    fil = []
    for s, r in R.items():
        A, Hv = r.asignaciones, _vivas(r)
        ya = set(A[_decididos(A) & (A.nivel == "línea")].mejor.astype(str))
        jz = A["juez_ion"].fillna("").astype(str).ne("") if "juez_ion" in A else pd.Series(False, index=A.index)
        for x in A[~_decididos(A) & ~jz].itertuples():
            c, por = proponer(s, x.candidato, Hv, S, k)
            if c and c not in ya:
                dl = float(Hv[(Hv.candidato == x.candidato) & (Hv.clave == c)].delta_nm.abs().min())
                fil.append(dict(shot=s, candidato=x.candidato, lam=float(x.lam_obs), snr=float(x.snr_max),
                                nivel_antes=x.nivel, antes=str(x.identificacion), linea=c, dl=dl,
                                shots_apoyo=len(S[c] - {s})))
    F = pd.DataFrame(fil)
    if F.empty:
        return F
    F = F.sort_values("dl")
    return F[~F.duplicated(["shot", "linea"])].reset_index(drop=True)


def escribir(r, F: pd.DataFrame, sesion: str):
    A = r.asignaciones
    if "consenso" not in A:
        A["consenso"] = ""
    for x in F[F.shot == r.shot].itertuples():
        i = A.index[A.candidato == x.candidato][0]
        A.at[i, "mejor"] = x.linea
        A.at[i, "estado"] = f"probable (consenso de sesión: decidida en {x.shots_apoyo} shots de {sesion})"
        A.at[i, "nivel"] = "línea"
        A.at[i, "identificacion"] = x.linea
        A.at[i, "iones_posibles"] = x.linea.rsplit(" ", 1)[0]
        if "fiabilidad" in A:
            A.at[i, "fiabilidad"] = ""
            A.at[i, "motivo_fiabilidad"] = ""
        A.at[i, "consenso"] = f"{x.linea}: decidida con SNR ≥ {SNR_SEMILLA:g} en {x.shots_apoyo} otros shots de {sesion}"


def tapar(R: dict, k=K_SHOTS) -> pd.DataFrame:
    fil = []
    for s, r in R.items():
        A, Hv = r.asignaciones, _vivas(r)
        est = A.estado.astype(str)
        d = A[_decididos(A) & (A.nivel == "línea") & (A.snr_max >= SNR_SEMILLA)
              & ~est.str.contains("sin prueba de multiplete") & ~est.str.contains("consenso")]
        for x in d.itertuples():
            c, por = proponer(s, x.candidato, Hv, semillas(R, excluir=(s, x.candidato)), k)
            real = str(x.mejor)
            fil.append(dict(shot=s, lam=float(x.lam_obs), real=real, consenso=c, por=por,
                            resultado=("acierta" if c == real else
                                       "mismo ion, otra línea" if c and c.rsplit(" ", 1)[0] == real.rsplit(" ", 1)[0] else
                                       "se equivoca" if c else "no decide")))
    return pd.DataFrame(fil)


def para_shot(res, carpeta: str, gas=None, minimo: int = 3):
    from . import analisis_shot
    S = sesiones_puc()
    ses = S.get(int(res.shot))
    if not ses:
        return pd.DataFrame(), 0, None
    R = {int(res.shot): res}
    for s, se in S.items():
        if se == ses and s != int(res.shot):
            r = analisis_shot.obtener_si_esta(s, carpeta, gas)
            if r is None and gas:
                r = analisis_shot.obtener_si_esta(s, carpeta, None)
            if r is not None and (r.gas or "") == (res.gas or ""):
                R[s] = r
    if len(R) < minimo:
        return pd.DataFrame(), len(R) - 1, ses
    F = aplicar(R)
    return (F[F.shot == int(res.shot)] if not F.empty else F), len(R) - 1, ses


def texto(res, carpeta: str, gas=None) -> str:
    F, n, ses = para_shot(res, carpeta, gas)
    if ses is None:
        return "Consenso de sesión: este shot no está en la base GOLEM-PUC (sin sesión)."
    cab = (f"Consenso de sesión ({ses}, gas {res.gas or '?'}; {n} shots hermanos ya analizados en esta carpeta; "
           f"semillas: líneas decididas con SNR ≥ {SNR_SEMILLA:g} en ≥ {K_SHOTS} hermanos):")
    if n + 1 < 3:
        return cab + "\n   (hacen falta al menos 2 hermanos analizados; ábrelos o corre respaldo_ajustes/consenso_sesion.py)"
    if F.empty:
        return cab + "\n   ninguna línea de este shot sube por consenso."
    L = [cab] + [f"   {x.candidato}  {x.lam:8.3f} nm  «{x.antes}» → {x.linea}  (decidida en {x.shots_apoyo} hermanos)"
                 for x in F.itertuples()]
    return "\n".join(L) + "\n   (solo informa: el resultado del shot no cambia; ver A70)"
