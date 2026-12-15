from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

_COLUMNAS = [
    ("plasma", "gas"), ("pos. ctrl.", "pos_ctrl"), ("ubt", "U_Bt_V"), ("bt max", "Bt_max_T"), ("uet", "U_Et_V"),
    ("ip max", "Ip_max_kA"), ("req. pwg", "p_req_mPa"), ("meas. pwg", "p_med_mPa"), ("plasma duration", "duracion_ms"),
    ("ne (t)", "ne_interf"), ("time", "segmento_ms"), ("τe ⭐", "tauE_ms"), ("⟨bt⟩", "Bt_medio_T"),
    ("⟨ip⟩", "Ip_medio_kA"), ("⟨ne⟩", "ne_medio_m3"), ("⟨te⟩", "Te_medio_eV"), ("observations", "observaciones"),
    ("program", "programa"), ("ip (t)", "ref_Ip"), ("fast cameras", "ref_camaras"), ("τe golem", "ref_tauE"),
]
NUMERICAS = ["U_Bt_V", "Bt_max_T", "U_Et_V", "Ip_max_kA", "p_req_mPa", "p_med_mPa", "duracion_ms", "segmento_ms",
             "tauE_ms", "Bt_medio_T", "Ip_medio_kA", "ne_medio_m3", "Te_medio_eV"]


def _norm(x) -> str:
    return re.sub(r"\s+", " ", str(x)).strip().lower() if pd.notna(x) else ""


def _num(x):
    if pd.isna(x):
        return np.nan
    s = str(x).strip().replace(",", ".")
    m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", s)
    return float(m.group()) if (m and s not in ("-", "")) else np.nan


def _leer_crudo(ruta: Path) -> pd.DataFrame:
    if ruta.suffix.lower() in (".xlsx", ".xlsm", ".xls"):
        return pd.read_excel(ruta, header=None, dtype=str)
    return pd.read_csv(ruta, header=None, dtype=str, encoding="utf-8-sig")


def _sesion(celda: str) -> dict:
    lineas = [l.strip() for l in str(celda).splitlines()]
    out = dict(sesion=lineas[0] if lineas else "", sesion_shots="", fecha_sesion=pd.NaT, equipo="", diag_ok="",
               diag_fallas="")
    if len(lineas) > 1 and re.fullmatch(r"[\dx]+\s*/\s*[\dx]+", lineas[1] or ""):
        out["sesion_shots"] = lineas[1]
    i_fecha = next((i for i, l in enumerate(lineas) if re.fullmatch(r"\d{1,2}\.\d{1,2}\.\d{4}", l)), None)
    if i_fecha is not None:
        out["fecha_sesion"] = pd.to_datetime(lineas[i_fecha], format="%d.%m.%Y", errors="coerce")
        out["equipo"] = ", ".join(l for l in lineas[2:i_fecha] if l)
        resto, modo, ok, mal = lineas[i_fecha + 1:], None, [], []
        for l in resto:
            if not l:
                continue
            for sim, nuevo in (("✅", "ok"), ("❌", "mal")):
                if l.startswith(sim):
                    modo, l = nuevo, l[len(sim):].strip()
            if l and modo == "ok":
                ok.append(l)
            elif l and modo == "mal":
                mal.append(l)
        out["diag_ok"], out["diag_fallas"] = ", ".join(ok), ", ".join(mal)
    return out


def cargar_bitacora(ruta) -> pd.DataFrame:
    ruta = Path(ruta)
    d = _leer_crudo(ruta)
    filas_h = [i for i in range(min(len(d), 30)) if any(_norm(v) == "shot#" for v in d.iloc[i])]
    if not filas_h:
        raise ValueError(f"{ruta.name}: no encuentro la fila de encabezados (la que tiene «shot#»)")
    h = filas_h[0]
    enc = [_norm(v) for v in d.iloc[h]]
    c_shot = enc.index("shot#")
    cols = {}
    for clave, nombre in _COLUMNAS:
        j = next((k for k, e in enumerate(enc) if k > c_shot and e.startswith(clave) and k not in cols.values()), None)
        if j is not None:
            cols[nombre] = j
    filas, ses = [], {}
    for i in range(h + 1, len(d)):
        r = d.iloc[i]
        c0 = r.iloc[0]
        if pd.notna(c0) and re.match(r"^S\d+", str(c0).strip()):
            ses = _sesion(c0)
        celda = str(r.iloc[c_shot]) if pd.notna(r.iloc[c_shot]) else ""
        m = re.search(r"\b(\d{5})\b", celda)
        if not m:
            continue
        f = dict(shot=int(m.group(1)), destacado="⭐" in celda, **ses)
        for nombre, j in cols.items():
            v = r.iloc[j]
            f[nombre] = (None if (pd.isna(v) or str(v).strip() in ("", "-")) else str(v).strip())
        filas.append(f)
    B = pd.DataFrame(filas)
    if B.empty:
        raise ValueError(f"{ruta.name}: no hay filas con número de shot")
    for c in NUMERICAS:
        if c in B:
            B[c] = B[c].map(_num)
    g = B.get("gas", pd.Series("", index=B.index)).fillna("")
    B["calibracion"] = g.str.extract(r"(\w+)\s*calib", flags=re.I)[0].fillna("")
    B["gas"] = g.str.split("\n").str[0].str.strip()
    B["plasma"] = ~B.gas.str.lower().isin(["no", ""])
    obs = B.get("observaciones", pd.Series(None, index=B.index)).fillna("")
    partes = obs.str.split(r"\[ANALYSIS\]", n=1, regex=True)
    B["observaciones"] = partes.str[0].str.strip()
    B["analisis"] = partes.str[1].fillna("").str.strip()
    if "programa" in B:
        B["programa_bloque"] = B.groupby("sesion", dropna=False).programa.ffill()
    else:
        B["programa"] = None
        B["programa_bloque"] = None
    for c in ("ref_Ip", "ref_camaras", "ref_tauE", "pos_ctrl", "ne_interf"):
        if c not in B:
            B[c] = None
    B = B.sort_values("shot").drop_duplicates("shot", keep="first").reset_index(drop=True)
    B.attrs["archivo"] = str(ruta)
    return B


def buscar_shot(B: pd.DataFrame, shot: int) -> Optional[pd.Series]:
    if B is None:
        return None
    f = B[B.shot == int(shot)]
    return f.iloc[0] if len(f) else None


def shots_de_la_sesion(B: pd.DataFrame, shot: int) -> pd.DataFrame:
    r = buscar_shot(B, shot)
    if r is None or not r.get("sesion"):
        return B.iloc[0:0]
    return B[B.sesion == r.sesion]


def resumen_bitacora(B: pd.DataFrame) -> pd.DataFrame:
    g = B.groupby("sesion", dropna=False)
    return pd.DataFrame({
        "fecha": g.fecha_sesion.first(), "equipo": g.equipo.first(), "shots": g.shot.size(),
        "desde": g.shot.min(), "hasta": g.shot.max(), "con_plasma": g.plasma.sum(),
        "H2": g.gas.apply(lambda s: (s == "H2").sum()), "He": g.gas.apply(lambda s: (s == "He").sum()),
        "H2+He": g.gas.apply(lambda s: s.str.replace(" ", "").eq("H2+He").sum()),
        "destacados": g.destacado.sum(), "diag_fallas": g.diag_fallas.first(),
    }).reset_index()
