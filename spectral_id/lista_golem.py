from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Optional, Tuple

import numpy as np
import pandas as pd

from spectral_id.rutas import GOLEM_XLSX as XLSX, GOLEM_CSV as CSV
FUENTE = "spectral line ID.xlsx (Weinzettl, GOLEM wiki, 2024)"

_ION = re.compile(r"^\s*([A-Z][a-z]?)\s+([IVX]+)")


def _norm_ion(s: str) -> str:
    m = _ION.match(str(s))
    return f"{m.group(1)} {m.group(2)}" if m else str(s).strip()


def _componentes(ion: str, comentario: str) -> list:
    if not isinstance(comentario, str):
        return []
    out = []
    for m in re.finditer(r"(\d{3,4}\.\d+)", comentario):
        antes = comentario[max(0, m.start() - 12):m.start()]
        otro = re.search(r"([A-Z][a-z]?)\s+([IVX]+)\s*$", antes)
        if otro and f"{otro.group(1)} {otro.group(2)}" != ion:
            continue
        out.append(float(m.group(1)))
    return out


def construir_csv(xlsx: Path = XLSX, csv: Path = CSV) -> pd.DataFrame:
    x = pd.read_excel(xlsx, header=0)
    x = x.loc[:, [c for c in x.columns if not str(c).startswith("Unnamed")]]
    x.columns = ["wl_nm", "ion_hoja", "comentario"][: len(x.columns)]
    x = x.dropna(subset=["wl_nm"])
    rows = []
    for r in x.itertuples():
        ion = _norm_ion(r.ion_hoja)
        comp = sorted({round(float(r.wl_nm), 5), *[round(v, 5) for v in _componentes(ion, r.comentario)]})
        rows.append(dict(ion=ion, wl_nm=float(r.wl_nm), ion_hoja=str(r.ion_hoja).strip(),
                         componentes=";".join(f"{v:.5f}" for v in comp),
                         comentario=r.comentario if isinstance(r.comentario, str) else "", fuente=FUENTE))
    d = pd.DataFrame(rows)
    if Path(csv).exists():
        v = pd.read_csv(csv)
        v = v[v.fuente.astype(str).str.startswith("agregada por el usuario")]
        if len(v):
            d = pd.concat([d, v], ignore_index=True)
    d = d.sort_values("wl_nm").reset_index(drop=True)
    d.to_csv(csv, index=False)
    return d


@lru_cache(maxsize=4)
def cargar(csv: str = str(CSV)) -> Tuple[frozenset, pd.DataFrame]:
    d = pd.read_csv(csv)
    filas = [(r.ion, float(v), float(r.wl_nm)) for r in d.itertuples() for v in str(r.componentes).split(";") if v]
    comp = pd.DataFrame(filas, columns=["ion", "wl", "wl_principal"])
    return frozenset(d.ion), comp


def nivel(ion: str, wl: float, tol_nm: float, iones_extra: Iterable[str] = (), csv: Optional[str] = None):
    iones, comp = cargar(str(csv or CSV))
    g = comp[comp.ion == ion]
    if len(g):
        d = (g.wl - wl).abs()
        i = int(np.argmin(d.values))
        if d.iloc[i] <= tol_nm:
            return "A", f"{ion} {g.wl_principal.iloc[i]:.3f}"
    if ion in iones or ion in set(iones_extra):
        return "B", ""
    return "C", ""


if __name__ == "__main__":
    pd.set_option("display.width", 200); pd.set_option("display.max_colwidth", 60); pd.set_option("display.max_rows", 100)
    d = construir_csv()
    print(d[["ion", "wl_nm", "componentes", "comentario"]].to_string(index=False))
    print(f"\n{len(d)} líneas · iones: {', '.join(sorted(set(d.ion)))}  →  {CSV.name}")
