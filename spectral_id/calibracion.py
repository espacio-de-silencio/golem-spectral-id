from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import pandas as pd

from .parametros import (
    EXTRAP_NM_POR_NM, EXTRAP_PROBADO_NM)


@dataclass
class Regla:
    spec: str
    coeffs: List[float] = field(default_factory=list)
    fab_corr_px: List[float] = field(default_factory=list)
    fab_corr_nm: List[float] = field(default_factory=list)
    px_min: Optional[float] = None
    px_max: Optional[float] = None
    lam_min: Optional[float] = None
    lam_max: Optional[float] = None
    rms_nm: Optional[float] = None
    fwhm_lamp_nm: Optional[float] = None
    sigma_linea: Optional[float] = None
    lineas_cal: List[str] = field(default_factory=list)
    fuente: str = "h5_wavelengths"

    def nm(self, px):
        px = np.asarray(px, dtype=float)
        return np.polyval(self.coeffs[::-1], px) if self.coeffs else None

    def dnm_dpx(self, px):
        px = np.asarray(px, dtype=float)
        if not self.coeffs:
            return None
        der = [k * c for k, c in enumerate(self.coeffs)][1:]
        return np.polyval(der[::-1], px)

    def lam(self, wl_h5) -> np.ndarray:
        wl_h5 = np.asarray(wl_h5, dtype=float)
        px = np.arange(len(wl_h5), dtype=float)
        if self.coeffs:
            return np.asarray(self.nm(px), dtype=float)
        if self.fab_corr_px:
            return wl_h5 - np.interp(px, self.fab_corr_px, self.fab_corr_nm)
        return wl_h5.copy()

    def sigma_extrapolacion(self, lam, wl_final, wl_h5) -> np.ndarray:
        lam = np.atleast_1d(np.asarray(lam, dtype=float))
        out = np.zeros_like(lam)
        wl_final = np.asarray(wl_final, float); wl_h5 = np.asarray(wl_h5, float)
        lo, hi = self.lam_min, self.lam_max
        if lo is None or hi is None or len(wl_final) < 2:
            return out
        D = wl_final - wl_h5
        dlo, dhi = np.interp(lo, wl_final, D), np.interp(hi, wl_final, D)
        Dl = np.interp(lam, wl_final, D)
        bajo, sobre = lam < lo, lam > hi
        piso = lambda d: EXTRAP_NM_POR_NM * d * np.maximum(1.0, d / EXTRAP_PROBADO_NM)
        out[bajo] = np.maximum(np.abs(Dl[bajo] - dlo), piso(lo - lam[bajo]))
        out[sobre] = np.maximum(np.abs(Dl[sobre] - dhi), piso(lam[sobre] - hi))
        return out

    def es_linea_de_calibracion(self, ion: str, wl_nm: float, tol_nm: float = 0.3) -> bool:
        for t in self.lineas_cal:
            try:
                i, w = t.rsplit(" ", 1)
                if i.strip() == str(ion).strip() and abs(float(w) - float(wl_nm)) <= tol_nm:
                    return True
            except Exception:
                continue
        return False


def regla_desde_fila(row: Optional[pd.Series], spec: str, nombre_tabla: str = "") -> Regla:
    if row is None:
        return Regla(spec=spec, fuente=f"h5_wavelengths ({nombre_tabla or 'sin tabla'})")
    coeffs = []
    for k in range(12):
        v = row.get(f"c{k}", np.nan)
        if pd.isna(v):
            break
        coeffs.append(float(v))
    g = lambda c: (float(row[c]) if c in row and pd.notna(row[c]) else None)
    lista = lambda c: ([float(v) for v in str(row[c]).split(";") if v.strip()] if c in row and pd.notna(row[c]) else [])
    cpx, cnm = lista("fab_corr_px"), lista("fab_corr_nm")
    if len(cpx) != len(cnm) or len(cpx) < 2:
        cpx, cnm = [], []
    fuente = (f"CSV: {nombre_tabla}" if coeffs else
              f"eje del fabricante corregido con {len(cpx)} nodos ({nombre_tabla})" if cpx else
              f"h5_wavelengths (eje del fabricante, indicado en {nombre_tabla})")
    lineas = ([t.strip() for t in str(row["lineas_de_calibracion"]).split(";") if t.strip()]
              if "lineas_de_calibracion" in row and pd.notna(row["lineas_de_calibracion"]) else [])
    return Regla(spec=spec, coeffs=coeffs, fab_corr_px=cpx, fab_corr_nm=cnm, px_min=g("px_lines_min"),
                 px_max=g("px_lines_max"), lam_min=g("lam_lines_min_nm"), lam_max=g("lam_lines_max_nm"),
                 rms_nm=g("rms_nm"), fwhm_lamp_nm=g("fwhm_lamp_nm"), sigma_linea=g("sigma_linea_nm"),
                 lineas_cal=lineas, fuente=fuente)
