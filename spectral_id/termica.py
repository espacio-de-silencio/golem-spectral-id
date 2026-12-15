from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd


@dataclass
class Termica:
    T_ref: Optional[float] = None
    coef: Optional[float] = None
    lambda0: Optional[float] = None
    shift: Optional[float] = None
    T_min: Optional[float] = None
    T_max: Optional[float] = None
    lam_min: Optional[float] = None
    lam_max: Optional[float] = None

    @property
    def activa(self) -> bool:
        return bool(self.estira or self.shift)

    @property
    def estira(self) -> bool:
        return bool(self.coef) and self.lambda0 is not None

    def _T_valida(self, T) -> bool:
        return T is not None and self.T_ref is not None and np.isfinite(T)

    def aplicar(self, lam, T) -> np.ndarray:
        lam = np.asarray(lam, dtype=float)
        if not self._T_valida(T):
            return lam
        dT = float(T) - self.T_ref
        if self.estira:
            lam = lam - self.coef * (lam - self.lambda0) / 100.0 * dT
        if self.shift:
            lam = lam - self.shift * dT
        return lam

    def sigma(self, lam, T) -> np.ndarray:
        lam = np.atleast_1d(np.asarray(lam, dtype=float))
        out = np.zeros_like(lam)
        if T is None or self.T_ref is None or self.lam_min is None or self.lam_max is None or not self.estira:
            return out
        dT = abs(float(T) - float(self.T_ref))
        k = lambda x: self.coef * (x - self.lambda0) / 100.0
        borde = np.clip(lam, self.lam_min, self.lam_max)
        return dT * np.abs(k(lam) - k(borde))

    def fuera_de_rango(self, T) -> bool:
        if not self.activa or T is None or self.T_min is None or self.T_max is None:
            return False
        return not (self.T_min <= float(T) <= self.T_max)


def termica_desde_fila(row: Optional[pd.Series]) -> Termica:
    if row is None:
        return Termica()
    g = lambda c: (float(row[c]) if c in row and pd.notna(row[c]) else None)
    return Termica(T_ref=g("temp_ref_C"), coef=g("temp_coef_nm_C_100nm"), lambda0=g("temp_lambda0_nm"),
                   shift=g("temp_shift_nm_C"), T_min=g("temp_min_C"), T_max=g("temp_max_C"),
                   lam_min=g("temp_lambda_min_nm"), lam_max=g("temp_lambda_max_nm"))
