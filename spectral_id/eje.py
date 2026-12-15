from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from spectral_id.calibracion import Regla, regla_desde_fila
from spectral_id.termica import Termica, termica_desde_fila

COLUMNAS_EJE = tuple(f"c{i}" for i in range(12)) + ("fab_corr_px", "fab_corr_nm", "temp_ref_C", "temp_coef_nm_C_100nm",
                                                   "temp_lambda0_nm", "temp_shift_nm_C")


@dataclass
class Eje:
    spec: str
    regla: Regla = None
    termica: Termica = field(default_factory=Termica)

    def __post_init__(self):
        if self.regla is None:
            self.regla = Regla(spec=self.spec)

    def eje(self, wl_h5, temp_C: Optional[float] = None) -> np.ndarray:
        return self.termica.aplicar(self.regla.lam(wl_h5), temp_C)

    _ANTIGUOS = {"coeffs": ("regla", "coeffs"), "px_min": ("regla", "px_min"), "px_max": ("regla", "px_max"),
                 "rms_nm": ("regla", "rms_nm"), "fwhm_lamp_nm": ("regla", "fwhm_lamp_nm"), "source": ("regla", "fuente"),
                 "fab_corr_px": ("regla", "fab_corr_px"), "fab_corr_nm": ("regla", "fab_corr_nm"),
                 "sigma_linea": ("regla", "sigma_linea"), "lam_cal_min": ("regla", "lam_min"),
                 "lam_cal_max": ("regla", "lam_max"), "lineas_cal": ("regla", "lineas_cal"), "nm": ("regla", "nm"),
                 "dnm_dpx": ("regla", "dnm_dpx"), "sigma_extrapolacion": ("regla", "sigma_extrapolacion"),
                 "es_linea_de_calibracion": ("regla", "es_linea_de_calibracion"),
                 "temp_ref_C": ("termica", "T_ref"), "temp_coef": ("termica", "coef"), "temp_lambda0": ("termica", "lambda0"),
                 "temp_shift": ("termica", "shift"), "temp_min_C": ("termica", "T_min"), "temp_max_C": ("termica", "T_max"),
                 "temp_lam_min": ("termica", "lam_min"), "temp_lam_max": ("termica", "lam_max"),
                 "sigma_termica": ("termica", "sigma"), "tiene_termica": ("termica", "activa"),
                 "temperatura_fuera_de_rango": ("termica", "fuera_de_rango")}

    def __getattr__(self, nombre):
        if nombre in Eje._ANTIGUOS:
            parte, attr = Eje._ANTIGUOS[nombre]
            return getattr(object.__getattribute__(self, parte), attr)
        raise AttributeError(nombre)


def _fila(cal_csv, spec: str) -> Optional[pd.Series]:
    if not cal_csv or not Path(cal_csv).exists():
        return None
    cal = pd.read_csv(cal_csv)
    sub = cal[cal["spectrometer"].astype(str) == spec]
    return None if sub.empty else sub.iloc[0]


def cargar_eje(cal_csv, spec: str) -> Eje:
    row = _fila(cal_csv, spec)
    nombre = Path(cal_csv).name if cal_csv else ""
    if row is None:
        motivo = "sin CSV" if not cal_csv or not Path(cal_csv).exists() else "espectrómetro no está en el CSV"
        return Eje(spec=spec, regla=Regla(spec=spec, fuente=f"h5_wavelengths ({motivo})"))
    return Eje(spec=spec, regla=regla_desde_fila(row, spec, nombre), termica=termica_desde_fila(row))


def huella_eje(cal_csv, spec: str) -> str:
    try:
        r = _fila(cal_csv, spec)
        if r is None:
            return ""
        txt = "|".join(f"{k}={'' if (k not in r or pd.isna(r[k])) else r[k]}" for k in COLUMNAS_EJE)
        return hashlib.sha1(txt.encode()).hexdigest()[:10]
    except Exception:
        return ""
