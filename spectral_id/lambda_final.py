from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from spectral_id.tara import sigma_centro

from .parametros import SIGMA_LINEA_AVISO_NM


def sigma_eje(sd, lam: float) -> Tuple[float, float]:
    c = getattr(sd, "calib", None)
    if c is None:
        return 0.0, 0.0
    sf = float(c.regla.sigma_linea or 0.0)
    se = float(c.regla.sigma_extrapolacion(lam, sd.wl, sd.wl_h5)[0]) if sd.wl is not None and sd.wl_h5 is not None else 0.0
    T = sd.dump.get("temperature_C") if isinstance(sd.dump, dict) else None
    st = float(c.termica.sigma(lam, T)[0])
    return sf, float(np.hypot(se, st))


def lambda_observada(nm_eje: float, sigma_centro_nm: float, tara: Optional[float], sigma_tara: Optional[float], sd,
                     sesgo_desconocido_nm: float) -> dict:
    lam_obs = float(nm_eje) - (tara if tara is not None else 0.0)
    sf_linea, sf_extrap = sigma_eje(sd, float(nm_eje))
    sf = float(np.hypot(sf_linea, sf_extrap))
    sig = float(np.hypot(np.hypot(sigma_centro_nm, sigma_tara if tara is not None else sesgo_desconocido_nm), sf))
    return dict(lam_obs=lam_obs, sigma=sig, sigma_linea=sf_linea, sigma_extrap=sf_extrap, sigma_eje=sf)


def eje_con_tara(sd, tara: Optional[float]):
    if sd is None or getattr(sd, "wl", None) is None:
        return None
    return np.asarray(sd.wl, dtype=float) - (tara if tara is not None else 0.0)


def lambda_esperada(wl_lab: float, sigma_obs: float, sigma_mezcla: float, sd_lam, sesgo_propio=None):
    if sesgo_propio is None:
        return wl_lab, float(np.hypot(sigma_obs, sigma_mezcla))
    c_l = getattr(sd_lam, "calib", None)
    s_lin = float(c_l.regla.sigma_linea or 0.0) if c_l is not None else 0.0
    return wl_lab + sesgo_propio[0], float(np.sqrt(max(sigma_obs ** 2 - s_lin ** 2, 0.0) + sesgo_propio[1] ** 2
                                                  + sigma_mezcla ** 2))


def sigma_lambda_fina(sigma_ajuste_nm: float, sigma_tara: Optional[float], sd, lam: float,
                      sesgo_desconocido_nm: float, sigma_fina_min_nm: float) -> float:
    sf_f, se_f = sigma_eje(sd, lam)
    return float(np.sqrt(sigma_ajuste_nm ** 2 + (sigma_tara if sigma_tara is not None else sesgo_desconocido_nm) ** 2
                         + sigma_fina_min_nm ** 2 + sf_f ** 2 + se_f ** 2))
