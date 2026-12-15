from __future__ import annotations

from functools import lru_cache
from typing import Optional

import numpy as np
import pandas as pd

from . import rutas
from .datos import instrument_fwhm_nm, nm_to_px
from .gas import iones_del_gas
from .lambda_final import sigma_eje
from .tara import sigma_centro, FRAMES_LARGOS_MAX

TESTIGOS_CSV = rutas.TABLAS / "lineas" / "lineas_testigo.csv"
SNR_MIN = 15.0
MIN_FRAMES = 2
VENTANA_NM = 0.3
MARGEN_BORDE_PX = 10


@lru_cache(maxsize=1)
def tabla_testigos() -> pd.DataFrame:
    T = pd.read_csv(TESTIGOS_CSV, dtype={"excluir_en": str, "cuidado": str}).fillna({"excluir_en": "", "cuidado": ""})
    return T


@lru_cache(maxsize=1)
def _catalogo() -> pd.DataFrame:
    from .bultos import _catalogo as cat
    return cat()


def _sigma_tara(res, esp) -> tuple:
    S = res.sesgos if isinstance(getattr(res, "sesgos", None), pd.DataFrame) else pd.DataFrame()
    f = S[S.espectrometro == esp] if len(S) else S
    if not len(f):
        return 0.0, np.nan, "sin tara"
    r = f.iloc[0]
    return float(r.sesgo_nm), float(r.sigma_nm), str(r.get("nivel", ""))


def medir(res, snr_min: float = SNR_MIN) -> pd.DataFrame:
    iones = set(iones_del_gas(getattr(res, "gas", "") or ""))
    T = tabla_testigos()
    T = T[T.ion.isin(iones)]
    df = res.peaks
    if T.empty or df is None or df.empty:
        return pd.DataFrame()
    db = _catalogo()
    AN = res.anclas if isinstance(getattr(res, "anclas", None), pd.DataFrame) else pd.DataFrame()
    filas = []
    for t in T.itertuples():
        comp = db[(db.ion == t.ion) & db.wl.between(t.desde_nm, t.hasta_nm) & db.gA.notna()]
        if comp.empty:
            continue
        fuerte = float(comp.loc[comp.gA.idxmax(), "wl"])
        excl = {e.strip() for e in str(t.excluir_en).split(";") if e.strip()}
        for s, sd in res.data.items():
            if sd is None or sd.spectra is None or sd.wl is None:
                continue
            c = sd.calib
            px = nm_to_px(sd, fuerte)
            lo_px = (c.regla.px_min if c and c.regla.px_min is not None else 0) + MARGEN_BORDE_PX
            hi_px = (c.regla.px_max if c and c.regla.px_max is not None else len(sd.wl) - 1) - MARGEN_BORDE_PX
            if not (np.isfinite(px) and lo_px <= px <= hi_px):
                continue
            fw = instrument_fwhm_nm(sd)
            g = db[(db.ion == t.ion) & ((db.wl - fuerte).abs() <= fw) & db.gA.notna()]
            lam = float(np.average(g.wl, weights=g.gA)) if len(g) else fuerte
            tara, s_tara, nivel_tara = _sigma_tara(res, s)
            pk = df[(df.espectrometro == s) & (((df.nm - tara) - lam).abs() <= VENTANA_NM) & (df.forma != "impulso")
                    & (~df.saturado) & (df.n_px_sat == 0) & (df.snr >= snr_min)].copy()
            if pk.empty:
                continue
            pk["_d"] = (pk.nm - tara) - lam
            tz = pk.groupby("traza_id").agg(_m=("_d", "median"), _s=("snr", "sum"))
            tz["_a"] = tz._m.abs()
            traza = tz.sort_values(["_a", "_s"], ascending=[True, False]).index[0]
            pk = pk[pk.traza_id == traza]
            pk = pk.loc[pk.groupby("frame").snr.idxmax()]
            mf = 1 if sd.spectra.shape[0] <= FRAMES_LARGOS_MAX else MIN_FRAMES
            if pk.frame.nunique() < mf:
                continue
            d = float(np.average(pk._d, weights=pk.snr))
            snr_max = float(pk.snr.max())
            s_c = sigma_centro(s, snr_max, fw)
            s_c = float(s_c) if s_c is not None else 0.0
            s_lin, s_ext = sigma_eje(sd, lam + tara)
            sig = float(np.sqrt(s_c ** 2 + (s_tara if np.isfinite(s_tara) else 0.0) ** 2 + s_lin ** 2 + s_ext ** 2))
            es_ancla = bool(len(AN) and ((AN.espectrometro == s) & ((AN.lam_nist - lam).abs() <= 0.01)).any())
            rol = "no usable aquí" if s in excl else "ancla" if es_ancla else "testigo"
            z = d / sig if sig > 0 else np.nan
            ver = ("" if rol == "no usable aquí" else
                   "bien" if abs(z) <= 2 else "al límite" if abs(z) <= 3 else "FUERA")
            filas.append(dict(espectrometro=s, linea=f"{t.ion} {lam:.3f}", ion=t.ion, lam_nist=lam, rol=rol,
                              error_nm=d, sigma_nm=sig, z=z, veredicto=ver, n_frames=int(pk.frame.nunique()),
                              snr_max=snr_max, dispersion_frames_nm=float(pk._d.std()) if len(pk) > 1 else np.nan,
                              sigma_centro_nm=s_c, sigma_tara_nm=s_tara, sigma_linea_eje_nm=s_lin,
                              sigma_extrap_nm=s_ext, rango_calibrado=bool(pk.dentro_rango_cal.all()),
                              tara_nm=tara, nivel_tara=nivel_tara, traza=str(traza), cuidado=t.cuidado if (s in excl or t.cuidado) else ""))
    out = pd.DataFrame(filas)
    if len(out):
        out = out.sort_values(["espectrometro", "lam_nist"]).reset_index(drop=True)
    return out


def cruzadas(M: pd.DataFrame) -> pd.DataFrame:
    if M is None or M.empty:
        return pd.DataFrame()
    X = M[M.rol != "no usable aquí"]
    filas = []
    for lin, g in X.groupby("linea"):
        g = g.reset_index(drop=True)
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                a, b = g.iloc[i], g.iloc[j]
                dif = a.error_nm - b.error_nm
                sg = float(np.hypot(a.sigma_nm, b.sigma_nm))
                filas.append(dict(linea=lin, esp_a=a.espectrometro, esp_b=b.espectrometro, dif_nm=dif, sigma_nm=sg,
                                  z=dif / sg if sg > 0 else np.nan))
    return pd.DataFrame(filas)


def resumen(M: pd.DataFrame) -> pd.DataFrame:
    if M is None or M.empty:
        return pd.DataFrame()
    filas = []
    for s, g in M.groupby("espectrometro"):
        t = g[g.rol == "testigo"]
        if t.empty:
            filas.append(dict(espectrometro=s, testigos=0, frase="sin líneas testigo medibles en este shot"))
            continue
        peor = t.iloc[t.z.abs().argmax()]
        n_mal = int((t.z.abs() > 2).sum())
        frase = (f"{len(t)} testigo(s) entre {t.lam_nist.min():.0f} y {t.lam_nist.max():.0f} nm: error típico "
                 f"{t.error_nm.abs().median():.3f} nm frente a σ típica {t.sigma_nm.median():.3f} nm → "
                 + ("la σ declarada CUBRE el error" if n_mal == 0 else
                    f"{n_mal} fuera de 2σ (peor: {peor.linea}, {peor.error_nm:+.3f} nm, z {peor.z:+.1f})"))
        filas.append(dict(espectrometro=s, testigos=len(t), lam_min=t.lam_nist.min(), lam_max=t.lam_nist.max(),
                          error_tipico_nm=float(t.error_nm.abs().median()), sigma_tipica_nm=float(t.sigma_nm.median()),
                          peor_z=float(peor.z), fuera_2sigma=n_mal, frase=frase))
    return pd.DataFrame(filas)


def texto(res, M: Optional[pd.DataFrame] = None) -> str:
    M = medir(res) if M is None else M
    L = ["LÍNEAS TESTIGO · control del eje λ ENTRE anclas (líneas del gas que la tara no usa; solo se miden, no "
         "cambian nada)",
         "  error = λ medida (con la tara del shot) − λ NIST · σ = la que la app daría a una línea cualquiera ahí · "
         "z = error / σ (|z| ≤ 2 bien)"]
    if M is None or M.empty:
        return "\n".join(L + ["  (sin líneas testigo medibles: gas desconocido o líneas débiles / saturadas)"])
    for r in resumen(M).itertuples():
        L.append(f"  {r.espectrometro:8s} {r.frase}")
    L.append("")
    L.append(f"  {'esp.':8s} {'línea':14s} {'rol':15s} {'error':>8s} {'σ':>7s} {'z':>6s}  {'veredicto':10s} "
             f"{'frames':>6s} {'SNR':>6s}  notas")
    for r in M.itertuples():
        nota = ("FUERA DEL RANGO CALIBRADO · " if not r.rango_calibrado else "") + (r.cuidado or "")
        L.append(f"  {r.espectrometro:8s} {r.linea:14s} {r.rol:15s} {r.error_nm:+8.3f} {r.sigma_nm:7.3f} "
                 f"{r.z:+6.1f}  {r.veredicto:10s} {r.n_frames:6d} {r.snr_max:6.0f}  {nota[:110]}")
    C = cruzadas(M)
    if len(C):
        L.append("")
        L.append("  MISMA línea en dos espectrómetros (instrumentos independientes): diferencia de errores")
        for r in C.itertuples():
            L.append(f"    {r.linea:14s} {r.esp_a} − {r.esp_b}: {r.dif_nm:+.3f} nm (σ {r.sigma_nm:.3f}, z {r.z:+.1f})")
    return "\n".join(L)
