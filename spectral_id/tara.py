from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

from spectral_id.datos import HUB, instrument_fwhm_nm, nm_to_px
from spectral_id.eje import huella_eje

from spectral_id import rutas
TABLAS = rutas.TABLAS
RAIZ_APP = Path(__file__).resolve().parents[1]


TARAS_SHOT_CSV = rutas.TARAS_SHOT_CSV
DERIVA_CSV = rutas.DERIVA_CSV
CAL_CSV = rutas.CAL_CSV
from .parametros import (
    TARA_DIA_MIN_SHOTS, DISP_MIN_NM, EXTRAP_MAX_DIAS, SIGMA_TARA_MIN_NM, CONCUERDA_K, LIMPIEZA_MIN_NM,
    NO_CONCUERDAN_NM, FRAMES_LARGOS_MAX, SESGO_MIN_DIAS)

_CACHE: Dict = {}


def _tablas():
    k = tuple((f, f.stat().st_mtime if f.exists() else 0) for f in (TARAS_SHOT_CSV, DERIVA_CSV, CAL_CSV))
    if _CACHE.get("k") != k:
        T = pd.read_csv(TARAS_SHOT_CSV) if TARAS_SHOT_CSV.exists() else pd.DataFrame()
        D = pd.read_csv(DERIVA_CSV).set_index("espectrometro") if DERIVA_CSV.exists() else pd.DataFrame()
        vigente, aviso = {}, {}
        if not T.empty:
            T["dia"] = pd.to_datetime(T.fecha).map(pd.Timestamp.toordinal).astype(float)
            for s in T.espectrometro.unique():
                h = huella_eje(CAL_CSV, s)
                ok = (T[T.espectrometro == s].huella_eje.astype(str) == h).all()
                vigente[s] = bool(ok)
                if not ok:
                    aviso[s] = (f"taras_por_shot.csv se midió con otra calibración de {s} (huella distinta): no se usa; "
                                f"regenerar con respaldo_ajustes/calibracion/25_taras_forma_deriva.py")
        _CACHE.update(k=k, T=T, D=D, vigente=vigente, aviso=aviso, dias={})
    return _CACHE


def aviso_tabla(spec: str) -> str:
    return _tablas()["aviso"].get(spec, "")


def _dias(spec: str) -> pd.DataFrame:
    C = _tablas()
    if spec in C["dias"]:
        return C["dias"][spec]
    T = C["T"]
    g = T[(T.espectrometro == spec)] if not T.empty else T
    rows = []
    for (fecha, dia), x in g.groupby(["fecha", "dia"]):
        if len(x) < TARA_DIA_MIN_SHOTS:
            continue
        v = x.sesgo_shot_nm.values
        med = float(np.median(v)); disp = max(1.4826 * float(np.median(np.abs(v - med))), DISP_MIN_NM)
        rows.append(dict(fecha=fecha, dia=dia, shot_min=int(x.shot.min()), shot_max=int(x.shot.max()), sesgo_nm=med,
                         dispersion_nm=disp, n=len(x)))
    d = pd.DataFrame(rows).sort_values("dia").reset_index(drop=True) if rows else pd.DataFrame()
    C["dias"][spec] = d
    return d


def fecha_real(shot: int, carpeta=None) -> Optional[float]:
    T = _tablas()["T"]
    x = T[T.shot == shot] if not T.empty else T
    if len(x):
        return float(x.dia.iloc[0])
    if carpeta:
        import json
        f = Path(carpeta) / f"shot_{shot}" / "golem_ficha.json"
        try:
            fh = json.loads(f.read_text(encoding="utf-8")).get("fecha_hora")
            if fh:
                return float(pd.Timestamp(fh[:10]).toordinal())
        except Exception:
            pass
    try:
        import sys
        if str(RAIZ_APP) not in sys.path:
            sys.path.insert(0, str(RAIZ_APP))
        from shot_info import bitacora as bt
        csvs = list(RAIZ_APP.glob("GOLEM-PUC_shots*.csv"))
        if csvs:
            B = _CACHE.get("bitacora")
            if B is None:
                B = bt.cargar_bitacora(csvs[0]); _CACHE["bitacora"] = B
            r = bt.buscar_shot(B, shot)
            if r is not None and pd.notna(r.get("fecha_sesion")):
                return float(pd.Timestamp(r["fecha_sesion"]).toordinal())
    except Exception:
        pass
    return None


def _dia_del_shot(shot: int, carpeta=None):
    r = fecha_real(shot, carpeta)
    if r is not None:
        return r, True
    T = _tablas()["T"]
    if T.empty:
        return None, False
    g = T.groupby("dia").shot.agg(["min", "max"]).reset_index().sort_values("min")
    dentro = g[(g["min"] <= shot) & (g["max"] >= shot)]
    if len(dentro):
        return float(dentro.dia.iloc[0]), True
    mid = (g["min"] + g["max"]) / 2.0
    if shot < g["min"].iloc[0] or shot > g["max"].iloc[-1]:
        ritmo = (mid.iloc[-1] - mid.iloc[0]) / max(g.dia.iloc[-1] - g.dia.iloc[0], 1.0)
        ref = 0 if shot < g["min"].iloc[0] else -1
        return float(g.dia.iloc[ref] + (shot - mid.iloc[ref]) / max(ritmo, 1e-6)), False
    return float(np.interp(shot, mid, g.dia)), False


def tara_del_dia(spec: str, shot: int, carpeta=None):
    C = _tablas()
    if not C["vigente"].get(spec, False):
        return None
    T = C["T"]
    dia, real = _dia_del_shot(shot, carpeta)
    if dia is None or not real:
        return None
    x = T[(T.espectrometro == spec) & (T.dia == dia) & (T.shot != shot)]
    if len(x) < TARA_DIA_MIN_SHOTS:
        return None
    v = x.sesgo_shot_nm.values
    med = float(np.median(v)); disp = max(1.4826 * float(np.median(np.abs(v - med))), DISP_MIN_NM)
    sem = 1.2533 * disp / np.sqrt(len(v))
    fecha = str(x.fecha.iloc[0])
    return med, float(np.hypot(disp, sem)), f"tara del día {fecha} ({len(v)} otros shots, sin este)", len(v)


def sigma_deriva(spec: str, dias: float, extrapolando: bool = False) -> float:
    D = _tablas()["D"]
    sfx = "_extrap" if extrapolando else ""
    if D.empty or spec not in D.index or f"sigma0_nm{sfx}" not in D.columns:
        return float(0.02 + 0.01 * np.sqrt(max(dias, 0.0)))
    r = D.loc[spec]
    s0, k = float(r[f"sigma0_nm{sfx}"]), float(r[f"tasa_nm_raiz_dia{sfx}"])
    gmax = float(r.get(f"gap_max_probado{sfx}", np.inf))
    t = max(dias, 0.0)
    termino = k * np.sqrt(t) if t <= gmax else k * np.sqrt(gmax) * (t / gmax)
    return float(np.hypot(s0, termino))


def deriva_lenta(spec: str, shot: int, carpeta=None):
    C = _tablas()
    if not C["vigente"].get(spec, False):
        return None
    d = _dias(spec)
    dia, real = _dia_del_shot(shot, carpeta)
    if d.empty or dia is None:
        return None
    d = d[d.dia != dia]
    if d.empty:
        return None
    pocos = f" · solo {len(d)} días medidos para {spec}" if len(d) < 15 else ""
    antes, despues = d[d.dia < dia], d[d.dia > dia]
    if len(antes) and len(despues):
        a, b = antes.iloc[-1], despues.iloc[0]
        w = (dia - a.dia) / (b.dia - a.dia)
        sesgo = float(a.sesgo_nm + w * (b.sesgo_nm - a.sesgo_nm))
        gap = float(min(dia - a.dia, b.dia - dia)) if real else float(b.dia - a.dia)
        txt = (f"deriva lenta: entre {a.fecha} y {b.fecha} (a {gap:.0f} días" + ("" if real else "; fecha del shot estimada")
               + f"){pocos}")
        sig = sigma_deriva(spec, gap, False)
    else:
        r = antes.iloc[-1] if len(antes) else despues.iloc[0]
        gap = float(abs(dia - r.dia))
        if gap > EXTRAP_MAX_DIAS:
            return None
        sesgo = float(r.sesgo_nm)
        txt = (f"deriva lenta: fuera del periodo medido de este espectrómetro, valor de {r.fecha} (a {gap:.0f} días; "
               f"extrapolado" + ("" if real else "; fecha del shot estimada") + f"){pocos}")
        sig = sigma_deriva(spec, gap, True) * (1.0 if real else 2.0)
    return sesgo, sig, txt


def referencia(spec: str, shot: int, carpeta=None) -> Optional[dict]:
    t = tara_del_dia(spec, shot, carpeta)
    if t is not None:
        return dict(sesgo_nm=t[0], sigma_nm=t[1], fuente=t[2], nivel="tara del día")
    d = deriva_lenta(spec, shot, carpeta)
    if d is not None:
        return dict(sesgo_nm=d[0], sigma_nm=d[1], fuente=d[2], nivel="deriva lenta")
    return None


ANCLAS = {
    "H I": [(656.20, 656.36), (486.05, 486.21), (433.97, 434.12)],
    "He I": [(667.80, 667.83), (706.50, 706.60), (728.10, 728.16), (447.13, 447.18), (388.84, 388.88), (471.30, 471.34)],
    "O I": [(777.15, 777.56), (844.60, 844.70)],
}


EXCLUIR: Dict = {}
FUENTE_ANCLAS = "lista interna (anclas.py)"


def _cargar_anclas(csv=rutas.ANCLAS_CSV):
    global ANCLAS, EXCLUIR, FUENTE_ANCLAS
    try:
        t = pd.read_csv(csv)
    except Exception:
        return
    A, X = {}, {}
    for r in t.itertuples():
        k = (str(r.ion).strip(), float(r.desde_nm), float(r.hasta_nm))
        A.setdefault(k[0], []).append(k[1:])
        ex = str(r.excluir_en) if pd.notna(r.excluir_en) else ""
        X[k] = {e.strip() for e in ex.split(";") if e.strip()}
    if A:
        ANCLAS, EXCLUIR, FUENTE_ANCLAS = A, X, csv.name


_cargar_anclas()


def _limpiar(a: pd.DataFrame):
    if len(a) >= 3:
        r = a.residuo_nm.values; med = float(np.median(r)); mad = 1.4826 * float(np.median(np.abs(r - med)))
        malo = np.abs(r - med) > max(3 * mad, LIMPIEZA_MIN_NM)
        if malo.any() and (~malo).sum() >= 2:
            desc = [f"{x.ancla} ({x.residuo_nm - med:+.3f} nm de la mediana)" for x in a[malo].itertuples()]
            return a[~malo], desc, [f"anclas descartadas por estar lejos de las demás: {', '.join(desc)}"]
    if len(a) == 2 and abs(float(a.residuo_nm.iloc[0] - a.residuo_nm.iloc[1])) > NO_CONCUERDAN_NM:
        return a, [], [f"las 2 anclas difieren {abs(float(a.residuo_nm.iloc[0] - a.residuo_nm.iloc[1])):.3f} nm "
                       f"({', '.join(a.ancla)}): una puede estar mal medida, no se sabe cuál"]
    return a, [], []


from .parametros import ANCLAS as _PARAM_ANCLAS


@dataclass
class AnclaParams:
    snr_min: float = _PARAM_ANCLAS["snr_min"]
    min_frames: int = _PARAM_ANCLAS["min_frames"]
    min_anclas: int = _PARAM_ANCLAS["min_anclas"]
    ventana_min_nm: float = _PARAM_ANCLAS["ventana_min_nm"]
    margen_borde_px: int = _PARAM_ANCLAS["margen_borde_px"]


def measure_anchors(df: pd.DataFrame, data, db: pd.DataFrame, iones, p: Optional[AnclaParams] = None,
                    gas=None) -> pd.DataFrame:
    p = p or AnclaParams()
    rows = []
    for ion in iones:
        for lo, hi in ANCLAS.get(ion, []):
            excl = EXCLUIR.get((ion, lo, hi), set())
            comp = db[(db.ion == ion) & db.wl.between(lo, hi) & db.gA.notna()]
            if comp.empty:
                continue
            fuerte = float(comp.loc[comp.gA.idxmax(), "wl"])
            for s, sd in data.items():
                if sd.spectra is None or s in excl:
                    continue
                fw = instrument_fwhm_nm(sd)
                px = nm_to_px(sd, fuerte)
                c = sd.calib
                lo_px = (c.regla.px_min if c and c.regla.px_min is not None else 0) + p.margen_borde_px
                hi_px = (c.regla.px_max if c and c.regla.px_max is not None else len(sd.wl) - 1) - p.margen_borde_px
                if not (np.isfinite(px) and lo_px <= px <= hi_px):
                    continue
                g = db[(db.ion == ion) & ((db.wl - fuerte).abs() <= fw) & db.gA.notna()]
                lam = float(np.average(g.wl, weights=g.gA)) if len(g) else fuerte
                win = max(p.ventana_min_nm, fw)
                pk = df[(df.espectrometro == s) & ((df.nm - lam).abs() <= win) & (df.forma != "impulso")
                        & (~df.saturado) & (df.n_px_sat == 0) & (df.snr >= p.snr_min)]
                mf = 1 if (sd.spectra is not None and sd.spectra.shape[0] <= FRAMES_LARGOS_MAX) else p.min_frames
                if pk.frame.nunique() < mf:
                    continue
                w = pk.snr.values
                nombre = f"{ion} {lam:.3f}"
                sp_, ssp_ = sesgo_propio(s, nombre, gas)
                rows.append(dict(espectrometro=s, ancla=nombre, ion=ion, lam_nist=lam,
                                 lam_medida=float(np.average(pk.nm, weights=w)), n_frames=int(pk.frame.nunique()),
                                 snr_max=float(pk.snr.max()), sesgo_propio_nm=sp_, sigma_sesgo_propio_nm=ssp_,
                                 residuo_nm=float(np.average(pk.nm, weights=w)) - lam - sp_))
    return pd.DataFrame(rows)


SESGO_CSV = rutas.SESGO_CSV
ERROR_CENTRO_CSV = rutas.ERROR_CENTRO_CSV
_TAB: Dict = {}


def familia_gas(gas) -> str:
    g = str(gas or "").replace(" ", "").replace("I", "").upper()
    if g in ("H", "H2"):
        return "H"
    if g == "HE":
        return "He"
    return "H+He"


def _tablas_anclas():
    k = tuple(f.stat().st_mtime if f.exists() else 0 for f in (SESGO_CSV, ERROR_CENTRO_CSV, rutas.CAL_CSV))
    if _TAB.get("k") != k:
        S = pd.read_csv(SESGO_CSV) if SESGO_CSV.exists() else pd.DataFrame()
        E = pd.read_csv(ERROR_CENTRO_CSV).set_index("espectrometro") if ERROR_CENTRO_CSV.exists() else pd.DataFrame()
        cal = rutas.CAL_CSV
        vig = {s: (S[S.espectrometro == s].huella_eje.astype(str) == huella_eje(cal, s)).all()
               for s in (S.espectrometro.unique() if not S.empty else [])}
        _TAB.update(k=k, S=S, E=E, vig=vig)
    return _TAB


def _sesgo_familia(x, fam):
    y = x[(x.familia == fam) & (x.dias >= SESGO_MIN_DIAS)]
    return (float(y.sesgo_nm.iloc[0]), float(y.sigma_nm.iloc[0])) if len(y) else None


def sesgo_propio_linea(spec: str, ion: str, lam: float, gas=None, tol_nm: float = 0.02):
    T = _tablas_anclas()
    S = T["S"]
    if S.empty or not T["vig"].get(spec, False):
        return None
    x = S[(S.espectrometro == spec) & S.ancla.str.startswith(ion + " ") & ((S.lam_nist - lam).abs() <= tol_nm)]
    if x.empty:
        return None
    fam = familia_gas(gas)
    h, he = _sesgo_familia(x, "H"), _sesgo_familia(x, "He")
    if fam == "H+He" and h and he:
        return 0.5 * (h[0] + he[0]), float(np.hypot(0.5 * np.hypot(h[1], he[1]), 0.5 * abs(h[0] - he[0])))
    v = h if fam == "H" else he if fam == "He" else (h or he)
    if v:
        return v
    otra = he if fam == "H" else h
    return (otra[0], float(np.hypot(otra[1], 0.01))) if otra else None


def sesgo_propio(spec: str, ancla: str, gas=None):
    ion, _, wl = ancla.rpartition(" ")
    v = sesgo_propio_linea(spec, ion, float(wl), gas, tol_nm=5e-4)
    return v if v is not None else (0.0, 0.03)


def sigma_centro(spec: str, snr, fwhm_nm=None) -> np.ndarray:
    E = _tablas_anclas()["E"]
    snr = np.maximum(np.asarray(snr, dtype=float), 1.0)
    if E.empty or spec not in E.index:
        return None
    c = float(E.loc[spec, "c"]) if "c" in E.columns and pd.notna(E.loc[spec, "c"]) else 1.0
    d = float(E.loc[spec, "d"]) if "d" in E.columns and pd.notna(E.loc[spec, "d"]) else 0.0
    v = np.hypot(float(E.loc[spec, "a_nm"]) * (snr / 100.0) ** (-d), float(E.loc[spec, "b_nm"]) / snr ** c)
    return np.minimum(v, 0.5 * fwhm_nm) if fwhm_nm else v


def tara_con_anclas(s, sd, a, shot: int, carpeta, p: AnclaParams):
    a, desc, av_limpieza = _limpiar(a)
    ref = referencia(s, shot, carpeta)
    o = dict(n_anclas=len(a), descartadas="; ".join(desc), avisos=list(av_limpieza), referencia=ref)
    if aviso_tabla(s):
        o["avisos"].append(aviso_tabla(s))
    if len(a) >= p.min_anclas:
        b = float(a.residuo_nm.median())
        sig = max(1.2533 * float(a.residuo_nm.std(ddof=1)) / np.sqrt(len(a)), SIGMA_TARA_MIN_NM)
        o.update(sesgo_nm=b, sigma_nm=sig, fuente=f"anclas del shot ({len(a)}): " + ", ".join(a.ancla),
                 metodo=f"tara del shot con {len(a)} anclas (mediana)", nivel="anclas del shot", propio=(b, sig))
    elif len(a) == 1:
        r = a.iloc[0]
        b1 = float(r.residuo_nm)
        sc = sigma_centro(s, r.snr_max, instrument_fwhm_nm(sd))
        s1 = float(np.hypot(sc if sc is not None else SIGMA_TARA_MIN_NM, float(r.sigma_sesgo_propio_nm)))
        o["propio"] = (b1, s1)
        if ref is not None:
            w1, w2 = 1 / s1 ** 2, 1 / ref["sigma_nm"] ** 2
            b = (w1 * b1 + w2 * ref["sesgo_nm"]) / (w1 + w2)
            sig = float(1 / np.sqrt(w1 + w2))
            if abs(b1 - ref["sesgo_nm"]) <= CONCUERDA_K * np.hypot(s1, ref["sigma_nm"]):
                met = f"1 ancla del shot ({b1:+.3f}) combinada con la referencia sin el shot ({ref['sesgo_nm']:+.3f})"
            else:
                sig = float(max(sig, abs(b - b1), abs(b - ref["sesgo_nm"])))
                met = (f"1 ancla del shot ({b1:+.3f}) NO concuerda con la referencia sin el shot ({ref['sesgo_nm']:+.3f}): "
                       f"promedio con σ que cubre los dos")
                o["avisos"].append(f"la única ancla ({r.ancla}, {b1:+.3f} nm) no concuerda con la referencia sin el shot "
                                   f"({ref['sesgo_nm']:+.3f} ± {ref['sigma_nm']:.3f}, {ref['fuente']}): σ ampliada a {sig:.3f} nm")
            o.update(sesgo_nm=float(b), sigma_nm=sig, fuente=f"anclas del shot (1): {r.ancla} + {ref['fuente']}",
                     metodo=met, nivel="anclas del shot")
        else:
            o.update(sesgo_nm=b1, sigma_nm=s1, fuente=f"anclas del shot (1): {r.ancla}",
                     metodo="tara del shot con 1 ancla (± error de centro y sesgo propio)", nivel="anclas del shot")
    return o, a, desc


VIA_DELTA_MAX_NM = 0.30
VIA_SIGMA_MIN_1ANCLA = 0.10


def tara_sin_anclas(o: dict, s, D, hub: dict) -> None:
    via = None
    if (D is not None and s in D.index and str(D.loc[s, "fuente"]).startswith("medido") and "sesgo_nm" in hub
            and str(hub.get("fuente", "")).startswith("anclas")):
        via = dict(sesgo_nm=hub["sesgo_nm"] + float(D.loc[s, "delta_nm"]),
                   sigma_nm=float(np.hypot(hub["sigma_nm"], D.loc[s, "sigma_delta_nm"])),
                   fuente=f"IRVISUV (anclas) + δ del 2c ({D.loc[s, 'fuente']})", nivel="vía IRVISUV")
        un_ancla = "1 ancla" in str(D.loc[s, "fuente"])
        if abs(float(D.loc[s, "delta_nm"])) > VIA_DELTA_MAX_NM:
            via = None
        elif un_ancla:
            via["sigma_nm"] = max(via["sigma_nm"], VIA_SIGMA_MIN_1ANCLA)
    ref = o["referencia"]
    if ref is not None:
        o.update(ref); o["metodo"] = f"sin anclas en el shot: {ref['nivel']}"
    elif via is not None:
        o.update(via); o["metodo"] = "sin anclas en el shot: vía IRVISUV"
    else:
        o.update(sesgo_nm=0.0, sigma_nm=0.10, fuente="sin anclas ni referencia: 0 ± 0.10 nm", metodo="sin tara",
                 nivel="sin tara")


def comprobar_tara(s, o: dict, anc: pd.DataFrame, data) -> dict:
    ref = o["referencia"]
    avisos = list(o["avisos"])
    b_p, s_p = o.get("propio", (np.nan, np.nan))
    dif = (b_p - ref["sesgo_nm"]) if ref is not None else np.nan
    if ref is not None and o["nivel"] == "anclas del shot" and abs(dif) > 3 * np.hypot(s_p, ref["sigma_nm"]):
        avisos.append(f"el sesgo del shot difiere de la referencia sin el shot en {dif:+.3f} nm (> 3σ)")
    a = anc[anc.espectrometro == s] if not anc.empty else anc
    fw = instrument_fwhm_nm(data[s])
    cal_s = getattr(data[s], "calib", None)
    usadas = []
    if cal_s is not None and cal_s.regla.lineas_cal and len(a):
        es_cal = a.ancla.astype(str).map(lambda t: cal_s.regla.es_linea_de_calibracion(*t.rsplit(" ", 1)))
        usadas = list(a.ancla[es_cal]); a = a[~es_cal]
    if o["nivel"] == "anclas del shot":
        if ref is not None and abs(dif) <= 3 * np.hypot(s_p, ref["sigma_nm"]):
            comprobada = f"sí ({len(a)} ancla(s) propia(s); concuerda con la referencia sin el shot a {dif:+.3f} nm)"
        elif ref is None:
            comprobada = f"sí ({len(a)} ancla(s) propia(s); sin referencia independiente)"
        else:
            comprobada = "NO (las anclas del shot no concuerdan con la referencia sin el shot)"
        if len(a) >= 2 and float(a.residuo_nm.max() - a.residuo_nm.min()) > 0.25 * fw:
            avisos.append(f"los testigos no concuerdan entre sí ({a.residuo_nm.min():+.3f} a {a.residuo_nm.max():+.3f} nm, "
                          f"> ¼ del ancho instrumental): el error no es un corrimiento parejo")
    elif o["nivel"] in ("tara del día", "deriva lenta"):
        comprobada = (f"no ({o['nivel']} con otros shots; sin anclas propias)" if not usadas else
                      f"no (el único testigo, {usadas[0]}, se usó para calibrar: no cuenta)")
    elif o["nivel"] == "vía IRVISUV":
        comprobada = "indirecta (vía IRVISUV)"
    else:
        comprobada = "NO (sin testigos ni referencia)"
    return (dict(espectrometro=s, sesgo_nm=o["sesgo_nm"], sigma_nm=o["sigma_nm"], fuente=o["fuente"],
                     metodo=o.get("metodo", ""), nivel=o["nivel"], n_anclas=o["n_anclas"],
                     anclas_descartadas=o.get("descartadas", ""),
                     sesgo_referencia_nm=(ref["sesgo_nm"] if ref is not None else np.nan),
                     sigma_referencia_nm=(ref["sigma_nm"] if ref is not None else np.nan),
                     referencia=(ref["fuente"] if ref is not None else ""), diferencia_nm=dif,
                     comprobada=comprobada, aviso="; ".join(avisos)))


def shot_bias(df, data, db, shot: int, iones, desfases: Optional[pd.DataFrame] = None,
              p: Optional[AnclaParams] = None, gas=None, carpeta=None):
    p = p or AnclaParams()
    anc = measure_anchors(df, data, db, iones, p, gas=gas)
    D = desfases.set_index("espectrometro") if desfases is not None else None
    out = {}
    for s, sd in data.items():
        if sd.spectra is None:
            continue
        a = anc[anc.espectrometro == s] if not anc.empty else anc
        out[s], a, desc = tara_con_anclas(s, sd, a, shot, carpeta, p)
        if desc:
            anc = anc[~((anc.espectrometro == s) & ~anc.ancla.isin(a.ancla))]
    hub = out.get(HUB, {})
    for s, o in out.items():
        if "sesgo_nm" in o:
            continue
        tara_sin_anclas(o, s, D, hub)
    rows = [comprobar_tara(s, o, anc, data) for s, o in out.items()]
    return pd.DataFrame(rows), anc
