from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional


import numpy as np
import pandas as pd

from spectral_id import datos, deteccion, cruce, lineas_nist, lista_golem
from spectral_id.tara import referencia, sesgo_propio_linea
from spectral_id.lambda_final import (sigma_eje, lambda_observada, sigma_lambda_fina, lambda_esperada,
                                      SIGMA_LINEA_AVISO_NM)


from .parametros import ASIG_TODOS
IONES_CALIENTES = {"O IV", "O V", "N IV", "N V"}
EK_MAX_CALIENTES_EV = 110.0


@dataclass
class AsigParams:
    k_sigma: float = ASIG_TODOS["k_sigma"]
    min_ventana_nm: float = ASIG_TODOS["min_ventana_nm"]
    sesgo_desconocido_nm: float = ASIG_TODOS["sesgo_desconocido_nm"]
    densidad_ventana_nm: float = ASIG_TODOS["densidad_ventana_nm"]
    ek_max_eV: float = ASIG_TODOS["ek_max_eV"]
    hermanas_dEk_eV: float = ASIG_TODOS["hermanas_dEk_eV"]
    hermanas_frac_gA: float = ASIG_TODOS["hermanas_frac_gA"]
    max_hermanas: int = ASIG_TODOS["max_hermanas"]
    p_azar_una_hermana: float = ASIG_TODOS["p_azar_una_hermana"]
    ocupacion_nm: float = ASIG_TODOS["ocupacion_nm"]
    margen_puntaje: float = ASIG_TODOS["margen_puntaje"]
    min_lineas_ion_confirmado: int = ASIG_TODOS["min_lineas_ion_confirmado"]
    bono_ion_confirmado: float = ASIG_TODOS["bono_ion_confirmado"]
    iones_previos: tuple = ASIG_TODOS["iones_previos"]
    factor_sin_calibracion: float = ASIG_TODOS["factor_sin_calibracion"]
    contradiccion_dEk_eV: float = ASIG_TODOS["contradiccion_dEk_eV"]
    contradiccion_dlam_frac: float = ASIG_TODOS["contradiccion_dlam_frac"]
    p_azar_hermanas_max: float = ASIG_TODOS["p_azar_hermanas_max"]
    ancho_aviso: float = ASIG_TODOS["ancho_aviso"]
    snr_presente: float = ASIG_TODOS["snr_presente"]
    snr_esperado_min: float = ASIG_TODOS["snr_esperado_min"]
    incluir_prohibidas: bool = ASIG_TODOS["incluir_prohibidas"]
    categorias_excluidas: tuple = ASIG_TODOS["categorias_excluidas"]
    gas_automatico: bool = ASIG_TODOS["gas_automatico"]
    ancho_max_asignar: float = ASIG_TODOS["ancho_max_asignar"]
    hermana_requiere_peak: bool = ASIG_TODOS["hermana_requiere_peak"]
    factor_ausencia_fuerte: float = ASIG_TODOS["factor_ausencia_fuerte"]
    elementos_excluidos: tuple = ASIG_TODOS["elementos_excluidos"]
    snr_min_asignar: float = ASIG_TODOS["snr_min_asignar"]
    no_asignar_anchos: bool = ASIG_TODOS["no_asignar_anchos"]
    usar_lista_golem: bool = ASIG_TODOS["usar_lista_golem"]
    lista_golem_csv: str = ASIG_TODOS["lista_golem_csv"]
    tol_lista_golem_nm: float = ASIG_TODOS["tol_lista_golem_nm"]
    bono_nivel_A: float = ASIG_TODOS["bono_nivel_A"]
    margen_evidencia: float = ASIG_TODOS["margen_evidencia"]
    usar_lineas_guia: bool = ASIG_TODOS["usar_lineas_guia"]
    guia_margen_poblacion: float = ASIG_TODOS["guia_margen_poblacion"]
    guia_gA_min_rel: float = ASIG_TODOS["guia_gA_min_rel"]
    guia_dEk_eV: float = ASIG_TODOS["guia_dEk_eV"]
    guia_dlam_frac: float = ASIG_TODOS["guia_dlam_frac"]
    guia_max: int = ASIG_TODOS["guia_max"]
    usar_lambda_fina: bool = ASIG_TODOS["usar_lambda_fina"]
    snr_lambda_fina: float = ASIG_TODOS["snr_lambda_fina"]
    sigma_fina_min_nm: float = ASIG_TODOS["sigma_fina_min_nm"]
    k_acuerdo_fina: float = ASIG_TODOS["k_acuerdo_fina"]
    desplazamiento_robustez_nm: float = ASIG_TODOS["desplazamiento_robustez_nm"]
    decisiones_robustas: bool = ASIG_TODOS["decisiones_robustas"]
    usar_iones_frecuentes: bool = ASIG_TODOS["usar_iones_frecuentes"]
    frac_ion_frecuente: float = ASIG_TODOS["frac_ion_frecuente"]
    bono_ion_frecuente: float = ASIG_TODOS["bono_ion_frecuente"]
    iones_frecuentes: tuple = ()
    castigo_nivel_C: float = ASIG_TODOS["castigo_nivel_C"]
    contradiccion_misma_multiplicidad: bool = ASIG_TODOS["contradiccion_misma_multiplicidad"]
    ausencia_fuerte_dEk_eV: float = ASIG_TODOS["ausencia_fuerte_dEk_eV"]
    saturada_no_contradice: bool = ASIG_TODOS["saturada_no_contradice"]
    debil_contradice: bool = ASIG_TODOS["debil_contradice"]
    debil_factor: float = ASIG_TODOS["debil_factor"]
    snr_min_probable: float = ASIG_TODOS["snr_min_probable"]
    snr_min_sin_multiplete: float = ASIG_TODOS["snr_min_sin_multiplete"]
    no_decidir_categorias: tuple = ASIG_TODOS["no_decidir_categorias"]
    evaluar_dudosas_1frame: bool = ASIG_TODOS["evaluar_dudosas_1frame"]


def iones_frecuentes_golem(gas: str, frac_min: float) -> tuple:
    from .rutas import TABLAS
    try:
        T = pd.read_csv(TABLAS / "lineas" / "iones_frecuentes_golem.csv")
    except (FileNotFoundError, OSError):
        return ()
    g = set(gases(gas))
    return tuple(sorted(set(T[T.gas.isin(g) & (T.frac_shots >= frac_min)].ion)))


def _margen_otro_ion(Hc, col):
    if len(Hc) < 2:
        return np.inf
    Hs = Hc.sort_values(col)
    otros = Hs[Hs.ion != Hs.ion.iloc[0]]
    return float(otros[col].iloc[0] - Hs[col].iloc[0]) if len(otros) else np.inf

def _lambda_fina(lam_true, s_m, data, RS, specs, res, _b, _sem, cparams, p):
    from scipy.optimize import curve_fit
    import warnings
    g = lambda x, a, m, s_, c0: a * np.exp(-0.5 * ((x - m) / s_) ** 2) + c0
    mejor = None
    for s in specs:
        if s == s_m or not (res.get(s, 99) < 0.8 * res.get(s_m, 99)):
            continue
        sd = data[s]
        if sd.spectra is None:
            continue
        b = _b(s) or 0.0
        if not cruce.covers(sd, lam_true + b, cparams):
            continue
        Rr, Ss = RS[s]; px = cruce.nm_to_px(sd, lam_true + b)
        if not np.isfinite(px):
            continue
        i = int(round(px))
        if i < 5 or i > Rr.shape[1] - 6:
            continue
        snr_f = Rr[:, i - 1:i + 2].max(axis=1) / Ss[:, i]
        f = int(np.nanargmax(snr_f)); snr = float(snr_f[f])
        if not np.isfinite(snr) or snr < p.snr_lambda_fina:
            continue
        if float(np.max(sd.spectra[f, i - 3:i + 4])) >= 0.98 * deteccion.DetParams().sat_level:
            continue
        disp = abs(float(np.median(np.diff(sd.wl))))
        fw_px = cruce.instrument_fwhm_nm(sd) / disp
        x = np.arange(i - 4, i + 5, dtype=float); y = Rr[f, i - 4:i + 5]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                q, cov = curve_fit(g, x, y, p0=[max(float(y.max()), 1e-9), px, fw_px / 2.3548, 0.0], maxfev=3000)
        except Exception:
            continue
        if not (abs(q[1] - px) <= 1.5 and 0.3 <= abs(q[2]) <= 2.0 * fw_px and q[0] > 0 and np.isfinite(cov[1, 1])):
            continue
        lam_fit = float(np.interp(q[1], np.arange(len(sd.wl), dtype=float), sd.wl)) - (_b(s) or 0.0)
        sig_f = sigma_lambda_fina(np.sqrt(cov[1, 1]) * disp, _sem(s), sd, lam_fit,
                                  p.sesgo_desconocido_nm, p.sigma_fina_min_nm)
        if mejor is None or sig_f < mejor[1]:
            mejor = (lam_fit, sig_f, s, snr)
    return mejor


def _empatadas(Hc, p):
    col = "puntaje_shot" if "puntaje_shot" in Hc and Hc.puntaje_shot.notna().all() else "puntaje"
    ev0 = Hc[col].astype(float) - Hc.ajuste_golem.fillna(0.0).astype(float)
    cerca, cerca0 = set(), set()
    shifts = [0.0]
    if "sigma_obs_nm" in Hc and Hc.sigma_obs_nm.notna().all():
        shifts += [+_desplazamiento(p, Hc), -_desplazamiento(p, Hc)]
    for d in shifts:
        if d == 0.0:
            ev = ev0
        else:
            z0 = Hc.delta_sigma.astype(float); z1 = (Hc.delta_nm.astype(float) + d) / Hc.sigma_obs_nm.astype(float)
            ev = ev0 + 0.5 * (z1 ** 2 - z0 ** 2) / np.log(10)
        nuevos = set(Hc.index[ev <= ev.min() + p.margen_evidencia])
        cerca |= nuevos
        if d == 0.0:
            cerca0 = nuevos
    E = Hc.loc[sorted(cerca)].assign(_ev=ev0.loc[sorted(cerca)]).sort_values("_ev")
    return E, ev0, cerca - cerca0


def _nivel_identificacion(r, H_, p):
    est = str(r.estado)
    if est.startswith(("asignada", "probable", "ambigua")):
        return "línea", str(r.mejor), (str(r.mejor).rsplit(" ", 1)[0] if isinstance(r.mejor, str) else "")
    if H_ is None or H_.empty:
        return "sin identificar", "sin hipótesis", ""
    Hc = H_[(H_.candidato == r.candidato) & (H_.estado != "descartada")]
    if Hc.empty:
        return "sin identificar", "sin hipótesis compatibles", ""
    E, _ev0, _por_corrimiento = _empatadas(Hc, p)
    iones = list(dict.fromkeys(E.ion))
    fuera = {i for i in iones if "nivel_golem" in E and (E[E.ion == i].nivel_golem.astype(str) == "C").all()}
    nom = lambda i: f"{i}*" if i in fuera else i
    if len(iones) == 1:
        w = E.wl_lab.astype(float)
        txt = f"{nom(iones[0])} {w.iloc[0]:.3f}" if len(w) == 1 else f"{nom(iones[0])} ({w.min():.2f}–{w.max():.2f}, {len(w)} líneas)"
        return "ion", txt, iones[0]
    if len(iones) <= 3:
        return "grupo", " / ".join(nom(i) for i in iones), "; ".join(iones)
    return "sin identificar", f"{len(iones)} iones posibles", "; ".join(iones)


SENS_ZONA_NM = {"IRVISUV": 546.0}


def factor_sensibilidad(esps, l1: float, l2: float) -> float:
    dl = abs(l1 - l2) / l2
    if any(e in SENS_ZONA_NM and min(l1, l2) < SENS_ZONA_NM[e] for e in esps):
        return 1.5 if dl <= 0.05 else 3.0 if dl <= 0.20 else 10.0 if dl <= 0.50 else np.inf
    return 1.0 if dl <= 0.05 else 3.0 if dl <= 0.20 else 10.0 if dl <= 0.50 else np.inf


def _desplazamiento(p, Hc) -> float:
    sf = float(Hc.sigma_linea_nm.max()) if "sigma_linea_nm" in Hc and Hc.sigma_linea_nm.notna().any() else 0.0
    return max(p.desplazamiento_robustez_nm, sf)


def _decidir(Hc, col, usar_golem, p):
    Hs = Hc.sort_values(col); top = Hs.iloc[0]
    margen = _margen_otro_ion(Hs, col)
    mejor = f"{top.ion} {top.wl_lab:.3f}"
    if usar_golem and top.nivel_golem == "C":
        return f"compatible, {len(Hs)} opciones (la mejor está fuera de la lista GOLEM)", mejor
    if top.ion_confirmado_en_shot and margen >= p.margen_puntaje:
        return "probable (ion conocido o confirmado en el shot)", mejor
    if usar_golem and top.nivel_golem == "A" and margen >= p.margen_puntaje:
        return "probable (línea oficial GOLEM)", mejor
    if margen >= p.margen_puntaje:
        return "probable (sin prueba de multiplete)", mejor
    return f"compatible, {len(Hs)} opciones sin verificar", mejor


def _referencia_sin_shot(spec: str, shot: int) -> tuple:
    r = referencia(spec, shot)
    return (None, None) if r is None else (float(r["sesgo_nm"]), float(r["sigma_nm"]))


from spectral_id.gas import (GAS_IONES, IONES_EXCLUIDOS, _GAS_ALIAS, gases, iones_del_gas,
                             gas_normalizado, gas_de_trabajo)


_TIEMPOS_CACHE: Dict[int, tuple] = {}


def _frame_at_desc(sd: datos.SpecData, t: float) -> int:
    key = id(sd.timing)
    c = _TIEMPOS_CACHE.get(key)
    if c is None or c[0] is not sd.timing:
        tm = sd.timing
        c = (tm, tm.t_desc_ini_ms.to_numpy(float), tm.t_desc_fin_ms.to_numpy(float),
             tm.t_desc_centro_ms.to_numpy(float), tm.frame.to_numpy())
        _TIEMPOS_CACHE[key] = c
    _, ini, fin, cen, fr = c
    dentro = np.flatnonzero((ini <= t) & (t < fin))
    if len(dentro):
        return int(fr[dentro[0]])
    return int(fr[int(np.argmin(np.abs(cen - t)))])


def _binom_sf(k: int, n: int, q: float) -> float:
    from math import comb
    return float(sum(comb(n, i) * q ** i * (1 - q) ** (n - i) for i in range(k, n + 1)))


class ContextoShot:

    def __init__(self, R: dict, data: Dict[str, datos.SpecData], shot: int, p: Optional[AsigParams] = None,
                 cparams: Optional[cruce.CruceParams] = None, df: Optional[pd.DataFrame] = None, gas: str = "",
                 sesgos: Optional[Dict[str, tuple]] = None):
        p = p or AsigParams()
        cparams = cparams or cruce.CruceParams()
        if p.gas_automatico and gas:
            from dataclasses import replace
            p = replace(p, iones_previos=tuple(sorted(set(p.iones_previos) | set(iones_del_gas(gas)))))
        if p.usar_iones_frecuentes and gas and not p.iones_frecuentes:
            from dataclasses import replace
            p = replace(p, iones_frecuentes=iones_frecuentes_golem(gas, p.frac_ion_frecuente))
        self.p, self.cparams, self.data, self.shot, self.df, self.gas = p, cparams, data, shot, df, gas
        self.cand, self.T, self.D = R["candidatos"], R["trazas"], R["desfases"].set_index("espectrometro")
        self.curves, self.RS = R["curvas"], R["residuales"]
        self.specs = list(self.RS.keys())
        self.res = {s: cruce.instrument_fwhm_nm(data[s]) for s in self.specs}
        self.bias = ({s: tuple(sesgos.get(s, (None, None))) for s in self.specs} if sesgos is not None
                     else {s: _referencia_sin_shot(s, shot) for s in self.specs})
        self.csv_golem = p.lista_golem_csv or str(lista_golem.CSV)
        self.usar_golem = bool(p.usar_lista_golem) and Path(self.csv_golem).exists()
        self.iones_gas = tuple(iones_del_gas(gas)) + tuple(p.iones_previos)
        w_inst_px = {s: self.res[s] / abs(np.median(np.diff(data[s].wl))) for s in self.specs}
        self.PK = {}
        if df is not None and not df.empty:
            ok = (df.forma != "impulso") & df.tipo.isin(["máximo", "cabeza"])
            for (s_, f_), g in df[ok].groupby(["espectrometro", "frame"]):
                ww = g.fwhm_px.values
                wi = (datos.instrument_fwhm_px_local(data[s_], g.pixel.values)
                      if s_ in data and datos.tiene_ancho_local(data[s_]) else np.full(len(g), w_inst_px.get(s_, 99)))
                self.PK[(s_, int(f_))] = g.pixel_sub.values[(~np.isfinite(ww)) | (ww <= p.ancho_max_asignar * wi)]
        self.frames_traza = cruce.frames_de_trazas(df)
        self.occ_cache = {}
        from . import ruido
        self.rayo_x = (ruido.rayo_x_previo(self.cand, self.T, df) if SALTAR_RAYO_X and df is not None else set())
        self.fino_de = {}
        self.rows_g = []

    def b(self, s_):
        return None if self.bias[s_][0] is None else float(self.bias[s_][0])

    def sem(self, s_):
        return None if self.bias[s_][0] is None else float(self.bias[s_][1])

    def nivel_golem(self, ion, wl, s_):
        p = self.p
        if not self.usar_golem:
            return "", "", 0.0
        nv, ref = lista_golem.nivel(ion, wl, max(p.tol_lista_golem_nm, 0.5 * self.res[s_]), self.iones_gas, self.csv_golem)
        return nv, ref, (-p.bono_nivel_A if nv == "A" else p.castigo_nivel_C if nv == "C" else 0.0)

    def hay_peak(self, s_, f_, px_):
        for ff in (f_ - 1, f_, f_ + 1):
            a_ = self.PK.get((s_, ff))
            if a_ is not None and len(a_) and np.min(np.abs(a_ - px_)) <= 1.5:
                return True
        return False

    def occupancy(self, s: str, f: int, px: Optional[float] = None) -> float:
        p, occ_cache = self.p, self.occ_cache
        if (s, f) not in occ_cache:
            Rr, Ss = self.RS[s]
            r = Rr[f]
            mx = np.maximum(np.maximum(r, np.r_[r[1:], r[-1]]), np.r_[r[0], r[:-1]])
            hit = (mx / Ss[f] >= p.snr_presente).astype(float)
            occ_cache[(s, f)] = np.r_[0.0, np.cumsum(hit)]
        cs = occ_cache[(s, f)]
        n = len(cs) - 1
        if px is None or not np.isfinite(px):
            return float(cs[-1] / n)
        disp = abs(float(np.median(np.diff(self.data[s].wl))))
        h = max(5, int(round(p.ocupacion_nm / disp)))
        i0, i1 = max(0, int(px) - h), min(n, int(px) + h + 1)
        return float((cs[i1] - cs[i0]) / max(i1 - i0, 1))

    def visto_en_otro(self, lam_true: float, excluir: str, t_ms: float):
        p, data, cparams = self.p, self.data, self.cparams
        for s_ in self.specs:
            if s_ == excluir or data[s_].spectra is None:
                continue
            b_ = self.b(s_) or 0.0
            if not cruce.ubica(data[s_], lam_true + b_, cparams):
                continue
            px_ = cruce.nm_to_px(data[s_], lam_true + b_)
            f_ = _frame_at_desc(data[s_], t_ms)
            R_, S_ = self.RS[s_]
            for ff in (f_ - 1, f_, f_ + 1):
                if 0 <= ff < R_.shape[0]:
                    _, snr_ = cruce.forced(R_, S_, px_, ff)
                    if np.isfinite(snr_) and snr_ >= p.snr_presente and self.hay_peak(s_, ff, px_):
                        return s_, float(snr_)
        return None

    def covering(self, lam_true: float) -> List[str]:
        out = []
        for s in self.specs:
            b = self.b(s) or 0.0
            if cruce.covers(self.data[s], lam_true + b, self.cparams):
                out.append(s)
        return sorted(out, key=lambda s: self.res[s])


def preparar_catalogo(db: pd.DataFrame, p: AsigParams) -> SimpleNamespace:
    if p.elementos_excluidos:
        db = db[~db.elemento.isin(p.elementos_excluidos)]
    lines = db if p.incluir_prohibidas else db[~db.prohibida]
    lines = lines[~lines.ion.isin(IONES_EXCLUIDOS)]
    lines = lines.sort_values("wl").reset_index(drop=True)
    for c_ in ("A_fuente", "A_marca", "wl_fuente"):
        lines[c_] = lines[c_].fillna("").astype(str)
    tx = lambda c: lines[c].fillna("").astype(str)
    has_terms = (tx("term_i") != "") & (tx("term_k") != "")
    hid = lines.ion.isin(["H I", "D I", "He II"])
    lines["multiplete"] = np.where(hid, lines.ion + "|λ" + (lines.wl / 0.5).round().astype(int).astype(str), "")
    lines["multiplete"] = np.where(lines.multiplete != "", lines.multiplete, np.where(has_terms, lines.ion + "|" + tx("conf_i") + "|" + tx("term_i") + "|" + tx("conf_k") + "|" + tx("term_k"),
                                   lines.ion + "|λ" + (lines.wl / 0.05).round().astype(int).astype(str)))
    lines["nivel_sup"] = lines.ion + "|" + tx("conf_k") + "|" + tx("term_k") + "|" + tx("J_k")
    lines["index_orig"] = lines.index
    by_ion = {ion: g.sort_values("wl") for ion, g in lines.groupby("ion")}
    ion_arr = {}
    for ion, g in by_ion.items():
        espin = g.term_k.fillna("").astype(str).str.extract(r"^(\d+)")[0].fillna("").to_numpy(dtype=object)
        ion_arr[ion] = dict(espin=espin, wl=g.wl.to_numpy(dtype=float), gA=g.gA.to_numpy(dtype=float),
                            Ek=g.Ek_eV.to_numpy(dtype=float), mult=g.multiplete.to_numpy(dtype=object),
                            nivel=g.nivel_sup.to_numpy(dtype=object), sig=g.A_sigma_dex.to_numpy(dtype=float),
                            src=g.A_fuente.to_numpy(dtype=object), idx=g.index_orig.to_numpy())
    W = lines.wl.values
    return SimpleNamespace(lines=lines, by_ion=by_ion, ion_arr=ion_arr, W=W)


def assign(R: dict, data: Dict[str, datos.SpecData], db: pd.DataFrame, shot: int,
           p: Optional[AsigParams] = None, cparams: Optional[cruce.CruceParams] = None,
           df: Optional[pd.DataFrame] = None, gas: str = "", sesgos: Optional[Dict[str, tuple]] = None,
           progreso=None):
    from spectral_id import revisiones as rev
    from spectral_id import balmer
    ctx = ContextoShot(R, data, shot, p, cparams, df, gas, sesgos)
    cat = preparar_catalogo(db, ctx.p)
    rows_a, rows_h, rows_s = [], [], []
    for r in _evaluar_todos(ctx, cat, progreso):
        if r is None:
            continue
        rows_a.append(r[0])
        rows_h.extend(r[1])
        rows_s.extend(r[2])
    A_, H_, S_ = pd.DataFrame(rows_a), pd.DataFrame(rows_h), pd.DataFrame(rows_s)
    from . import huella
    A_.attrs["huella"] = huella.revisar(A_, H_).to_dict("records")
    huella.descartes_probados(H_)
    H_ = rev.hermanas_que_son_otro_candidato(A_, H_, S_, ctx)
    rev.degradar_snr_bajo_o_ancho(A_, H_, S_, ctx)
    iones_conf = rev.segunda_pasada_iones_del_shot(A_, H_, S_, ctx)
    rev.no_asignar_anchos(A_, H_, S_, ctx)
    rev.no_decidir_1frame(A_, H_, S_, ctx)
    rev.snr_minimo_probable(A_, H_, S_, ctx)
    balmer.no_es_hdelta(A_, H_, S_, ctx)
    rev.no_decidir_sin_respaldo_del_cruce(A_, H_, S_, ctx)
    rev.no_decidir_sin_gA(A_, H_, S_, ctx)
    rev.nivel_golem_de_la_mejor(A_, H_, S_, ctx)
    A_.attrs["iones_confirmados"] = iones_conf
    rev.nivel_de_identificacion(A_, H_, S_, ctx)
    H_ = balmer.mezcla_hgamma(A_, H_, S_, ctx)
    A_["sin_huella"] = huella.por_candidato(A_, H_)
    if ctx.rows_g:
        S_ = pd.concat([S_, pd.DataFrame(ctx.rows_g)], ignore_index=True)
    return dict(asignaciones=A_, hipotesis=H_, hermanas=S_, iones_confirmados=iones_conf)


PARALELO = True
SALTAR_RAYO_X = True
ESPERA_MAX_S = 300
MIN_CANDIDATOS_PARALELO = 40
_W = {}


MEMORIA_POR_PROCESO_GB = 0.30
MEMORIA_RESERVA_GB = 0.60


def memoria_libre_gb():
    try:
        import psutil
        return psutil.virtual_memory().available / 2 ** 30
    except Exception:
        pass
    import os
    try:
        if os.name == "nt":
            import ctypes

            class _M(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            m = _M(); m.dwLength = ctypes.sizeof(_M)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return m.ullAvailPhys / 2 ** 30
        for l in open("/proc/meminfo"):
            if l.startswith("MemAvailable:"):
                return int(l.split()[1]) / 2 ** 20
    except Exception:
        pass
    return None


def n_procesos() -> int:
    import os
    v = os.environ.get("SPECTRAL_ID_PROCESOS", "").strip()
    if v.isdigit():
        return max(1, int(v))
    if not PARALELO:
        return 1
    n = max(1, min(os.cpu_count() or 1, 8))
    libre = memoria_libre_gb()
    if libre is not None:
        n = min(n, int((libre - MEMORIA_RESERVA_GB) // MEMORIA_POR_PROCESO_GB))
    return n if n >= 2 else 1


def _iniciar_proceso(ctx, cat):
    import warnings
    warnings.filterwarnings("ignore")
    _W["ctx"], _W["cat"] = ctx, cat


def _evaluar_bloque(i0: int, i1: int):
    ctx, cat = _W["ctx"], _W["cat"]
    n_g = len(ctx.rows_g)
    out, fino = [], {}
    for c in ctx.cand.iloc[i0:i1].itertuples():
        out.append(evaluar_candidato(c, ctx, cat))
        if c.candidato in ctx.fino_de:
            fino[c.candidato] = ctx.fino_de[c.candidato]
    return out, fino, ctx.rows_g[n_g:]


def _evaluar_todos(ctx, cat, progreso=None) -> list:
    import multiprocessing as mp
    import os
    n_cand, n_p = len(ctx.cand), n_procesos()
    if mp.parent_process() is not None:
        n_p = 1
    if n_p == 1 and PARALELO and not os.environ.get("SPECTRAL_ID_PROCESOS", "").strip() and n_cand >= MIN_CANDIDATOS_PARALELO:
        lib = memoria_libre_gb()
        print(f"[spectral_id] identificación de a uno: poca memoria libre ({lib:.1f} GB)" if lib is not None
              else "[spectral_id] identificación de a uno", flush=True)
    if n_p > 1 and n_cand >= MIN_CANDIDATOS_PARALELO:
        try:
            return _evaluar_en_paralelo(ctx, cat, n_p, progreso)
        except Exception as e:
            print(f"[spectral_id] no se pudo evaluar en paralelo ({type(e).__name__}: {e}); se sigue de a uno",
                  flush=True)
            ctx.rows_g.clear()
            ctx.fino_de.clear()
    out = []
    for i_cand, c in enumerate(ctx.cand.itertuples()):
        if progreso is not None and i_cand % 5 == 0:
            progreso(i_cand, n_cand)
        out.append(evaluar_candidato(c, ctx, cat))
    return out


def _evaluar_en_paralelo(ctx, cat, n_p: int, progreso=None) -> list:
    import multiprocessing as mp
    import os
    from concurrent.futures import ProcessPoolExecutor
    n = len(ctx.cand)
    tam = max(1, -(-n // (n_p * 4)))
    bloques = [(i, min(n, i + tam)) for i in range(0, n, tam)]
    metodo = os.environ.get("SPECTRAL_ID_MP", "")
    cx = mp.get_context(metodo) if metodo else None
    resultados = [None] * len(bloques)
    import time
    from concurrent.futures import FIRST_COMPLETED, wait
    espera = float(os.environ.get("SPECTRAL_ID_ESPERA_S", ESPERA_MAX_S))
    print(f"[spectral_id] identificación: {n} candidatos en {n_p} procesos", flush=True)
    t0 = time.time()
    ex = ProcessPoolExecutor(max_workers=n_p, mp_context=cx, initializer=_iniciar_proceso, initargs=(ctx, cat))
    try:
        fut = {ex.submit(_evaluar_bloque, a, b): k for k, (a, b) in enumerate(bloques)}
        pendientes, hechos = set(fut), 0
        while pendientes:
            listos, pendientes = wait(pendientes, timeout=espera, return_when=FIRST_COMPLETED)
            if not listos:
                raise TimeoutError(f"ningún bloque terminó en {espera:.0f} s")
            for f in listos:
                resultados[fut[f]] = f.result()
                hechos += bloques[fut[f]][1] - bloques[fut[f]][0]
                if progreso is not None:
                    progreso(hechos - 1, n)
    except BaseException:
        for pr in list(getattr(ex, "_processes", {}).values()):
            try:
                pr.terminate()
            except Exception:
                pass
        ex.shutdown(wait=False, cancel_futures=True)
        raise
    ex.shutdown(wait=True)
    print(f"[spectral_id] identificación en paralelo: {time.time() - t0:.0f} s", flush=True)
    out = []
    for r, fino, rg in resultados:
        out.extend(r)
        ctx.fino_de.update(fino)
        ctx.rows_g.extend(rg)
    return out


def medir_candidato(c, ctx: "ContextoShot") -> SimpleNamespace:
    p, data, RS, res, T, curves, specs, cparams, df = (
        ctx.p, ctx.data, ctx.RS, ctx.res, ctx.T, ctx.curves, ctx.specs, ctx.cparams, ctx.df)
    _b, _sem = (ctx.b, ctx.sem)
    fino_de = ctx.fino_de
    miembros = T[T.candidato == c.candidato]
    col_s = "sigma_resol" if "sigma_resol" in miembros else "sigma_nm"
    npers = miembros.n_persistente if "n_persistente" in miembros else 0
    m = (miembros.assign(_suelta=(miembros.n_frames == 1) & (miembros.n_linea == 0),
                         _solo_suma=(npers >= miembros.n_frames),
                         _debil=((miembros.n_frames - npers) <= 1) & (miembros.n_linea == 0))
         .sort_values(["_suelta", "_solo_suma", "_debil", col_s]).iloc[0])
    s_m = m.espectrometro
    L = lambda_observada(m.nm_medio, m.sigma_nm, _b(s_m), _sem(s_m), data[s_m], p.sesgo_desconocido_nm)
    lam_obs, sig, sf_linea, sf_extrap, sf = L["lam_obs"], L["sigma"], L["sigma_linea"], L["sigma_extrap"], L["sigma_eje"]
    msg_fino = None
    if p.usar_lambda_fina:
        fz = _lambda_fina(lam_obs, s_m, data, RS, specs, res, _b, _sem, cparams, p)
        if fz is not None and fz[1] < sig and abs(fz[0] - lam_obs) <= p.k_acuerdo_fina * float(np.hypot(sig, fz[1])):
            msg_fino = (f"λ medida en {fz[2]} (medición forzada, SNR {fz[3]:.0f}): {fz[0]:.3f} ± {fz[1]:.3f} nm "
                        f"(con {s_m}: {lam_obs:.3f} ± {sig:.3f})")
            lam_obs, sig = fz[0], fz[1]
            fino_de[c.candidato] = fz[2]
            sf = 0.0
    win = max(p.k_sigma * sig, p.min_ventana_nm)
    f_pk, amp_m = cruce._max_en_traza(curves, ctx.frames_traza, m.traza_id)
    t_pk = float(data[s_m].timing.t_desc_centro_ms.iloc[f_pk])
    aviso = [msg_fino] if msg_fino else []
    if sf > 0 and sf_extrap >= 0.005:
        c_ = data[s_m].calib
        aviso.append(f"FUERA DEL RANGO CALIBRADO de {s_m} ({c_.regla.lam_min:.0f}–{c_.regla.lam_max:.0f} nm): eje extrapolado, "
                     f"se suma ±{sf_extrap:.2f} nm a la λ y la decisión debe resistir ±{max(p.desplazamiento_robustez_nm, sf):.2f} nm")
    elif sf > 0 and sf_linea >= SIGMA_LINEA_AVISO_NM:
        aviso.append(f"σ de línea de {s_m} ({sf_linea:.3f} nm: sesgo propio desconocido de una línea cualquiera): se suma "
                     f"±{sf:.2f} nm a la λ y la decisión debe resistir un corrimiento de ±{max(p.desplazamiento_robustez_nm, sf):.2f} nm")
    ancho_excesivo = False
    if df is not None:
        q_t = df[(df.traza_id == m.traza_id)]
        q_t = q_t[q_t.snr >= deteccion.SNR_MIN_FORMA]
        w = q_t.fwhm_px.median() if len(q_t) else np.nan
        w_inst = (float(datos.instrument_fwhm_px_local(data[s_m], q_t.pixel.median()))
                  if len(q_t) and datos.tiene_ancho_local(data[s_m])
                  else res[s_m] / abs(np.median(np.diff(data[s_m].wl))))
        if np.isfinite(w) and w > p.ancho_aviso * w_inst:
            aviso.append(f"más ancho que el instrumento ({w:.1f} px vs {w_inst:.1f} px): posible mezcla o banda")
        ancho_excesivo = bool(np.isfinite(w) and w > p.ancho_max_asignar * w_inst)
    bf = lineas_nist.band_flags(lam_obs, hay_cerca=lambda L: bool(((T.nm_medio - L).abs() <= 1.0).any()))
    if bf:
        aviso.append("banda molecular: " + bf)

    s_lam = fino_de.get(c.candidato, s_m)
    res_lam = res[s_lam]
    return SimpleNamespace(c=c, miembros=miembros, m=m, s_m=s_m, lam_obs=lam_obs, sig=sig, sf_linea=sf_linea, sf_extrap=sf_extrap, sf=sf, win=win, f_pk=f_pk, amp_m=amp_m, t_pk=t_pk, aviso=aviso, ancho_excesivo=ancho_excesivo, s_lam=s_lam, res_lam=res_lam)


def probar_hipotesis(key, G, M, ctx: "ContextoShot", cat) -> tuple:
    p, data, RS, res, D, curves, gas = (ctx.p, ctx.data, ctx.RS, ctx.res, ctx.D, ctx.curves, ctx.gas)
    _b, covering, nivel_golem = (ctx.b, ctx.covering, ctx.nivel_golem)
    rows_g = ctx.rows_g
    by_ion, ion_arr = (cat.by_ion, cat.ion_arr)
    c, miembros, s_m, lam_obs, sig, sf, win, f_pk, amp_m, t_pk, s_lam, res_lam = (
        M.c, M.miembros, M.s_m, M.lam_obs, M.sig, M.sf, M.win, M.f_pk, M.amp_m, M.t_pk, M.s_lam, M.res_lam)
    g_ion = by_ion[G.ion.iloc[0]]
    comp = g_ion[(g_ion.multiplete == key) & ((g_ion.wl - lam_obs).abs() <= max(win, res_lam / 2))]
    if comp.empty:
        comp = G
    h = comp.loc[comp.gA.idxmax()] if comp.gA.notna().any() else comp.iloc[0]
    gA_h = float(np.nansum(comp.gA)) if comp.gA.notna().any() else np.nan
    okw = comp.gA.notna() & (comp.gA > 0)
    wl_h = float(np.average(comp.wl[okw], weights=comp.gA[okw])) if okw.any() else float(h.wl)
    s_mez = (0.5 * float(np.sqrt(np.average((comp.wl[okw] - wl_h) ** 2, weights=comp.gA[okw])))
             if okw.sum() > 1 else 0.0)
    sp_ = sesgo_propio_linea(s_lam, h.ion, wl_h, gas)
    wl_esp, sig_h = lambda_esperada(wl_h, sig, s_mez, data[s_lam], sp_)
    if abs(lam_obs - wl_esp) > max(p.k_sigma * sig_h, p.min_ventana_nm):
        return None, []
    sigA_h = float(comp.A_sigma_dex.max()) if comp.A_sigma_dex.notna().any() else np.nan
    Z0 = ion_arr[h.ion]
    near50 = np.abs(Z0["wl"] - wl_h) <= 50
    gmax = np.nanmax(Z0["gA"][near50]) if np.isfinite(Z0["gA"][near50]).any() else np.nan
    near5 = np.abs(Z0["wl"] - wl_h) <= p.densidad_ventana_nm
    visible = near5 & (~np.isfinite(Z0["gA"]) | (Z0["gA"] >= 0.01 * gmax) if np.isfinite(gmax) else near5)
    wv = np.sort(np.unique(np.r_[Z0["wl"][visible], wl_h]))
    n_rasgos = 1 + int((np.diff(wv) > 0.5 * res_lam).sum())
    dens = n_rasgos / (2 * p.densidad_ventana_nm)
    p_azar = 1 - np.exp(-dens * 2 * win)
    dz = (lam_obs - wl_esp) / sig_h
    if np.isfinite(h.Ek_eV):
        _ekm = EK_MAX_CALIENTES_EV if str(h.ion) in IONES_CALIENTES else p.ek_max_eV
        plaus = "pasa" if h.Ek_eV <= _ekm else "falla"
    else:
        plaus = "no evaluable"
    herm, her_res, rs_coh, p_her, n_pres, n_contr = probar_hermanas(h, gA_h, sigA_h, wl_h, comp, key, M, ctx, cat)
    if plaus == "falla" or herm == "falla":
        estado = "descartada"
    elif herm == "pasa":
        estado = "respaldada"
    else:
        estado = "compatible"
    faltan_guia = []
    if p.usar_lineas_guia and np.isfinite(gA_h) and gA_h > 0 and np.isfinite(h.Ek_eV):
        n0_g = len(rows_g)
        faltan_guia = _lineas_guia(c, h, wl_h, gA_h, sigA_h, comp, s_m, miembros, amp_m, f_pk, t_pk,
                                   ion_arr, res, covering, D, _b, data, RS, curves, p, rows_g, ctx.frames_traza)
        for e in rows_g[n0_g:]:
            e["multiplete"] = key
        if faltan_guia:
            estado = "descartada"
    nv_g, ref_g, aj_g = nivel_golem(h.ion, wl_h, s_m)
    fila = dict(
        candidato=c.candidato, ion=h.ion, wl_lab=wl_h, multiplete=key, n_componentes=len(comp), wl_fuente=h.wl_fuente,
        nivel_golem=nv_g, linea_golem=ref_g, ajuste_golem=aj_g,
        delta_nm=lam_obs - wl_esp, delta_sigma=dz, sigma_obs_nm=sig_h, sigma_mezcla_nm=s_mez,
        sesgo_propio_nm=(sp_[0] if sp_ is not None else 0.0), sigma_linea_nm=sf, p_azar=p_azar, Ek_eV=h.Ek_eV, gA=gA_h,
        A_fuente=", ".join(x for x in comp.A_fuente.unique() if x) or "sin A",
        A_sigma_dex=sigA_h, A_marca=", ".join(x for x in comp.A_marca.unique() if x),
        transicion=" ".join(str(x) for x in (h.conf_i, h.term_i, "→", h.conf_k, h.term_k) if pd.notna(x) and str(x) != "nan")
                   if pd.notna(h.term_k) else ("serie hidrogenoide" if h.ion in ("H I", "D I", "He II") else ""),
        lineas_guia_faltan=", ".join(faltan_guia),
        prueba_plausibilidad=plaus, prueba_hermanas=herm, hermanas_presentes=n_pres, hermanas_contradicen=n_contr,
        hermanas_evaluadas=len(her_res), p_azar_hermanas=p_her,
        coherencia_temporal=float(np.median(rs_coh)) if rs_coh else np.nan, estado=estado)
    return fila, her_res


def elegir_hermanas(h, gA_h, wl_h, comp, key, s_m, Z, res, p) -> list:
    comp_set = set(comp.index_orig) if "index_orig" in comp else set()
    msk = (np.isfinite(Z["gA"]) & (np.abs(Z["Ek"] - h.Ek_eV) <= p.hermanas_dEk_eV)
           & (np.abs(Z["wl"] - wl_h) > res[s_m]) & (Z["gA"] >= 0.1 * p.hermanas_frac_gA * gA_h)
           & ~np.isin(Z["idx"], list(comp_set)))
    ii = np.flatnonzero(msk)
    order = np.lexsort((Z["wl"][ii], Z["mult"][ii]))
    ii = ii[order]
    blobs = []
    for j in ii:
        if blobs and Z["mult"][j] == Z["mult"][blobs[-1][-1]] and Z["wl"][j] - Z["wl"][blobs[-1][-1]] <= 0.5 * res[s_m]:
            blobs[-1].append(j)
        else:
            blobs.append([j])
    comp_niv = set(comp.nivel_sup)
    info = []
    for bl in blobs:
        gA_s = float(Z["gA"][bl].sum())
        if gA_s < p.hermanas_frac_gA * gA_h:
            continue
        niv = {Z["nivel"][j] for j in bl}
        rel = ("mismo nivel superior" if niv & comp_niv else
               "mismo multiplete" if Z["mult"][bl[0]] == key else "Ek parecida")
        info.append((rel == "Ek parecida", -gA_s, bl, gA_s, rel))
    info.sort(key=lambda x: (x[0], x[1]))
    return info


def evaluar_hermana(bl, gA_s, relacion, h, gA_h, sigA_h, wl_h, M, ctx: "ContextoShot", Z, rs_coh: list):
    p, data, RS, D, curves = (ctx.p, ctx.data, ctx.RS, ctx.D, ctx.curves)
    _b, covering, hay_peak, occupancy, _visto_en_otro = (
        ctx.b, ctx.covering, ctx.hay_peak, ctx.occupancy, ctx.visto_en_otro)
    c, m, s_m, f_pk, amp_m, t_pk = (M.c, M.m, M.s_m, M.f_pk, M.amp_m, M.t_pk)
    wl_s = float(np.average(Z["wl"][bl], weights=Z["gA"][bl]))
    cov = covering(wl_s)
    if not cov:
        return None
    s_meas = s_m if s_m in cov else cov[0]
    k_meas, k_m = D.sensibilidad_vs_hub.get(s_meas, np.nan), D.sensibilidad_vs_hub.get(s_m, np.nan)
    ratio_sens = 1.0 if s_meas == s_m else (k_meas / k_m if np.isfinite(k_meas) and np.isfinite(k_m) else np.nan)
    bb = _b(s_meas) or 0.0
    px = cruce.nm_to_px(data[s_meas], wl_s + bb)
    if not np.isfinite(px):
        return None
    f_meas = f_pk if s_meas == s_m else _frame_at_desc(data[s_meas], t_pk)
    Rr, Ss = RS[s_meas]
    _a_obs, snr_obs = cruce.forced(Rr, Ss, px, f_meas)
    sA_s = np.nanmax(Z["sig"][bl]) if np.isfinite(Z["sig"][bl]).any() else 0.3
    sig_A = np.hypot(sigA_h if np.isfinite(sigA_h) else 0.3, sA_s)
    exp_snr = (amp_m * (gA_s / gA_h) * ratio_sens / float(Ss[f_meas, int(round(px))])
               if np.isfinite(ratio_sens) else np.nan)
    exp_low = exp_snr / 10 ** (2 * sig_A) if np.isfinite(exp_snr) else np.nan
    cerca = s_meas == s_m and abs(wl_s - wl_h) <= p.contradiccion_dlam_frac * wl_h
    dEk = abs(float(np.mean(Z["Ek"][bl])) - h.Ek_eV)
    dl = abs(wl_s - wl_h) / wl_h
    F = factor_sensibilidad({s_meas, s_m}, wl_s, wl_h)
    if s_meas != s_m:
        F *= 3.0
    umbral_c = (p.snr_esperado_min * F if relacion != "Ek parecida" else
                2 * p.snr_esperado_min * F if dEk <= p.contradiccion_dEk_eV else np.inf)
    esp_h = (str(h.term_k).strip()[:1] if pd.notna(h.term_k) and str(h.term_k).strip()[:1].isdigit() else "")
    esp_s = {Z["espin"][j] for j in bl}
    mismo_espin = (relacion != "Ek parecida" or not p.contradiccion_misma_multiplicidad
                   or (esp_h != "" and esp_s == {esp_h}))
    raw = data[s_meas].spectra[f_meas]
    i0_, i1_ = max(0, int(px) - 2), min(len(raw), int(px) + 3)
    saturada = p.saturada_no_contradice and float(np.max(raw[i0_:i1_])) >= 0.98 * deteccion.DetParams().sat_level
    t_int = lambda e: (data[e].dump.get("integration_ms") if isinstance(data[e].dump, dict) else None)
    mismo_tint = (s_meas == s_m or t_int(s_meas) is None or t_int(s_m) is None
                  or abs(float(t_int(s_meas)) - float(t_int(s_m))) < 0.5)
    puede_contradecir = np.isfinite(umbral_c) and mismo_espin and not saturada and mismo_tint
    if snr_obs >= p.snr_presente and relacion == "Ek parecida":
        ver = "presente (otro multiplete: no cuenta como apoyo)"
    elif snr_obs >= p.snr_presente:
        f_extra = (1.0 if cerca else 3.0 if any(e in SENS_ZONA_NM and min(wl_s, wl_h) < SENS_ZONA_NM[e]
                                                 for e in (s_meas, s_m)) else p.factor_sin_calibracion)
        hi = exp_snr * 10 ** (2 * sig_A) * f_extra if np.isfinite(exp_snr) else np.nan
        lo = exp_low / f_extra if np.isfinite(exp_low) else np.nan
        if not np.isfinite(exp_snr):
            ver = "presente (sin predicción)"
        elif snr_obs > hi:
            ver = "presente, más intensa de lo esperado (otra línea encima)"
        elif snr_obs < lo:
            ver = "presente, más débil de lo esperado"
            if (p.debil_contradice and relacion != "Ek parecida" and mismo_espin and not saturada
                    and np.isfinite(F) and np.isfinite(exp_low) and exp_low >= p.snr_esperado_min
                    and snr_obs * p.debil_factor < exp_low / (F * f_extra)):
                ver = "contradice (mucho más débil de lo que exige la hipótesis)"
        else:
            ver = "presente"
        if ver == "presente" and p.hermana_requiere_peak and not hay_peak(s_meas, f_meas, px):
            ver = "señal sin peak de línea (no cuenta)"
    if snr_obs >= p.snr_presente and ver == "presente":
        cur_c, _ = cruce.forced(Rr, Ss, px)
        if cur_c is not None:
            xa = curves[m.traza_id]
            xb = np.interp(data[s_m].timing.t_desc_centro_ms, data[s_meas].timing.t_desc_centro_ms, cur_c)
            if np.std(xa) > 0 and np.std(xb) > 0:
                rs_coh.append(float(np.corrcoef(xa, xb)[0, 1]))
    elif snr_obs >= p.snr_presente:
        pass
    elif ((puede_contradecir and np.isfinite(exp_low) and exp_low >= umbral_c)
          or (s_meas == s_m and dl <= 0.05 and np.isfinite(exp_snr) and mismo_espin and not saturada
              and dEk <= (p.ausencia_fuerte_dEk_eV if relacion == "Ek parecida" else p.hermanas_dEk_eV)
              and exp_snr >= p.factor_ausencia_fuerte * p.snr_presente)):
        otro = _visto_en_otro(wl_s, s_meas, t_pk)
        ver = (f"presente en {otro[0]} (SNR {otro[1]:.0f}): la ausencia en {s_meas} no contradice"
               if otro is not None else "contradice")
    elif saturada:
        ver = "no evaluable: saturada"
    elif np.isfinite(exp_low) and exp_low >= p.snr_esperado_min:
        ver = "ausente (no concluyente: sin calibración de intensidad)"
    else:
        ver = "inconcluso (se esperaba débil)"
    return (dict(candidato=c.candidato, hipotesis=f"{h.ion} {wl_h:.3f}", hermana=f"{h.ion} {wl_s:.3f}",
                      n_componentes=len(bl), relacion=relacion, gA_relativa=gA_s / gA_h,
                      Ek_eV=float(np.mean(Z["Ek"][bl])), espectrometro=s_meas, frame=f_meas,
                      snr_esperado=exp_snr, snr_esperado_min_2sigma=exp_low, snr_medido=snr_obs,
                      veredicto=ver, A_fuente=", ".join(sorted({Z["src"][j] for j in bl})),
                      ocupacion=occupancy(s_meas, f_meas, px)))


def veredicto_hermanas(evals: list, p) -> tuple:
    n_pres = sum(e["veredicto"] == "presente" for e in evals)
    n_contr = sum(str(e["veredicto"]).startswith("contradice") for e in evals)
    con_pred = [e for e in evals if e["relacion"] != "Ek parecida" and np.isfinite(e["snr_esperado"])
                and e["snr_esperado"] * 10 ** 0.6 >= p.snr_presente]
    q = float(np.mean([e["ocupacion"] for e in con_pred])) if con_pred else np.nan
    p_her = _binom_sf(n_pres, len(con_pred), q) if con_pred and n_pres else np.nan
    if n_contr:
        herm = "falla"
    elif n_pres and p_her <= p.p_azar_hermanas_max and (n_pres >= 2 or p_her <= p.p_azar_una_hermana):
        herm = "pasa"
    else:
        herm = "no evaluable"
    return herm, p_her, n_pres, n_contr


def probar_hermanas(h, gA_h, sigA_h, wl_h, comp, key, M, ctx: "ContextoShot", cat) -> tuple:
    p, res = (ctx.p, ctx.res)
    her_res, rs_coh, p_her = [], [], np.nan
    n_pres = n_contr = 0
    if np.isfinite(gA_h) and np.isfinite(h.Ek_eV):
        Z = cat.ion_arr[h.ion]
        info = elegir_hermanas(h, gA_h, wl_h, comp, key, M.s_m, Z, res, p)
        evals = []
        for _, _, bl, gA_s, relacion in info[: 3 * p.max_hermanas]:
            e = evaluar_hermana(bl, gA_s, relacion, h, gA_h, sigA_h, wl_h, M, ctx, Z, rs_coh)
            if e is None:
                continue
            evals.append(e)
            if len(evals) >= p.max_hermanas:
                break
        for e in evals:
            e["multiplete"] = key
        her_res = evals
        herm, p_her, n_pres, n_contr = veredicto_hermanas(evals, p)
    else:
        herm = "no evaluable"
    return herm, her_res, rs_coh, p_her, n_pres, n_contr


QUITAR_PREMIO_PRESTADO = True
_OF = {}


def _oficiales():
    if "c" not in _OF:
        _, OF = lista_golem.cargar()
        _OF["c"] = OF.groupby("ion").wl.apply(lambda v: np.asarray(v, float)).to_dict()
        from .bultos import _catalogo
        L = _catalogo()
        _OF["m"] = L.groupby("multiplete").wl.apply(lambda v: np.asarray(v, float)).to_dict()
    return _OF["c"], _OF["m"]


def _es_oficial(ion, multiplete, wl_lab, ofs, mult) -> bool:
    o = ofs.get(ion)
    if o is None or not len(o):
        return False
    lineas = mult.get(multiplete)
    lineas = np.r_[lineas if lineas is not None else [], wl_lab]
    return bool((np.abs(lineas[:, None] - o[None, :]) <= 0.002).any())


def _sin_premio_prestado(Hd: pd.DataFrame, p) -> pd.DataFrame:
    if "nivel_golem" not in Hd or not (Hd.nivel_golem == "A").any():
        return Hd
    ofs, mult = _oficiales()
    Hd = Hd.copy()
    es_of = [_es_oficial(r.ion, r.multiplete, r.wl_lab, ofs, mult) for r in Hd.itertuples()]
    Hd["_es_of"] = es_of
    vivas_of = set(Hd[(Hd.estado != "descartada") & Hd._es_of].ion)
    for i in Hd.index[(Hd.nivel_golem == "A") & ~Hd._es_of]:
        if Hd.at[i, "ion"] not in vivas_of:
            Hd.at[i, "nivel_golem"] = "B"
            Hd.at[i, "linea_golem"] = f"(premio prestado de {Hd.at[i, 'linea_golem']}: quitado, A83)"
            Hd.at[i, "ajuste_golem"] = 0.0
    return Hd.drop(columns="_es_of")


def estado_del_candidato(hyps, M, ctx: "ContextoShot") -> tuple:
    p = ctx.p
    c, lam_obs, sig, win, aviso, ancho_excesivo = (M.c, M.lam_obs, M.sig, M.win, M.aviso, M.ancho_excesivo)
    Hd = pd.DataFrame(hyps)
    orden = {"respaldada": 0, "compatible": 1, "descartada": 2}
    if not Hd.empty and QUITAR_PREMIO_PRESTADO:
        Hd = _sin_premio_prestado(Hd, p)
    if not Hd.empty:
        Hd["puntaje"] = (np.log10(Hd.p_azar.clip(lower=1e-12)) + np.log10(Hd.p_azar_hermanas.fillna(1.0).clip(lower=1e-12))
                         + 0.5 * Hd.delta_sigma ** 2 / np.log(10) + Hd.ajuste_golem)
        Hd = Hd.assign(_o=Hd.estado.map(orden)).sort_values(["_o", "puntaje"]).drop(columns="_o")
    n_resp = int((Hd.estado == "respaldada").sum()) if not Hd.empty else 0
    n_comp = int((Hd.estado == "compatible").sum()) if not Hd.empty else 0
    margen = (float(Hd[Hd.estado == "respaldada"].puntaje.iloc[1] - Hd.puntaje.iloc[0]) if n_resp > 1 else np.nan)
    if n_resp == 1:
        est = "asignada"
    elif n_resp > 1 and margen >= p.margen_puntaje:
        est = "asignada (alternativas con evidencia mucho menor)"
    elif n_resp > 1:
        est = f"ambigua ({n_resp} respaldadas)"
    elif n_comp:
        Hc = Hd[Hd.estado == "compatible"]
        margen = _margen_otro_ion(Hc, "puntaje")
        est = ("probable (sin prueba de multiplete)" if margen >= p.margen_puntaje
               else f"compatible, {len(Hc)} opciones sin verificar")
    else:
        est = "sin asignar"
    top = Hd.head(3) if not Hd.empty else Hd
    fila_a = (dict(
        candidato=c.candidato, categoria_2c=c.categoria, espectrometros=c.espectrometros, lam_obs=lam_obs, sigma_nm=sig,
        ventana_nm=win, estado=est,
        mejor=(f"{top.iloc[0].ion} {top.iloc[0].wl_lab:.3f}" if len(top) else ""),
        mejor_estado=(top.iloc[0].estado if len(top) else ""),
        alternativas="; ".join(f"{r.ion} {r.wl_lab:.3f} [{r.estado}]" for r in top.iloc[1:].itertuples()) if len(top) > 1 else "",
        n_hipotesis=len(Hd), n_respaldadas=n_resp, n_compatibles=n_comp, margen_puntaje=margen,
        n_descartadas=int((Hd.estado == "descartada").sum()) if not Hd.empty else 0,
        snr_max=c.snr_max, n_frames=c.n_frames_max, avisos="; ".join(aviso), ancho_excesivo=ancho_excesivo))
    return fila_a, (Hd.to_dict("records") if not Hd.empty else [])


def evaluar_candidato(c, ctx: "ContextoShot", cat) -> Optional[tuple]:
    p = ctx.p
    if any(c.categoria.startswith(x) for x in p.categorias_excluidas) and not (
            p.evaluar_dudosas_1frame and str(c.categoria).startswith("dudosa (1 frame")):
        return None
    M = medir_candidato(c, ctx)
    lines, W = (cat.lines, cat.W)
    c, lam_obs, win, res_lam = (M.c, M.lam_obs, M.win, M.res_lam)
    marg = res_lam / 2
    i0, i1 = np.searchsorted(W, lam_obs - win - marg), np.searchsorted(W, lam_obs + win + marg)
    H = lines.iloc[i0:i1] if c.candidato not in ctx.rayo_x else lines.iloc[0:0]
    hyps = []
    filas_s = []
    for key, G in H.groupby("multiplete", sort=False):
        fila, her_res = probar_hipotesis(key, G, M, ctx, cat)
        filas_s.extend(her_res)
        if fila is not None:
            hyps.append(fila)
    fila_a, filas_h = estado_del_candidato(hyps, M, ctx)
    return fila_a, filas_h, filas_s


def _lineas_guia(c, h, wl_h, gA_h, sigA_h, comp, s_m, miembros, amp_m, f_pk, t_pk, ion_arr, res, covering, D, _b,
                 data, RS, curves, p, rows_g, frames_traza=None) -> List[str]:
    Z = ion_arr[h.ion]
    comp_set = set(comp.index_orig) if "index_orig" in comp else set()
    m = (np.isfinite(Z["gA"]) & (Z["gA"] >= p.guia_gA_min_rel * gA_h) & np.isfinite(Z["Ek"])
         & (np.abs(Z["Ek"] - h.Ek_eV) <= p.guia_dEk_eV) & (np.abs(Z["wl"] - wl_h) > res[s_m])
         & (np.abs(Z["wl"] - wl_h) <= p.guia_dlam_frac * wl_h) & ~np.isin(Z["idx"], list(comp_set)))
    jj = np.flatnonzero(m)
    jj = jj[np.argsort(-Z["gA"][jj])]
    elegidas, faltan = [], []
    k_m = D.sensibilidad_vs_hub.get(s_m, np.nan)
    for j in jj:
        if len(elegidas) >= p.guia_max:
            break
        wl_g = float(Z["wl"][j])
        if any(abs(wl_g - Z["wl"][k]) <= res[s_m] for k in elegidas):
            continue
        cov = covering(wl_g)
        if not cov:
            continue
        elegidas.append(j)
        conoc = [x for x in cov if np.isfinite(D.sensibilidad_vs_hub.get(x, np.nan))]
        s_g = s_m if s_m in cov else (conoc[0] if conoc else cov[0])
        k_g = D.sensibilidad_vs_hub.get(s_g, np.nan)
        rs_g = 1.0 if s_g == s_m else (k_g / k_m if np.isfinite(k_g) and np.isfinite(k_m) else np.nan)
        amp_ref, f_ref, mismo = amp_m, f_pk, s_g == s_m
        mg = miembros[miembros.espectrometro == s_g]
        if not mismo and len(mg):
            tid = mg.sort_values("snr_max", ascending=False).iloc[0].traza_id
            f_ref, amp_ref = cruce._max_en_traza(curves, frames_traza, tid)
            rs_g, mismo = 1.0, True
        px = cruce.nm_to_px(data[s_g], wl_g + (_b(s_g) or 0.0))
        if not np.isfinite(px):
            continue
        f_g = f_ref if mismo else _frame_at_desc(data[s_g], t_pk)
        Rg, Sg = RS[s_g]
        _, snr_g = cruce.forced(Rg, Sg, px, f_g)
        sig = np.hypot(sigA_h if np.isfinite(sigA_h) else 0.3, Z["sig"][j] if np.isfinite(Z["sig"][j]) else 0.3)
        exp = amp_ref * (Z["gA"][j] / gA_h) * rs_g / float(Sg[f_g, int(round(px))]) if np.isfinite(rs_g) else np.nan
        exp_low = exp / 10 ** (2 * sig) if np.isfinite(exp) else np.nan
        F = factor_sensibilidad({s_g, s_m}, wl_g, wl_h)
        if not mismo:
            F *= 3.0
        raw = data[s_g].spectra[f_g]
        i0, i1 = max(0, int(px) - 2), min(len(raw), int(px) + 3)
        sat = float(np.max(raw[i0:i1])) >= 0.98 * deteccion.DetParams().sat_level
        umbral = p.snr_esperado_min * F * p.guia_margen_poblacion
        if sat:
            ver = "no evaluable: saturada"
        elif snr_g >= p.snr_presente:
            ver = "vista (línea guía: no cuenta como apoyo)"
        elif np.isfinite(exp_low) and exp_low >= umbral:
            ver = "contradice (falta una línea guía del ion)"
            faltan.append(f"{h.ion} {wl_g:.3f}")
        elif not np.isfinite(exp_low):
            ver = "inconcluso (sensibilidad desconocida)"
        else:
            ver = "inconcluso (se esperaba débil con los márgenes)"
        rows_g.append(dict(candidato=c.candidato, hipotesis=f"{h.ion} {wl_h:.3f}", hermana=f"{h.ion} {wl_g:.3f}",
                           n_componentes=1, relacion="línea guía", gA_relativa=float(Z["gA"][j] / gA_h),
                           Ek_eV=float(Z["Ek"][j]), espectrometro=s_g, frame=f_g, snr_esperado=exp,
                           snr_esperado_min_2sigma=exp_low, snr_medido=snr_g, veredicto=ver, A_fuente=str(Z["src"][j]),
                           ocupacion=np.nan, umbral_guia=umbral))
    return faltan
