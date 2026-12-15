import numpy as np
import pandas as pd

USAR = True
LIGEROS = {"H", "D", "He", "C", "N", "O", "Cl"}
N_TOP = 8
T_EV = 5.0
DESPL_NM = 1.3
RANGO_NM = (300.0, 900.0)
MIN_ACIERTOS = 2
MIN_EXCESO = 2.0
DIST_MAX_NM = 0.2
SNR_MIN = 5.0
FRAMES_MIN = 2
ZONA_BULTO_O3 = (366.0, 379.0)
GA_LIGERO_FUERTE = 1e7
SEP_LIGERO_NM = 0.3

_TOP = {}


def _elemento(ion: str) -> str:
    return str(ion).split()[0]


def lineas_fuertes(ion: str) -> np.ndarray:
    if ion in _TOP:
        return _TOP[ion]
    from .rutas import DB_CSV
    if "db" not in _TOP:
        _TOP["db"] = pd.read_csv(DB_CSV, usecols=["ion", "wl", "gA", "Ek_eV"]).dropna()
    d = _TOP["db"]
    if "lig" not in _TOP:
        L = d[d.ion.str.split().str[0].isin(LIGEROS) & (d.gA >= GA_LIGERO_FUERTE)].wl.values
        _TOP["lig"] = np.sort(L)
    lig = _TOP["lig"]
    d = d[(d.ion == ion) & d.wl.between(*RANGO_NM)]
    if len(lig):
        i = np.clip(np.searchsorted(lig, d.wl.values), 1, len(lig) - 1)
        cerca = np.minimum(np.abs(lig[i] - d.wl.values), np.abs(lig[i - 1] - d.wl.values)) <= SEP_LIGERO_NM
        d = d[~cerca]
    d = d.assign(_p=d.gA * np.exp(-d.Ek_eV / T_EV)).sort_values("_p", ascending=False)
    out = []
    for w in d.wl:
        if all(abs(w - o) > 0.5 for o in out):
            out.append(float(w))
        if len(out) == N_TOP:
            break
    _TOP[ion] = np.array(out)
    return _TOP[ion]


def medir(ion: str, lam: np.ndarray, ven: np.ndarray) -> dict:
    L = lineas_fuertes(ion)
    acierta = lambda LL: int(sum(bool((np.abs(lam - w) <= ven).any()) for w in LL))
    real = acierta(L)
    azar = (acierta(L + DESPL_NM) + acierta(L - DESPL_NM)) / 2
    return dict(ion=ion, lineas=len(L), aciertos=real, azar=azar,
                presente=bool(len(L) and real >= MIN_ACIERTOS and real - azar >= MIN_EXCESO))


def elegibles(A_: pd.DataFrame, H_: pd.DataFrame) -> np.ndarray:
    vivas = H_[H_.estado != "descartada"]
    con_ligero = set(vivas[vivas.ion.map(_elemento).isin(LIGEROS)].candidato)
    lam = A_.lam_obs.astype(float)
    ok = ((A_.snr_max.astype(float) >= SNR_MIN) & (A_.n_frames.fillna(0).astype(float) >= FRAMES_MIN)
          & ~lam.between(*ZONA_BULTO_O3) & ~A_.candidato.isin(con_ligero))
    return ok.values


def revisar(A_: pd.DataFrame, H_: pd.DataFrame) -> pd.DataFrame:
    if not USAR or A_.empty or H_.empty or "lineas_guia_faltan" not in H_:
        return pd.DataFrame()
    ok = elegibles(A_, H_)
    lam = A_.lam_obs.astype(float).values[ok]
    ven = np.clip(2 * A_.sigma_nm.astype(float).fillna(0.05).values[ok], 0.05, DIST_MAX_NM)
    pesados = sorted(i for i in H_[H_.estado != "descartada"].ion.unique() if _elemento(i) not in LIGEROS)
    filas = [medir(i, lam, ven) for i in pesados]
    tabla = pd.DataFrame(filas)
    sin = tabla[~tabla.presente] if not tabla.empty else tabla
    for r in sin.itertuples():
        m = (H_.ion == r.ion) & (H_.estado != "descartada")
        txt = f"huella del {r.ion} ausente en el shot ({r.aciertos} de {r.lineas} líneas fuertes; azar {r.azar:.1f})"
        prev = H_.loc[m, "lineas_guia_faltan"].fillna("").astype(str)
        H_.loc[m, "lineas_guia_faltan"] = np.where(prev != "", prev + "; " + txt, txt)
    return tabla


def por_candidato(A_: pd.DataFrame, H_: pd.DataFrame) -> list:
    if H_.empty or "lineas_guia_faltan" not in H_:
        return [""] * len(A_)
    m = H_.lineas_guia_faltan.fillna("").astype(str).str.contains("huella del")
    d = H_[m].groupby("candidato").ion.agg(lambda x: ", ".join(dict.fromkeys(x)))
    return [d.get(c, "") for c in A_.candidato]


def descartes_probados(H_: pd.DataFrame) -> int:
    from .rutas import TABLAS
    p = TABLAS / "lineas" / "descartes_probados.csv"
    if H_.empty or "lineas_guia_faltan" not in H_ or not p.exists():
        return 0
    n = 0
    for r in pd.read_csv(p).itertuples():
        m = (H_.ion == r.ion) & ((H_.wl_lab - r.wl_nm).abs() <= r.tol_nm) & (H_.estado != "descartada")
        if m.any():
            txt = f"descartada por prueba física: {r.motivo}"
            prev = H_.loc[m, "lineas_guia_faltan"].fillna("").astype(str)
            H_.loc[m, "lineas_guia_faltan"] = np.where(prev != "", prev + "; " + txt, txt)
            n += int(m.sum())
    return n
