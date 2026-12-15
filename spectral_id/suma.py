import numpy as np
import pandas as pd

HOMBRO_PX = 4.0
HOMBRO_SNR = 10.0


MAX_FRAMES_PROPIOS = 1
TOPE_CON_FRAME_SUELTO = False


def marcar(A: pd.DataFrame, C: pd.DataFrame, tr: pd.DataFrame, peaks: pd.DataFrame) -> tuple:
    out = pd.Series("", index=A.index, dtype=object)
    propios = pd.Series(np.nan, index=A.index, dtype=float)
    if A.empty or tr is None or tr.empty or "n_persistente" not in tr:
        return out, propios
    T = tr.set_index("traza_id")
    det = peaks[(peaks.tipo != "suma") & (peaks.forma != "impulso")] if peaks is not None and not peaks.empty else None
    for i, c in zip(A.index, A.candidato):
        if c not in C.index:
            continue
        ids = [t.strip() for t in str(C.loc[c].get("trazas", "")).split(",") if t.strip() in T.index]
        if not ids:
            continue
        t = T.loc[ids]
        if not (t.n_persistente > 0).any():
            continue
        k = int((t.n_frames - t.n_persistente).max())
        if k > MAX_FRAMES_PROPIOS:
            continue
        tipo = "débil"
        if det is not None:
            for tid, r in t.iterrows():
                q = det[(det.espectrometro == r.espectrometro) & ((det.pixel_sub - r.pixel_medio).abs() <= HOMBRO_PX)
                        & (det.snr >= HOMBRO_SNR)]
                if "traza_id" in q:
                    q = q[~q.traza_id.isin(ids)]
                if len(q):
                    tipo = "hombro"
                    break
        out[i] = tipo
        propios[i] = k
    return out, propios


TEXTO = {"débil": "solo en la suma de frames", "hombro": "hombro en la suma (junto a un pico fuerte)"}

EXPLICA = {
    "débil": ("SOLO EN LA SUMA: no se ve como pico por sí solo en ningún frame (o en uno solo, suelto); aparece al sumar los frames con plasma "
              "(≥ 3 frames con ≥ 1σ y ninguno aporta más de la mitad, A21). Estos picos suelen ser reales (el 44 % se repite en el shot hermano, A81), pero "
              "sin frames propios no se puede comprobar que suba y baje junto con su ion (A85)."),
    "hombro": ("HOMBRO EN LA SUMA: aparece al sumar los frames, pegado a un pico fuerte que sí se ve frame a frame. Su "
               "SNR «por frame» incluye el ala de ese vecino, así que no prueba que se vea por sí solo; puede ser una "
               "línea real junto al vecino o parte de su ala (A85)."),
}


TOPE_ACTIVO = True
EXCEPCION_INTENSIDAD = False
FACTOR = 3.0
DEK_EV = 0.5
DLAM_NM = 60.0
N_REF_MIN = 2


def _linea(mejor):
    t = str(mejor).split()
    try:
        return " ".join(t[:2]), float(t[2])
    except (IndexError, ValueError):
        return None, None


def _gA_Ek(H, cand, ion, wl):
    h = H[(H.candidato == cand) & (H.ion == ion) & ((H.wl_lab - wl).abs() < 0.002)]
    if h.empty:
        return np.nan, np.nan
    return float(h.gA.iloc[0]), float(h.Ek_eV.iloc[0])


def _amp_por_frame(peaks, ids, esp):
    q = peaks[peaks.traza_id.isin(ids) & (peaks.espectrometro == esp)]
    return q.groupby("frame").amplitud.max()


def tope(A: pd.DataFrame, C: pd.DataFrame, peaks: pd.DataFrame, H: pd.DataFrame) -> tuple:
    notas = []
    if not TOPE_ACTIVO or A.empty or "solo_suma" not in A or H is None or H.empty or "traza_id" not in peaks:
        return A, notas
    A = A.copy()
    if "nota_suma" not in A:
        A["nota_suma"] = ""
    trz = lambda c: [t.strip() for t in str(C.loc[c].get("trazas", "")).split(",") if t.strip()] if c in C.index else []
    sel = (A.solo_suma != "") & (A.nivel == "línea")
    if not TOPE_CON_FRAME_SUELTO and "frames_propios_suma" in A:
        sel &= A.frames_propios_suma.fillna(0) == 0
    for i in A.index[sel]:
        c = A.at[i, "candidato"]; ion, wl = _linea(A.at[i, "mejor"])
        if ion is None:
            continue
        gA, Ek = _gA_Ek(H, c, ion, wl)
        refs = A[(A.nivel == "línea") & (A.solo_suma == "") & (A.mejor.astype(str).str.startswith(ion + " "))
                 & (A.candidato != c)]
        motivo, ok = "", False
        if len(refs) < N_REF_MIN:
            motivo = f"su ion tiene {len(refs)} línea(s) decididas vistas frame a frame (hacen falta {N_REF_MIN})"
        elif not (np.isfinite(gA) and np.isfinite(Ek)):
            motivo = "sin g·A o Ek en el catálogo para comparar la intensidad"
        else:
            razones = []
            for r in refs.itertuples():
                _, wl_r = _linea(r.mejor)
                gA_r, Ek_r = _gA_Ek(H, r.candidato, ion, wl_r)
                if not (np.isfinite(gA_r) and np.isfinite(Ek_r)) or abs(Ek_r - Ek) > DEK_EV or abs(wl_r - wl) > DLAM_NM:
                    continue
                for esp in peaks[peaks.traza_id.isin(trz(c))].espectrometro.unique():
                    a_c, a_r = _amp_por_frame(peaks, trz(c), esp), _amp_por_frame(peaks, trz(r.candidato), esp)
                    fr = a_c.index.intersection(a_r.index)
                    if len(fr) < 2 or a_r[fr].sum() <= 0:
                        continue
                    medida = a_c[fr].sum() / a_r[fr].sum()
                    razones.append((medida / (gA / gA_r), f"{r.mejor} en {esp}"))
            if not razones:
                motivo = (f"ninguna de sus {len(refs)} líneas vistas frame a frame sirve de referencia (mismo "
                          f"espectrómetro, ≥ 2 frames en común, |ΔEk| ≤ {DEK_EV} eV, |Δλ| ≤ {DLAM_NM:.0f} nm)")
            else:
                k = float(np.median([x for x, _ in razones]))
                ok = 1 / FACTOR <= k <= FACTOR
                motivo = (f"intensidad medida / esperada = {k:.2f} con {len(razones)} referencia(s) "
                          f"({'; '.join(t for _, t in razones[:3])}): " + ("calza" if ok else f"fuera de ×{FACTOR:.0f}"))
        if ok and EXCEPCION_INTENSIDAD:
            A.at[i, "nota_suma"] = f"se mantiene la línea: {motivo}"
            continue
        if not EXCEPCION_INTENSIDAD:
            motivo = f"solo se ve en la suma de frames (tope a secas); dato informativo, no decide: {motivo}"
        A.at[i, "estado"] = f"compatible (solo en la suma: {motivo}; queda el ion)"
        A.at[i, "nivel"] = "ion"
        A.at[i, "identificacion"] = f"{ion} (solo en la suma)"
        A.at[i, "iones_posibles"] = ion
        A.at[i, "nota_suma"] = f"tope en «ion»: {motivo}"
        notas.append(f"{c} {A.at[i, 'mejor']}: {motivo}")
    return A, notas
