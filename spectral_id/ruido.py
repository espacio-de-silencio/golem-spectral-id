import pandas as pd

USAR = True
UMBRAL = {"Halpha": 6.0, "IR": 5.0, "IRVISUV": 5.0, "UV": 4.5, "VIS": 4.0}


USAR_RAYO_X = True


def _uno_y_esp(A):
    esp = A.espectrometros.astype(str).str.split(",")
    return (esp.str.len() == 1) & (A.n_frames.fillna(0) <= 1), esp.str[0].str.strip()


def marcar(A: pd.DataFrame) -> pd.Series:
    if not USAR or A.empty:
        return pd.Series(False, index=A.index)
    uno, e = _uno_y_esp(A)
    return (uno & (A.snr_max.astype(float) < e.map(UMBRAL).fillna(0.0))).astype(bool)


MARGEN_FIN_MS = 3.0


def clasificar(A: pd.DataFrame, P: pd.DataFrame, intervalo=None) -> tuple:
    clase = pd.Series("", index=A.index, dtype=object); det = pd.Series("", index=A.index, dtype=object)
    if not USAR or A.empty:
        return clase, det
    uno, e = _uno_y_esp(A)
    ruido = marcar(A)
    imp = P[P.forma == "impulso"] if (USAR_RAYO_X and P is not None and not P.empty and "forma" in P) else None
    for i in A.index[uno]:
        if imp is not None and isinstance(A.at[i, "traza_rep"], str):
            q = P[(P.traza_id == A.at[i, "traza_rep"]) & (P.tipo != "suma")]
            if len(q):
                t0, t1 = float(q.t_desc_ini_ms.min()), float(q.t_desc_fin_ms.max())
                o = imp[(imp.espectrometro != e[i]) & (imp.t_desc_fin_ms > t0) & (imp.t_desc_ini_ms < t1)]
                if len(o):
                    clase[i] = "rayo X"
                    det[i] = ", ".join(f"{k} ×{n}" for k, n in o.espectrometro.value_counts().items())
                    continue
                s0, s1 = float(q.t_ini_ms.min()), float(q.t_fin_ms.max())
                if intervalo is not None and (s1 < intervalo[0] or s0 > intervalo[1] + MARGEN_FIN_MS):
                    clase[i] = "ruido"; det[i] = "fuera del plasma"
                    continue
        clase[i] = "ruido" if ruido[i] else "línea real"
    return clase, det


FORMAS_DE_LINEA = ("línea", "cabeza", "hombro", "persistente", "saturado")


def rayo_x_previo(C: pd.DataFrame, T: pd.DataFrame, P: pd.DataFrame) -> set:
    if not (USAR and USAR_RAYO_X) or C is None or C.empty or P is None or P.empty or "forma" not in P:
        return set()
    from .resultado import _traza_representativa
    imp = P[P.forma == "impulso"]
    if imp.empty:
        return set()
    esp = C.espectrometros.astype(str).str.split(",")
    uno = (esp.str.len() == 1) & (C.n_frames_max.fillna(0) <= 1)
    out = set()
    for i in C.index[uno]:
        rep = _traza_representativa(C.loc[i], T)
        if not isinstance(rep, str):
            continue
        q = P[(P.traza_id == rep) & (P.tipo != "suma")]
        if q.empty or q.forma.isin(FORMAS_DE_LINEA).any():
            continue
        t0, t1 = float(q.t_desc_ini_ms.min()), float(q.t_desc_fin_ms.max())
        e = esp[i][0].strip()
        if ((imp.espectrometro != e) & (imp.t_desc_fin_ms > t0) & (imp.t_desc_ini_ms < t1)).any():
            out.add(C.at[i, "candidato"])
    return out


def texto(r) -> str:
    e = str(r.espectrometros).split(",")[0].strip()
    c = str(getattr(r, "clase_1frame", "") or ("ruido" if getattr(r, "posible_ruido", False) else ""))
    if c == "rayo X":
        o = " (o ruido del Halpha)" if e == "Halpha" else ""
        return f"probable rayo X{o} (impulsos en {getattr(r, 'impulsos_a_la_vez', '')} en ese instante)"
    if c == "ruido":
        if str(getattr(r, "impulsos_a_la_vez", "")) == "fuera del plasma":
            return "posible ruido del detector (1 frame, fuera del intervalo de plasma)"
        return f"posible ruido del detector ({e}: < {UMBRAL.get(e, 0):g}σ en 1 frame)"
    if c == "línea real":
        return "posible línea real (1 frame)"
    return ""


def luz_fuera_del_plasma(P: pd.DataFrame, intervalo, snr_min: float = 20.0, margen_ms: float = 3.0) -> str:
    if intervalo is None or P is None or P.empty:
        return "Luz fuera del plasma: no se puede revisar (sin intervalo de plasma)."
    t0, t1 = intervalo
    q = P[((P.t_desc_fin_ms < t0) | (P.t_desc_ini_ms > t1 + margen_ms)) & (P.tipo != "suma")
          & (P.forma != "impulso") & (P.snr >= snr_min)]
    if q.empty:
        return f"Luz fuera del plasma: no (ninguna línea ≥ {snr_min:g}σ antes del plasma ni > {margen_ms:g} ms después)."
    top = q.sort_values("snr", ascending=False).drop_duplicates(subset=["espectrometro"]).head(5)
    return ("LUZ FUERA DEL PLASMA: sí — " + f"{len(q)} picos ≥ {snr_min:g}σ fuera del intervalo de plasma "
            + f"({t0:.1f}–{t1:.1f} ms), p. ej. " + "; ".join(f"{r.espectrometro} {r.nm:.1f} nm ({r.snr:.0f}σ, "
            f"{r.t_desc_centro_ms:.1f} ms)" for r in top.itertuples())
            + ". ¿Lámpara encendida o gas que sigue brillando? Ahí los frames «sin plasma» no sirven para medir ruido.")
