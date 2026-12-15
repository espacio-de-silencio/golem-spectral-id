import pandas as pd

USAR = True
ALAS_NM = 3.0
LINEAS_ENORMES = (656.28, 587.56, 667.82, 706.52)
AVISO_CAL = ("ION CALIENTE: decidido en la segunda pasada, con líneas de O IV / O V / N IV / N V de NIST que el catálogo "
             "principal no trae (A98)")
AVISO = ("g·A CALCULADO: decidida en la segunda pasada, con g·A de Kurucz (cálculo, ± 0.3 dex) para líneas que NIST "
         "no trae; la primera pasada (solo g·A de NIST) no podía decidirla (A95)")


SOLO_OBSERVADAS = True
CALIENTE_LAM, CALIENTE_TOL, CALIENTE_FRAMES = 650.024, 0.08, 2
USAR_CALIENTES = True


HERMANAS = True
HERMANA_TOL, HERMANA_FRAMES = 0.08, 2


def _multiplete(c: pd.DataFrame) -> pd.Series:
    q = lambda s: s.astype(str).str.replace(r"<[^>]*>", "", regex=True)
    return c.ion + "|" + q(c.conf_i) + "|" + c.term_i.astype(str) + "|" + q(c.conf_k) + "|" + c.term_k.astype(str)


def _familia(d: pd.DataFrame) -> pd.Series:
    import re
    lim = lambda x: re.sub(r"<[^>]*>", "", str(x))
    return (d.ion + "|" + d.conf_i.map(lim) + " " + d.term_i.astype(str) + "|" + d.conf_k.map(lim) + " "
            + d.term_k.astype(str))


_CAL = {}


def _calientes(p=None) -> pd.DataFrame:
    if "t" not in _CAL:
        if p is None:
            from .rutas import TABLAS
            p = TABLAS / "lineas" / "iones_calientes_nist.csv"
        c = pd.read_csv(p)
        c["familia"] = _familia(c)
        _CAL["t"] = c
    return _CAL["t"]


def _linea_caliente(mejor: str):
    try:
        ion, w = " ".join(str(mejor).split()[:2]), float(str(mejor).split()[2].rstrip("*"))
    except (IndexError, ValueError):
        return True, ""
    c = _calientes()
    r = c[(c.ion == ion) & ((c.wl - w).abs() < 0.0015)]
    if r.empty:
        return True, ""
    return bool(r.wl_obs.notna().iloc[0]), str(r.familia.iloc[0])


def _con_calientes(db: pd.DataFrame, TABLAS, A1: pd.DataFrame | None = None) -> pd.DataFrame:
    p = TABLAS / "lineas" / "iones_calientes_nist.csv"
    if not USAR_CALIENTES or not p.exists():
        return db
    if A1 is not None and not shot_caliente(A1):
        return db
    c = _calientes(p)
    c = c[~c.ion.isin(db.ion.unique())]
    if SOLO_OBSERVADAS:
        obs = c.wl_obs.notna()
        keep = obs
        if HERMANAS and A1 is not None and not A1.empty:
            vistos = A1[A1.n_frames.fillna(0) >= HERMANA_FRAMES].lam_obs.to_numpy()
            visto = c.wl.map(lambda w: bool(len(vistos)) and float(abs(vistos - w).min()) <= HERMANA_TOL)
            mult = _multiplete(c)
            con_hermana = set(mult[obs & visto])
            keep = obs | mult.isin(con_hermana)
        c = c[keep]
    return pd.concat([db, c[db.columns]], ignore_index=True) if len(c) else db


def catalogo_completado(db: pd.DataFrame, A1: pd.DataFrame | None = None):
    from .rutas import TABLAS
    p = TABLAS / "lineas" / "gA_calculado_ligeros.csv"
    if not USAR or not p.exists():
        return None
    db = _con_calientes(db, TABLAS, A1)
    o = pd.read_csv(p)
    k = lambda d: d.ion.astype(str) + "|" + d.wl.round(5).astype(str) + "|" + d.Ek_cm.round(2).astype(str)
    m = dict(zip(k(o), o.index))
    clave = k(db)
    idx = clave.map(m)
    sel = idx.notna() & db.gA.isna()
    if not sel.any() and not USAR_CALIENTES:
        return None
    db2 = db.copy()
    j = idx[sel].astype(int).values
    for c in ("A", "A_fuente", "A_sigma_dex", "A_marca", "gA"):
        db2.loc[sel, c] = o[c].values[j]
    return db2


def shot_caliente(A1: pd.DataFrame) -> bool:
    if A1.empty or "lam_obs" not in A1:
        return False
    m = ((A1.lam_obs - CALIENTE_LAM).abs() <= CALIENTE_TOL) & (A1.n_frames.fillna(0) >= CALIENTE_FRAMES)
    return bool(m.any())


def combinar(AS1: dict, AS2: dict) -> tuple:
    A1, A2 = AS1["asignaciones"], AS2["asignaciones"]
    if A1.empty or A2.empty:
        return AS1, []
    n1 = A1.set_index("candidato").nivel
    n2 = A2.set_index("candidato").nivel
    lam = A2.set_index("candidato").lam_obs
    en_ala = lambda c: any(abs(float(lam[c]) - L) <= ALAS_NM for L in LINEAS_ENORMES)
    toma = [c for c in n2.index if n2[c] == "línea" and n1.get(c, "") != "línea" and not en_ala(c)]
    from .identificacion import IONES_CALIENTES
    RANGO = {"sin identificar": 0, "grupo": 1, "ion": 2, "línea": 3}
    m2 = A2.set_index("candidato").mejor.astype(str).str.split().str[:2].str.join(" ")
    nf2 = A2.set_index("candidato").n_frames.fillna(0)
    caliente = shot_caliente(A1)
    toma = [c for c in toma if caliente or m2.get(c, "") not in IONES_CALIENTES]
    toma += [c for c in n2.index if caliente and c not in toma and m2.get(c, "") in IONES_CALIENTES and not en_ala(c)
             and nf2.get(c, 0) >= 2
             and RANGO.get(n2[c], -1) > RANGO.get(n1.get(c, ""), -1)]
    mej = A2.set_index("candidato").mejor.astype(str)
    info = {c: _linea_caliente(mej[c]) for c in toma if m2.get(c, "") in IONES_CALIENTES}
    fam_obs = {f for o, f in info.values() if o and f}
    toma = [c for c in toma if c not in info or info[c][0] or info[c][1] in fam_obs]
    if not toma:
        return AS1, []
    out = dict(AS1)
    r2 = A2[A2.candidato.isin(toma)].copy()
    cal = r2.mejor.astype(str).str.split().str[:2].str.join(" ").isin(IONES_CALIENTES)
    r2["avisos"] = [((a + " · ") if a else "") + (AVISO_CAL if k else AVISO)
                    for a, k in zip(r2.avisos.fillna("").astype(str), cal)]
    A = pd.concat([A1[~A1.candidato.isin(toma)], r2], ignore_index=True)
    out["asignaciones"] = A.set_index("candidato").loc[A1.candidato].reset_index()
    for k in ("hipotesis", "hermanas"):
        d1, d2 = AS1.get(k), AS2.get(k)
        if isinstance(d1, pd.DataFrame) and isinstance(d2, pd.DataFrame) and "candidato" in d1 and "candidato" in d2:
            out[k] = pd.concat([d1[~d1.candidato.isin(toma)], d2[d2.candidato.isin(toma)]], ignore_index=True)
    out["asignaciones"].attrs = dict(A1.attrs)
    return out, toma
