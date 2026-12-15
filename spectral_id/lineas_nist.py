from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

ROMAN = {1: "I", 2: "II", 3: "III", 4: "IV", 5: "V", 6: "VI"}
KURUCZ_IONS = {"2400": "Cr I", "2401": "Cr II", "2500": "Mn I", "2801": "Ni II", "4200": "Mo I",
               "4201": "Mo II", "1801": "Ar II", "2600": "Fe I"}
KURUCZ_GFALL = "http://kurucz.harvard.edu/linelists/gfall/gf{c}.all"
KURUCZ_CALC = "http://kurucz.harvard.edu/atoms/{c}/gf{c}.pos"
CALC_REFS = {"K88", "K94", "K16", "K11", "KP", "K75", "K"}
NIST_ACC_DEX = {"AAA": 0.01, "AA": 0.01, "A+": 0.01, "A": 0.013, "B+": 0.03, "B": 0.04,
                "C+": 0.07, "C": 0.1, "D+": 0.15, "D": 0.2, "E": 0.3}
CM1_TO_EV = 1.0 / 8065.544


def _clean(v):
    if not isinstance(v, str):
        return v
    m = re.fullmatch(r'="(.*)"', v)
    return (m.group(1) if m else v).strip()


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.fillna("").astype(str).str.replace(r"[^\d.eE+-]", "", regex=True), errors="coerce")


def read_nist_csv(path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str)
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    for c in df.columns:
        df[c] = df[c].map(_clean)
    out = pd.DataFrame({
        "ion": df.element.str.strip() + " " + _num(df.sp_num).astype(int).map(ROMAN),
        "elemento": df.element.str.strip(),
        "wl_obs": _num(df["obs_wl_air(nm)"]), "unc_obs": _num(df["unc_obs_wl"]),
        "wl_ritz": _num(df["ritz_wl_air(nm)"]), "unc_ritz": _num(df["unc_ritz_wl"]),
        "intens_nist": _num(df["intens"]), "A_nist": _num(df["Aki(s^-1)"]), "acc_nist": df["Acc"].fillna(""),
        "Ei_cm": _num(df["Ei(cm-1)"]), "Ek_cm": _num(df["Ek(cm-1)"]),
        "conf_i": df.conf_i, "term_i": df.term_i, "J_i": df.J_i,
        "conf_k": df.conf_k, "term_k": df.term_k, "J_k": df.J_k,
        "g_i": _num(df.g_i), "g_k": _num(df.g_k), "tipo": df.Type.fillna(""),
    })
    use_ritz = out.wl_obs.isna() | (out.unc_ritz.notna() & out.unc_obs.notna() & (out.unc_ritz < out.unc_obs))
    out["wl"] = np.where(use_ritz & out.wl_ritz.notna(), out.wl_ritz, out.wl_obs)
    out["wl_fuente"] = np.where(use_ritz & out.wl_ritz.notna(), "Ritz", "observada")
    return out.dropna(subset=["wl"]).reset_index(drop=True)


def read_kurucz(path) -> pd.DataFrame:
    rows = []
    for L in open(path, errors="replace"):
        if len(L) < 100:
            continue
        try:
            rows.append((float(L[0:11]), float(L[11:18]), float(L[24:36]), float(L[36:41]),
                         float(L[52:64]), float(L[64:69]), L[98:102].strip()))
        except ValueError:
            continue
    d = pd.DataFrame(rows, columns=["wl", "loggf", "E1", "J1", "E2", "J2", "ref"])
    up = np.abs(d.E2) >= np.abs(d.E1)
    d["Elow"] = np.where(up, np.abs(d.E1), np.abs(d.E2))
    d["Eup"] = np.where(up, np.abs(d.E2), np.abs(d.E1))
    d["gup"] = 2 * np.where(up, d.J2, d.J1) + 1
    d["A"] = 6.6702e15 * 10 ** d.loggf / (d.gup * (d.wl * 10) ** 2)
    return d.sort_values("wl").reset_index(drop=True)


def download_kurucz(folder, progress=print):
    import requests
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for c in KURUCZ_IONS:
        for url, name in ((KURUCZ_GFALL.format(c=c), f"gf{c}.all"), (KURUCZ_CALC.format(c=c), f"calc{c}.pos")):
            p = folder / name
            if p.exists() and p.stat().st_size > 1000:
                continue
            progress(f"Descargando {url}")
            r = requests.get(url, timeout=300)
            if r.status_code == 200:
                p.write_bytes(r.content)


def _match(n: pd.DataFrame, k: pd.DataFrame, tol_nm=0.004, tol_cm=5.0):
    kw = k.wl.values
    idx = np.full(len(n), -1)
    for i, r in enumerate(n.itertuples()):
        i0, i1 = np.searchsorted(kw, r.wl - tol_nm), np.searchsorted(kw, r.wl + tol_nm)
        best = None
        for j in range(i0, i1):
            if np.isfinite(r.Ek_cm) and np.isfinite(r.Ei_cm):
                e = abs(k.Eup.iat[j] - r.Ek_cm) + abs(k.Elow.iat[j] - r.Ei_cm)
            else:
                e = abs(k.wl.iat[j] - r.wl) * 1e3
            if best is None or e < best[0]:
                best = (e, j)
        if best is not None and best[0] < tol_cm:
            idx[i] = best[1]
    return idx


def build_db(nist_path, kurucz_dir: Optional[Path] = None, wl_min=240.0, wl_max=1100.0) -> pd.DataFrame:
    paths = [nist_path] if isinstance(nist_path, (str, Path)) else list(nist_path)
    db = pd.concat([read_nist_csv(p) for p in paths], ignore_index=True)
    db = db[db.wl.between(wl_min, wl_max)].reset_index(drop=True)
    db["A"] = db.A_nist
    db["A_fuente"] = np.where(db.A_nist.notna(), "NIST " + db.acc_nist, "")
    db["A_sigma_dex"] = db.acc_nist.map(NIST_ACC_DEX).where(db.A_nist.notna())
    db["A_marca"] = ""
    if kurucz_dir and Path(kurucz_dir).exists():
        for c, ion in KURUCZ_IONS.items():
            sel = db.index[(db.ion == ion)]
            if not len(sel):
                continue
            n = db.loc[sel]
            for fname, kind in ((f"gf{c}.all", "gfall"), (f"calc{c}.pos", "calc")):
                p = Path(kurucz_dir) / fname
                if not p.exists():
                    continue
                k = read_kurucz(p)
                k = k[k.wl.between(wl_min - 1, wl_max + 1)].reset_index(drop=True)
                idx = _match(n, k)
                for row_i, j in zip(sel, idx, strict=True):
                    if j < 0 or pd.notna(db.at[row_i, "A"]) and db.at[row_i, "A_fuente"].startswith(("NIST", "Kurucz lab")):
                        continue
                    ref = k.ref.iat[j]
                    if kind == "gfall":
                        if ref in ("GUES",):
                            src, sig, marca = f"Kurucz {ref} (estimado)", 0.40, "valor estimado"
                        elif ref.startswith("CB"):
                            src, sig, marca = f"Kurucz {ref} (arco antiguo)", 0.30, "fuente antigua"
                        elif ref in CALC_REFS or re.fullmatch(r"K\d\d", ref or ""):
                            src, sig, marca = f"Kurucz cálculo antiguo ({ref})", 0.30, ""
                        else:
                            src, sig, marca = f"Kurucz lab ({ref})", 0.10, ""
                    else:
                        src, sig, marca = "Kurucz cálculo 2016", 0.25, ""
                    cur = db.at[row_i, "A_sigma_dex"]
                    if pd.isna(db.at[row_i, "A"]) or (pd.notna(cur) and sig < cur):
                        db.at[row_i, "A"] = k.A.iat[j]
                        db.at[row_i, "A_fuente"] = src
                        db.at[row_i, "A_sigma_dex"] = sig
                        db.at[row_i, "A_marca"] = marca
    db["gA"] = db.g_k * db.A
    db["Ek_eV"] = db.Ek_cm * CM1_TO_EV
    db["Ei_eV"] = db.Ei_cm * CM1_TO_EV
    db["prohibida"] = db.tipo.isin(["E2", "M1", "M1+E2", "M2", "E3"])
    return db


def coverage_table(db: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for ion, g in db[~db.prohibida].groupby("ion"):
        top = g.dropna(subset=["intens_nist"]).sort_values("intens_nist", ascending=False).head(20)
        rows.append(dict(ion=ion, lineas=len(g), con_A=g.A.notna().mean(), A_de_NIST=g.A_fuente.str.startswith("NIST").mean(),
                         A_de_Kurucz=g.A_fuente.str.startswith("Kurucz").mean(),
                         top20_con_A=top.A.notna().mean() if len(top) else np.nan,
                         fuentes=", ".join(f"{k} ({v})" for k, v in g.A_fuente.replace("", "sin A").str.replace(r"NIST .*", "NIST", regex=True)
                                           .value_counts().head(4).items())))
    return pd.DataFrame(rows)


BANDAS = pd.DataFrame([
    ("N₂ 2.º positivo (1,0)", 315.9, "violeta"), ("N₂ 2.º positivo (0,0)", 337.1, "violeta"),
    ("N₂ 2.º positivo (1,2)", 353.7, "violeta"), ("N₂ 2.º positivo (0,1)", 357.7, "violeta"),
    ("N₂ 2.º positivo (2,4)", 371.0, "violeta"), ("N₂ 2.º positivo (1,3)", 375.5, "violeta"),
    ("N₂ 2.º positivo (0,2)", 380.5, "violeta"), ("N₂ 2.º positivo (2,5)", 394.3, "violeta"),
    ("N₂ 2.º positivo (1,4)", 399.8, "violeta"), ("N₂ 2.º positivo (0,3)", 405.9, "violeta"),
    ("N₂⁺ 1.º negativo (1,0)", 358.2, "violeta"), ("N₂⁺ 1.º negativo (0,0)", 391.4, "violeta"),
    ("N₂⁺ 1.º negativo (0,1)", 427.8, "violeta"), ("N₂⁺ 1.º negativo (0,2)", 470.9, "violeta"),
    ("CN violeta (1,0)", 359.0, "violeta"), ("CN violeta (0,0)", 388.3, "violeta"), ("CN violeta (0,1)", 421.6, "violeta"),
    ("CH A–X (0,0)", 431.4, "—"), ("CH B–X (0,0)", 388.9, "—"),
    ("C₂ Swan (2,0)", 438.3, "violeta"), ("C₂ Swan (1,0)", 473.7, "violeta"), ("C₂ Swan (0,0)", 516.5, "violeta"),
    ("C₂ Swan (0,1)", 563.6, "violeta"),
    ("OH A–X (0,0)", 306.4, "rojo"), ("NH A–X (0,0)", 336.0, "—"),
], columns=["sistema", "cabeza_nm", "sombreado"])
ZONAS_BANDA = pd.DataFrame([
    ("H₂ Fulcher-α (d–a)", 590.0, 650.0),
    ("N₂ 1.º positivo (secuencias Δv=2–4)", 570.0, 690.0),
    ("N₂ 1.º positivo (secuencia Δv=1)", 740.0, 790.0),
    ("N₂ 1.º positivo (secuencia Δv=0)", 850.0, 1050.0),
], columns=["sistema", "desde_nm", "hasta_nm"])


def _cabeza_principal(sistema: str):
    m = re.search(r"\((\d+),(\d+)\)", sistema)
    if not m or int(m.group(1)) == 0:
        return None
    nombre = sistema[:m.start()] + f"(0,{int(m.group(2)) - int(m.group(1))})"
    q = BANDAS[BANDAS.sistema == nombre]
    return (nombre, float(q.cabeza_nm.iloc[0])) if len(q) else None


def band_flags(lam: float, ancho_nm: float = 2.0, hay_cerca=None) -> str:
    out = []
    for r in BANDAS.itertuples():
        cp = _cabeza_principal(r.sistema) if hay_cerca is not None else None
        if cp is not None and not hay_cerca(cp[1]):
            continue
        d = lam - r.cabeza_nm
        lado = (-ancho_nm * 2 <= d <= 0.5) if r.sombreado == "violeta" else (-0.5 <= d <= ancho_nm * 2) if r.sombreado == "rojo" else abs(d) <= ancho_nm
        if lado:
            out.append(f"{r.sistema} (cabeza {r.cabeza_nm})")
    for r in ZONAS_BANDA.itertuples():
        if r.desde_nm <= lam <= r.hasta_nm:
            out.append(f"zona {r.sistema}")
    return "; ".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Construye la base de líneas NIST + Kurucz.")
    ap.add_argument("--nist", required=True, nargs="+", help="uno o más CSV de NIST ASD (Lines, formato CSV)")
    ap.add_argument("--kurucz", default="kurucz")
    ap.add_argument("--descargar", action="store_true", help="bajar los archivos de Kurucz que falten")
    ap.add_argument("--out", default="lineas_db.csv")
    a = ap.parse_args()
    if a.descargar:
        download_kurucz(a.kurucz)
    db = build_db(a.nist, a.kurucz)
    db.to_csv(a.out, index=False)
    pd.set_option("display.width", 220)
    print(coverage_table(db).round(2).to_string(index=False))
    print(f"\n{len(db)} líneas → {a.out}")
