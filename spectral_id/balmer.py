from __future__ import annotations

import numpy as np
import pandas as pd

HBETA = 486.135
HGAMMA, O_II_434 = 434.047, 434.834
BALMER_BAJO_RUIDO = (410.174, 397.007, 388.905)
BALMER = dict(
    razon_hgamma=(0.03, 0.10),
    razon_hdelta_max=0.025,
    z_min=3.0, frames_min=2,
    hbeta_min_cuentas=150.0,
)
DEC = ("asignada", "probable")


def _hbeta_decidida(A_) -> bool:
    if A_.empty:
        return False
    m = A_.mejor.astype(str).str.startswith("H I 486.1") & A_.estado.astype(str).str.startswith(DEC)
    return bool(m.any())


def _irvisuv(ctx):
    d = ctx.data.get("IRVISUV")
    if d is None or d.spectra is None or d.wl is None:
        return None, None
    return np.asarray(d.wl, float) - (ctx.b("IRVISUV") or 0.0), np.asarray(d.spectra, float)


def _perfil_hbeta(wl, y):
    m0 = (wl > 482) & (wl < 490)
    fondo = np.median(y[(wl > 478) & (wl < 494) & ~m0])
    T = y[m0] - fondo
    return wl[m0], T / T.max() if T.max() > 0 else T, float(T.max())


def _ajuste_dos(wl, y, Tw, T, c1, c2, a, b):
    m = (wl > a) & (wl < b)
    x, z = wl[m], y[m]
    f = lambda c: np.interp(x - c + HBETA, Tw, T, left=0, right=0)
    X = np.c_[f(c1), f(c2), np.ones_like(x)]
    co, *_ = np.linalg.lstsq(X, z, rcond=None)
    r = z - X @ co
    s = np.sqrt(np.sum(r ** 2) / max(1, len(z) - 3) * np.diag(np.linalg.pinv(X.T @ X)))
    return co[0], s[0], co[1], s[1]


def _ruido(wl, y, a, b):
    m = (wl > a) & (wl < b)
    return float(np.std(np.diff(y[m])) / np.sqrt(2)) if m.sum() > 5 else np.nan


def no_es_hdelta(A_, H_, S_, ctx):
    if A_.empty or H_.empty or not _hbeta_decidida(A_):
        return
    wl, S = _irvisuv(ctx)
    if wl is None:
        return
    hb = np.array([_perfil_hbeta(wl, S[k])[2] for k in range(S.shape[0])])
    for lab in BALMER_BAJO_RUIDO:
        ruido = np.array([_ruido(wl, S[k], lab - 8, lab + 8) for k in range(S.shape[0])])
        visible = np.nanmax(BALMER["razon_hdelta_max"] * hb / ruido)
        if not np.isfinite(visible) or visible >= 3:
            continue
        mh = (H_.ion == "H I") & ((H_.wl_lab - lab).abs() < 0.01) & (H_.estado != "descartada")
        solo_irv = H_.candidato.map(A_.set_index("candidato").espectrometros.astype(str)) == "IRVISUV"
        mh &= solo_irv
        if not mh.any():
            continue
        motivo = (f"no es H I {lab:.3f}: con la Hβ de este shot quedaría a SNR ≤ {visible:.1f} en el IRVISUV "
                  f"(Hδ/Hβ ≤ {BALMER['razon_hdelta_max']}, A65)")
        H_.loc[mh, "estado"] = "descartada"
        if "motivo_balmer" not in H_:
            H_["motivo_balmer"] = ""
        H_.loc[mh, "motivo_balmer"] = motivo
        for c in H_.loc[mh, "candidato"].unique():
            i = A_.index[A_.candidato == c][0]
            if str(A_.at[i, "mejor"]).startswith(f"H I {lab:.3f}"[:9]):
                viv = H_[(H_.candidato == c) & (H_.estado != "descartada")].sort_values("puntaje")
                A_.at[i, "mejor"] = (f"{viv.iloc[0].ion} {viv.iloc[0].wl_lab:.3f}" if len(viv) else "")
                A_.at[i, "estado"] = f"compatible ({motivo})"


def mezcla_hgamma(A_, H_, S_, ctx):
    if A_.empty or not _hbeta_decidida(A_):
        return H_
    wl, S = _irvisuv(ctx)
    if wl is None:
        return H_
    c = A_[A_.espectrometros.astype(str).str.contains("IRVISUV") & A_.lam_obs.between(HGAMMA - 0.2, O_II_434 + 0.4)]
    if c.empty:
        return H_
    i = (c.lam_obs - (HGAMMA + O_II_434) / 2).abs().idxmin()
    if str(A_.at[i, "mejor"]).startswith("H I 434.0") and str(A_.at[i, "estado"]).startswith(DEC):
        return H_
    filas = []
    for k in range(S.shape[0]):
        Tw, T, hb = _perfil_hbeta(wl, S[k])
        if hb < BALMER["hbeta_min_cuentas"]:
            continue
        g, sg, o, so = _ajuste_dos(wl, S[k], Tw, T, HGAMMA, O_II_434, 431.5, 437.5)
        filas.append((k, hb, g, sg, o, so))
    if not filas:
        return H_
    F = pd.DataFrame(filas, columns=["frame", "hb", "g", "sg", "o", "so"])
    F["z"], F["zo"], F["razon"] = F.g / F.sg, F.o / F.so, F.g / F.hb
    claros = F[F.z >= BALMER["z_min"]]
    a, b = BALMER["razon_hgamma"]
    if len(claros) < BALMER["frames_min"] or not (a <= claros.razon.median() <= b):
        return H_
    z, zo, rz = float(F.z.max()), float(F.zo.max()), float(claros.razon.median())
    otro = f" + O II {O_II_434:.3f} ({zo:.0f}σ)" if zo >= BALMER["z_min"] else ""
    A_.at[i, "mejor"] = f"H I {HGAMMA:.3f}"
    A_.at[i, "estado"] = (f"probable (mezcla separada con el perfil de Hβ: Hγ {z:.0f}σ, Hγ/Hβ = {rz:.3f}{otro})")
    A_.at[i, "nivel"] = "línea"
    A_.at[i, "identificacion"] = f"H I {HGAMMA:.3f}" + (f" (mezcla con O II {O_II_434:.3f})" if otro else " (mezcla)")
    A_.at[i, "iones_posibles"] = "H I" + ("; O II" if otro else "")
    if "fiabilidad" in A_:
        A_.at[i, "fiabilidad"] = ""
        A_.at[i, "motivo_fiabilidad"] = ""
    if "mezcla" not in A_:
        A_["mezcla"] = ""
    A_.at[i, "mezcla"] = (f"Hγ {HGAMMA:.3f}: {z:.1f}σ, Hγ/Hβ {rz:.3f} en {len(claros)} frames"
                          + (f"; O II {O_II_434:.3f}: {zo:.1f}σ" if otro else ""))
    cand = A_.at[i, "candidato"]
    base = H_[H_.candidato == cand]
    fila = (base.iloc[0].copy() if len(base) else pd.Series(index=H_.columns, dtype=object))
    for col in fila.index:
        if col not in ("candidato",):
            fila[col] = np.nan
    fila.update(dict(candidato=cand, ion="H I", wl_lab=HGAMMA, multiplete="H I|n=2|n=5 (Hγ)", n_componentes=1,
                     wl_fuente="observada", delta_nm=float(A_.at[i, "lam_obs"]) - HGAMMA, estado="respaldada",
                     transicion="n=2 → n=5 (Hγ)", prueba_plausibilidad="pasa",
                     prueba_hermanas="mezcla separada con Hβ (balmer.py)", puntaje=-99.0, puntaje_shot=-99.0))
    try:
        nv, ref, _ = ctx.nivel_golem("H I", HGAMMA, "IRVISUV")
        fila["nivel_golem"], fila["linea_golem"] = nv, ref
    except Exception:
        pass
    H_ = pd.concat([H_, fila.to_frame().T], ignore_index=True)
    return H_
