from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from . import rutas
from .parametros import ANCHO_EXTRA

GRID = np.round(np.arange(-8, 8.0001, 0.1), 2)
E_EXTRA = np.r_[0, 0.1, np.arange(0.2, 6.01, 0.2)]
X = np.arange(-10, 11, dtype=float)


def _momento(x, v):
    w = np.clip(v, 0, None); c = np.sum(x * w) / w.sum()
    return 2.3548 * np.sqrt(max(np.sum((x - c) ** 2 * w) / w.sum() - 1 / 12, 1e-6))


@lru_cache(maxsize=1)
def _tablas():
    C = pd.read_csv(rutas.ANCHO_MOMENTO_CSV); F = pd.read_csv(rutas.FORMA_PLASMA_CSV); P = pd.read_csv(rutas.PERFIL_CSV)
    return C, F, P


def disponible(esp: str) -> bool:
    if not ANCHO_EXTRA.get("usar") or esp not in ANCHO_EXTRA.get("esps", ()):
        return False
    try:
        return (_tablas()[0].espectrometro == esp).any()
    except Exception:
        return False


def ancho_instrumento(esp, px) -> tuple:
    C = _tablas()[0]; c = C[C.espectrometro == esp].sort_values("px")
    return float(np.interp(px, c.px, c.ancho_momento_px)), bool(np.interp(px, c.px, c.extrapolado.astype(float)) > 0.5)


def forma_base(esp, px):
    _, F, P = _tablas()
    f = F[F.espectrometro == esp]
    if len(f):
        L = sorted(((float(g.px.iloc[0]), g.sort_values("offset_px").valor.to_numpy(float)) for _, g in f.groupby("lam")), key=lambda t: t[0])
        if L[0][0] <= px <= L[-1][0] and len(L) >= 2:
            izq = [t for t in L if t[0] <= px][-1]; der = [t for t in L if t[0] > px] or [izq]; der = der[0]
            w = 0.0 if der[0] == izq[0] else (px - izq[0]) / (der[0] - izq[0])
            return GRID, (1 - w) * izq[1] + w * der[1], "plasma"
    t = P[P.espectrometro == esp]; pc = t.px_centro.unique(); c = pc[np.argmin(np.abs(pc - px))]
    g = t[t.px_centro == c].sort_values("offset_px")
    return g.offset_px.to_numpy(float), g.valor.to_numpy(float), "lámpara"


@lru_cache(maxsize=4096)
def _banco(esp, px):
    W, ext = ancho_instrumento(esp, px); o, v, fuente = forma_base(esp, px)
    m = np.abs(o) <= 4; s = W / _momento(o[m], v[m])
    E0 = np.interp(GRID / s, o, v, left=0, right=0); E0 = E0 / E0.sum()
    B = [E0]
    for e in E_EXTRA[1:]:
        k = np.exp(-0.5 * (np.arange(-60, 61) * 0.1 / (e / 2.3548)) ** 2); B.append(np.convolve(E0, k / k.sum(), mode="same"))
    return W, ext, fuente, B


def medir(y, px, ruido, esp, vecinas=()) -> dict:
    px = int(px)
    if px < 10 or px > len(y) - 11:
        return dict(ok=False)
    t = np.asarray(y[px - 10:px + 11], float)
    W, ext, fuente, B = _banco(esp, px)
    h = max(3, int(round(1.5 * W)))
    m = np.abs(X) <= h; x = X[m]
    base = float(np.median(np.r_[t[m][:2], t[m][-2:]])); alto = float(t[np.abs(X) <= 1].max() - base)
    if alto <= 0 or ruido <= 0:
        return dict(ok=False)
    yy = (t[m] - base) / alto; ru = ruido / alto; snr = alto / ruido
    off = [float(v) - px for v in vecinas if 1.0 <= abs(float(v) - px) <= h + 1]
    nv = len(off); E0 = B[0]
    chis = []; c0 = 0.0
    for Eb in B:
        def f(q, Eb=Eb):
            mod = q[0] * np.interp(x - q[1], GRID, Eb, left=0, right=0) + q[2] + q[3] * x
            for j in range(nv):
                mod = mod + q[4 + 2 * j] * np.interp(x - q[5 + 2 * j], GRID, E0, left=0, right=0)
            return (mod - yy) / ru
        q0 = [1.0 / max(Eb.max(), 1e-9), c0, 0, 0] + sum(([0.3 / max(E0.max(), 1e-9), o] for o in off), [])
        lo = [0, -1.5, -np.inf, -np.inf] + sum(([0, o - 0.7] for o in off), [])
        hi = [np.inf, 1.5, np.inf, np.inf] + sum(([np.inf, o + 0.7] for o in off), [])
        r = least_squares(f, q0, bounds=(lo, hi))
        chis.append(float(np.sum(r.fun ** 2))); c0 = r.x[1]
    chis = np.array(chis); k = int(np.argmin(chis)); dof = max(int(m.sum()) - 5 - 2 * nv, 1)
    infl = 1 + (ANCHO_EXTRA["k_modelo"] * snr) ** 2
    d = (chis - chis[k]) / infl; dentro = E_EXTRA[d <= 1]
    err = (dentro.max() - dentro.min()) / 2 if len(dentro) > 1 else 0.05
    sig = bool(d[0] > ANCHO_EXTRA["dchi"])
    return dict(ok=True, e=float(E_EXTRA[k]), err=float(err), W=W, W_extrapolado=ext, forma=fuente, snr=float(snr),
                significativo=sig, mas_alla=bool(sig and E_EXTRA[k] > ANCHO_EXTRA["frac_inst"] * W),
                n_vecinas=nv, chi_gl=float(chis[k] / dof), forma_no_calza=bool(fuente == "plasma" and chis[k] / dof > 3 * infl))


_CACHE: dict = {}
_DUENO: dict = {}


def medir_en_res(res, esp, lam) -> dict:
    i = id(res)
    if _DUENO.get(i) is not res:
        for k_ in [k_ for k_ in _CACHE if k_[0] == i]:
            _CACHE.pop(k_, None)
        _DUENO[i] = res
        if len(_DUENO) > 8:
            viejo = next(iter(_DUENO)); _DUENO.pop(viejo)
            for k_ in [k_ for k_ in _CACHE if k_[0] == viejo]:
                _CACHE.pop(k_, None)
    k = (i, id(getattr(res, "data", None)), esp, round(float(lam), 3))
    if k not in _CACHE:
        _CACHE[k] = _medir_en_res(res, esp, lam)
    return _CACHE[k]


def _medir_en_res(res, esp, lam) -> dict:
    from . import composicion as co, deteccion
    wl, y, sat = co.espectro(res, esp)
    wl = np.asarray(wl, float); i0 = int(np.argmin(np.abs(wl - lam)))
    P0 = deteccion.DetParams(); rb = y - deteccion.baseline(y, P0)
    if i0 < 12 or i0 > len(y) - 13:
        return dict(ok=False)
    i = i0 - 2 + int(np.argmax(rb[i0 - 2:i0 + 3]))
    if sat[max(i - 3, 0):i + 4].any():
        return dict(ok=False, saturado=True)
    sig = float(deteccion.local_sigma(rb, P0.baseline_window_px)[i])
    vec = []
    A = getattr(res, "asignaciones", None)
    if A is not None and "lam_obs" in A:
        px_de = lambda l: float(np.interp(l, wl, np.arange(len(wl), dtype=float))) if wl[0] < wl[-1] else float(np.interp(l, wl[::-1], np.arange(len(wl), dtype=float)[::-1]))
        for l in A.lam_obs.dropna().astype(float):
            if abs(l - lam) > 0.01 and abs(px_de(l) - i) <= 12:
                vec.append(px_de(l))
    return medir(y, i, sig, esp, vec)


def impulso_o_linea(r, px, sig, esp) -> dict:
    px = int(px)
    if px < 5 or px > len(r) - 6 or sig <= 0:
        return dict(ok=False)
    x = np.arange(-4, 5, dtype=float); y = np.asarray(r[px - 4:px + 5], float)
    alto = float(y[4])
    if alto <= 0:
        return dict(ok=False)
    yy = y / alto; ru = sig / alto; snr = alto / sig
    E0 = _banco(esp, px)[3][0]
    fl = lambda q: (q[0] * np.interp(x - q[1], GRID, E0, left=0, right=0) + q[2] + q[3] * x - yy) / ru
    rl = least_squares(fl, [1.0 / max(E0.max(), 1e-9), 0.0, 0, 0], bounds=([0, -0.7, -np.inf, -np.inf], [np.inf, 0.7, np.inf, np.inf]))
    lado = 1 if y[5] >= y[3] else -1
    d0 = (x == 0).astype(float); d1 = (x == lado).astype(float)
    fi = lambda q: (q[0] * d0 + q[1] * d1 + q[2] + q[3] * x - yy) / ru
    ri = least_squares(fi, [1.0, 0.1, 0, 0], bounds=([0, 0, -np.inf, -np.inf], [np.inf, np.inf, np.inf, np.inf]))
    cl, ci = float(np.sum(rl.fun ** 2)), float(np.sum(ri.fun ** 2))
    infl = 1 + (ANCHO_EXTRA["k_modelo"] * snr) ** 2; d = (cl - ci) / infl
    dec = "impulso" if d > ANCHO_EXTRA["dchi"] else ("línea" if d < -ANCHO_EXTRA["dchi"] else "ambiguo")
    return dict(ok=True, decision=dec, dchi=float(d), chi_linea=cl, chi_impulso=ci, snr=float(snr))
