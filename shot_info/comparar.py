from __future__ import annotations

import numpy as np
import pandas as pd

GAS_PUC_A_GOLEM = {"H2": "H", "He": "He", "D2": "D", "No": None}


def _num(x):
    try:
        x = float(x)
        return x if np.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def _cmp(nombre, puc, golem, tol_rel=0.03, tol_abs=0.0, unidad="", nota=""):
    a, b = _num(puc), _num(golem)
    if a is None or b is None:
        est = "·"
    else:
        est = "✓" if abs(a - b) <= max(tol_abs, tol_rel * max(abs(a), abs(b))) else "⚠"
    f = lambda v: "—" if v is None else (f"{v:g}" if isinstance(v, float) else str(v))
    return dict(magnitud=nombre, bitacora_PUC=f(a) + (f" {unidad}" if a is not None and unidad else ""),
                GOLEM=f(b) + (f" {unidad}" if b is not None and unidad else ""), estado=est, nota=nota)


def comparar(fila, ficha) -> pd.DataFrame:
    fila = fila if fila is not None else pd.Series(dtype=object)
    g = ficha or {}
    R = []

    fp, fg = fila.get("fecha_sesion"), g.get("fecha_hora")
    if pd.notna(fp) and fg:
        dg = pd.to_datetime(fg)
        dias = (dg.normalize() - pd.Timestamp(fp).normalize()).days
        R.append(dict(magnitud="fecha", bitacora_PUC=pd.Timestamp(fp).strftime("%d-%m-%Y") + f" (sesión {fila.get('sesion')})",
                      GOLEM=dg.strftime("%d-%m-%Y %H:%M:%S"), estado="✓" if dias == 0 else "⚠",
                      nota="" if dias == 0 else f"difieren {abs(dias)} día(s): la fecha de la hoja es la de la sesión"))
    else:
        R.append(dict(magnitud="fecha", bitacora_PUC=str(pd.Timestamp(fp).date()) if pd.notna(fp) else "—",
                      GOLEM=fg or "—", estado="·", nota=""))

    hp = _num(g.get("hubo_plasma"))
    pp = fila.get("plasma")
    if pp is not None and hp is not None:
        R.append(dict(magnitud="¿hubo plasma?", bitacora_PUC="sí" if pp else "no", GOLEM="sí" if hp >= 0.5 else "no",
                      estado="✓" if bool(pp) == (hp >= 0.5) else "⚠", nota=""))
    gp, gg = (fila.get("gas") or ""), g.get("gas_pedido")
    if gp and gp != "No":
        partes = [p.strip() for p in gp.replace(" ", "").split("+")]
        esperado = [GAS_PUC_A_GOLEM.get(p, p) for p in partes]
        if len(esperado) > 1:
            est, nota = ("·", f"mezcla en la hoja; GOLEM registra solo el gas pedido ({gg})")
        else:
            est, nota = ("✓" if gg == esperado[0] else "⚠", "")
        R.append(dict(magnitud="gas de trabajo", bitacora_PUC=gp, GOLEM=f"{gg} (pedido)" if gg else "—",
                      estado=est if gg else "·", nota=nota))

    R.append(_cmp("U_Bt pedido", fila.get("U_Bt_V"), g.get("U_Bt_pedido_V"), 0, 1, "V"))
    R.append(_cmp("U_Et (U_cd) pedido", fila.get("U_Et_V"), g.get("U_cd_pedido_V"), 0, 1, "V"))
    for nom, k in (("U_Bt final (cargado en los condensadores)", "U_Bt_final_V"), ("U_cd final", "U_cd_final_V")):
        if g.get(k) is not None:
            R.append(dict(magnitud=nom, bitacora_PUC="", GOLEM=f"{g[k]:g} V", estado="·",
                          nota="informativo: lo que realmente quedó cargado"))
    if g.get("modo_gas") == "U_v":
        R.append(_cmp("«Req. pWG» ↔ voltaje de válvula", fila.get("p_req_mPa"), g.get("U_valvula_V"), 0, 0.05, "",
                      "en modo U_v GOLEM pide un VOLTAJE de válvula (V), no una presión: la columna «Req. pWG» "
                      "de la hoja guarda ese voltaje"))
    else:
        R.append(_cmp("presión pedida", fila.get("p_req_mPa"), g.get("p_wg_pedida_mPa"), 0, 0.05, "mPa"))
    R.append(_cmp("presión medida (antes de la descarga)", fila.get("p_med_mPa"), g.get("p_camara_pre_mPa"),
                  0.03, 0.05, "mPa"))
    R.append(_cmp("Bt máx", fila.get("Bt_max_T"), g.get("Bt_max_T"), 0.03, 0.005, "T"))
    R.append(_cmp("Ip máx", fila.get("Ip_max_kA"), g.get("Ip_max_kA"), 0.03, 0.02, "kA"))
    R.append(_cmp("duración del plasma", fila.get("duracion_ms"), g.get("duracion_plasma_ms"), 0.03, 0.05, "ms"))
    for nom, a, b, u in (("⟨Bt⟩", "Bt_medio_T", "Bt_medio_T", "T"), ("⟨Ip⟩", "Ip_medio_kA", "Ip_medio_kA", "kA")):
        c = _cmp(nom, fila.get(a), g.get(b), unidad=u,
                 nota="no comparable: la hoja promedia en su segmento de análisis; GOLEM en toda la descarga")
        c["estado"] = "·"
        R.append(c)
    return pd.DataFrame(R)
