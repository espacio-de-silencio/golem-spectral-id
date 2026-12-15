from __future__ import annotations

import re
from pathlib import Path

from spectral_id import datos


GAS_IONES = {"H": ("H I",), "He": ("He I", "He II"), "Ar": ("Ar I", "Ar II"), "N": ("N I", "N II")}
from .parametros import IONES_EXCLUIDOS
_GAS_ALIAS = {"H2": "H", "N2": "N", "HE": "He", "AR": "Ar", "H": "H", "N": "N"}


def gases(gas: str) -> tuple:
    out = []
    for g in re.split(r"[+,/&]", str(gas or "")):
        g = g.strip()
        if not g:
            continue
        g = _GAS_ALIAS.get(g.upper(), g)
        if g not in out:
            out.append(g)
    return tuple(out)


def iones_del_gas(gas: str) -> tuple:
    return tuple(i for g in gases(gas) for i in GAS_IONES.get(g, ()))


def gas_normalizado(gas: str) -> str:
    return "+".join(gases(gas))


def gas_de_trabajo(base_dir, shot: int, auto_download: bool = True) -> str:
    f = Path(base_dir).expanduser() / f"shot_{shot}" / "X_working_gas_discharge_request"
    if not f.exists() and auto_download:
        try:
            import requests
            r = requests.get(f"{datos.GOLEM_SHOTS_URL}/{shot}/Operation/Discharge/X_working_gas_discharge_request", timeout=20)
            if r.status_code == 200 and 0 < len(r.content) < 20:
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_bytes(r.content)
        except Exception:
            pass
    return f.read_text().strip() if f.exists() else ""
