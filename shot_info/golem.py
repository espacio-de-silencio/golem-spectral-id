from __future__ import annotations

import html
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Optional

BASE_SHOTS = "http://golem.fjfi.cvut.cz/shots"
BASE_DIR = "http://golem.fjfi.cvut.cz/shotdir"
VERSION_FICHA = 2

ARCHIVOS = {
    "gas_pedido": "Operation/Discharge/X_working_gas_discharge_request",
    "p_wg_pedida_mPa": "Operation/Discharge/p_working_gas_discharge_request",
    "U_Bt_pedido_V": "Operation/Discharge/U_bt_discharge_request",
    "U_cd_pedido_V": "Operation/Discharge/U_cd_discharge_request",
    "U_Bt_final_V": "Operation/Discharge/U_Bt_final",
    "U_cd_final_V": "Operation/Discharge/U_CD_final",
    "t_Bt_pedido_us": "Operation/Discharge/t_bt_discharge_request",
    "t_cd_pedido_us": "Operation/Discharge/t_cd_discharge_request",
    "p_camara_antes_mPa": "Operation/Discharge/p_chamber_pressure_before_discharge",
    "p_camara_pre_mPa": "Operation/Discharge/p_chamber_pressure_predischarge",
    "T_camara_despues_C": "Operation/Discharge/t_chamber_temperature_after_discharge",
    "hubo_plasma": "Diagnostics/PlasmaDetection/Results/b_plasma",
    "t_plasma_inicio_ms": "Diagnostics/PlasmaDetection/Results/t_plasma_start",
    "t_plasma_fin_ms": "Diagnostics/PlasmaDetection/Results/t_plasma_end",
    "duracion_plasma_ms": "Diagnostics/PlasmaDetection/Results/t_plasma_duration",
    "Bt_max_T": "Diagnostics/BasicDiagnostics/Results/Bt_max",
    "Bt_medio_T": "Diagnostics/BasicDiagnostics/Results/Bt_mean",
    "Ip_max_kA": "Diagnostics/BasicDiagnostics/Results/Ip_max",
    "Ip_medio_kA": "Diagnostics/BasicDiagnostics/Results/Ip_mean",
    "U_loop_max_V": "Diagnostics/BasicDiagnostics/Results/U_loop_max",
    "U_loop_medio_V": "Diagnostics/BasicDiagnostics/Results/U_loop_mean",
    "comentario": "Production/Parameters/comment",
    "linea_de_comando": "Production/Parameters/CommandLine",
    "parametros_bt_ecd": "Production/Parameters/infrastructure.bt_ecd",
    "parametros_gas": "Production/Parameters/infrastructure.workinggas",
}
NUMERICOS = {k for k in ARCHIVOS if k.endswith(("_mPa", "_V", "_us", "_C", "_ms", "_T", "_kA")) or k == "hubo_plasma"}
DUMPS = ["Diagnostics/MiniSpectrometer/DAS_raw_data_dir/DumpedCommunication.txt",
         "Devices/Radiation/MiniSpectrometer/DumpedCommunication.txt",
         "Devices/Radiation/MiniSpectrometer/HR2000+ES-a/DumpedCommunication.txt"]


def _get(url: str, timeout: float, es_pagina: bool = False) -> Optional[str]:
    import requests
    try:
        r = requests.get(url, timeout=timeout)
    except Exception:
        return None
    if r.status_code != 200:
        return None
    t = r.text
    if not es_pagina and t.lstrip().startswith(("<!DOCTYPE", "<html", "<HTML")):
        return None
    return t.strip()


def _de_pagina(texto_html: Optional[str]) -> Dict[str, Optional[str]]:
    out = dict(fecha_hora=None, mision=None, sesion_id=None)
    if not texto_html:
        return out
    t = re.sub(r"<script.*?</script>|<style.*?</style>", "", texto_html, flags=re.S)
    t = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", t)))
    m = (re.search(r"(?:Time stamp|date of discharge execution)\s*(\d\d-\d\d-\d\d \d\d:\d\d:\d\d)", t)
         or re.search(r"(\d\d-\d\d-\d\d \d\d:\d\d:\d\d)\s*\[Shot logbook\]", t))
    if m:
        out["fecha_hora"] = "20" + m.group(1)
    m = re.search(r"The session mission\s*(.*?)\s*The session ID\s*(\d+)", t)
    if m:
        out["mision"] = re.sub(r"\s*-->\s*", " · ", m.group(1)).strip()
        out["sesion_id"] = m.group(2)
    return out


def _espectrometros(text: Optional[str]) -> Dict[str, Dict]:
    out: Dict[str, Dict] = {}
    if not text:
        return out
    for m in re.finditer(r"Setting spectrometer (\S+) \((\w+)\)([\s\S]*?)(?=\nSetting spectrometer|\nCollecting spectra|\Z)", text):
        serial, alias, body = m.group(1), m.group(2), m.group(3)
        d = out.setdefault(alias, {})
        d["serial"] = serial
        if (x := re.search(r"Firmware:\s*(\d+)", body)):
            d["firmware"] = int(x.group(1))
        if (x := re.search(r"Integration time is (\d+) us", body)):
            d["t_integracion_ms"] = float(x.group(1)) / 1000.0
        if (x := re.search(r"Specta count is (\d+)", body)):
            d["n_espectros"] = int(x.group(1))
    for m in re.finditer(r"Acquisition statistic for spectrometer (\S+) \((\w+)\)([\s\S]*?)(?=\nAcquisition statistic|\nSaving|\Z)", text):
        serial, alias, body = m.group(1), m.group(2), m.group(3)
        d = out.setdefault(alias, {"serial": serial})
        if (x := re.search(r"Temperature:\s*([-\d\.eE]+)", body)):
            d["temperatura_C"] = float(x.group(1))
        if (x := re.search(r"Average time:\s*([-\d\.eE]+)\s*ms", body)):
            d["t_promedio_ms"] = float(x.group(1))
        if (x := re.search(r"Delay relative to the first finished spectrometer:\s*([-\d\.eE]+)\s*ms", body)):
            d["retardo_ms"] = float(x.group(1))
    return out


def ficha_golem(shot: int, carpeta: Optional[str] = ".", timeout: float = 10.0, usar_cache: bool = True) -> Dict:
    shot = int(shot)
    cache = Path(carpeta) / f"shot_{shot}" / "golem_ficha.json" if carpeta else None
    if usar_cache and cache is not None and cache.exists():
        try:
            d = json.loads(cache.read_text(encoding="utf-8"))
            if d.get("_version") == VERSION_FICHA:
                return d
        except Exception:
            pass
    urls = {k: f"{BASE_DIR}/{shot}/{v}" for k, v in ARCHIVOS.items()}
    urls["_pagina"] = f"{BASE_SHOTS}/{shot}/"
    for i, ruta in enumerate(DUMPS):
        urls[f"_dump{i}"] = f"{BASE_DIR}/{shot}/{ruta}"
    with ThreadPoolExecutor(max_workers=12) as ex:
        res = dict(zip(urls, ex.map(lambda ku: _get(ku[1], timeout, ku[0] == "_pagina"), urls.items())))
    if res["_pagina"] is None and all(res[k] is None for k in ARCHIVOS):
        raise ConnectionError(f"no se pudo leer el shot {shot} en GOLEM (¿sin red, o el shot no existe?)")
    d: Dict = {"shot": shot, "_version": VERSION_FICHA, "url": urls["_pagina"]}
    for k in ARCHIVOS:
        v = res[k]
        if k in NUMERICOS and v is not None:
            try:
                v = float(v.replace(",", ".").split()[0])
            except ValueError:
                pass
        d[k] = v
    d.update(_de_pagina(res["_pagina"]))
    pg = d.get("parametros_gas") or ""
    m = re.search(r"S_mode='(\w+)'", pg)
    d["modo_gas"] = m.group(1) if m else None
    m = re.search(r"U_v=([-\d.]+)", pg)
    d["U_valvula_V"] = float(m.group(1)) if m else None
    dump = next((res[f"_dump{i}"] for i in range(len(DUMPS)) if res.get(f"_dump{i}")), None)
    d["espectrometros"] = _espectrometros(dump)
    if d.get("duracion_plasma_ms") is not None and d["duracion_plasma_ms"] < 0:
        d["duracion_plasma_ms"] = None
    if cache is not None:
        try:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
        except Exception:
            pass
    return d
