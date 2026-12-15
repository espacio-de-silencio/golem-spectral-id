from __future__ import annotations

import threading
from pathlib import Path
from typing import Dict, Optional


from . import identificacion as ac2
from . import rutas
from . import datos, deteccion, eje

from .parametros import DET, TRAZAS, CRUCE, ASIG, ASIG_V2, ANCLAS, CAL_CSV, DB_CSV
from . import flujo

from .resultado import *
from .resultado import (DECIDIDOS, ResultadoCompleto, estado_corto, _rotulo, es_hallazgo,
                        _traza_representativa, _EXPLICA, _EXPLICA_2C, explicar_estado)
from .consultas import *
from .consultas import ESP_PANEL
from .textos import *


AVANCE: Dict[int, str] = {}


def _correr(shot: int, carpeta: str, descargar: bool, gas_forzado: str, aviso=None) -> ResultadoCompleto:
    import time
    import traceback
    t0 = time.time()
    registro = []

    def paso(txt):
        linea = f"{time.time() - t0:6.1f} s  {txt}"
        registro.append(linea)
        AVANCE[shot] = txt
        guardar_registro()
        if aviso is not None:
            try:
                aviso(txt)
            except Exception:
                pass

    def guardar_registro(extra=""):
        try:
            f = Path(carpeta) / f"shot_{shot}" / "spectral_id_registro.txt"
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(f"spectral_id completo · shot {shot} · {VERSION_RESULTADOS}\n" + "\n".join(registro)
                         + ("\n" + extra if extra else "") + "\n", encoding="utf-8")
        except Exception:
            pass

    try:
        import sys
        E = flujo.correr_etapas(shot, carpeta, descargar, gas_forzado, sys.modules[__name__], paso)
        for f_, m_ in datos.errores_descarga(shot).items():
            paso(f"descarga fallida de {f_}: {m_}")
        tr, R = E["trazas"], E["cruce"]
        A = E["asignaciones"].copy()
        if not A.empty:
            C = R["candidatos"].set_index("candidato")
            from .suma import marcar as _marcar_suma, tope as _tope_suma
            A["solo_suma"], A["frames_propios_suma"] = _marcar_suma(A, C, tr, E["peaks"])
            A, _notas_suma = _tope_suma(A, C, E["peaks"], E["hipotesis"])
            for n_ in _notas_suma:
                paso(f"solo en la suma → ion: {n_}")
            A["estado_corto"] = A.estado.map(estado_corto)
            A["traza_rep"] = [(_traza_representativa(C.loc[c], tr) if c in C.index else None) for c in A.candidato]
            from .ruido import clasificar as _clas_1frame
            from .deteccion import intervalo_plasma as _intervalo
            try:
                _iv = _intervalo(E["data"])
            except Exception:
                _iv = None
            A["clase_1frame"], A["impulsos_a_la_vez"] = _clas_1frame(A, E["peaks"], _iv)
            A["posible_ruido"] = A.clase_1frame == "ruido"
            A["rotulo"] = [_rotulo(r) for r in A.itertuples()]
            dup = A.rotulo.duplicated(keep=False)
            A.loc[dup, "rotulo"] = A.loc[dup, "rotulo"] + " (" + A.loc[dup, "candidato"] + ")"
        paso("listo")
        guardar_registro()
        res = ResultadoCompleto(shot, E["gas"], E["peaks"], tr, E["data"], R, E["taras"], E["anclas"], A,
                                E["hipotesis"], E["hermanas"], E["faltan"], E["lamparas"])
        from .deteccion import posibles_impulsos
        res.asignaciones = posibles_impulsos(res.asignaciones, R["candidatos"], E["peaks"], E["data"], res)
        return res
    except Exception:
        guardar_registro("ERROR:\n" + traceback.format_exc())
        raise
    finally:
        AVANCE.pop(shot, None)


GAS_APP: Optional[str] = None

VERSION_DESCRIPCION = "spectral_id 1.3 · 13-dic-2026 (historia de cada cambio: docs/HISTORIAL_DE_CAMBIOS.txt)"


def _huella_codigo_y_tablas() -> str:
    import hashlib
    h = hashlib.sha1()
    for f in sorted(list(rutas.TABLAS.rglob("*.csv")) + list(rutas.PAQUETE.glob("*.py"))):
        h.update(str(f.relative_to(rutas.PAQUETE)).encode())
        h.update(f.read_bytes())
    return h.hexdigest()[:12]


VERSION_RESULTADOS = f"{VERSION_DESCRIPCION} · huella {_huella_codigo_y_tablas()}"


def _archivo_cache(shot: int, carpeta: str, gas: str) -> Path:
    return Path(carpeta) / f"shot_{shot}" / f"spectral_id_completo_{(gas or 'auto').replace('+', '-')}.pkl"


_MEM: Dict[tuple, "ResultadoCompleto"] = {}


def obtener_si_esta(shot: int, carpeta: str = ".", gas: Optional[str] = None, usar_disco: bool = True):
    import pickle
    carpeta = str(Path(carpeta).resolve())
    clave = (int(shot), carpeta, gas or "")
    if clave in _MEM:
        return _MEM[clave]
    f = _archivo_cache(int(shot), carpeta, gas or "")
    if usar_disco and f.exists():
        try:
            with open(f, "rb") as fh:
                version, res = pickle.load(fh)
            if version == VERSION_RESULTADOS and not (lo_que_falta(res) and _ahora_esta_local(res, carpeta)):
                _MEM[clave] = res
                return res
        except Exception:
            pass
    return None


def lo_que_falta(res: "ResultadoCompleto") -> list:
    falta = list(res.faltan or [])
    if not any(isinstance(d.dump, dict) and d.dump for d in res.data.values() if d.spectra is not None):
        falta.append("dump")
    return falta


def _ahora_esta_local(res, carpeta) -> bool:
    for f in lo_que_falta(res):
        nombre = "DumpedCommunication.txt" if f == "dump" else datos.SPECTROMETER_FILES.get(f)
        if nombre and datos.find_local(carpeta, res.shot, nombre) is not None:
            return True
    return False


def _intentar_completar(res, carpeta) -> bool:
    ok = False
    for f in lo_que_falta(res):
        try:
            if f == "dump":
                ok |= bool(datos.get_dump_text(carpeta, res.shot, True))
            elif f in datos.SPECTROMETER_FILES:
                ok |= datos.get_h5(carpeta, res.shot, f, True) is not None
        except Exception:
            pass
    return ok


_LOCKS: Dict[tuple, "threading.Lock"] = {}
_LOCKS_GUARD = threading.Lock()


def correr(shot: int, carpeta: str = ".", descargar: bool = True, gas: Optional[str] = None,
           usar_disco: bool = True, aviso=None) -> ResultadoCompleto:
    import pickle
    carpeta = str(Path(carpeta).resolve())
    clave = (int(shot), carpeta, gas or "")
    if not usar_disco:
        _MEM.pop(clave, None)
    res = obtener_si_esta(shot, carpeta, gas, usar_disco)
    if res is not None:
        if not (lo_que_falta(res) and descargar and _intentar_completar(res, carpeta)):
            return res
        _MEM.pop(clave, None)
    with _LOCKS_GUARD:
        lock = _LOCKS.setdefault(clave, threading.Lock())
    with lock:
        if usar_disco and clave in _MEM:
            return _MEM[clave]
        f = _archivo_cache(int(shot), carpeta, gas or "")
        res = _correr(int(shot), carpeta, bool(descargar), gas or "", aviso)
        _MEM[clave] = res
    if usar_disco and lo_que_falta(res):
        print(f"Aviso: shot {shot} incompleto (faltan: {', '.join(lo_que_falta(res))}); se guarda, pero se reintentará la descarga")
    if usar_disco:
        try:
            f.parent.mkdir(parents=True, exist_ok=True)
            with open(f, "wb") as fh:
                pickle.dump((VERSION_RESULTADOS, res), fh, protocol=pickle.HIGHEST_PROTOCOL)
        except Exception as e:
            print(f"Aviso: no se pudo guardar {f}: {e}")
    return res


