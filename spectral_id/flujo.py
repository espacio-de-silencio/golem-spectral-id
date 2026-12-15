from __future__ import annotations

from typing import Callable, Dict, Optional

import pandas as pd

from . import datos, deteccion
from . import cruce as cc
from . import identificacion as ac2
from . import gas as gas_
from . import tara as an


def _nada(_txt):
    pass


def etapa_1_archivos(shot: int, carpeta: str, descargar: bool, paso: Callable = _nada) -> None:
    if descargar:
        from concurrent.futures import ThreadPoolExecutor
        paso("1/6 archivos: se bajan de GOLEM, a la vez, los H5 de los 5 espectrómetros que falten")
        with ThreadPoolExecutor(max_workers=len(datos.SPECTROMETERS) + 1) as ex:
            tareas = [ex.submit(datos.get_h5, carpeta, shot, e, True) for e in datos.SPECTROMETERS]
            tareas.append(ex.submit(guardar_fecha, shot, carpeta))
            for t in tareas:
                t.result()


USAR_FICHA_GOLEM = True


def guardar_fecha(shot: int, carpeta: str) -> None:
    if not USAR_FICHA_GOLEM:
        return
    from pathlib import Path
    if (Path(carpeta) / f"shot_{int(shot)}" / "golem_ficha.json").exists():
        return
    try:
        import sys
        raiz = str(Path(__file__).resolve().parents[1])
        if raiz not in sys.path:
            sys.path.insert(0, raiz)
        from shot_info.golem import ficha_golem
        ficha_golem(int(shot), carpeta, timeout=10.0)
    except Exception as e:
        print(f"[spectral_id] shot {shot}: sin ficha de GOLEM ({type(e).__name__}); la fecha se estima", flush=True)


def etapa_2_deteccion(shot: int, carpeta: str, descargar: bool, cal_csv, det: deteccion.DetParams,
                      paso: Callable = _nada):
    paso("2/6 detección frame a frame en los 5 espectrómetros")
    df, data, _dump = deteccion.run_shot(carpeta, shot, str(cal_csv), params=det, auto_download=descargar)
    faltan = [s for s, d in data.items() if d.spectra is None]
    lamparas = datos.espectrometros_con_lampara(data, shot)
    if df.empty:
        raise RuntimeError(f"sin peaks en el shot {shot} (¿faltan los H5? {', '.join(faltan)})")
    return df, data, faltan, lamparas


def etapa_3_trazas(df: pd.DataFrame, trazas: dict, paso: Callable = _nada):
    paso("3/6 trazas en el tiempo")
    df = deteccion.link_traces(df, **trazas)
    return df, deteccion.traces_table(df)


def etapa_4_cruce(df, tr, data, shot: int, det, cpar, paso: Callable = _nada) -> Dict:
    paso("4/6 cruce entre espectrómetros")
    return cc.cross_match(df, tr, data, shot, det, cpar)


def etapa_5_gas_y_tara(df, data, db, shot: int, carpeta: str, descargar: bool, gas_forzado: str, R: Dict,
                       lamparas: list, anclas: dict, paso: Callable = _nada):
    gas = gas_.gas_normalizado(gas_forzado or gas_.gas_de_trabajo(carpeta, shot, descargar))
    paso(f"5/6 sesgo de λ con las líneas del gas ({gas or '?'})")
    iones_anc = [i for i in gas_.iones_del_gas(gas) if i in an.ANCLAS]
    sesgos, BT, ANC = None, pd.DataFrame(), pd.DataFrame()
    if iones_anc:
        df_anc = df[~df.espectrometro.isin(lamparas)] if lamparas else df
        BT, ANC = an.shot_bias(df_anc, data, db, shot, tuple(iones_anc), R["desfases"],
                               an.AnclaParams(**anclas), gas=gas, carpeta=carpeta)
        sesgos = {r.espectrometro: (float(r.sesgo_nm), float(r.sigma_nm)) for r in BT.itertuples()}
    return gas, BT, ANC, sesgos


def etapa_6_identificacion(R: Dict, data, db, shot: int, df, gas: str, sesgos, asig: dict, asig_v2: dict, cpar,
                           paso: Callable = _nada) -> Dict:
    paso(f"6/6 asignación: {len(R['candidatos'])} candidatos")
    AS = ac2.assign(R, data, db, shot, ac2.AsigParams(**asig, **asig_v2), cpar, df=df, gas=gas,
                    sesgos=sesgos, progreso=lambda i, n: paso(f"6/6 asignación: candidato {i + 1} de {n}"))
    from . import ga_calculado
    db2 = ga_calculado.catalogo_completado(db, AS["asignaciones"])
    if db2 is not None:
        AS2 = ac2.assign(R, data, db2, shot, ac2.AsigParams(**asig, **asig_v2), cpar, df=df, gas=gas, sesgos=sesgos,
                         progreso=lambda i, n: paso(f"6/6 segunda pasada (g·A calculados): candidato {i + 1} de {n}"))
        AS, _toma = ga_calculado.combinar(AS, AS2)
        if _toma:
            paso(f"6/6 segunda pasada: {len(_toma)} candidato(s) pasan a «línea» con g·A calculado")
    from . import bultos
    AS["asignaciones"], _n = bultos.revisar_nivel(AS["asignaciones"], R, df, data, sesgos)
    from . import un_ion
    paso("6/6 asignación: ¿un solo ion explica cada pico?")
    AS["asignaciones"], _n = un_ion.revisar(AS["asignaciones"], R, df, data, sesgos, gas)
    from . import estructuras
    AS["asignaciones"], _n = estructuras.revisar(AS["asignaciones"], R, df, data, sesgos, gas)
    return AS


def correr_etapas(shot: int, carpeta: str, descargar: bool, gas_forzado: str, P, paso: Optional[Callable] = None
                  ) -> Dict:
    paso = paso or _nada
    det = deteccion.DetParams(**P.DET)
    cpar = cc.CruceParams(**P.CRUCE)
    etapa_1_archivos(shot, carpeta, descargar, paso)
    df, data, faltan, lamparas = etapa_2_deteccion(shot, carpeta, descargar, P.CAL_CSV, det, paso)
    df, tr = etapa_3_trazas(df, P.TRAZAS, paso)
    R = etapa_4_cruce(df, tr, data, shot, det, cpar, paso)
    db = pd.read_csv(P.DB_CSV, low_memory=False)
    gas, BT, ANC, sesgos = etapa_5_gas_y_tara(df, data, db, shot, carpeta, descargar, gas_forzado, R, lamparas,
                                              P.ANCLAS, paso)
    AS = etapa_6_identificacion(R, data, db, shot, df, gas, sesgos, P.ASIG, P.ASIG_V2, cpar, paso)
    return dict(peaks=df, trazas=tr, data=data, faltan=faltan, lamparas=lamparas, cruce=R, gas=gas,
                taras=BT, anclas=ANC, asignaciones=AS["asignaciones"], hipotesis=AS["hipotesis"],
                hermanas=AS["hermanas"])
