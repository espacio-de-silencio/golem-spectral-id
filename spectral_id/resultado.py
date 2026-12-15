from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import pandas as pd

from . import datos

DECIDIDOS = ("asignada", "probable", "ambigua")


def estado_corto(e: str) -> str:
    e = str(e)
    for k in ("asignada", "probable", "ambigua"):
        if e.startswith(k):
            return k
    if e.startswith("compatible (1 frame"):
        return "1 frame"
    if e.startswith("mezcla"):
        return "mezcla"
    if e.startswith("compatible"):
        return "compatible"
    return "sin asignar"


@dataclass
class ResultadoCompleto:
    shot: int
    gas: str
    peaks: pd.DataFrame
    trazas: pd.DataFrame
    data: Dict[str, datos.SpecData]
    cruce: Dict
    sesgos: pd.DataFrame
    anclas: pd.DataFrame
    asignaciones: pd.DataFrame
    hipotesis: pd.DataFrame
    hermanas: pd.DataFrame
    faltan: list
    lamparas: list = field(default_factory=list)

    def tabla(self) -> pd.DataFrame:
        A = self.asignaciones
        if A.empty:
            return A
        orden = {"asignada": 0, "probable": 1, "ambigua": 2, "compatible": 3, "1 frame": 4, "mezcla": 5,
                 "sin asignar": 6}
        A = A.assign(_o=A.estado_corto.map(orden)).sort_values(["_o", "snr_max"], ascending=[True, False])
        cols = ["rotulo", "lam_obs", "espectrometros", "categoria_2c", "estado", "mejor", "alternativas",
                "nivel_golem", "snr_max", "n_frames", "avisos", "candidato"]
        return A[[c for c in cols if c in A.columns]].reset_index(drop=True)


def _fuera_de_rango(r) -> str:
    import re
    av = str(getattr(r, "avisos", "") or "")
    m = re.search(r"FUERA DEL RANGO CALIBRADO de (\S+) .*?se suma ±([\d.]+) nm", av)
    return f"fuera del rango calibrado del {m.group(1)} (±{m.group(2)} nm)" if m and float(m.group(2)) >= 0.05 else ""


def _rotulo(r) -> str:
    t = _rotulo_base(r)
    from .ruido import texto as _txt_ruido
    _t1 = _txt_ruido(r)
    if _t1:
        t += f" · {_t1}"
    ss = str(getattr(r, "solo_suma", "") or "")
    if ss in ("débil", "hombro"):
        from .suma import TEXTO
        t += f" · {TEXTO[ss]}"
        fp = getattr(r, "frames_propios_suma", 0)
        if pd.notna(fp) and fp >= 1:
            t += " (más 1 frame suelto)"
    if r.estado_corto not in DECIDIDOS:
        f = _fuera_de_rango(r)
        if f:
            t += f" · {f}"
    return t


def _rotulo_base(r) -> str:
    est = r.estado_corto
    lam = f"[{r.lam_obs:.2f}]"
    ident = str(getattr(r, "identificacion", "") or "")
    nivel = str(getattr(r, "nivel", "") or "")
    if est in DECIDIDOS:
        mejor = str(r.mejor) if isinstance(r.mejor, str) and r.mejor else f"λ {r.lam_obs:.2f}"
        if est == "ambigua" and isinstance(getattr(r, "alternativas", None), str) and r.alternativas:
            otra = r.alternativas.split(";")[0].split("[")[0].strip()
            return f"{mejor} o {otra} {lam} · ambigua"
        return f"{mejor} {lam} · {est}"
    estr = str(getattr(r, "estructura", "") or "")
    if estr and estr != "nan":
        from .estructuras import corto
        if corto(estr):
            return f"λ {r.lam_obs:.2f} · {corto(estr)}" + (f" (¿{ident}?)" if nivel in ("ion", "grupo") and ident else "")
    if est == "1 frame":
        return f"λ {r.lam_obs:.2f} · 1 frame, sin decidir" + (f" (¿{ident}?)" if nivel in ("ion", "grupo") else "")
    if est == "mezcla":
        return f"λ {r.lam_obs:.2f} · mezcla o banda"
    if nivel in ("ion", "grupo") and ident:
        return f"¿{ident}? {lam} · sin decidir"
    if ident.startswith("sin hipótesis"):
        sh = str(getattr(r, "sin_huella", "") or "")
        if sh and sh != "nan":
            return f"λ {r.lam_obs:.2f} · sin identificar (solo calzan {sh}, sin huella en el shot)"
        return f"λ {r.lam_obs:.2f} · sin identificar (ninguna línea del catálogo)"
    return f"λ {r.lam_obs:.2f} · sin identificar"


def _ion_de(mejor) -> str:
    return " ".join(str(mejor).split()[:2]) if isinstance(mejor, str) else ""


def identificado(r) -> tuple:
    nv, mejor = getattr(r, "nivel", ""), getattr(r, "mejor", "")
    ident, ip = getattr(r, "identificacion", None), getattr(r, "iones_posibles", None)
    if ident is None or not isinstance(ident, str):
        i_ = _ion_de(mejor) if nv in ("línea", "ion") else ""
        return i_, (mejor if isinstance(mejor, str) else ""), i_
    if nv == "línea":
        return _ion_de(mejor), str(mejor), _ion_de(mejor)
    if nv == "ion":
        i_ = " ".join(str(ip).split()[:2]) if isinstance(ip, str) and ip else _ion_de(ident.replace("*", ""))
        return i_, ident, i_ + ("*" if "*" in ident else "")
    if nv == "grupo":
        return "", ident, ident.replace(" / ", "/")
    return "", "", ""


def es_hallazgo(r) -> bool:
    ident = str(getattr(r, "identificacion", "") or "")
    if not ident.startswith("sin hipótesis"):
        return False
    snr, nfr, varios = float(r.snr_max), int(r.n_frames), "," in str(r.espectrometros)
    return (varios and nfr >= 3 and snr >= 10) or (nfr >= 5 and snr >= 20)


def _traza_representativa(cand: pd.Series, tr: pd.DataFrame) -> Optional[str]:
    ids = [t.strip() for t in str(cand.get("trazas", "")).split(",") if t.strip()]
    T = tr[tr.traza_id.isin(ids)]
    if T.empty:
        return None
    irv = T[T.espectrometro == "IRVISUV"]
    return str((irv if len(irv) else T).sort_values("snr_max").traza_id.iloc[-1])


_EXPLICA = [
    ("asignada (alternativas", "La mejor hipótesis pasó la prueba del multiplete y las otras respaldadas tienen "
                               "mucha menos evidencia (margen de puntaje ≥ 2)."),
    ("asignada", "La mejor hipótesis pasó la prueba del multiplete: sus líneas hermanas esperadas con SNR suficiente "
                 "aparecen en el shot y ninguna contradice. Es la única respaldada."),
    ("ambigua", "Hay más de una hipótesis respaldada (o la respaldada choca con el gas de trabajo) y sus puntajes "
                "son parecidos: no se elige."),
    ("probable (ion conocido", "No hubo prueba de multiplete concluyente, pero el ion es del gas de trabajo, ya tiene "
                              "≥ 2 líneas asignadas en este shot o es frecuente en GOLEM con este gas (A30), y la mejor "
                              "hipótesis supera por ≥ 2 en puntaje a la mejor de OTRO ion."),
    ("probable (línea oficial", "No hubo prueba de multiplete concluyente, pero es una línea de nivel A de la lista "
                               "oficial de GOLEM y supera por ≥ 2 en puntaje a la mejor hipótesis de otro ion."),
    ("probable (sin prueba", "Una sola hipótesis destaca (margen ≥ 2 sobre la de otro ion), sin prueba de multiplete."),
    ("compatible (1 frame", "Aparece en un solo frame: se evalúa pero no se decide (puede ser un impulso o ruido)."),
    ("compatible (SNR", "La señal es débil (SNR < 10): se evalúa pero no se decide."),
    ("compatible (peak más ancho", "El peak es más ancho que el instrumento (posible mezcla): no se decide."),
    ("compatible (sin probabilidad", "La mejor hipótesis no tiene probabilidad de transición (gA) en la base: sin gA no "
                                     "se pueden pedir sus hermanas ni sus líneas guía, así que no se decide por "
                                     "eliminación."),
    ("compatible (el cruce", "Se ve en más de un espectrómetro, pero las curvas temporales no se parecen y otro "
                             "espectrómetro que cubre esa λ no la ve: se muestra pero no se decide."),
    ("compatible, ", "Varias hipótesis caben en Δλ y ninguna se pudo verificar con sus hermanas; la mejor no supera "
                     "por 2 en puntaje a la de otro ion (o está fuera de la lista oficial de GOLEM)."),
    ("mezcla", "El peak mide más del doble del ancho del instrumento: mezcla de líneas o banda. No se asigna."),
    ("sin asignar", "Ninguna línea de la base (NIST + Kurucz) cabe en Δλ, o todas las que caben quedaron descartadas "
                    "(plausibilidad, hermanas o líneas guía)."),
]
_EXPLICA_DENTRO = [
    ("mezcla separada con el perfil de Hβ", "El pico es Hγ (434.05) y O II (434.83) juntas: están a 0.8 nm y el IRVISUV no las "
                                            "separa, así que se ve un solo pico en el medio. Se ajustó con dos copias de la "
                                            "Hβ del mismo frame (la forma real del instrumento): la parte Hγ es clara y su "
                                            "razón a Hβ es la esperada (≈ 0.06, A65). Se decide Hγ; la O II queda anotada."),
    ("bulto 369–376.6", "Zona del bulto de O III: pico por pico se rompe en pedazos; ajustada entera (366–379 nm) la explica O III, "
                        "con la compuerta del catálogo corrido (A71–A79, A82)."),
    ("un solo ion explica el pico", "El pico se ajustó con el espectro de cada ion por separado (todas sus líneas cercanas, "
                                    "con sus intensidades teóricas y la forma real del instrumento). Un solo ion lo "
                                    "explica tan bien como todos juntos y claramente mejor que cualquier otro (A68): se "
                                    "sabe el ION, no cuál de sus líneas, porque el pico es la mezcla de varias."),
    ("la composición dice", "La app había decidido una línea sin prueba de multiplete, pero ajustando el pico con el "
                            "espectro de cada ion, otro ion lo explica mucho mejor (A69: «C I 566.894» era la mezcla "
                            "N II 566.66 + 567.60). Se deshace la decisión y queda el ion del ajuste."),
    ("no es H I", "Con la Hβ de este shot, esa línea de Balmer quedaría bajo el ruido del IRVISUV (A65): el pico es otra "
                  "cosa (el de 409.9 nm aparece igual en shots de He). Se descarta la hipótesis H I."),
    ("decisión frágil", "Una hipótesis ganaba, pero la decisión cambia si la λ se corre dentro de su error (o del error "
                        "del eje): no se decide. El texto entre paréntesis dice hacia dónde cambia."),
    ("decisión solo por la lista", "La hipótesis ganaba solo por estar en la lista oficial de GOLEM; la evidencia física "
                                   "(posición, hermanas) no la separa de las otras lo suficiente: no se decide."),
]

_EXPLICA_FUERA = ("La λ cae más allá de las líneas con que se calibró ese espectrómetro: el eje es una "
                                   "extrapolación y su error crece con la distancia (en el IR, de ±0.1 nm en 970 nm a "
                                   "±1.7 nm en 1080 nm). Con la λ tan insegura, caben muchas líneas (o ninguna, si el eje se "
                                   "corrió más que su error) y no se decide. Antes de llamarla línea desconocida hace "
                                   "falta calibrar ahí (A85).")


_EXPLICA_2C = {
    "confirmada": "visto en ≥ 2 espectrómetros, en la λ esperada y con curvas temporales parecidas",
    "probable": "visto en ≥ 2 espectrómetros, o en uno con buena forma y persistencia",
    "posible": "visto en un espectrómetro; persiste pero la forma no decide",
    "dudosa": "un solo frame o forma de impulso",
    "contradicha": "otro espectrómetro cubre esa λ con sensibilidad suficiente y NO lo ve",
}


def explicar_estado(estado: str) -> str:
    for k, t in _EXPLICA_DENTRO:
        if k in str(estado):
            return t
    for k, t in _EXPLICA:
        if str(estado).startswith(k):
            return t
    return ""
