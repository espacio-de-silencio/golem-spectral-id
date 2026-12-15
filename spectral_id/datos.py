from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
import pandas as pd
from scipy.ndimage import median_filter

from spectral_id.eje import Eje, cargar_eje

SPECTROMETERS = ["IRVISUV", "VIS", "UV", "Halpha", "IR"]
SPECTROMETER_FILES = {s: f"{s}_0.h5" for s in SPECTROMETERS}
GOLEM_SHOTS_URL = "http://golem.fjfi.cvut.cz/shots"
H5_URL_PATTERNS = [
    "{base}/{shot}/Devices/Radiation/MiniSpectrometer/{fname}",
    "{base}/{shot}/Devices/Radiation/MiniSpectrometer/HR2000+ES-a/{fname}",
    "{base}/{shot}/Diagnostics/Spectroscopy/{spec}/Results/{fname}",
    "{base}/{shot}/Diagnostics/Spectroscopy/{spec}/{fname}",
]
DUMP_URL_PATTERNS = [
    "{base}/{shot}/Devices/Radiation/MiniSpectrometer/DumpedCommunication.txt",
    "{base}/{shot}/Devices/Radiation/MiniSpectrometer/HR2000+ES-a/DumpedCommunication.txt",
    "{base}/{shot}/Diagnostics/Spectroscopy/DumpedCommunication.txt",
]
from .parametros import (
    ADC_CEILING, OFFSET_DESCARGA_MS, INTERVALO_IMPOSIBLE_MS, TOLERANCIA_HUECO_MS, AJUSTE_LLEGADA, RAZON_REGLA_ANCHO, INCERTIDUMBRE_TIEMPO_MS,
    LAMPARA_MIN_FOTOS, LAMPARA_MIN_SOBRE_MEDIANA, LAMPARA_CV_MAX)


def parse_dump(text: str) -> Dict[str, Dict]:
    out: Dict[str, Dict] = {}
    if not text:
        return out
    for m in re.finditer(r"Setting spectrometer (\S+) \((\w+)\)([\s\S]*?)(?=\nSetting spectrometer|\nCollecting spectra|\Z)", text):
        serial, alias, body = m.group(1), m.group(2), m.group(3)
        d = out.setdefault(alias, {"alias": alias})
        d["serial"] = serial
        if (x := re.search(r"Firmware:\s*(\d+)", body)):
            d["firmware"] = int(x.group(1))
        if (x := re.search(r"Integration time is (\d+) us", body)):
            d["integration_ms"] = float(x.group(1)) / 1000.0
        if (x := re.search(r"Specta count is (\d+)", body)):
            d["spectra_count"] = int(x.group(1))
    for m in re.finditer(r"Acquisition statistic for spectrometer (\S+) \((\w+)\)([\s\S]*?)(?=\nAcquisition statistic|\nSaving|\Z)", text):
        serial, alias, body = m.group(1), m.group(2), m.group(3)
        d = out.setdefault(alias, {"alias": alias, "serial": serial})
        if (x := re.search(r"Temperature:\s*([-\d\.eE]+)", body)):
            d["temperature_C"] = float(x.group(1))
        if (x := re.search(r"Average time:\s*([-\d\.eE]+)\s*ms", body)):
            d["average_ms"] = float(x.group(1))
        if (x := re.search(r"Delay relative to the first finished spectrometer:\s*([-\d\.eE]+)\s*ms", body)):
            d["delay_ms"] = float(x.group(1))
    return out


def shot_dir(base_dir: str | Path, shot: int) -> Path:
    return Path(base_dir).expanduser() / f"shot_{shot}"


HDF5_FIRMA = b"\x89HDF\r\n\x1a\n"


def _dump_valido(path: Path) -> bool:
    try:
        t = Path(path).read_text(errors="replace")
        return "Acquisition statistic for spectrometer" in t
    except Exception:
        return False


def archivo_valido(path: Path, nombre: Optional[str] = None) -> bool:
    path = Path(path)
    nombre = nombre or path.name
    try:
        if nombre.lower().endswith(".h5"):
            with open(path, "rb") as fh:
                if fh.read(8) != HDF5_FIRMA:
                    return False
            with h5py.File(path, "r") as h:
                return "Spectra" in h and "Wavelengths" in h
        if nombre == "DumpedCommunication.txt":
            return _dump_valido(path)
        return path.stat().st_size > 0
    except Exception:
        return False


def _apartar(path: Path) -> None:
    try:
        path.replace(path.with_name(path.name + ".invalido"))
    except Exception:
        pass


def find_local(base_dir: str | Path, shot: int, fname: str) -> Optional[Path]:
    base = Path(base_dir).expanduser()
    for p in (base / f"shot_{shot}" / fname, base / f"shot_{shot}" / "spectrometers" / fname,
              base / str(shot) / fname, base / "data" / f"shot_{shot}" / fname):
        if p.exists():
            if archivo_valido(p):
                return p
            print(f"Aviso: {p} no es un archivo válido (¿página de error guardada?); se aparta como .invalido")
            _apartar(p)
    return None


ERRORES_DESCARGA: Dict[Tuple[int, str], str] = {}
DUMP = "DumpedCommunication.txt"
INCOMPLETO = ".incompleto"


def download(url_patterns: List[str], dest: Path, spec: str, shot: int, min_bytes: int) -> Optional[Path]:
    try:
        import requests
    except ImportError:
        ERRORES_DESCARGA[(shot, dest.name)] = "falta el paquete requests (pip install requests)"
        return None
    motivos = []
    for pat in url_patterns:
        url = pat.format(base=GOLEM_SHOTS_URL, shot=shot, spec=spec, fname=dest.name)
        donde = url.split(f"/{shot}/", 1)[-1]
        try:
            r = requests.get(url, timeout=30)
            if r.status_code != 200:
                motivos.append(f"{donde}: HTTP {r.status_code}")
                continue
            if len(r.content) < min_bytes:
                motivos.append(f"{donde}: respuesta de solo {len(r.content)} bytes")
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(dest.name + ".parcial")
            tmp.write_bytes(r.content)
            if archivo_valido(tmp, dest.name):
                tmp.replace(dest)
                ERRORES_DESCARGA.pop((shot, dest.name), None)
                return dest
            if dest.name == DUMP and b"Setting spectrometer" in r.content:
                tmp.replace(dest.with_name(DUMP + INCOMPLETO))
                motivos.append(f"{donde}: dump sin la estadística de adquisición (guardado como {DUMP}{INCOMPLETO})")
                break
            tmp.unlink(missing_ok=True)
            motivos.append(f"{donde}: no es un {'HDF5 válido' if dest.name.endswith('.h5') else 'archivo válido'} "
                           f"(¿página de error?)")
        except Exception as e:
            motivos.append(f"{donde}: {type(e).__name__} ({str(e)[:80]})")
    ERRORES_DESCARGA[(shot, dest.name)] = " · ".join(motivos) or "ninguna dirección respondió"
    return None


PLASMA_URL = "{base}/{shot}/Diagnostics/PlasmaDetection/Results/{q}"


def plasma_detection(base_dir, shot: int, auto_download: bool = True) -> Optional[Tuple[float, float]]:
    d = shot_dir(base_dir, shot)
    val = {}
    for q in ("t_plasma_start", "t_plasma_end", "b_plasma"):
        f = d / f"PlasmaDetection_{q}.txt"
        if not f.exists() and auto_download:
            try:
                import requests
                r = requests.get(PLASMA_URL.format(base=GOLEM_SHOTS_URL, shot=shot, q=q), timeout=15)
                if r.status_code == 200 and len(r.content) < 64 and not r.content.lstrip().startswith(b"<"):
                    d.mkdir(parents=True, exist_ok=True)
                    f.write_bytes(r.content)
            except Exception:
                pass
        try:
            val[q] = float(f.read_text().strip())
        except Exception:
            val[q] = None
    t0, t1, b = val["t_plasma_start"], val["t_plasma_end"], val["b_plasma"]
    if t0 is None or t1 is None or (b is not None and b == 0) or t0 < 0 or not t1 > t0:
        return None
    return float(t0), float(t1)


def errores_descarga(shot: int) -> Dict[str, str]:
    return {f: m for (s, f), m in ERRORES_DESCARGA.items() if s == shot}


def get_h5(base_dir, shot: int, spec: str, auto_download: bool = True) -> Optional[Path]:
    fname = SPECTROMETER_FILES[spec]
    p = find_local(base_dir, shot, fname)
    if p is None and auto_download:
        p = download(H5_URL_PATTERNS, shot_dir(base_dir, shot) / fname, spec, shot, 1000)
    return p


def get_dump_text(base_dir, shot: int, auto_download: bool = True) -> str:
    p = find_local(base_dir, shot, DUMP)
    if p is None:
        inc = shot_dir(base_dir, shot) / (DUMP + INCOMPLETO)
        if inc.exists():
            ERRORES_DESCARGA[(shot, DUMP)] = f"el dump de GOLEM no trae la estadística de adquisición (se usa {inc.name})"
            return inc.read_text(errors="replace")
    if p is None and auto_download:
        p = download(DUMP_URL_PATTERNS, shot_dir(base_dir, shot) / DUMP, "", shot, 100)
        if p is None and (shot_dir(base_dir, shot) / (DUMP + INCOMPLETO)).exists():
            return (shot_dir(base_dir, shot) / (DUMP + INCOMPLETO)).read_text(errors="replace")
    return p.read_text(errors="replace") if p else ""


def load_h5(path: Path) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    with h5py.File(path, "r") as h5:
        wl = np.asarray(h5["Wavelengths"][:], dtype=float)
        spectra = np.asarray(h5["Spectra"][:], dtype=float)
        td = np.asarray(h5["TimeDifferences"][:], dtype=float) if "TimeDifferences" in h5 else None
    return wl, spectra, td


FRAME0_REF_MS = 2.0


from spectral_id.rutas import SHOTS_LAMPARA_CSV


def luz_de_lineas_por_foto(spectra: np.ndarray, ventana_px: int = 101, k_sigma: float = 5.0) -> np.ndarray:
    out = []
    for y in np.asarray(spectra, dtype=float):
        r = y - median_filter(y, size=ventana_px, mode="nearest")
        s = 1.4826 * np.median(np.abs(np.diff(r))) / np.sqrt(2) + 1e-9
        out.append(float(r[r > k_sigma * s].sum()))
    return np.asarray(out)


def luz_constante(spectra) -> Optional[bool]:
    if spectra is None or len(spectra) < LAMPARA_MIN_FOTOS:
        return None
    L = luz_de_lineas_por_foto(spectra)
    med = float(np.median(L))
    if med <= 0:
        return False
    return bool(L.min() / med >= LAMPARA_MIN_SOBRE_MEDIANA and np.std(L) / med <= LAMPARA_CV_MAX)


def _tabla_shots_lampara() -> pd.DataFrame:
    try:
        return pd.read_csv(SHOTS_LAMPARA_CSV, comment="#")
    except Exception:
        return pd.DataFrame(columns=["shot", "lampara", "espectrometros", "fuente"])


def shots_lampara_conocidos() -> Dict[int, str]:
    return {int(r.shot): str(r.lampara) for r in _tabla_shots_lampara().itertuples()}


def espectrometros_con_lampara(data: Dict[str, "SpecData"], shot: Optional[int] = None) -> List[str]:
    vistos = {s for s, sd in data.items() if sd.spectra is not None and luz_constante(sd.spectra)}
    if shot is not None:
        T = _tabla_shots_lampara()
        for r in T[T.shot == int(shot)].itertuples():
            vistos |= {s.strip() for s in str(r.espectrometros).split(";") if s.strip() in data}
    return [s for s in data if s in vistos]


def frame_timing(n_frames: int, td_s: Optional[np.ndarray], dump: Dict, fallback_ms: float = 2.0,
                 global_offset_ms: float = 0.0, offset_descarga_ms: float = OFFSET_DESCARGA_MS) -> pd.DataFrame:
    avg = dump.get("average_ms") or fallback_ms
    t_int = dump.get("integration_ms")
    if not t_int:
        ok_td = None
        if td_s is not None and len(td_s) > 1:
            x = np.asarray(td_s[1:], float) * 1e3
            ok_td = x[(x > 0) & (x <= INTERVALO_IMPOSIBLE_MS)]
        t_int = float(np.median(ok_td)) if ok_td is not None and len(ok_td) else (
            avg if avg <= INTERVALO_IMPOSIBLE_MS else fallback_ms)
    delay = dump.get("delay_ms") or 0.0
    aviso_reloj = ""
    if abs(delay) > INTERVALO_IMPOSIBLE_MS:
        aviso_reloj = (f"reloj malo en el dump de GOLEM (retardo {delay:.0f} ms, «Average time» {avg:.0f} ms): se ignora "
                       f"el retardo y se usa el trigger común, como en los demás espectrómetros")
        delay = 0.0
    fuera = np.zeros(n_frames, bool)
    if td_s is not None and len(td_s) == n_frames and n_frames > 1:
        td_ms = np.asarray(td_s, float) * 1e3
        malos = [k for k in range(1, n_frames) if not (0 < td_ms[k] <= INTERVALO_IMPOSIBLE_MS)]
        if malos:
            k0 = max(malos)
            buenos = td_ms[k0 + 1:]
            paso = float(np.median(buenos)) if len(buenos) else avg
            td_ms = td_ms.copy(); td_ms[1:k0 + 1] = paso
            fuera[:k0] = True
            t_end = np.r_[0.0, np.cumsum(td_ms[1:])] - k0 * paso
            src = f"TimeDifferences (H5); frames 0–{k0 - 1} fuera de la descarga (intervalo de {max(td_s[1:]) * 1e3:.0f} ms)"
        else:
            t_end = np.r_[0.0, np.cumsum(td_ms[1:])]
            src = "TimeDifferences (H5)"
    else:
        t_end = np.arange(n_frames, dtype=float) * avg
        src = "Average time (dump)" if dump.get("average_ms") else f"valor de respaldo {fallback_ms} ms"
    t_pc = t_end.copy()
    if AJUSTE_LLEGADA and src.startswith("TimeDifferences") and n_frames > 1:
        a0 = int(np.argmin(fuera)) if fuera.any() else 0
        for k in range(n_frames - 2, a0, -1):
            lim = t_end[k + 1] - t_int
            if t_end[k] - lim > TOLERANCIA_HUECO_MS:
                t_end[k] = lim
        for k in range(a0 + 1, n_frames):
            lim = t_end[k - 1] + t_int
            if lim - t_end[k] > TOLERANCIA_HUECO_MS:
                t_end[k] = lim
    ajuste_llegada = t_pc - t_end
    t_end = t_end + (t_int - FRAME0_REF_MS) + delay + global_offset_ms
    dt_prev = np.r_[np.nan, np.diff(t_end)]
    med = np.nanmedian(dt_prev) if n_frames > 1 else avg
    df = pd.DataFrame({
        "frame": np.arange(n_frames),
        "t_ini_ms": t_end - t_int,
        "t_centro_ms": t_end - t_int / 2.0,
        "t_fin_ms": t_end,
        "dt_prev_ms": dt_prev,
    })
    df["salto"] = df["dt_prev_ms"] > 1.5 * med
    df["fuera_de_descarga"] = fuera
    if fuera.any():
        df.loc[fuera, "salto"] = False
        df.loc[int(np.argmin(fuera)), "salto"] = False
    sin_medir = np.r_[0.0, (t_end[1:] - t_int) - t_end[:-1]]
    sin_medir[(sin_medir < TOLERANCIA_HUECO_MS) | np.r_[True, fuera[:-1]]] = 0.0
    df["ms_sin_medir_antes"] = sin_medir
    df["hora_incierta_ms"] = sin_medir
    df["t_desc_ini_ms"] = df["t_ini_ms"] + offset_descarga_ms
    df["t_desc_centro_ms"] = df["t_centro_ms"] + offset_descarga_ms
    df["t_desc_fin_ms"] = df["t_fin_ms"] + offset_descarga_ms
    df.attrs["offset_descarga_ms"] = offset_descarga_ms
    df.attrs["fuente_tiempo"] = src + (f" · ⚠ {aviso_reloj}" if aviso_reloj else "")
    df.attrs["aviso_reloj"] = aviso_reloj
    df["ajuste_llegada_ms"] = ajuste_llegada
    df.attrs["integration_ms"] = t_int
    n_aj = int((np.abs(ajuste_llegada) > 1e-9).sum())
    if n_aj:
        df.attrs["fuente_tiempo"] = src + f"; {n_aj} frame(s) movidos por llegada tarde al PC (A34)"
    return df


@dataclass
class SpecData:
    spec: str
    path: Optional[str]
    wl_h5: Optional[np.ndarray]
    wl: Optional[np.ndarray]
    spectra: Optional[np.ndarray]
    timing: Optional[pd.DataFrame]
    calib: Optional[Eje]
    dump: Dict
    error: str = ""


def load_spec(base_dir, shot: int, spec: str, cal_csv, dump_all: Dict, auto_download=True,
              fallback_ms=2.0, global_offset_ms=0.0, offset_descarga_ms=OFFSET_DESCARGA_MS) -> SpecData:
    dump = dump_all.get(spec, {})
    path = get_h5(base_dir, shot, spec, auto_download)
    if path is None:
        return SpecData(spec, None, None, None, None, None, None, dump, "sin H5 (no local y no descargable)")
    try:
        wl_h5, spectra, td = load_h5(path)
    except Exception as exc:
        return SpecData(spec, str(path), None, None, None, None, None, dump, f"error leyendo H5: {exc}")
    cal = cargar_eje(cal_csv, spec)
    wl = cal.eje(wl_h5, dump.get("temperature_C"))
    timing = frame_timing(spectra.shape[0], td, dump, fallback_ms, global_offset_ms, offset_descarga_ms)
    return SpecData(spec, str(path), wl_h5, wl, spectra, timing, cal, dump)


def huecos_sin_medir(timing: pd.DataFrame) -> pd.DataFrame:
    cols = ["antes_del_frame", "desde_ms", "hasta_ms", "ms"]
    if timing is None or "ms_sin_medir_antes" not in timing:
        return pd.DataFrame(columns=cols)
    H = timing[timing.ms_sin_medir_antes > 0]
    return pd.DataFrame({"antes_del_frame": H.frame.to_numpy(),
                         "desde_ms": (H.t_desc_ini_ms - H.ms_sin_medir_antes).to_numpy(),
                         "hasta_ms": H.t_desc_ini_ms.to_numpy(),
                         "ms": H.ms_sin_medir_antes.to_numpy()}, columns=cols)


def tramos_medidos(timing: pd.DataFrame, solo_hora_segura: bool = False):
    if timing is None or timing.empty:
        return []
    T = timing[~timing.fuera_de_descarga] if "fuera_de_descarga" in timing else timing
    if solo_hora_segura and "hora_incierta_ms" in T:
        T = T[T.hora_incierta_ms == 0]
        tramos = []
        prev_fin = None
        for r in T.itertuples():
            seguido = prev_fin is not None and r.t_desc_ini_ms - prev_fin < TOLERANCIA_HUECO_MS
            if tramos and seguido:
                tramos[-1][1] = max(tramos[-1][1], r.t_desc_fin_ms)
            else:
                tramos.append([r.t_desc_ini_ms, r.t_desc_fin_ms])
            prev_fin = r.t_desc_fin_ms
        return [tuple(t) for t in tramos]
    tramos = []
    for r in T.itertuples():
        if tramos and getattr(r, "ms_sin_medir_antes", 0.0) == 0.0:
            tramos[-1][1] = max(tramos[-1][1], r.t_desc_fin_ms)
        else:
            tramos.append([r.t_desc_ini_ms, r.t_desc_fin_ms])
    return [tuple(t) for t in tramos]


def medido_en(timing: pd.DataFrame, t_ms, solo_hora_segura: bool = False) -> np.ndarray:
    t = np.asarray(t_ms, dtype=float)
    ok = np.zeros(t.shape, bool)
    for a, b in tramos_medidos(timing, solo_hora_segura):
        ok |= (t >= a) & (t <= b)
    return ok


def texto_sin_medir(timing: pd.DataFrame) -> str:
    H = huecos_sin_medir(timing)
    if H.empty:
        return ""
    tr = [f"{r.desde_ms:.2f}–{r.hasta_ms:.2f}" for r in H.itertuples()]
    lista = tr[0] if len(tr) == 1 else ", ".join(tr[:-1]) + " y " + tr[-1]
    return f"{H.ms.sum():.2f} ms: {lista} ms"


def texto_hora_incierta(timing: pd.DataFrame) -> str:
    H = huecos_sin_medir(timing)
    return ", ".join(f"frame {int(r.antes_del_frame)} (hasta {r.ms:.2f} ms antes)" for r in H.itertuples())


def timing_table(data: Dict[str, SpecData]) -> pd.DataFrame:
    rows = []
    for s, sd in data.items():
        d = sd.dump
        r = dict(espectrometro=s, serial=d.get("serial"), frames=None, integracion_ms=d.get("integration_ms"),
                 average_ms=d.get("average_ms"), delay_ms=d.get("delay_ms"), temperatura_C=d.get("temperature_C"),
                 fuente_tiempo=None, sin_medir=None, calibracion=(sd.calib.regla.fuente if sd.calib else None), error=sd.error)
        if sd.timing is not None:
            tm = sd.timing
            r.update(frames=len(tm), fuente_tiempo=tm.attrs.get("fuente_tiempo"),
                     integracion_ms=tm.attrs.get("integration_ms", r["integracion_ms"]),
                     sin_medir=texto_sin_medir(tm) or "—")
        rows.append(r)
    return pd.DataFrame(rows)


def frame_at_time(timing: pd.DataFrame, t_ms: float) -> int:
    inside = timing[(timing.t_ini_ms <= t_ms) & (t_ms < timing.t_fin_ms)]
    if not inside.empty:
        return int(inside.frame.iloc[0])
    return int(timing.frame.iloc[(timing.t_centro_ms - t_ms).abs().argmin()])


HUB = "IRVISUV"


def instrument_fwhm_nm(sd: SpecData) -> float:
    if sd.calib and sd.calib.regla.fwhm_lamp_nm:
        return float(sd.calib.regla.fwhm_lamp_nm)
    return float(2.0 * abs(np.median(np.diff(sd.wl))))


_ANCHO_LOCAL = {}


def _tabla_ancho_local():
    if "t" not in _ANCHO_LOCAL:
        from . import rutas
        try:
            T = pd.read_csv(rutas.ANCHO_LOCAL_CSV)
            _ANCHO_LOCAL["t"] = {e: (g.px.to_numpy(float), g.fwhm_px.to_numpy(float), g.extrapolado.to_numpy(bool))
                                 for e, g in T.sort_values("px").groupby("espectrometro")}
        except (FileNotFoundError, OSError):
            _ANCHO_LOCAL["t"] = {}
    return _ANCHO_LOCAL["t"]


def instrument_fwhm_px_local(sd: SpecData, px) -> np.ndarray:
    px = np.asarray(px, float)
    T = _tabla_ancho_local().get(sd.spec)
    if T is None:
        wl = np.asarray(sd.wl, float)
        d = np.abs(np.gradient(wl))
        k = RAZON_REGLA_ANCHO.get(sd.spec, 1.0)
        return k * instrument_fwhm_nm(sd) / np.interp(px, np.arange(len(wl), dtype=float), d)
    return np.interp(px, T[0], T[1])


def ancho_local_extrapolado(sd: SpecData, px) -> bool:
    T = _tabla_ancho_local().get(sd.spec)
    return bool(T is not None and np.interp(float(px), T[0], T[2].astype(float)) >= 0.5)


def instrument_fwhm_nm_local(sd: SpecData, lam: float) -> float:
    px = nm_to_px(sd, lam)
    if not np.isfinite(px):
        return instrument_fwhm_nm(sd)
    wl = np.asarray(sd.wl, float)
    i = int(np.clip(round(px), 1, len(wl) - 2))
    return float(instrument_fwhm_px_local(sd, px)) * abs(wl[i + 1] - wl[i - 1]) / 2


_PERFIL = {}


def perfil_instrumento(sd: SpecData, px: float):
    if "t" not in _PERFIL:
        from . import rutas
        try:
            T = pd.read_csv(rutas.PERFIL_CSV)
            _PERFIL["t"] = {e: [(float(pc), g.sort_values("offset_px").offset_px.to_numpy(float),
                                 g.sort_values("offset_px").valor.to_numpy(float), float(g.fwhm_px.iloc[0]))
                                for pc, g in h.groupby("px_centro")] for e, h in T.groupby("espectrometro")}
        except (FileNotFoundError, OSError):
            _PERFIL["t"] = {}
    z = _PERFIL["t"].get(sd.spec)
    if not z:
        return None
    pc, o, v, fw = min(z, key=lambda t: abs(t[0] - px))
    return o, v, fw


def tiene_ancho_local(sd: SpecData) -> bool:
    return sd.spec in _tabla_ancho_local()


def nm_to_px(sd: SpecData, lam: float) -> float:
    px = np.arange(len(sd.wl), dtype=float)
    wl = sd.wl if sd.wl[-1] > sd.wl[0] else sd.wl[::-1]
    pxs = px if sd.wl[-1] > sd.wl[0] else px[::-1]
    return float(np.interp(lam, wl, pxs, left=np.nan, right=np.nan))
