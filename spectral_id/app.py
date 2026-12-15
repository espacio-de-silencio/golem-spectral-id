from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import pandas as pd

CONFIG = Path.home() / ".golem_spectral_id.json"
URL_IP = "http://golem.fjfi.cvut.cz/shots/{shot}/Diagnostics/BasicDiagnostics/Results/Ip.csv"
GASES = ("auto", "H", "He", "H+He")


def _leer_config() -> dict:
    try:
        return json.loads(CONFIG.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _guardar_config(c: dict) -> None:
    try:
        CONFIG.write_text(json.dumps(c, ensure_ascii=False, indent=1), encoding="utf-8")
    except OSError:
        pass


def bajar_ip(shot: int, carpeta: str, timeout: float = 10.0):
    ruta = Path(carpeta) / f"shot_{int(shot)}" / "Ip.csv"
    try:
        if ruta.exists():
            d = pd.read_csv(ruta)
        else:
            import io
            import requests
            r = requests.get(URL_IP.format(shot=int(shot)), timeout=timeout)
            r.raise_for_status()
            d = pd.read_csv(io.StringIO(r.text), header=None, names=["time_ms", "Ip"])
            ruta.parent.mkdir(parents=True, exist_ok=True)
            d.to_csv(ruta, index=False)
        d = d[["time_ms", "Ip"]].apply(pd.to_numeric, errors="coerce").dropna()
        return d if len(d) else None
    except Exception as e:
        print(f"[spectral_id] shot {shot}: sin Ip ({e})", flush=True)
        return None


def gas_del_shot(shot: int, gas_elegido: str, bitacora):
    if gas_elegido and gas_elegido != "auto":
        return gas_elegido, "elegido a mano"
    if bitacora is not None:
        f = bitacora[bitacora.shot == int(shot)]
        if len(f):
            g = str(f.gas.iloc[0] or "").strip()
            if g and g.lower() != "no":
                from .gas import gas_normalizado
                return gas_normalizado(g), f"bitácora PUC («{g}»)"
    return None, "GOLEM (gas pedido)"


class Inicio(tk.Tk):

    def __init__(self):
        super().__init__()
        from .pantalla import escala_tk
        escala_tk(self)
        self.title("GOLEM spectral_id")
        self.cfg = _leer_config()
        self.bitacora = None
        f = tk.Frame(self, padx=12, pady=10)
        f.pack(fill=tk.BOTH, expand=True)

        tk.Label(f, text="Shot:").grid(row=0, column=0, sticky="e")
        self.ent = tk.Entry(f, width=10)
        self.ent.grid(row=0, column=1, sticky="w", padx=4)
        self.ent.bind("<Return>", lambda e: self.analizar())
        tk.Button(f, text="Analizar", command=self.analizar).grid(row=0, column=2, padx=4)
        tk.Button(f, text="Shot info", command=self.shot_info).grid(row=0, column=3, padx=4)

        tk.Label(f, text="Gas:").grid(row=1, column=0, sticky="e", pady=4)
        self.gas = tk.StringVar(value=self.cfg.get("gas", "auto"))
        ttk.Combobox(f, textvariable=self.gas, values=GASES, width=8, state="readonly").grid(row=1, column=1, sticky="w",
                                                                                         padx=4)
        tk.Label(f, text="auto = bitácora del grupo o, si no, el gas que pidió GOLEM", fg="#666666").grid(
            row=1, column=2, columnspan=2, sticky="w")

        tk.Label(f, text="Carpeta de datos:").grid(row=2, column=0, sticky="e")
        self.carpeta = tk.StringVar(value=self.cfg.get("carpeta", os.getcwd()))
        tk.Entry(f, textvariable=self.carpeta, width=46).grid(row=2, column=1, columnspan=2, sticky="we", padx=4)
        tk.Button(f, text="Cambiar…", command=self._elegir_carpeta).grid(row=2, column=3, padx=4)

        tk.Label(f, text="Bitácora (opcional):").grid(row=3, column=0, sticky="e", pady=4)
        self.lbl_b = tk.Label(f, text="—", anchor="w", fg="#333333")
        self.lbl_b.grid(row=3, column=1, columnspan=2, sticky="we", padx=4)
        tk.Button(f, text="Elegir…", command=lambda: self._cargar_bitacora(elegir=True)).grid(row=3, column=3, padx=4)

        self.estado = tk.Label(f, text="Escribe un número de shot y presiona Analizar (o Enter).", anchor="w",
                               fg="#666666")
        self.estado.grid(row=4, column=0, columnspan=4, sticky="we", pady=(8, 0))
        f.columnconfigure(2, weight=1)
        self._cargar_bitacora(elegir=False)
        self.ent.focus_set()
        self.protocol("WM_DELETE_WINDOW", self.cerrar)

    def cerrar(self):
        self._guardar()
        self.quit()
        self.destroy()

    def _elegir_carpeta(self):
        d = filedialog.askdirectory(parent=self, initialdir=self.carpeta.get(), title="Carpeta de datos")
        if d:
            self.carpeta.set(d)

    def _cargar_bitacora(self, elegir: bool):
        ruta = self.cfg.get("bitacora")
        if elegir:
            ruta = filedialog.askopenfilename(parent=self, title="Bitácora GOLEM-PUC (CSV o Excel)",
                                              filetypes=[("Bitácora", "*.csv *.xlsx"), ("Todos", "*.*")])
        if not ruta or not os.path.exists(ruta):
            return
        try:
            from shot_info.bitacora import cargar_bitacora
            self.bitacora = cargar_bitacora(ruta)
            self.cfg["bitacora"] = os.path.abspath(ruta)
            self.lbl_b.config(text=f"{os.path.basename(ruta)} ({len(self.bitacora)} shots)")
            self._guardar()
        except Exception as e:
            messagebox.showerror("Bitácora", f"No pude leer {os.path.basename(ruta)}:\n{e}", parent=self)

    def _guardar(self):
        self.cfg.update(gas=self.gas.get(), carpeta=self.carpeta.get())
        _guardar_config(self.cfg)

    def _shot(self):
        try:
            return int(str(self.ent.get()).strip())
        except ValueError:
            messagebox.showwarning("Shot", "Escribe un número de shot (por ejemplo 46484).", parent=self)
            return None

    def analizar(self, shot=None):
        shot = shot or self._shot()
        if not shot:
            return
        carpeta = self.carpeta.get() or "."
        os.makedirs(carpeta, exist_ok=True)
        self._guardar()
        gas, fuente = gas_del_shot(shot, self.gas.get(), self.bitacora)
        self.estado.config(text=f"Shot {shot}: bajando la corriente de plasma (Ip)…")
        from .segundo_plano import en_segundo_plano

        def abrir(ip):
            from .ventana import VentanaAnalisis
            self.estado.config(text=f"Shot {shot} abierto · gas: {gas or 'el de GOLEM'} ({fuente})"
                                    + ("" if ip is not None else " · sin Ip"))
            VentanaAnalisis(self, shot, carpeta=carpeta, gas=gas, ip=ip, fuente_gas=fuente)

        en_segundo_plano(self, lambda: bajar_ip(shot, carpeta), abrir, al_fallar=lambda e: abrir(None))

    def shot_info(self):
        shot = self._shot()
        if not shot:
            return
        from shot_info.ventana import VentanaShotInfo
        VentanaShotInfo(self, shot, self.bitacora, self.carpeta.get() or ".",
                        al_abrir_shot=lambda s: self.analizar(int(s)))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    app = Inicio()
    if argv:
        app.ent.insert(0, argv[0])
        app.after(300, app.analizar)
    app.mainloop()


if __name__ == "__main__":
    main()
