from __future__ import annotations

import os
import tkinter as tk
import webbrowser
from tkinter import messagebox, ttk

import pandas as pd

from .bitacora import buscar_shot, resumen_bitacora, shots_de_la_sesion
from .comparar import comparar
from .golem import ficha_golem

COLS_TABLA = [("shot", 60), ("⭐", 30), ("sesion", 45), ("gas", 70), ("U_Bt_V", 60), ("U_Et_V", 60),
              ("p_req_mPa", 70), ("Ip_max_kA", 70), ("duracion_ms", 80), ("programa_bloque", 160),
              ("observaciones", 420)]


def _f(v, fmt="{:g}"):
    if v is None or (isinstance(v, float) and pd.isna(v)) or (v is pd.NaT):
        return "—"
    try:
        return fmt.format(v)
    except (ValueError, TypeError):
        return str(v)


class VentanaShotInfo(tk.Toplevel):
    def __init__(self, parent, shot: int, bitacora: pd.DataFrame = None, carpeta: str = ".", al_abrir_shot=None):
        super().__init__(parent)
        self.B, self.carpeta, self.al_abrir_shot = bitacora, carpeta, al_abrir_shot
        self.shot = None
        try:
            from spectral_id.pantalla import ajustar
            ajustar(self, 1250, 780)
        except ImportError:
            self.geometry("1250x780")
        barra = self.barra = tk.Frame(self); barra.pack(side=tk.TOP, fill=tk.X)
        tk.Label(barra, text="Shot:").pack(side=tk.LEFT, padx=(6, 2))
        self.ent = tk.Entry(barra, width=8); self.ent.pack(side=tk.LEFT)
        self.ent.bind("<Return>", lambda e: self.mostrar(self.ent.get()))
        tk.Button(barra, text="Ver", command=lambda: self.mostrar(self.ent.get())).pack(side=tk.LEFT, padx=3)
        tk.Button(barra, text="◀", command=lambda: self.mostrar(self.shot - 1)).pack(side=tk.LEFT)
        tk.Button(barra, text="▶", command=lambda: self.mostrar(self.shot + 1)).pack(side=tk.LEFT, padx=(0, 8))
        tk.Button(barra, text="Abrir en la web de GOLEM", command=self._web).pack(side=tk.LEFT, padx=3)
        if al_abrir_shot:
            tk.Button(barra, text="Cargar este shot en la app", command=self._cargar).pack(side=tk.LEFT, padx=3)
        self.lbl = tk.Label(barra, text="", font=("TkDefaultFont", 11, "bold"), anchor="w")
        self.lbl.pack(side=tk.LEFT, padx=10)
        fuente = (f"bitácora: {os.path.basename(bitacora.attrs.get('archivo', ''))}"
                  if bitacora is not None else "sin bitácora PUC (solo datos de GOLEM)")
        tk.Label(barra, text=fuente, fg="#666666").pack(side=tk.RIGHT, padx=6)

        self.nb = ttk.Notebook(self); self.nb.pack(fill=tk.BOTH, expand=True)
        f1 = tk.Frame(self.nb); self.nb.add(f1, text="Resumen")
        self.txt = tk.Text(f1, wrap="word", font=("Courier New", 10))
        sb = tk.Scrollbar(f1, command=self.txt.yview); self.txt.configure(yscrollcommand=sb.set)
        sb.pack(side=tk.RIGHT, fill=tk.Y); self.txt.pack(fill=tk.BOTH, expand=True)
        for tag, kw in (("h", dict(font=("Courier New", 11, "bold"), foreground="#1a237e")),
                        ("ok", dict(foreground="#1b5e20")),
                        ("mal", dict(foreground="#c62828", font=("Courier New", 10, "bold"))),
                        ("gris", dict(foreground="#777777")), ("estrella", dict(foreground="#e65100"))):
            self.txt.tag_configure(tag, **kw)

        f2 = tk.Frame(self.nb); self.nb.add(f2, text="Sesión")
        self.tv_ses = self._tabla(f2)
        f3 = tk.Frame(self.nb); self.nb.add(f3, text="Bitácora")
        fb = tk.Frame(f3); fb.pack(side=tk.TOP, fill=tk.X)
        tk.Label(fb, text="buscar (shot, gas, programa u observación):").pack(side=tk.LEFT, padx=4)
        self.q = tk.StringVar(); e = tk.Entry(fb, textvariable=self.q, width=30); e.pack(side=tk.LEFT)
        e.bind("<KeyRelease>", lambda ev: self._llenar_bitacora())
        self.solo_estrella = tk.BooleanVar(value=False)
        tk.Checkbutton(fb, text="solo ⭐ destacadas", variable=self.solo_estrella,
                       command=self._llenar_bitacora).pack(side=tk.LEFT, padx=8)
        self.lbl_ses = tk.Label(f3, text="", justify="left", anchor="w", font=("Courier New", 9))
        self.lbl_ses.pack(side=tk.TOP, fill=tk.X, padx=4)
        self.tv_bit = self._tabla(f3)
        self._llenar_bitacora()
        self.mostrar(shot)

    def _tabla(self, padre):
        cols = [c for c, _ in COLS_TABLA]
        tv = ttk.Treeview(padre, columns=cols, show="headings")
        for c, w in COLS_TABLA:
            tv.heading(c, text=c); tv.column(c, width=w, anchor="w")
        tv.tag_configure("actual", background="#fff3c4")
        tv.tag_configure("sin_plasma", foreground="#888888")
        sb = tk.Scrollbar(padre, command=tv.yview); tv.configure(yscrollcommand=sb.set)
        sb.pack(side=tk.RIGHT, fill=tk.Y); tv.pack(fill=tk.BOTH, expand=True)
        tv.bind("<Double-1>", lambda e, tv=tv: self._doble_clic(tv))
        return tv

    def _filas_en(self, tv, D):
        tv.delete(*tv.get_children())
        for r in D.itertuples():
            prog = str(r.programa_bloque).replace("\n", " ") if pd.notna(r.programa_bloque) else ""
            vals = [r.shot, "⭐" if r.destacado else "", r.sesion,
                    r.gas + (f" ({r.calibracion} calib)" if r.calibracion else ""),
                    _f(r.U_Bt_V), _f(r.U_Et_V), _f(r.p_req_mPa), _f(r.Ip_max_kA), _f(r.duracion_ms), prog,
                    str(r.observaciones or "").replace("\n", " · ")[:200]]
            tags = (("actual",) if r.shot == self.shot else ()) + (() if r.plasma else ("sin_plasma",))
            tv.insert("", "end", iid=str(r.shot), values=vals, tags=tags)

    def _llenar_bitacora(self):
        if self.B is None:
            return
        D = self.B
        q = self.q.get().strip().lower()
        if q:
            texto = (D.shot.astype(str) + " " + D.gas.fillna("") + " " + D.programa_bloque.fillna("").astype(str) + " "
                     + D.observaciones.fillna("") + " " + D.analisis.fillna("")).str.lower()
            D = D[texto.str.contains(q, regex=False)]
        if self.solo_estrella.get():
            D = D[D.destacado]
        self._filas_en(self.tv_bit, D)
        R = resumen_bitacora(self.B)
        self.lbl_ses.config(text="Sesiones: " + "   ".join(
            f"{r.sesion} {r.fecha:%d-%m-%Y} ({r.shots} shots, {r.con_plasma} con plasma, ⭐{r.destacados})"
            for r in R.itertuples() if pd.notna(r.fecha)))

    def _doble_clic(self, tv):
        sel = tv.selection()
        if sel:
            self.mostrar(int(sel[0]))
            self.nb.select(0)

    def mostrar(self, shot):
        try:
            self.shot = int(str(shot).strip())
        except ValueError:
            messagebox.showwarning("Shot info", f"«{shot}» no es un número de shot", parent=self)
            return
        self.ent.delete(0, tk.END); self.ent.insert(0, str(self.shot))
        self.title(f"Shot info · #{self.shot}")
        fila = buscar_shot(self.B, self.shot)
        try:
            self.config(cursor="watch"); self.update_idletasks()
            ficha, err = ficha_golem(self.shot, self.carpeta), None
        except Exception as e:
            ficha, err = None, e
        finally:
            self.config(cursor="")
        self._pintar(fila, ficha, err)
        if self.B is not None:
            self._filas_en(self.tv_ses, shots_de_la_sesion(self.B, self.shot))
            self._llenar_bitacora()
            if str(self.shot) in self.tv_bit.get_children():
                self.tv_bit.see(str(self.shot))

    def _pintar(self, fila, g, err):
        T = self.txt
        T.config(state="normal"); T.delete("1.0", tk.END)
        w = lambda s, tag=None: T.insert(tk.END, s, tag)
        fecha = (g or {}).get("fecha_hora") or (_f(fila.fecha_sesion, "{:%Y-%m-%d}") if fila is not None else "")
        gas = (fila.gas if fila is not None else None) or ((g or {}).get("gas_pedido") or "?")
        self.lbl.config(text=f"#{self.shot} · {fecha} · {gas}" + (" · ⭐ destacada" if fila is not None and fila.destacado else ""))

        w("BITÁCORA GOLEM-PUC\n", "h")
        if fila is None:
            w("  Este shot no está en la bitácora del grupo.\n\n" if self.B is not None else
              "  No hay bitácora cargada.\n\n", "gris")
        else:
            if fila.destacado:
                w("  ⭐ Descarga destacada por el grupo\n", "estrella")
            w(f"  Sesión {fila.sesion} ({fila.sesion_shots} con plasma / total) · {_f(fila.fecha_sesion, '{:%d-%m-%Y}')}\n")
            w(f"  Equipo: {fila.equipo}\n")
            if fila.diag_ok:
                w(f"  Diagnósticos que funcionaron en la sesión: {fila.diag_ok}\n", "ok")
            if fila.diag_fallas:
                w(f"  Diagnósticos que FALLARON en la sesión: {fila.diag_fallas}\n", "mal")
            prog = fila.programa_bloque if pd.notna(fila.programa_bloque) else None
            if prog:
                w(f"  Programa (bloque): {str(prog).replace(chr(10), ' ')}"
                  + ("" if pd.notna(fila.programa) else "   (heredado de la fila anterior del bloque)") + "\n")
            w(f"  Gas: {fila.gas}" + (f" · shot de calibración ({fila.calibracion})" if fila.calibracion else "")
              + f" · control de posición: {fila.pos_ctrl or '—'}\n")
            w(f"  Análisis del grupo: τE = {_f(fila.tauE_ms)} ms · ⟨Bt⟩ = {_f(fila.Bt_medio_T)} T · ⟨Ip⟩ = "
              f"{_f(fila.Ip_medio_kA)} kA · ⟨ne⟩ = {_f(fila.ne_medio_m3)} (hoja: m⁻³) · ⟨Te⟩ = {_f(fila.Te_medio_eV)} eV · "
              f"segmento {_f(fila.segmento_ms)} ms\n")
            if fila.observaciones:
                w("  Observaciones:\n", "h"); w("    " + str(fila.observaciones).replace("\n", "\n    ") + "\n")
            if fila.analisis:
                w("  [ANALYSIS]:\n", "h"); w("    " + str(fila.analisis).replace("\n", "\n    ") + "\n")
            refs = [f"{n}: {v}" for n, v in (("Ip(t)", fila.ref_Ip), ("cámaras", fila.ref_camaras), ("τE GOLEM", fila.ref_tauE))
                    if v and pd.notna(v)]
            if refs:
                w("  Referencias en la hoja: " + " · ".join(refs) + "  («Imagen» = imagen pegada en la hoja)\n", "gris")
            w("\n")

        w("BASE DE DATOS DE GOLEM\n", "h")
        if g is None:
            w(f"  No se pudo leer: {err}\n\n", "mal")
        else:
            w(f"  Fecha y hora: {g.get('fecha_hora') or '—'} · sesión GOLEM {g.get('sesion_id') or '—'}\n")
            w(f"  Misión: {g.get('mision') or '—'}\n")
            w(f"  Comentario del operador: {g.get('comentario') or '—'}\n")
            w(f"  Plasma: {'sí' if (g.get('hubo_plasma') or 0) >= 0.5 else 'no'}"
              + (f" · de {_f(g.get('t_plasma_inicio_ms'))} a {_f(g.get('t_plasma_fin_ms'))} ms "
                 f"({_f(g.get('duracion_plasma_ms'))} ms)" if g.get('duracion_plasma_ms') else "") + "\n")
            modo = g.get("modo_gas")
            w(f"  Gas pedido: {g.get('gas_pedido') or '—'} · modo de llenado: "
              + ({"U_v": f"voltaje de válvula U_v = {_f(g.get('U_valvula_V'))} V",
                  "p_wg": f"presión p_WG = {_f(g.get('p_wg_pedida_mPa'))} mPa"}.get(modo, str(modo)))
              + f" · cámara: {_f(g.get('p_camara_antes_mPa'))} mPa antes del gas, {_f(g.get('p_camara_pre_mPa'))} mPa "
                f"con gas · T después: {_f(g.get('T_camara_despues_C'))} °C\n")
            w(f"  U_loop: medio {_f(g.get('U_loop_medio_V'))} V, máx {_f(g.get('U_loop_max_V'))} V\n")
            E = g.get("espectrometros") or {}
            if E:
                w("  Espectrómetros (DumpedCommunication.txt):\n")
                for a in ("UV", "VIS", "IRVISUV", "Halpha", "IR"):
                    if a in E:
                        e = E[a]
                        w(f"    {a:8s} {e.get('serial', ''):10s} integración {_f(e.get('t_integracion_ms'))} ms · "
                          f"{_f(e.get('n_espectros'))} espectros · promedio real {_f(e.get('t_promedio_ms'), '{:.3f}')} ms · "
                          f"retardo {_f(e.get('retardo_ms'), '{:+.3f}')} ms · {_f(e.get('temperatura_C'), '{:.1f}')} °C\n")
                faltan = [a for a in ("UV", "VIS", "IRVISUV", "Halpha", "IR") if a not in E]
                if faltan:
                    w(f"    sin registro: {', '.join(faltan)}\n", "mal")
            else:
                w("  Espectrómetros: sin DumpedCommunication.txt en este shot\n", "gris")
            w("\n")

        if fila is not None or g is not None:
            w("COMPARACIÓN BITÁCORA ↔ GOLEM   (✓ coincide · ⚠ difiere · · no comparable o falta)\n", "h")
            C = comparar(fila, g)
            for r in C.itertuples():
                tag = {"✓": "ok", "⚠": "mal"}.get(r.estado, "gris")
                w(f"  {r.estado} {r.magnitud:40s} {r.bitacora_PUC:>26s}   {r.GOLEM:>26s}", tag)
                w(f"   {r.nota}\n" if r.nota else "\n", "gris")
            w("\n")

        res, gas_b = None, None
        try:
            from spectral_id import analisis_shot as co
            if fila is not None and fila.gas and str(fila.gas).lower() != "no":
                gas_b = co.ac2.gas_normalizado(fila.gas)
            res = (co.obtener_si_esta(self.shot, self.carpeta, gas=gas_b) if gas_b else None) \
                or co.obtener_si_esta(self.shot, self.carpeta)
        except Exception:
            pass
        w("IDENTIFICACIÓN ESPECTRAL (spectral_id completo)\n", "h")
        if gas_b and "+" in gas_b:
            w(f"  Mezcla según la bitácora: spectral_id usa {gas_b} (anclas de λ e iones conocidos de los dos gases); "
              f"GOLEM registra solo {((g or {}).get('gas_pedido') or '?')}.\n", "estrella")
        if res is None:
            w("  Aún no calculada para este shot (botón «Spectral analysis» de la app).\n", "gris")
        else:
            A = res.asignaciones
            dec = A[A.estado_corto.isin(co.DECIDIDOS)].sort_values("snr_max", ascending=False)
            w(f"  gas usado: {res.gas or '?'} · {len(A)} candidatos · {len(dec)} decididos:\n")
            w("    " + ", ".join(f"{m} ({e})" for m, e in zip(dec.mejor.astype(str), dec.estado_corto)) + "\n")
        T.config(state="disabled")

    def _web(self):
        webbrowser.open(f"http://golem.fjfi.cvut.cz/shots/{self.shot}/")

    def _cargar(self):
        if self.al_abrir_shot:
            self.al_abrir_shot(self.shot)
