from __future__ import annotations

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from . import analisis_shot as co
from .segundo_plano import en_segundo_plano

COLOR_ESTADO = {"asignada": "#1b5e20", "probable": "#2e7d32", "ambigua": "#ef6c00", "compatible": "#455a64",
                "1 frame": "#9e9e9e", "mezcla": "#6a1b9a", "sin asignar": "#9e9e9e"}
COLOR_IMPULSO = "#d63384"
COLOR_SEL = "#00acc1"
COLOR_ESP = {"UV": "#6a1b9a", "VIS": "#1565c0", "IRVISUV": "#2e7d32", "Halpha": "#c62828", "IR": "#ef6c00"}
FILTROS = {"Decididas (asignada / probable / ambigua)": ("asignada", "probable", "ambigua"),
           "Compatibles": ("compatible",),
           "Sin decidir (1 frame / mezcla / sin asignar)": ("1 frame", "mezcla", "sin asignar"),
           "Todas": tuple(COLOR_ESTADO),
           "1 frame: probable rayo X": "clase:rayo X",
           "1 frame: posible ruido del detector": "clase:ruido",
           "1 frame: posible línea real": "clase:línea real",
           "Solo en la suma de frames": "solo_suma"}


COLOR_RUIDO = "#a0a0a0"


def _g(r, k, d=""):
    v = r.get(k, d) if isinstance(r, pd.Series) else getattr(r, k, d)
    return "" if (isinstance(v, float) and np.isnan(v)) or str(v) in ("nan", "None") else v


from .resumen import clase_rx


def filtrar(A: pd.DataFrame, fl) -> pd.DataFrame:
    if A.empty:
        return A
    if isinstance(fl, str) and fl.startswith("clase:"):
        return A[np.array([clase_rx(r) == fl[6:] for r in A.itertuples()], dtype=bool)]
    if fl == "solo_suma":
        return A[A.solo_suma.astype(str).isin(["débil", "hombro"])] if "solo_suma" in A else A.iloc[:0]
    return A[A.estado_corto.isin(fl)]


def tag_fila(r) -> str:
    k = clase_rx(r)
    return "posible_impulso" if k == "rayo X" else ("clase_ruido" if k == "ruido" else str(r.estado_corto))


def nota_corta(r) -> str:
    out = []
    c = clase_rx(r)
    if c == "rayo X":
        f, v = bool(_g(r, "posible_impulso", False)), str(_g(r, "clase_1frame")) == "rayo X"
        out.append("probable rayo X (" + ("forma y a la vez" if f and v else "forma" if f else "a la vez") + ")")
    elif c:
        out.append({"ruido": "posible ruido", "línea real": "¿línea real? (1 frame)"}[c])
    ss = str(getattr(r, "solo_suma", "") or "")
    if ss and ss not in ("nan", "None"):
        out.append(f"solo en la suma ({ss})")
    e = str(getattr(r, "estructura", "") or "")
    if e and e not in ("nan", "None"):
        from .estructuras import corto
        out.append(corto(e))
    return " · ".join(out)


class _Tooltips:

    def __init__(self, canvas, radio_px: float = 8):
        self.canvas, self.radio = canvas, radio_px
        self.grupos, self.anot = [], None
        canvas.mpl_connect("motion_notify_event", self._mover)
        canvas.mpl_connect("button_press_event", self._clic)

    def limpiar(self):
        self.grupos, self.anot = [], None

    def agregar(self, ax, xs, ys, textos, al_clic=None):
        if len(xs):
            self.grupos.append((ax, np.asarray(xs, float), np.asarray(ys, float), list(textos), al_clic))

    def _cercano(self, ev):
        mejor = None
        for g in self.grupos:
            ax = g[0]
            if ev.inaxes is not ax:
                continue
            pts = ax.transData.transform(np.column_stack([g[1], g[2]]))
            d = np.hypot(pts[:, 0] - ev.x, pts[:, 1] - ev.y)
            i = int(np.argmin(d))
            if d[i] <= self.radio and (mejor is None or d[i] < mejor[0]):
                mejor = (d[i], g, i)
        return mejor

    def _mover(self, ev):
        m = self._cercano(ev) if ev.inaxes is not None else None
        if self.anot is not None:
            try:
                self.anot.remove()
            except Exception:
                pass
            self.anot = None
        if m is not None:
            _, (ax, xs, ys, txt, _c), i = m
            fx = (ax.transData.transform((xs[i], ys[i]))[0] - ax.bbox.x0) / max(ax.bbox.width, 1)
            self.anot = ax.annotate(txt[i], (xs[i], ys[i]), xytext=(-12 if fx > 0.6 else 12, 10),
                                    textcoords="offset points", ha="right" if fx > 0.6 else "left", va="bottom",
                                    fontsize=8, zorder=50, annotation_clip=False,
                                    bbox=dict(boxstyle="round", fc="#fffde7", ec="0.4", alpha=0.95))
        self.canvas.draw_idle()

    def _clic(self, ev):
        if ev.button != 1 or ev.dblclick or ev.inaxes is None:
            return
        tb = getattr(self.canvas, "toolbar", None)
        if tb is not None and getattr(tb, "mode", ""):
            return
        m = self._cercano(ev)
        if m is not None and m[1][4] is not None:
            m[1][4](m[2])


def _dibujar_curva(ax, t, I, sig, sat, detect, color, label, normalizar=False, timing=None):
    esc = float(np.nanmax(I)) if normalizar and np.nanmax(I) > 0 else 1.0
    y, e = np.asarray(I, float) / esc, np.asarray(sig, float) / esc
    t = np.asarray(t, float)
    if timing is not None and len(timing) == len(t):
        if "fuera_de_descarga" in timing:
            fuera = timing.fuera_de_descarga.to_numpy(bool)
            y, e = np.where(fuera, np.nan, y), np.where(fuera, np.nan, e)
        corte = timing.ms_sin_medir_antes.to_numpy() > 0 if "ms_sin_medir_antes" in timing else np.zeros(len(t), bool)
        tl, yl = [], []
        for k in range(len(t)):
            if corte[k]:
                tl.append(np.nan); yl.append(np.nan)
            tl.append(t[k]); yl.append(y[k])
        ax.plot(tl, yl, "-", color=color, lw=1.2, label=label, alpha=0.9)
        ax.hlines(y, timing.t_desc_ini_ms.to_numpy(), timing.t_desc_fin_ms.to_numpy(), color=color, lw=3, alpha=0.35)
        if "hora_incierta_ms" in timing:
            inc = timing.hora_incierta_ms.to_numpy()
            for k in np.where(inc > 0)[0]:
                if np.isfinite(y[k]):
                    ax.plot([t[k] - inc[k], t[k]], [y[k], y[k]], ":", color=color, lw=1.4, alpha=0.9)
                    ax.plot(t[k] - inc[k], y[k], "|", color=color, ms=9, mew=1.4)
    else:
        ax.plot(t, y, "-", color=color, lw=1.2, label=label, alpha=0.9)
    ax.errorbar(t, y, yerr=e, fmt="none", ecolor=color, elinewidth=1, capsize=2, alpha=0.6)
    det = np.asarray(detect, bool)
    ax.plot(t[det], y[det], "o", ms=6, color=color)
    ax.plot(t[~det], y[~det], "o", ms=5, mfc="white", mec=color, alpha=0.45)
    if np.any(sat):
        ax.plot(t[sat], y[sat], "o", mfc="none", mec="k", ms=11, mew=1)
    ax.axhline(0, color="0.6", lw=0.6)
    return y, e


def _sombrear_huecos(ax, timing, esp=""):
    from . import datos
    H = datos.huecos_sin_medir(timing)
    for i, r in enumerate(H.itertuples()):
        ax.axvspan(r.desde_ms, r.hasta_ms, color="0.85", zorder=0, lw=0)
        ax.text((r.desde_ms + r.hasta_ms) / 2, 0.98 if i % 2 == 0 else 0.88, f"{esp} sin medir o corrido\n{r.desde_ms:.2f}–{r.hasta_ms:.2f} ms".strip(),
                transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=7, color="0.35")
    return H


class VentanaAnalisis(tk.Toplevel):
    def __init__(self, parent, shot: int, carpeta: str = ".", gas=None, ip=None, fuente_gas: str = ""):
        super().__init__(parent)
        self.shot, self.carpeta, self.gas, self.fuente_gas = int(shot), carpeta, gas, fuente_gas
        self.ip = ip if (ip is not None and len(ip) and {"time_ms", "Ip"} <= set(ip.columns)) else None
        self.res = None
        self.title(f"Spectral analysis · shot {self.shot} · spectral_id completo")
        try:
            from .pantalla import ajustar
            ajustar(self, 1450, 820)
        except ImportError:
            self.geometry("1450x820")

        barra = tk.Frame(self); barra.pack(side=tk.TOP, fill=tk.X)
        self.estado = tk.Label(barra, text="", anchor="w"); self.estado.pack(side=tk.LEFT, padx=6)
        self.prog = ttk.Progressbar(barra, mode="indeterminate", length=160); self.prog.pack(side=tk.LEFT, padx=6)
        tk.Button(barra, text="Export table (CSV)", command=self._exportar_csv).pack(side=tk.RIGHT, padx=4, pady=3)
        tk.Button(barra, text="Export detail (TXT)", command=self._exportar_txt).pack(side=tk.RIGHT, padx=4, pady=3)

        self.nb = ttk.Notebook(self); self.nb.pack(fill=tk.BOTH, expand=True)
        self._armar_candidatos()
        self._armar_espectros()
        self._armar_evolucion()
        self._armar_calidad()
        self._armar_fases()
        self._armar_resumen()

        self.protocol("WM_DELETE_WINDOW", self._cerrar)
        self._lanzar()

    def _cerrar(self):
        plt.close(self.fig)
        plt.close(self.fig_e)
        plt.close(self.fig_t)
        plt.close(self.fig_f)
        self.destroy()

    def _lanzar(self):
        self.estado.config(text=f"Analizando el shot {self.shot}: 5 espectrómetros, cruce y asignación "
                                f"(≈ 1 min la primera vez; baja de GOLEM los H5 que falten)…")
        self.prog.start(12)
        import time
        self._t0 = time.time()
        self._tic()
        raiz = self.master if self.master is not None else self
        en_segundo_plano(raiz, lambda: co.correr(self.shot, self.carpeta, gas=self.gas),
                         self._listo, self._fallo)

    def _tic(self):
        import time
        if self.res is not None or not self._vive():
            return
        paso = co.AVANCE.get(self.shot)
        if paso:
            self.estado.config(text=f"Shot {self.shot} · {paso} · {time.time() - self._t0:.0f} s "
                                    f"(registro en shot_{self.shot}/spectral_id_registro.txt)")
        self.after(500, self._tic)

    def _vive(self):
        try:
            return bool(self.winfo_exists())
        except tk.TclError:
            return False

    def _fallo(self, e):
        if not self._vive():
            return
        self.prog.stop(); self.prog.pack_forget()
        self.estado.config(text=f"Error: {e}")
        messagebox.showerror("spectral_id", f"No se pudo analizar el shot {self.shot}:\n{e}", parent=self)

    def _listo(self, x):
        if not self._vive():
            return
        self.prog.stop(); self.prog.pack_forget()
        self.res = x
        from .deteccion import asegurar_posibles_impulsos
        asegurar_posibles_impulsos(x)
        A = x.asignaciones
        n_dec = int(A.estado_corto.isin(co.DECIDIDOS).sum()) if not A.empty else 0
        cl = pd.Series([clase_rx(r) for r in A.itertuples()], dtype=object) if not A.empty else pd.Series([], dtype=object)
        n_rx, n_ru, n_lr = int((cl == "rayo X").sum()), int((cl == "ruido").sum()), int((cl == "línea real").sum())
        n_f = int(A.posible_impulso.sum()) if "posible_impulso" in A else 0
        self.estado.config(text=f"Shot {self.shot} · gas: {x.gas or '?'}"
                                + (f" ({self.fuente_gas})" if self.fuente_gas else "") + f" · {len(A)} candidatos · "
                                f"{n_dec} decididos · 1 frame: {n_rx} probable rayo X (rosado; {n_f} por la forma), "
                                f"{n_ru} posible ruido (gris), {n_lr} ¿línea real?" + (f" · sin H5: {', '.join(x.faltan)}" if x.faltan else ""))
        import time
        tt = []
        for nombre, f in (("resumen", lambda: (self._llenar_resumen(), self.update_idletasks())),
                          ("lista", self._llenar_lista), ("calidad", self._llenar_calidad),
                          ("espectros", self._preparar_espectros), ("evolución", self._preparar_evolucion),
                          ("fases (se lanza en 2.º plano)", lambda: self._calcular_fases(auto=True, fondo=True))):
            t0 = time.perf_counter(); f(); tt.append(f"{nombre} {time.perf_counter() - t0:.1f} s")
        print(f"[spectral_id] shot {self.shot} · al cargar: " + " · ".join(tt), flush=True)

    def _armar_candidatos(self):
        tab = tk.Frame(self.nb); self.nb.add(tab, text="Candidatos"); self._tab_cand = tab
        pw = ttk.PanedWindow(tab, orient=tk.HORIZONTAL); pw.pack(fill=tk.BOTH, expand=True)

        izq = tk.Frame(pw); pw.add(izq, weight=2)
        f = tk.Frame(izq); f.pack(side=tk.TOP, fill=tk.X)
        self.filtro = tk.StringVar(value=list(FILTROS)[0])
        cb = ttk.Combobox(f, textvariable=self.filtro, values=list(FILTROS), state="readonly", width=40)
        cb.pack(side=tk.LEFT, padx=3, pady=3); cb.bind("<<ComboboxSelected>>", lambda e: self._llenar_lista())
        tk.Label(f, text="buscar:").pack(side=tk.LEFT)
        self.buscar = tk.StringVar()
        e = tk.Entry(f, textvariable=self.buscar, width=14); e.pack(side=tk.LEFT, padx=3)
        e.bind("<KeyRelease>", lambda ev: self._llenar_lista())

        cols = ("estado", "mejor", "qué se sabe", "nota", "λ [nm]", "espectrómetros", "SNR", "frames", "ancho / instr.")
        self.tv = ttk.Treeview(izq, columns=cols, show="headings", selectmode="browse")
        for c, w in zip(cols, (90, 110, 170, 190, 75, 150, 60, 50, 85), strict=True):
            self.tv.heading(c, text=c, command=lambda c=c: self._ordenar(c))
            self.tv.column(c, width=w, anchor="w")
        for k, col in COLOR_ESTADO.items():
            self.tv.tag_configure(k, foreground=col)
        self.tv.tag_configure("posible_impulso", foreground=COLOR_IMPULSO)
        self.tv.tag_configure("clase_ruido", foreground=COLOR_RUIDO)
        sb = tk.Scrollbar(izq, orient="vertical", command=self.tv.yview); self.tv.configure(yscrollcommand=sb.set)
        sb.pack(side=tk.RIGHT, fill=tk.Y); self.tv.pack(fill=tk.BOTH, expand=True)
        self.tv.bind("<<TreeviewSelect>>", lambda e: None if self._sel_programatica else self._mostrar_detalle())
        self._sel_programatica = False
        self._cand_sel = None

        der = ttk.PanedWindow(pw, orient=tk.VERTICAL); pw.add(der, weight=5)
        ft = tk.Frame(der); der.add(ft, weight=1)
        self.txt = tk.Text(ft, wrap="none", font=("Courier New", 9), height=12)
        sy = tk.Scrollbar(ft, orient="vertical", command=self.txt.yview)
        sx = tk.Scrollbar(ft, orient="horizontal", command=self.txt.xview)
        self.txt.configure(yscrollcommand=sy.set, xscrollcommand=sx.set)
        sy.pack(side=tk.RIGHT, fill=tk.Y); sx.pack(side=tk.BOTTOM, fill=tk.X); self.txt.pack(fill=tk.BOTH, expand=True)
        self.txt.tag_configure("titulo", font=("Courier New", 11, "bold"))
        self.txt.insert("1.0", "Elige un candidato de la lista.")

        fg = tk.Frame(der); der.add(fg, weight=1)
        fc = tk.Frame(fg); fc.pack(side=tk.TOP, fill=tk.X)
        self.c_norm = tk.BooleanVar(value=False)
        tk.Checkbutton(fc, text="normalizar (solo formas; borra las proporciones)",
                       variable=self.c_norm, command=lambda: self._mostrar_detalle(self._marca_actual)).pack(side=tk.LEFT)
        self._marca_actual = None
        self.fig, self.ax = plt.subplots(figsize=(7, 3.4))
        self.canvas = FigureCanvasTkAgg(self.fig, master=fg)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.tips_c = _Tooltips(self.canvas)
        self._orden = ("SNR", True)

    def _filas(self):
        A = self.res.asignaciones if self.res is not None else pd.DataFrame()
        if A.empty:
            return A
        A = filtrar(A, FILTROS[self.filtro.get()])
        q = self.buscar.get().strip().lower()
        if q:
            m = A.mejor.astype(str).str.lower().str.contains(q, regex=False) | \
                A.lam_obs.map(lambda x: f"{x:.2f}").str.contains(q, regex=False)
            if "identificacion" in A:
                m = m | A.identificacion.astype(str).str.lower().str.contains(q, regex=False)
            A = A[m]
        return A

    def _llenar_lista(self):
        self.tv.delete(*self.tv.get_children())
        A = self._filas()
        if A.empty:
            return
        col, desc = self._orden
        clave = {"estado": "estado_corto", "mejor": "mejor", "qué se sabe": "sabe", "nota": "nota", "λ [nm]": "lam_obs",
                 "espectrómetros": "espectrometros", "SNR": "snr_max", "frames": "n_frames",
                 "ancho / instr.": "ancho_rel"}[col]
        A = A.assign(sabe=(A.nivel.astype(str) + ": " + A.identificacion.astype(str)) if "nivel" in A else "",
                     nota=[nota_corta(r) for r in A.itertuples()])
        A = A.sort_values(clave, ascending=not desc)
        for r in A.itertuples():
            imp = bool(getattr(r, "posible_impulso", False))
            rel = getattr(r, "ancho_rel", np.nan)
            self.tv.insert("", "end", iid=r.candidato, tags=(tag_fila(r),),
                           values=(r.estado_corto, r.mejor if isinstance(r.mejor, str) else "—",
                                   (r.sabe if str(getattr(r, "nivel", "")) != "línea" else "línea") if "nivel" in A else "",
                                   r.nota,
                                   f"{r.lam_obs:.3f}",
                                   r.espectrometros, f"{r.snr_max:.0f}", r.n_frames,
                                   (f"{rel:.2f}" if np.isfinite(rel) else "—") + (" ⚠" if imp else "")))

    def _ordenar(self, col):
        c, d = self._orden
        self._orden = (col, not d if c == col else col in ("SNR", "frames"))
        self._llenar_lista()

    def _mostrar_detalle(self, marcar_frame=None):
        sel = self.tv.selection()
        if not sel or self.res is None:
            return
        cand = sel[0]
        d = co.detalle(self.res, cand)
        d["marcar_frame"] = marcar_frame
        self._detalle_actual = d
        t = co.detalle_texto(d)
        self.txt.delete("1.0", tk.END)
        self.txt.insert("1.0", t)
        self.txt.tag_add("titulo", "1.0", "1.end")
        if d.get("nota_impulso"):
            self.txt.tag_configure("impulso", foreground=COLOR_IMPULSO, font=("Courier New", 9, "bold"))
            self.txt.tag_add("impulso", "3.0", "3.end")
        i_niv = self.txt.search("NIVEL:", "1.0", stopindex="end")
        if i_niv:
            self.txt.tag_configure("nivel", font=("Courier New", 9, "bold"))
            self.txt.tag_add("nivel", i_niv, f"{i_niv} lineend")
        if marcar_frame is not None:
            self.txt.tag_configure("marca", background="#fff3c4")
            pos = "1.0"
            primera = None
            while True:
                pos = self.txt.search("▶", pos, stopindex=tk.END)
                if not pos:
                    break
                self.txt.tag_add("marca", pos, f"{pos} lineend")
                primera = primera or pos
                pos = f"{pos} +1c"
            if primera:
                self.txt.see(primera)
        self._marca_actual = marcar_frame
        self.fig.clear()
        self.tips_c.limpiar()
        PF = d["por_frame"]
        trazas = [t for t in d["trazas"] if t in set(self.res.trazas.traza_id)]
        n = max(len(trazas), 1)
        ejes = [self.fig.add_subplot(n, 1, i + 1) for i in range(n)]
        for ax, tid in zip(ejes, trazas, strict=False):
            try:
                tt, I, sat, sig, esp = co.evolucion_traza_err(self.res, tid)
            except Exception:
                continue
            c = COLOR_ESP.get(esp, "k")
            det_t = PF[PF.traza == tid].set_index("frame") if not PF.empty else pd.DataFrame()
            detect = [(not det_t.empty) and k in det_t.index and bool(det_t.loc[k, "detectado"]) for k in range(len(I))]
            tm_e = self.res.data[esp].timing
            y, e = _dibujar_curva(ax, tt, I, sig, sat, detect, c, f"{esp} ({tid.split('-')[-1]})", self.c_norm.get(),
                                  timing=tm_e)
            _sombrear_huecos(ax, tm_e)
            if marcar_frame is not None and marcar_frame < len(tt):
                ax.axvline(tt[marcar_frame], color="#e65100", lw=1, ls=":")
            textos = []
            for k in range(len(I)):
                r = det_t.loc[k] if (not det_t.empty and k in det_t.index) else None
                linea = (f"frame {k} · {esp} · {r.t_ini_ms:.1f}–{r.t_fin_ms:.1f} ms\n" if r is not None else f"frame {k} · {esp}\n")
                if tm_e.ms_sin_medir_antes.iloc[k] > 0:
                    linea += (f"tras un salto de {tm_e.ms_sin_medir_antes.iloc[k]:.2f} ms: hora INCIERTA (pudo medirse hasta "
                              f"{tm_e.hora_incierta_ms.iloc[k]:.2f} ms antes)\n")
                linea += f"intensidad: {I[k]:.0f} ± {sig[k]:.0f} cuentas·px (I/σ = {I[k] / sig[k]:.1f})"
                if abs(I[k]) < 3 * sig[k]:
                    linea += "\n→ dentro de 3σ: no se distingue del ruido"
                if sat[k]:
                    linea += "\nSATURADO: la intensidad real es mayor"
                if r is not None and r.detectado:
                    linea += f"\npeak detectado: λ {r.nm:.3f} nm · SNR {r.snr:.0f} · {r.forma} · FWHM {r.fwhm_px:.1f} px"
                else:
                    linea += "\nsin peak detectado en este frame"
                textos.append(linea + "\nclic: ver este frame en «Espectros»")
            self.tips_c.agregar(ax, tt, y, textos, lambda k, cand=cand: self._ir_a_frame(cand, k))
            ax.set_ylabel(esp, fontsize=8, color=c, fontweight="bold")
            ax.tick_params(labelsize=7)
            ax.grid(True, ls="--", lw=0.5)
        ejes[0].set_title(d["rotulo"] + ("  ·  I / máx. de cada panel" if self.c_norm.get() else
                                         "  ·  cuentas·px de su espectrómetro"),
                          fontsize=8, loc="left")
        ejes[-1].set_xlabel("tiempo [ms] · barras ±1σ · ● con peak · ○ sin peak · anillo = saturado · clic = ver el frame",
                            fontsize=8)
        for ax in ejes[:-1]:
            ax.sharex(ejes[-1]); ax.tick_params(labelbottom=False)
        self.fig.tight_layout(h_pad=0.3)
        self.canvas.draw_idle()

    def _ir_a_frame(self, cand, k):
        self._seleccionar_en_lista(cand)
        self._mostrar_detalle(marcar_frame=k)
        self._cand_sel = cand
        self.frame_var.set(int(k))
        C = self.res.cruce["candidatos"].set_index("candidato")
        esps = []
        for tid in [t.strip() for t in str(C.loc[cand, "trazas"]).split(",") if t.strip()]:
            try:
                e, i0, i1, px0 = co.ventana_integracion(self.res, tid)
            except KeyError:
                continue
            wl = self._eje.get(e)
            if wl is None:
                continue
            lam = float(np.interp(px0, np.arange(len(wl)), wl))
            self._xlim[e] = (lam - 4.0, lam + 4.0)
            esps.append(e)
        if esps and self.modo_esp.get() not in esps:
            self.modo_esp.set("IRVISUV" if "IRVISUV" in esps else esps[0])
        self.nb.select(self._tab_esp)
        self._cambiar_modo()

    ORDEN_ESP = ["UV", "VIS", "IRVISUV", "Halpha", "IR"]

    def _armar_espectros(self):
        tab = tk.Frame(self.nb); self.nb.add(tab, text="Espectros"); self._tab_esp = tab
        self.nb.bind("<<NotebookTabChanged>>", lambda ev: self._al_cambiar_pestana(), add="+")
        ctl = tk.Frame(tab); ctl.pack(side=tk.TOP, fill=tk.X)
        tk.Label(ctl, text="frame").pack(side=tk.LEFT, padx=4)
        self.frame_var = tk.IntVar(value=0)
        self.sl = tk.Scale(ctl, from_=0, to=19, orient=tk.HORIZONTAL, variable=self.frame_var, length=260,
                           command=lambda v: self._dibujar_espectros())
        self.sl.pack(side=tk.LEFT)
        tk.Button(ctl, text="◀", command=lambda: self._paso(-1)).pack(side=tk.LEFT)
        tk.Button(ctl, text="▶", command=lambda: self._paso(+1)).pack(side=tk.LEFT, padx=(0, 10))
        tk.Label(ctl, text="espectrómetro:").pack(side=tk.LEFT)
        self.modo_esp = tk.StringVar(value="IRVISUV")
        cbm = ttk.Combobox(ctl, textvariable=self.modo_esp, values=self.ORDEN_ESP, state="readonly", width=9)
        cbm.pack(side=tk.LEFT, padx=(2, 8))
        cbm.bind("<<ComboboxSelected>>", lambda ev: self._cambiar_modo())
        self.ver_esp = {}
        self._chk_esp = {}
        for e in self.ORDEN_ESP:
            v = tk.BooleanVar(value=True); self.ver_esp[e] = v
            cb = tk.Checkbutton(ctl, text=e, variable=v, fg=COLOR_ESP[e], command=self._rearmar_ejes)
            self._chk_esp[e] = cb
        self.log_y = tk.BooleanVar(value=False)
        tk.Checkbutton(ctl, text="log y", variable=self.log_y, command=self._dibujar_espectros).pack(side=tk.LEFT, padx=8)
        self.rotulos = tk.BooleanVar(value=True)
        tk.Checkbutton(ctl, text="rótulos de lo decidido", variable=self.rotulos,
                       command=self._dibujar_espectros).pack(side=tk.LEFT)
        ley = tk.Frame(tab); ley.pack(side=tk.TOP, fill=tk.X)
        tk.Button(ley, text="Ver todo", command=self._quitar_zoom).pack(side=tk.LEFT, padx=4)
        tk.Label(ley, text="alto [px]:").pack(side=tk.LEFT, padx=(6, 2))
        self.alto_e = tk.IntVar(value=300)
        sp = tk.Spinbox(ley, from_=150, to=900, increment=50, width=4, textvariable=self.alto_e,
                        command=self._ajustar_tamano)
        sp.pack(side=tk.LEFT)
        sp.bind("<Return>", lambda e: self._ajustar_tamano())
        tk.Label(ley, text="  ▼", fg="#555555").pack(side=tk.LEFT)
        for k in ("asignada", "probable", "ambigua", "compatible", "mezcla", "sin asignar"):
            tk.Label(ley, text=k, fg=COLOR_ESTADO[k]).pack(side=tk.LEFT)
        tk.Label(ley, text="· × impulso", fg="#c62828").pack(side=tk.LEFT)
        self.fila_uno = tk.Frame(tab)
        tk.Label(self.fila_uno, text="mostrar:").pack(side=tk.LEFT, padx=(4, 2))
        from .rotulos_frame import CATEGORIAS, COL
        from matplotlib.colors import to_hex
        col_cat = {"decididos": "linea", "ion": "ion", "grupo": "grupo", "mezcla / bulto": "mezcla", "gas de trabajo": "gas",
                   "sin identificar": "sin", "sin candidato": "suelto", "puede ser impulso": "posimp",
                   "impulsos": "impulso", "débiles (< 4σ)": "debil"}
        self.ver_cat = {}
        for c in CATEGORIAS:
            v = tk.BooleanVar(value=True); self.ver_cat[c] = v
            tk.Checkbutton(self.fila_uno, text=c, variable=v, fg=to_hex(COL[col_cat[c]]),
                           command=self._dibujar_espectros).pack(side=tk.LEFT)
        self.solo_plasma = tk.BooleanVar(value=False)
        tk.Checkbutton(self.fila_uno, text="◀▶ solo frames con plasma", variable=self.solo_plasma).pack(side=tk.LEFT, padx=8)
        tk.Button(self.fila_uno, text="Exportar PDF…", command=self._exportar_pdf_frames).pack(side=tk.LEFT, padx=4)
        self.lbl_frame = tk.Label(tab, text="", anchor="w", font=("TkDefaultFont", 10, "bold"), fg="#333333")
        self.lbl_marcas = tk.Label(tab, anchor="w", fg="#555555", text=(
            "▼ máximo u hombro · ◆ cabeza (ajuste) · ◇ persistente (se ve en la suma de frames) · × impulso · "
            "○ débil (no pasó el umbral de 4σ) · barra morada = ancho del bulto · ↑ ×N = línea recortada (N veces más alta) · "
            "rosado = puede ser un impulso (1 frame, más angosto que el instrumento) · "
            "cursor en una marca: todo el detalle · clic en marca o fila: la elige (círculo celeste) · doble clic en fila: «Candidatos»"))
        ayuda = tk.Frame(tab); ayuda.pack(side=tk.TOP, fill=tk.X)
        self._ayuda_frame = ayuda
        tk.Label(ayuda, text="rueda: bajar/subir · Ctrl+rueda: zoom en ese espectrómetro · doble clic: verlo entero · "
                             "cursor en ▼: datos · clic en ▼: su área integrada", fg="#555555").pack(side=tk.LEFT, padx=4)
        pw = ttk.PanedWindow(tab, orient=tk.VERTICAL); pw.pack(fill=tk.BOTH, expand=True)
        fg = tk.Frame(pw); pw.add(fg, weight=8)
        self.fig_e = plt.figure(figsize=(12, 7))
        tbf = tk.Frame(fg); tbf.pack(side=tk.TOP, fill=tk.X)
        cont = tk.Frame(fg); cont.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.scr_e = tk.Canvas(cont, highlightthickness=0)
        sbv = tk.Scrollbar(cont, orient="vertical", command=self.scr_e.yview)
        self.scr_e.configure(yscrollcommand=sbv.set)
        sbv.pack(side=tk.RIGHT, fill=tk.Y); self.scr_e.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.canvas_e = FigureCanvasTkAgg(self.fig_e, master=self.scr_e)
        self._win_e = self.scr_e.create_window(0, 0, anchor="nw", window=self.canvas_e.get_tk_widget())
        self.scr_e.bind("<Configure>", lambda e: self._ajustar_tamano())
        from matplotlib.backends.backend_tkagg import NavigationToolbar2Tk
        self.tb_e = NavigationToolbar2Tk(self.canvas_e, tbf, pack_toolbar=False); self.tb_e.update()
        self.tb_e.pack(side=tk.LEFT, fill=tk.X)
        self.canvas_e.mpl_connect("scroll_event", self._rueda)
        self.canvas_e.mpl_connect("button_press_event", self._doble_clic_e)
        self._pw_e = pw
        fd = tk.Frame(pw); pw.add(fd, weight=3)
        self.fr_tabla = tk.Frame(fd)
        cols = ("lam", "snr", "tipo", "ancho", "que", "cand", "estructura", "vecinos", "motivo")
        tit = dict(lam="λ [nm]", snr="SNR", tipo="de dónde salió", ancho="ancho / instr.", que="qué es", cand="candidato",
                   estructura="estructura / composición", vecinos="vecinos (≤ 1 ancho del instrumento)", motivo="motivo")
        anc = dict(lam=65, snr=80, tipo=130, ancho=80, que=230, cand=70, estructura=200, vecinos=260, motivo=230)
        self.tv_pk = ttk.Treeview(self.fr_tabla, columns=cols, show="headings", height=7, selectmode="browse")
        for c in cols:
            self.tv_pk.heading(c, text=tit[c]); self.tv_pk.column(c, width=anc[c], anchor="w", stretch=c in ("que", "vecinos"))
        sbt = ttk.Scrollbar(self.fr_tabla, orient="vertical", command=self.tv_pk.yview)
        self.tv_pk.configure(yscrollcommand=sbt.set)
        sbt.pack(side=tk.RIGHT, fill=tk.Y); self.tv_pk.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.tv_pk.bind("<<TreeviewSelect>>", lambda ev: self._fila_elegida())
        self.tv_pk.bind("<Double-1>", lambda ev: self._fila_al_detalle())
        self._F_uno, self._fila_sel, self._arts_rot, self._items_rot = None, None, [], []
        bd = tk.Frame(fd); bd.pack(side=tk.TOP, fill=tk.X)
        self.lbl_desg = tk.Label(bd, text="Desglose: clic en una marca ▼ para elegir un candidato", anchor="w",
                                 font=("TkDefaultFont", 9, "bold"))
        self.lbl_desg.pack(side=tk.LEFT, padx=4)
        tk.Button(bd, text="Ver por qué quedó así → «Candidatos»", command=self._al_detalle).pack(side=tk.RIGHT, padx=4)
        tk.Button(bd, text="Quitar selección", command=self._quitar_sel).pack(side=tk.RIGHT, padx=4)
        self.txt_desg = tk.Text(fd, height=4, wrap="none", font=("Courier New", 9))
        self.txt_desg.pack(fill=tk.BOTH, expand=True)
        self.ax_e, self._xlim, self._cand_sel, self._dibujando = {}, {}, None, False
        self.tips_e = _Tooltips(self.canvas_e)

    def _preparar_espectros(self):
        r = self.res
        self._traza_cand = {}
        C = r.cruce.get("candidatos")
        if isinstance(C, pd.DataFrame):
            for c in C.itertuples():
                for t in str(c.trazas).split(","):
                    if t.strip():
                        self._traza_cand[t.strip()] = c.candidato
        A = r.asignaciones.set_index("candidato") if not r.asignaciones.empty else pd.DataFrame()
        self._cand_estado = A.estado_corto.to_dict() if not A.empty else {}
        self._cand_mejor = A.mejor.to_dict() if not A.empty else {}
        self._cand_rotulo = A.rotulo.to_dict() if not A.empty else {}
        self._cand_imp = (A.nota_impulso[A.posible_impulso].to_dict()
                          if not A.empty and "posible_impulso" in A else {})
        self._sesgo = {e: co.sesgo_de(r, e) for e in self.ORDEN_ESP}
        self._eje = {e: co.eje_corregido(r, e) for e in self.ORDEN_ESP}
        n = max((d.spectra.shape[0] for d in r.data.values() if d.spectra is not None), default=1)
        self.sl.config(to=n - 1)
        self._fila_sel = None
        self._rot_lanzado = None
        con_datos = [e for e in self.ORDEN_ESP if r.data.get(e) is not None and r.data[e].spectra is not None]
        if con_datos and self.modo_esp.get() not in con_datos:
            self.modo_esp.set(con_datos[0])
        P = r.peaks[(r.peaks.espectrometro == "IRVISUV") & (r.peaks.forma == "línea")]
        self.frame_var.set(int(P.frame.value_counts().idxmax()) if len(P) else 0)
        for e, v in self.ver_esp.items():
            if r.data.get(e) is None or r.data[e].spectra is None:
                v.set(False)
        self._cambiar_modo()
        if self.nb.select() == str(self._tab_esp):
            self._lanzar_rotulos()

    def _ajustar_tamano(self):
        try:
            alto = max(150, int(self.alto_e.get()))
        except (tk.TclError, ValueError):
            alto = 300
        n = 1 if self._modo_uno() else max(1, sum(v.get() for v in self.ver_esp.values()))
        if self._modo_uno():
            alto = max(alto, self.scr_e.winfo_height() - 70)
        W = max(self.scr_e.winfo_width(), 200)
        H = max(n * alto + 70, self.scr_e.winfo_height())
        if getattr(self, "_tam_e", None) != (W, H):
            self._tam_e = (W, H)
            self.scr_e.itemconfigure(self._win_e, width=W, height=H)
            self.scr_e.configure(scrollregion=(0, 0, W, H))
            if self.ax_e:
                self.after_idle(self._dibujar_espectros)

    def _rearmar_ejes(self):
        if self.res is None:
            return
        self._ajustar_tamano()
        self.fig_e.clear()
        vis = [self.modo_esp.get()] if self._modo_uno() else [e for e in self.ORDEN_ESP if self.ver_esp[e].get()]
        self.ax_e = {e: self.fig_e.add_subplot(len(vis), 1, i + 1) for i, e in enumerate(vis)} if vis else {}
        for e, ax in self.ax_e.items():
            ax.callbacks.connect("xlim_changed", lambda a, e=e: self._guardar_xlim(e, a))
        self._dibujar_espectros()

    def _guardar_xlim(self, e, ax):
        if not self._dibujando:
            self._xlim[e] = tuple(ax.get_xlim())
            if self._modo_uno():
                self.after_idle(self._recolocar_rotulos)

    def _quitar_zoom(self):
        self._xlim = {}
        self._dibujar_espectros()

    def _paso(self, d):
        k = int(self.frame_var.get()) + d
        top = int(self.sl.cget("to"))
        if self._modo_uno() and self.solo_plasma.get() and self.res is not None:
            from .rotulos_frame import info_frame
            e = self.modo_esp.get()
            pl = info_frame(self.res, e, 0)["plasma_todos"] if self.res.data.get(e) is not None else None
            if pl is not None and pl.any():
                while 0 <= k <= top and k < len(pl) and not pl[k]:
                    k += d
                if not (0 <= k < len(pl)):
                    return
        self.frame_var.set(int(np.clip(k, 0, top)))
        self._dibujar_espectros()

    def _rueda(self, ev):
        if not (ev.key and "control" in str(ev.key)):
            self.scr_e.yview_scroll(-3 if ev.button == "up" else 3, "units")
            return
        ax = ev.inaxes
        e = next((k for k, a in self.ax_e.items() if a is ax), None)
        if e is None or ev.xdata is None:
            return
        a, b = ax.get_xlim()
        f = 0.75 if ev.button == "up" else 1 / 0.75
        x = ev.xdata
        self._xlim[e] = (x - (x - a) * f, x + (b - x) * f)
        self._dibujar_espectros()

    def _doble_clic_e(self, ev):
        if not ev.dblclick or ev.inaxes is None:
            return
        e = next((k for k, a in self.ax_e.items() if a is ev.inaxes), None)
        if e is not None:
            self._xlim.pop(e, None)
            self._dibujar_espectros()

    def _dibujar_espectros(self):
        r = self.res
        if r is None or not self.ax_e:
            return
        if self._modo_uno():
            return self._dibujar_uno()
        self._dibujando = True
        k = int(self.frame_var.get())
        P = r.peaks
        self.tips_e.limpiar()
        sel_trazas = set()
        if self._cand_sel:
            C = r.cruce["candidatos"].set_index("candidato")
            if self._cand_sel in C.index:
                sel_trazas = {t.strip() for t in str(C.loc[self._cand_sel, "trazas"]).split(",") if t.strip()}
        for e, ax in self.ax_e.items():
            ax.clear()
            ax.callbacks.connect("xlim_changed", lambda a, e=e: self._guardar_xlim(e, a))
            sd = r.data.get(e)
            if sd is None or sd.spectra is None or k >= sd.spectra.shape[0]:
                ax.text(0.5, 0.5, f"{e}: sin datos", transform=ax.transAxes, ha="center")
                continue
            b = self._sesgo.get(e, 0.0)
            wl = self._eje[e]
            y = sd.spectra[k]
            ax.plot(wl, y, lw=0.8, color=COLOR_ESP[e])
            t = sd.timing.iloc[k]
            bt = f"sesgo λ {b:+.3f} nm"
            ax.set_title(f"{e} · frame {k} · {t.t_desc_ini_ms:.2f} – {t.t_desc_fin_ms:.2f} ms · {bt}",
                         loc="left", fontsize=8, color=COLOR_ESP[e], fontweight="bold", pad=2)
            for tid in sel_trazas:
                try:
                    e2, i0, i1, _ = co.ventana_integracion(r, tid)
                except KeyError:
                    continue
                if e2 != e:
                    continue
                v, base, sat, sg = co.integrar_frame(r, e, k, i0, i1)
                col = COLOR_ESTADO.get(self._cand_estado.get(self._cand_sel, "sin asignar"), "k")
                j0, j1 = max(i0 - 12, 0), min(i1 + 12, len(wl))
                ax.plot(wl[j0:j1], base[j0:j1], "--", color="0.35", lw=1, label="línea base del frame")
                ax.fill_between(wl[i0:i1], base[i0:i1], np.maximum(y[i0:i1], base[i0:i1]), color=col, alpha=0.35,
                                step="mid", label="área integrada")
                ax.axvspan(wl[i0], wl[i1 - 1], color=col, alpha=0.07)
                ax.annotate(f"área = {v:.0f} ± {sg:.0f}" + (" (SATURADO)" if sat else ""), (wl[i1 - 1], float(y[i0:i1].max())),
                            xytext=(6, 0), textcoords="offset points", fontsize=8, color=col, fontweight="bold")
            Q = P[(P.espectrometro == e) & (P.frame == k)]
            xs, ys, txts, cands = [], [], [], []
            for _, q in Q.iterrows():
                cand = self._traza_cand.get(q.traza_id)
                x, yy = float(q.nm) - b, float(q.cuentas)
                datos = (f"λ {x:.3f} nm (corregida) · SNR {q.snr:.0f} · forma: {q.forma} · FWHM {q.fwhm_px:.1f} px\n"
                         f"{e} · frame {k} · {t.t_desc_ini_ms:.1f}–{t.t_desc_fin_ms:.1f} ms · traza {q.traza_id}")
                if q.forma == "impulso":
                    ax.plot(x, yy, "x", color="#c62828", ms=7, mew=1.5)
                    xs.append(x); ys.append(yy); cands.append(None)
                    txts.append("IMPULSO (1–2 px: carga directa en el detector, origen no confirmado, o artefacto)\n" + datos)
                    continue
                est = self._cand_estado.get(cand, "sin asignar")
                elegido = cand is not None and cand == self._cand_sel
                ym = yy * 1.04 if not self.log_y.get() else yy * 1.3
                col_m = COLOR_IMPULSO if cand in self._cand_imp else COLOR_ESTADO[est]
                ax.plot(x, ym, "v", color=col_m, ms=10 if elegido else 7, mec="k" if elegido else col_m)
                xs.append(x); ys.append(ym); cands.append(cand)
                cab = self._cand_rotulo.get(cand, f"λ {x:.2f} · {est}") if cand else "sin candidato"
                txts.append(f"{cab}\n{datos}" + (f"\n⚠ {self._cand_imp[cand]}" if cand in self._cand_imp else "")
                            + (f"\ncandidato {cand} · clic: elegirlo" if cand else ""))
                if self.rotulos.get() and est in co.DECIDIDOS and isinstance(self._cand_mejor.get(cand), str):
                    alto = (not self.log_y.get()) and yy > np.nanmin(y) + 0.55 * (np.nanmax(y) - np.nanmin(y))
                    if alto:
                        ax.annotate(self._cand_mejor[cand], (x, yy), xytext=(5, -2), textcoords="offset points",
                                    ha="left", va="top", fontsize=7, color=COLOR_ESTADO[est], clip_on=True)
                    else:
                        ax.annotate(self._cand_mejor[cand], (x, yy), xytext=(0, 9), textcoords="offset points",
                                    ha="center", va="bottom", fontsize=7, color=COLOR_ESTADO[est], rotation=90,
                                    annotation_clip=True, clip_on=True)
            self.tips_e.agregar(ax, np.array(xs), np.array(ys), txts,
                                lambda i, cands=cands: self._elegir(cands[i]))
            x0, x1 = self._xlim.get(e, (float(wl.min()), float(wl.max())))
            ax.set_xlim(x0, x1)
            vis = (wl >= x0) & (wl <= x1)
            yv = y[vis] if vis.any() else y
            lo, hi = float(np.nanmin(yv)), float(np.nanmax(yv))
            if self.log_y.get():
                ax.set_yscale("log"); ax.set_ylim(max(1.0, lo * 0.8), max(hi, 2.0) * 6)
            else:
                ax.set_ylim(lo - 0.03 * (hi - lo + 1), hi + 0.6 * (hi - lo + 1))
            ax.grid(True, ls="--", lw=0.4)
            ax.tick_params(labelsize=8)
            if e in self._xlim:
                ax.text(0.995, 0.97, "zoom (doble clic = ver todo)", transform=ax.transAxes, ha="right", va="top",
                        fontsize=7, color="0.4")
        list(self.ax_e.values())[-1].set_xlabel("λ [nm] (corregida por el sesgo del shot)", fontsize=9)
        W, H = getattr(self, "_tam_e", (1200, 800))
        n = max(len(self.ax_e), 1)
        alto_eje = max((H - 70 - 45 * (n - 1)) / n, 50)
        self.fig_e.subplots_adjust(left=70 / W, right=1 - 15 / W, top=1 - 25 / H, bottom=45 / H,
                                   hspace=45 / alto_eje)
        self._dibujando = False
        self.canvas_e.draw_idle()
        self._llenar_desglose()

    def _modo_uno(self) -> bool:
        return getattr(self, "modo_esp", None) is not None and self.modo_esp.get() != "todos"

    def _lanzar_rotulos(self):
        from . import rotulos_frame as rf
        r = self.res
        if r is None or rf.listo(r) or getattr(self, "_rot_lanzado", None) is r:
            return
        self._rot_lanzado = r
        en_segundo_plano(self, lambda r=r: rf.rotulos_candidatos(r),
                         lambda _x, r=r: (self._dibujar_espectros() if self.res is r and self._modo_uno() else None),
                         lambda ex: None)

    def _al_cambiar_pestana(self):
        if self.res is not None and self.nb.select() == str(self._tab_esp):
            self._lanzar_rotulos()

    def _cambiar_modo(self):
        uno = self._modo_uno()
        if uno and self.nb.select() == str(self._tab_esp):
            self._lanzar_rotulos()
        for cb in self._chk_esp.values():
            cb.config(state=tk.DISABLED if uno else tk.NORMAL)
        if uno:
            self.fila_uno.pack(side=tk.TOP, fill=tk.X, before=self._ayuda_frame)
            self.lbl_frame.pack(side=tk.TOP, fill=tk.X, padx=4, before=self._ayuda_frame)
            self.lbl_marcas.pack(side=tk.TOP, fill=tk.X, padx=4, before=self._ayuda_frame)
            self.fr_tabla.pack(side=tk.TOP, fill=tk.BOTH, expand=True, before=self.lbl_desg.master)
            self.txt_desg.config(height=2)
        else:
            self.fila_uno.pack_forget(); self.lbl_frame.pack_forget(); self.fr_tabla.pack_forget()
            self.lbl_marcas.pack_forget()
            self.txt_desg.config(height=4)
        self._fila_sel = None
        self._tam_e = None
        self._rearmar_ejes()

    def _dibujar_uno(self):
        from . import rotulos_frame as rf
        r, e = self.res, self.modo_esp.get()
        ax = self.ax_e.get(e)
        if ax is None:
            return
        self._dibujando = True
        self.tips_e.limpiar()
        ax.clear(); self._arts_rot, self._items_rot = [], []
        ax.callbacks.connect("xlim_changed", lambda a, e=e: self._guardar_xlim(e, a))
        k = int(self.frame_var.get())
        sd = r.data.get(e)
        F = pd.DataFrame()
        if sd is None or sd.spectra is None or k >= sd.spectra.shape[0]:
            ax.text(0.5, 0.5, f"{e}: sin datos en el frame {k}", transform=ax.transAxes, ha="center")
            self.lbl_frame.config(text=f"{e} · frame {k}: sin datos")
        elif not rf.listo(r):
            ax.text(0.5, 0.5, "calculando los rótulos de este shot (composición de cada estructura)…",
                    transform=ax.transAxes, ha="center", color="0.4")
            self.lbl_frame.config(text=f"{e} · frame {k}: calculando…")
        else:
            F = rf.tabla_frame(r, e, k)
            fi = rf.info_frame(r, e, k)
            plz = {True: "CON PLASMA", False: "sin plasma", None: "plasma: no se decide (< 4 frames)"}[fi["plasma"]]
            inc = f" · ⚠ HORA INCIERTA (hasta {fi['hora_incierta']:.1f} ms antes)" if fi["hora_incierta"] > 0 else ""
            inc += " · FINAL DE LA DESCARGA (destellos reales posibles)" if fi.get("final") else ""
            npk = int((F.tipo != "débil").sum()) if len(F) else 0
            nim = int((F.tipo == "impulso").sum()) if len(F) else 0
            ndb = int((F.tipo == "débil").sum()) if len(F) else 0
            self.lbl_frame.config(text=f"{e} · FRAME {k} · {fi['t_ini']:.2f}–{fi['t_fin']:.2f} ms{inc} · {plz} · "
                                       f"{npk} peaks detectados ({nim} impulsos) · {ndb} débiles sin detectar")
            if len(F):
                F = F[F.categoria.map(lambda c: self.ver_cat[c].get())].reset_index(drop=True)
            wl = np.asarray(self._eje[e], float)
            y = np.asarray(sd.spectra[k], float)
            ax.plot(wl, y, lw=0.9, color=COLOR_ESP[e])
            x0, x1 = self._xlim.get(e, (float(np.nanmin(wl)), float(np.nanmax(wl))))
            ax.set_xlim(x0, x1)
            m = (wl >= x0) & (wl <= x1)
            lo = float(np.nanmin(y[m])) if m.any() else float(np.nanmin(y))
            if self.log_y.get():
                top = float(np.nanmax(y[m])) if m.any() else float(np.nanmax(y))
                ax.set_yscale("log"); ax.set_ylim(max(1.0, lo * 0.8), max(top, 2.0) * 30)
            else:
                top, rec = rf.ylim_con_recorte(y, m)
                ax.set_ylim(lo - 0.03 * (top - lo), top + 1.15 * (top - lo))
                if rec:
                    ax.annotate(f"↑ ×{rec[1]:.0f}", (wl[rec[0]], top), xytext=(10, -14), textcoords="offset points",
                                fontsize=8, ha="left", va="top", color="0.2")
            xs, ys, txts = [], [], []
            for _i, q in F.iterrows():
                j = int(np.argmin(np.abs(wl - q.lam)))
                yy = float(y[max(0, j - 1):j + 2].max())
                if not self.log_y.get():
                    yy = min(yy, top * 0.95 + lo * 0.05)
                hueco = q.tipo in ("suma", "débil")
                ax.plot(q.lam, yy, q.marca, color=q.color, ms=6.5 if q.tipo != "impulso" else 7,
                        mfc="none" if hueco else q.color, mew=1.4 if q.tipo == "impulso" else 1)
                if self._fila_sel is not None and abs(q.lam - self._fila_sel) < 1e-3:
                    ax.plot(q.lam, yy, "o", ms=17, mfc="none", mec=COLOR_SEL, mew=2)
                    ax.axvline(q.lam, color=COLOR_SEL, lw=0.8, alpha=0.5)
                if q.saturado:
                    ax.plot(q.lam, lo, "|", color="k", ms=12)
                if q.ancho_bulto:
                    ax.plot([q.lam - q.ancho_bulto / 2, q.lam + q.ancho_bulto / 2], [yy * 0.5 + lo * 0.5] * 2, "-",
                            color=rf.COL["mezcla"], lw=4, alpha=0.4, solid_capstyle="butt")
                xs.append(q.lam); ys.append(yy); txts.append(q.tooltip)
                self._items_rot.append((q.lam, yy, q.texto, q.color, q.estilo))
            self.tips_e.agregar(ax, np.array(xs), np.array(ys), txts, lambda i: self._elegir_fila(i))
            ax.set_title(f"{e} · frame {k}", loc="left", fontsize=9, color=COLOR_ESP[e], fontweight="bold", pad=2)
            ax.grid(True, ls="--", lw=0.4); ax.tick_params(labelsize=8)
            ax.set_xlabel("λ [nm] (corregida por la tara del shot)", fontsize=9)
            if e in self._xlim:
                ax.text(0.995, 0.985, "zoom (doble clic = ver todo)", transform=ax.transAxes, ha="right", va="top",
                        fontsize=7, color="0.4")
        W, H = getattr(self, "_tam_e", None) or (1200, 800)
        self.fig_e.subplots_adjust(left=70 / W, right=1 - 15 / W, top=1 - 25 / H, bottom=45 / H)
        self._F_uno = F
        self._llenar_tabla_pk(F)
        self._recolocar_rotulos(dibujar=False)
        self._dibujando = False
        self.canvas_e.draw_idle()
        self._llenar_desglose()

    def _recolocar_rotulos(self, dibujar=True):
        from . import rotulos_frame as rf
        for a in self._arts_rot:
            try:
                a.remove()
            except Exception:
                pass
        self._arts_rot = []
        ax = self.ax_e.get(self.modo_esp.get()) if self._modo_uno() else None
        if ax is None or not self._items_rot:
            return
        self._arts_rot = rf.colocar(ax, self._items_rot, sep_px=10, tam=7)
        if dibujar:
            self.canvas_e.draw_idle()

    def _llenar_tabla_pk(self, F):
        from matplotlib.colors import to_hex
        tv = self.tv_pk
        self._sel_tabla_prog = True
        tv.delete(*tv.get_children())
        sel = None
        for i, q in (F.iterrows() if len(F) else []):
            tag = f"c{to_hex(q.color)[1:]}"
            tv.tag_configure(tag, foreground=to_hex(q.color))
            tipo = {"suma": "persistente (suma)", "cabeza": "cabeza (ajuste)", "débil": "débil (no detectado)"}.get(q.tipo, q.tipo)
            snr = f"{q.snr:.1f}" + (f" [suma {q.snr_suma:.0f}]" if q.tipo == "suma" and np.isfinite(q.snr_suma) else "")
            anc = f"{q.ancho_rel:.2f}" if np.isfinite(q.ancho_rel) else "—"
            tv.insert("", tk.END, iid=str(i), tags=(tag,), values=(
                f"{q.lam:.2f}", snr, tipo, anc, q.que_es + (" · SATURADO" if q.saturado else ""), q.candidato,
                q.estructura, q.vecinos, q.motivo))
            if self._fila_sel is not None and abs(q.lam - self._fila_sel) < 1e-3:
                sel = str(i)
        if sel is not None:
            tv.selection_set(sel); tv.see(sel)
        self.after(50, lambda: setattr(self, "_sel_tabla_prog", False))

    def _elegir_fila(self, i):
        F = self._F_uno
        if F is None or i >= len(F):
            return
        q = F.iloc[i]
        self._fila_sel = float(q.lam)
        self._cand_sel = q.candidato or None
        self._dibujar_espectros()

    def _fila_elegida(self):
        if getattr(self, "_sel_tabla_prog", False):
            return
        s = self.tv_pk.selection()
        if s:
            self._elegir_fila(int(s[0]))

    def _fila_al_detalle(self):
        s = self.tv_pk.selection()
        F = self._F_uno
        if s and F is not None and int(s[0]) < len(F) and F.iloc[int(s[0])].candidato:
            self._cand_sel = F.iloc[int(s[0])].candidato
            self._al_detalle()

    def _exportar_pdf_frames(self):
        from . import rotulos_frame as rf
        r, e = self.res, self.modo_esp.get()
        if r is None or e == "todos":
            return
        ruta = filedialog.asksaveasfilename(defaultextension=".pdf", initialfile=f"{r.shot}_{e}_frames.pdf",
                                            filetypes=[("PDF", "*.pdf")])
        if not ruta:
            return
        self.lbl_frame.config(text=f"exportando {ruta} …")
        en_segundo_plano(self, lambda: rf.pdf(r, e, ruta),
                         lambda x: messagebox.showinfo("PDF frame a frame", f"Listo:\n{x}"),
                         lambda ex: messagebox.showerror("PDF frame a frame", f"No se pudo exportar:\n{ex}"))

    def _elegir(self, cand):
        if cand is None:
            return
        self._cand_sel = cand
        self._dibujar_espectros()

    def _quitar_sel(self):
        self._cand_sel = None
        self._dibujar_espectros()

    def _seleccionar_en_lista(self, cand):
        if cand not in self.tv.get_children():
            self.filtro.set("Todas"); self.buscar.set(""); self._llenar_lista()
        if cand in self.tv.get_children():
            self._sel_programatica = True
            self.tv.selection_set(cand); self.tv.see(cand)
            self.update_idletasks()
            self.after(50, lambda: setattr(self, "_sel_programatica", False))

    def _al_detalle(self):
        cand = self._cand_sel
        if not cand:
            return
        self._seleccionar_en_lista(cand)
        self.nb.select(self._tab_cand)
        self._mostrar_detalle(marcar_frame=int(self.frame_var.get()))

    def _llenar_desglose(self):
        T = self.txt_desg
        T.delete("1.0", tk.END)
        cand = self._cand_sel
        if not cand or self.res is None:
            self.lbl_desg.config(text="Desglose: clic en una marca ▼ para elegir un candidato")
            return
        k = int(self.frame_var.get())
        A = self.res.asignaciones.set_index("candidato")
        est = A.loc[cand, "estado"] if cand in A.index else "?"
        self.lbl_desg.config(text=f"Desglose · {self._cand_rotulo.get(cand, cand)} · frame {k}")
        PF = co.tabla_por_frame(self.res, cand)
        T.insert(tk.END, f"Estado: {est}\n  {co.explicar_estado(est)}\n")
        T.insert(tk.END, co.tabla_por_frame_texto(PF[PF.frame == k] if not PF.empty else PF) + "\n")
        T.insert(tk.END, "  (la intensidad es el área sombreada: suma de espectro − línea base en la ventana; "
                         "la tabla de todos los frames está en «Candidatos»)\n")

    def _armar_evolucion(self):
        tab = tk.Frame(self.nb); self.nb.add(tab, text="Evolución temporal")
        pw = ttk.PanedWindow(tab, orient=tk.HORIZONTAL); pw.pack(fill=tk.BOTH, expand=True)
        izq = tk.Frame(pw); pw.add(izq, weight=1)
        self.filtro_t = tk.StringVar(value=list(FILTROS)[0])
        cb = ttk.Combobox(izq, textvariable=self.filtro_t, values=list(FILTROS), state="readonly", width=38)
        cb.pack(side=tk.TOP, fill=tk.X, padx=3, pady=3)
        cb.bind("<<ComboboxSelected>>", lambda e: self._llenar_lista_t())
        tk.Label(izq, text="Ctrl/Shift + clic para elegir varias", fg="#555555").pack(side=tk.TOP, anchor="w")
        f = tk.Frame(izq); f.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.lb = tk.Listbox(f, selectmode=tk.EXTENDED, exportselection=False, font=("Courier New", 9))
        sb = tk.Scrollbar(f, orient="vertical", command=self.lb.yview); self.lb.configure(yscrollcommand=sb.set)
        sbx = tk.Scrollbar(f, orient="horizontal", command=self.lb.xview); self.lb.configure(xscrollcommand=sbx.set)
        sb.pack(side=tk.RIGHT, fill=tk.Y); sbx.pack(side=tk.BOTTOM, fill=tk.X); self.lb.pack(fill=tk.BOTH, expand=True)
        self.lb.bind("<<ListboxSelect>>", lambda e: self._dibujar_evolucion())
        op = tk.Frame(izq); op.pack(side=tk.TOP, fill=tk.X)
        fe = tk.Frame(op); fe.pack(side=tk.TOP, fill=tk.X)
        tk.Label(fe, text="espectrómetro:").pack(side=tk.LEFT)
        self.t_esp = tk.StringVar(value="IRVISUV")
        cbe = ttk.Combobox(fe, textvariable=self.t_esp, values=self.ORDEN_ESP, state="readonly", width=9)
        cbe.pack(side=tk.LEFT, padx=3)
        cbe.bind("<<ComboboxSelected>>", lambda e: self._llenar_lista_t(conservar=True))
        tk.Label(op, text="Un espectrómetro a la vez: las cuentas de espectrómetros\ndistintos no se comparan "
                          "(cada uno tiene su sensibilidad).", fg="#555555", justify="left").pack(side=tk.TOP, anchor="w")
        self.t_norm = tk.BooleanVar(value=False)
        self.t_log = tk.BooleanVar(value=False)
        self.t_ip = tk.BooleanVar(value=self.ip is not None)
        for txt, v in (("normalizar (solo forma; borra las proporciones)", self.t_norm), ("log y", self.t_log),
                       ("superponer Ip", self.t_ip)):
            tk.Checkbutton(op, text=txt, variable=v, command=self._dibujar_evolucion).pack(side=tk.TOP, anchor="w")
        der = tk.Frame(pw); pw.add(der, weight=4)
        self.fig_t, self.ax_t = plt.subplots(figsize=(9, 5))
        self.canvas_t = FigureCanvasTkAgg(self.fig_t, master=der)
        from matplotlib.backends.backend_tkagg import NavigationToolbar2Tk
        NavigationToolbar2Tk(self.canvas_t, der).update()
        self.canvas_t.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.tips_t = _Tooltips(self.canvas_t)
        self._lb_cands = []

    def _llenar_lista_t(self, preseleccion: int = 0, conservar: bool = False):
        A = self.res.asignaciones if self.res is not None else pd.DataFrame()
        antes = {self._lb_cands[i] for i in self.lb.curselection()} if conservar else set()
        self.lb.delete(0, tk.END); self._lb_cands = []
        if A.empty:
            return
        esp = self.t_esp.get()
        A = filtrar(A, FILTROS[self.filtro_t.get()])
        if A.empty:
            self._dibujar_evolucion()
            return
        A = A[np.array([co.traza_en(self.res, c, esp) is not None for c in A.candidato], dtype=bool)]
        A = A.sort_values("snr_max", ascending=False)
        for r in A.itertuples():
            nt = nota_corta(r)
            k = clase_rx(r)
            self.lb.insert(tk.END, (f"[{k}] " if k else "") + f"{str(getattr(r, 'rotulo', r.mejor))[:90]}   SNR {r.snr_max:.0f}"
                                   + (f"  · {nt}" if nt else ""))
            t = tag_fila(r)
            self.lb.itemconfig(tk.END, fg=(COLOR_IMPULSO if t == "posible_impulso" else COLOR_RUIDO if t == "clase_ruido"
                                           else COLOR_ESTADO.get(r.estado_corto, "black")))
            self._lb_cands.append(r.candidato)
        for i in range(min(preseleccion, len(self._lb_cands))):
            self.lb.selection_set(i)
        for i, c in enumerate(self._lb_cands):
            if c in antes:
                self.lb.selection_set(i)
        self._dibujar_evolucion()

    def _preparar_evolucion(self):
        self._llenar_lista_t(preseleccion=6)

    def _dibujar_evolucion(self):
        if self.res is None:
            return
        self.fig_t.clear()
        self.tips_t.limpiar()
        ax = self.fig_t.add_subplot(111)
        cands = [self._lb_cands[i] for i in self.lb.curselection()]
        A = self.res.asignaciones.set_index("candidato")
        colores = plt.get_cmap("tab10").colors
        esp = self.t_esp.get()
        for i, c in enumerate(cands):
            r = A.loc[c]
            col = colores[i % len(colores)]
            tid = co.traza_en(self.res, c, esp)
            if tid is None:
                continue
            t, I, sat, sig, _e = co.evolucion_traza_err(self.res, tid)
            P = self.res.peaks[self.res.peaks.traza_id == tid]
            detect = np.isin(np.arange(len(I)), P.frame.to_numpy())
            nombre = str(r.get("rotulo", "") or ((r.mejor if isinstance(r.mejor, str) else f"λ {r.lam_obs:.2f}")
                                                  + f" · {r.estado_corto}"))
            tm = self.res.data[esp].timing
            y, e = _dibujar_curva(ax, t, I, sig, sat, detect, col, nombre, self.t_norm.get(), timing=tm)
            self.tips_t.agregar(ax, t, y, [
                f"{nombre} · {esp}\nframe {k} · midió {tm.t_desc_ini_ms.iloc[k]:.2f}–{tm.t_desc_fin_ms.iloc[k]:.2f} ms\n"
                + (f"tras un salto de {tm.ms_sin_medir_antes.iloc[k]:.2f} ms: hora INCIERTA (pudo medirse hasta "
                   f"{tm.hora_incierta_ms.iloc[k]:.2f} ms antes)\n" if tm.ms_sin_medir_antes.iloc[k] > 0 else "")
                + f"intensidad: {I[k]:.0f} ± {sig[k]:.0f} cuentas·px (I/σ = {I[k] / sig[k]:.1f})"
                + ("\n→ dentro de 3σ: no se distingue del ruido" if abs(I[k]) < 3 * sig[k] else "")
                + (" · SATURADO" if sat[k] else "") + ("" if detect[k] else "\nsin peak detectado en este frame")
                + "\nclic: ver este frame en «Espectros»" for k in range(len(I))],
                lambda k, c=c: self._ir_a_frame(c, k))
        if cands and esp in self.res.data and self.res.data[esp].timing is not None:
            _sombrear_huecos(ax, self.res.data[esp].timing, esp)
        if self.t_log.get():
            ax.set_yscale("symlog", linthresh=max(1.0, float(np.nanmedian([abs(v) for v in ax.get_ylim()])) * 1e-3))
        ax.set_xlabel("tiempo [ms] (reloj de la descarga, ±0.5 ms) · 1 punto = 1 frame, trazo = lo que midió · gris = sin medir"
                      " o corrido · punteado = hora incierta"
                      " · anillo = saturado · clic = ver el frame",
                      fontsize=9)
        ax.set_ylabel("intensidad / máx. de cada curva" if self.t_norm.get() else f"intensidad [cuentas·px de {esp}]")
        ax.grid(True, ls="--", lw=0.5)
        if self.t_ip.get() and self.ip is not None:
            ax2 = ax.twinx()
            ax2.plot(self.ip.time_ms, self.ip.Ip, color="0.4", lw=1, ls="--", label="Ip")
            ax2.set_ylabel("Ip [kA]", color="0.4")
            ax2.tick_params(axis="y", colors="0.4")
            tt = [l.get_xdata() for l in ax.lines if len(l.get_xdata())]
            if tt:
                ax.set_xlim(min(np.nanmin(x) for x in tt) - 1, max(np.nanmax(x) for x in tt) + 1)
        if ax.has_data():
            ax.legend(fontsize=7, loc="upper right")
        ax.set_title(f"Shot {self.shot} · {esp} · barras ±1σ · ● con peak · ○ sin peak"
                     + ("  ·  NORMALIZADO: las alturas NO se comparan" if self.t_norm.get() else ""), fontsize=9)
        self.fig_t.tight_layout()
        self.canvas_t.draw_idle()

    def _armar_calidad(self):
        tab = tk.Frame(self.nb); self.nb.add(tab, text="Calidad del shot")
        self.txt_cal = tk.Text(tab, wrap="none", font=("Courier New", 9))
        self.txt_cal.pack(fill=tk.BOTH, expand=True)

    def _llenar_calidad(self):
        r = self.res
        L = [co.resumen(r), ""]
        if not r.anclas.empty:
            L += ["Anclas usadas para el sesgo de λ (líneas del gas medidas en este shot):",
                  r.anclas.round(3).to_string(index=False), ""]
        D = r.cruce.get("desfases")
        if isinstance(D, pd.DataFrame) and not D.empty:
            L += ["Desfase de λ y sensibilidad de cada espectrómetro respecto de IRVISUV (cruce, medidos en el shot):",
                  D.round(3).to_string(index=False), ""]
        tm = pc_timing(r)
        if tm is not None:
            L += ["Tiempos:", tm, ""]
        try:
            from . import testigos
            L += [testigos.texto(r), ""]
        except Exception as ex:
            L += [f"(líneas testigo: no se pudieron medir: {ex})", ""]
        try:
            from . import consenso
            L += [consenso.texto(r, self.carpeta, getattr(self, "gas", None) or None), ""]
        except Exception as ex:
            L += [f"(consenso de sesión: no se pudo calcular: {ex})", ""]
        try:
            from .ruido import luz_fuera_del_plasma
            from .datos import plasma_detection
            L += [luz_fuera_del_plasma(r.peaks, plasma_detection(self.carpeta, r.shot, auto_download=False)), ""]
        except Exception as ex:
            L += [f"(luz fuera del plasma: no se pudo revisar: {ex})", ""]
        P = r.peaks
        if not P.empty:
            L += ["Peaks por espectrómetro y forma (impulso = 1–2 px, origen no confirmado, o artefacto):",
                  P.groupby(["espectrometro", "forma"]).size().unstack(fill_value=0).to_string()]
        self.txt_cal.delete("1.0", tk.END)
        self.txt_cal.insert("1.0", "\n".join(L))

    def _armar_fases(self):
        tab = tk.Frame(self.nb); self.nb.add(tab, text="Fases de la descarga")
        barra = tk.Frame(tab); barra.pack(side=tk.TOP, fill=tk.X, padx=3, pady=3)
        tk.Label(barra, text="espectrómetro:").pack(side=tk.LEFT)
        self.f_esp = tk.StringVar(value="IRVISUV")
        cb = ttk.Combobox(barra, textvariable=self.f_esp, values=self.ORDEN_ESP, state="readonly", width=9)
        cb.pack(side=tk.LEFT, padx=3)
        cb.bind("<<ComboboxSelected>>", lambda e: self._calcular_fases(auto=True))
        tk.Label(barra, text="   frame ANTES / COMIENZO:").pack(side=tk.LEFT)
        self.f_ka = tk.IntVar(value=0); self.f_kd = tk.IntVar(value=0)
        self.sp_ka = tk.Spinbox(barra, from_=0, to=99, width=4, textvariable=self.f_ka); self.sp_ka.pack(side=tk.LEFT)
        tk.Label(barra, text="  DESPUÉS / MAYOR TEMP.:").pack(side=tk.LEFT)
        self.sp_kd = tk.Spinbox(barra, from_=0, to=99, width=4, textvariable=self.f_kd); self.sp_kd.pack(side=tk.LEFT)
        tk.Button(barra, text="Recalcular con estos frames", command=lambda: self._calcular_fases(auto=False)).pack(
            side=tk.LEFT, padx=6)
        tk.Button(barra, text="Propuesta automática", command=lambda: self._calcular_fases(auto=True)).pack(side=tk.LEFT)
        tk.Button(barra, text="Exportar fases (CSV)", command=self._exportar_fases).pack(side=tk.RIGHT, padx=4)

        pw = ttk.PanedWindow(tab, orient=tk.HORIZONTAL); pw.pack(fill=tk.BOTH, expand=True)
        izq = ttk.PanedWindow(pw, orient=tk.VERTICAL); pw.add(izq, weight=2)
        f1 = tk.Frame(izq); izq.add(f1, weight=2)
        cols = ("frame", "hora", "azul/rojo", "qué pasa")
        self.tv_fr = ttk.Treeview(f1, columns=cols, show="headings", height=8)
        for c, w in zip(cols, (45, 110, 95, 400), strict=True):
            self.tv_fr.heading(c, text=c); self.tv_fr.column(c, width=w, anchor="w", stretch=c == "qué pasa")
        self.tv_fr.tag_configure("antes", background="#fde2e2"); self.tv_fr.tag_configure("despues", background="#dbe9f7")
        self.tv_fr.tag_configure("sin", foreground="#999999")
        sb1 = tk.Scrollbar(f1, orient="vertical", command=self.tv_fr.yview); self.tv_fr.configure(yscrollcommand=sb1.set)
        sb1.pack(side=tk.RIGHT, fill=tk.Y); self.tv_fr.pack(fill=tk.BOTH, expand=True)
        self.tv_fr.bind("<Double-1>", self._fases_frame_doble)
        self.txt_fases = tk.Text(izq, height=7, wrap="word", font=("Courier New", 9)); izq.add(self.txt_fases, weight=1)
        f2 = tk.Frame(izq); izq.add(f2, weight=4)
        cols2 = ("λ nm", "asignación", "nivel", "antes", "después", "crece ×", "cambio")
        self.tv_li = ttk.Treeview(f2, columns=cols2, show="headings", selectmode="browse")
        for c, w in zip(cols2, (65, 130, 95, 50, 60, 60, 160), strict=True):
            self.tv_li.heading(c, text=c, command=lambda c=c: self._ordenar_fases(c))
            self.tv_li.column(c, width=w, anchor="w")
        for tag, col in (("solo después", "#1f4e9e"), ("crece", "#2a6fb5"), ("baja", "#b03a2e"), ("solo antes", "#b03a2e"),
                         ("igual", "#555555"), ("saturada (no se compara)", "#999999"), ("—", "#999999")):
            self.tv_li.tag_configure(tag, foreground=col)
        self.tv_li.tag_configure("ref", background="#eeeeee")
        self.tv_li.tag_configure("posible_impulso", foreground=COLOR_IMPULSO)
        sb2 = tk.Scrollbar(f2, orient="vertical", command=self.tv_li.yview); self.tv_li.configure(yscrollcommand=sb2.set)
        sb2.pack(side=tk.RIGHT, fill=tk.Y); self.tv_li.pack(fill=tk.BOTH, expand=True)
        self.tv_li.bind("<<TreeviewSelect>>", lambda e: self._dibujar_fases())
        tk.Label(f2, text="Doble clic en un frame: lo usa como DESPUÉS (Shift+doble clic: como ANTES). Clic en una línea:"
                          " se marca en el espectro. Clic en un título: ordena. En el espectro: mouse sobre un pico ="
                          " su detalle; clic = su fila aquí; la lupa muestra más nombres.", fg="#555555", justify="left",
                 wraplength=600).pack(side=tk.BOTTOM, anchor="w")
        der = tk.Frame(pw); pw.add(der, weight=3)
        self.fig_f = plt.figure(figsize=(9, 7))
        self.canvas_f = FigureCanvasTkAgg(self.fig_f, master=der)
        from matplotlib.backends.backend_tkagg import NavigationToolbar2Tk
        NavigationToolbar2Tk(self.canvas_f, der).update()
        self.canvas_f.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.tips_f = _Tooltips(self.canvas_f)
        self._F = None
        self._orden_fases = ("λ nm", False)

    def _calcular_fases(self, auto: bool = True, fondo: bool = False):
        if self.res is None:
            return
        from . import fases
        if fondo:
            r, esp = self.res, self.f_esp.get()

            def trabajo():
                return fases.analizar(r, esp)

            def al_terminar(F):
                if self.res is not r or not self._vive():
                    return
                self._F = F
                if F.get("ok"):
                    n = len(F["C"]) - 1
                    self.sp_ka.config(to=n); self.sp_kd.config(to=n)
                    self.f_ka.set(F["ka"]); self.f_kd.set(F["kd"])
                self._llenar_fases()
                self._dibujar_fases()

            self.txt_fases.delete("1.0", tk.END)
            self.txt_fases.insert("1.0", "calculando las fases de la descarga…")
            en_segundo_plano(self, trabajo, al_terminar,
                             lambda ex: messagebox.showerror("Fases de la descarga", str(ex), parent=self))
            return
        try:
            if auto:
                F = fases.analizar(self.res, self.f_esp.get())
            else:
                F = fases.analizar(self.res, self.f_esp.get(), ka=int(self.f_ka.get()), kd=int(self.f_kd.get()))
        except Exception as e:
            messagebox.showerror("Fases de la descarga", str(e), parent=self)
            return
        self._F = F
        if F.get("ok"):
            n = len(F["C"]) - 1
            self.sp_ka.config(to=n); self.sp_kd.config(to=n)
            self.f_ka.set(F["ka"]); self.f_kd.set(F["kd"])
        self._llenar_fases()
        self._dibujar_fases()

    def _llenar_fases(self):
        from . import fases
        F = self._F
        for tv in (self.tv_fr, self.tv_li):
            tv.delete(*tv.get_children())
        self.txt_fases.delete("1.0", tk.END)
        self.txt_fases.insert("1.0", fases.texto_resumen(F) if F else "")
        if not F or "C" not in F:
            return
        for r in F["C"].itertuples():
            hora = f"{r.t_ini_ms:.2f}–{r.t_fin_ms:.2f}" + (" ?" if r.hora_incierta_ms > 0 else "")
            ar = (f"{r.azul_sobre_rojo:.2f} ± {r.azul_sobre_rojo_err:.2f}" if np.isfinite(r.azul_sobre_rojo) else "—")
            tag = ("antes",) if r.frame == F.get("ka") else ("despues",) if r.frame == F.get("kd") else \
                ("sin",) if not r.plasma else ()
            self.tv_fr.insert("", tk.END, iid=f"f{r.frame}", values=(r.frame, hora, ar, r.que_pasa), tags=tag)
        if not F.get("ok") or F["L"].empty:
            return
        col, desc = self._orden_fases
        clave = {"λ nm": "lam", "asignación": "identificado" if "identificado" in F["L"] else "mejor", "nivel": "nivel", "antes": "snr_antes", "después": "snr_despues",
                 "crece ×": "crece_x", "cambio": "cambio"}[col]
        L = F["L"].sort_values(clave, ascending=not desc, na_position="last")
        A_ = self.res.asignaciones.set_index("candidato")
        imp = set(A_.index[A_.posible_impulso.to_numpy(bool)]) if "posible_impulso" in A_ else set()
        for r in L.itertuples():
            cr = f"{r.crece_x:.1f}" if np.isfinite(r.crece_x) else ""
            tags = (("posible_impulso",) if r.candidato in imp else (r.cambio,)) + (("ref",) if r.es_referencia else ())
            self.tv_li.insert("", tk.END, iid=r.candidato,
                              values=(f"{r.lam:.2f}", (getattr(r, "identificado", "") or r.mejor or "—")
                                      + ("  ← referencia" if r.es_referencia else "")
                                      + ("  ⚠ ¿impulso?" if r.candidato in imp else ""),
                                      r.nivel, "sí" if r.antes else "no", "sí" if r.despues else "no", cr, r.cambio),
                              tags=tags)

    def _ordenar_fases(self, col):
        c, d = self._orden_fases
        self._orden_fases = (col, not d if c == col else col in ("crece ×", "antes", "después"))
        self._llenar_fases()

    def _fases_frame_doble(self, ev):
        it = self.tv_fr.identify_row(ev.y)
        if not it:
            return
        k = int(it[1:])
        (self.f_ka if (ev.state & 0x1) else self.f_kd).set(k)
        self._calcular_fases(auto=False)

    def _dibujar_fases(self):
        from . import fases
        if self._F is None:
            return
        self.tips_f.limpiar()
        info = fases.dibujar(self.fig_f, self.res, self._F, ip=self.ip)
        axs_esp = self.fig_f.axes[1:3] if len(self.fig_f.axes) >= 3 else []
        if info and axs_esp:
            for ax_, pts in zip(axs_esp, (info.get("puntos_a", []), info.get("puntos_d", []))):
                self.tips_f.agregar(ax_, [x for x, _, _, _ in pts], [y for _, y, _, _ in pts],
                                    [t for _, _, t, _ in pts], lambda i, c=[c for *_, c in pts]: self._fases_sel_linea(c[i]))
        sel = self.tv_li.selection()
        Li = self._F["L"].set_index("candidato") if self._F.get("ok") and not self._F["L"].empty else None
        if sel and Li is not None and sel[0] in Li.index and axs_esp:
            r = Li.loc[sel[0]]
            for ax2 in axs_esp:
                ax2.axvline(r.lam, color="tab:green", lw=1.5, alpha=0.8)
            ax2.text(r.lam, 0.02, f" {r.get('identificado', '') or r.mejor} {r.lam:.2f} · {r.cambio}" + (f" ×{r.crece_x:.1f}" if np.isfinite(r.crece_x)
                                                                             else ""),
                     transform=ax2.get_xaxis_transform(), color="tab:green", fontsize=8, va="bottom")
        self.canvas_f.draw_idle()

    def _fases_sel_linea(self, cand):
        if cand in self.tv_li.get_children():
            self.tv_li.selection_set(cand); self.tv_li.see(cand)

    def _exportar_fases(self):
        if not self._F or not self._F.get("ok"):
            return
        f = filedialog.asksaveasfilename(parent=self, defaultextension=".csv",
                                         initialfile=f"fases_{self.shot}_{self._F['esp']}.csv")
        if not f:
            return
        from . import fases
        base = f[:-4] if f.lower().endswith(".csv") else f
        self._F["C"].to_csv(base + "_frames.csv", index=False)
        self._F["L"].to_csv(base + "_lineas.csv", index=False)
        self._F["R"].to_csv(base + "_por_ion.csv", index=False)
        with open(base + "_resumen.txt", "w", encoding="utf-8") as fh:
            fh.write(fases.texto_resumen(self._F) + "\n")
        messagebox.showinfo("Fases de la descarga", f"Guardados:\n{base}_frames.csv\n{base}_lineas.csv\n"
                                                    f"{base}_por_ion.csv\n{base}_resumen.txt", parent=self)

    def _armar_resumen(self):
        from . import resumen as rs
        tab = tk.Frame(self.nb); self.nb.insert(0, tab, text="Resumen"); self.nb.select(tab)
        ctl = tk.Frame(tab); ctl.pack(side=tk.TOP, fill=tk.X)
        self.r_amb = tk.BooleanVar(value=False)
        self.r_max = tk.IntVar(value=rs.MAX_LINEAS)
        tk.Checkbutton(ctl, text="incluir ambiguas", variable=self.r_amb,
                       command=self._llenar_resumen).pack(side=tk.LEFT, padx=4)
        tk.Label(ctl, text="máx. líneas").pack(side=tk.LEFT, padx=(10, 2))
        tk.Spinbox(ctl, from_=3, to=30, width=4, textvariable=self.r_max,
                   command=self._llenar_resumen).pack(side=tk.LEFT)
        tk.Button(ctl, text="Export summary (CSV)", command=self._exportar_resumen).pack(side=tk.RIGHT, padx=4, pady=3)
        self.lbl_r = tk.Label(tab, text="", anchor="w", justify="left", fg="#333333")
        self.lbl_r.pack(side=tk.TOP, fill=tk.X, padx=6)
        tk.Label(tab, text="Entran: asignada o probable · no «poco fiable» · ≥ 2 frames · no es pico de 1 frame "
                           "(rayo X / ruido) · no solo en la suma; además las estructuras confirmadas (par O V 646.6/650.0, bulto O III). "
                           "τ = 0 inicio del plasma, 1 fin · aparece / apaga = primer y último frame con ≥ 30 % de su máximo · "
                           "subida → meseta = intensidad media en la meseta de Ip (≥ 85 % de su máximo) / en la subida "
                           "(«solo meseta» = no se veía en la subida; «—» sin Ip) · ordenada por τ máx. "
                           "Doble clic en una fila: ver por qué en «Candidatos».",
                 anchor="w", justify="left", fg="#666666", wraplength=1400).pack(side=tk.TOP, fill=tk.X, padx=6)
        izq = tk.Frame(tab); izq.pack(fill=tk.BOTH, expand=True)
        cols = ("linea", "esp", "tau_on", "tau_max", "tau_off", "sube", "lam", "estado", "frames", "snr")
        self.tv_r = ttk.Treeview(izq, columns=cols, show="headings", selectmode="browse")
        for c, t, w in (("linea", "línea identificada", 290), ("esp", "curva de", 80), ("tau_on", "τ aparece", 80),
                        ("tau_max", "τ máx", 70), ("tau_off", "τ apaga", 75), ("sube", "subida → meseta", 115),
                        ("lam", "λ obs [nm]", 85), ("estado", "estado", 200), ("frames", "frames", 60), ("snr", "SNR máx", 70)):
            self.tv_r.heading(c, text=t); self.tv_r.column(c, width=w, anchor="w")
        sb = tk.Scrollbar(izq, orient="vertical", command=self.tv_r.yview); self.tv_r.configure(yscrollcommand=sb.set)
        sb.pack(side=tk.RIGHT, fill=tk.Y); self.tv_r.pack(fill=tk.BOTH, expand=True)
        self.tv_r.bind("<Double-1>", lambda e: self._resumen_a_candidatos())
        self._resumen_df = pd.DataFrame()

    def _llenar_resumen(self):
        from . import resumen as rs
        if self.res is None:
            self.lbl_r.config(text="Calculando…")
            return
        try:
            m = max(1, int(self.r_max.get()))
        except (tk.TclError, ValueError):
            m = rs.MAX_LINEAS
        S, conteo = rs.lineas_resumen(self.res, incluir_ambiguas=self.r_amb.get(), max_lineas=m)
        S = rs.tiempos(self.res, S, ip=self.ip).sort_values(["tau_max", "snr_max"], ascending=[True, False],
                                                             na_position="last")
        self._resumen_df = S
        t0, t1, _ts, _tm, fuente = rs.fases_ip(self.res, self.ip)
        self.lbl_r.config(text=f"Shot {self.shot} · gas: {self.res.gas or '?'} · "
                               + rs.texto_conteo(len(self.res.asignaciones), len(S), conteo)
                               + (f"\nPlasma (τ = 0 → 1): {t0:.2f}–{t1:.2f} ms según {fuente}" if t0 is not None else ""))
        self.tv_r.delete(*self.tv_r.get_children())
        f2 = lambda v: f"{v:.2f}" if np.isfinite(v) else "—"
        for r in S.itertuples():
            sube = ("solo meseta" if r.sube_x == np.inf else f"×{r.sube_x:.1f}" if np.isfinite(r.sube_x) else "—")
            self.tv_r.insert("", tk.END, iid=r.candidato, tags=(r.estado_corto if r.estado_corto in COLOR_ESTADO else "estructura",), values=(
                r.linea, r.esp_rep, f2(r.tau_aparece), f2(r.tau_max), f2(r.tau_apaga), sube,
                f"{r.lam_obs:.2f}", r.estado_corto, int(r.n_frames), f"{r.snr_max:.0f}"))
        for est, col in COLOR_ESTADO.items():
            self.tv_r.tag_configure(est, foreground=col)
        self.tv_r.tag_configure("estructura", foreground="#8c2d04")

    def _resumen_a_candidatos(self):
        sel = self.tv_r.selection()
        if not sel:
            return
        self._seleccionar_en_lista(sel[0])
        self.nb.select(self._tab_cand)
        self._mostrar_detalle()

    def _exportar_resumen(self):
        if self.res is None or self._resumen_df.empty:
            return
        f = filedialog.asksaveasfilename(parent=self, defaultextension=".csv", initialfile=f"resumen_{self.shot}.csv")
        if f:
            self._resumen_df.to_csv(f, index=False)

    def _exportar_csv(self):
        if self.res is None:
            return
        f = filedialog.asksaveasfilename(parent=self, defaultextension=".csv",
                                         initialfile=f"asignacion_{self.shot}.csv")
        if f:
            self.res.asignaciones.to_csv(f, index=False)

    def _exportar_txt(self):
        if self.res is None:
            return
        f = filedialog.asksaveasfilename(parent=self, defaultextension=".txt",
                                         initialfile=f"detalle_asignacion_{self.shot}.txt")
        if not f:
            return
        A = self.res.asignaciones
        A = A.assign(_o=~A.estado_corto.isin(co.DECIDIDOS)).sort_values(["_o", "snr_max"], ascending=[True, False])
        with open(f, "w", encoding="utf-8") as fh:
            fh.write(co.resumen(self.res) + "\n\n")
            for c in A.candidato:
                fh.write(co.detalle_texto(co.detalle(self.res, c)) + "\n\n" + "─" * 100 + "\n\n")


def pc_timing(r):
    try:
        from . import datos
        return datos.timing_table(r.data)[["espectrometro", "frames", "delay_ms", "fuente_tiempo", "sin_medir"]].to_string(
            index=False)
    except Exception:
        return None
