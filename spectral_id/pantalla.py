import os


def escala_tk(root):
    forzada = os.environ.get("GOLEM_TK_SCALING")
    if forzada:
        try:
            root.tk.call("tk", "scaling", float(forzada))
            return float(forzada)
        except ValueError:
            pass
    esc = root.winfo_fpixels("1i") / 72.0
    root.tk.call("tk", "scaling", esc)
    return esc


def ajustar(win, ancho, alto, maximizar_si_no_cabe=True):
    sw, sh = win.winfo_screenwidth(), win.winfo_screenheight()
    W, H = min(int(ancho), sw - 10), min(int(alto), sh - 80)
    win.geometry(f"{W}x{H}+{max((sw - W) // 2, 0)}+0")
    if maximizar_si_no_cabe and (ancho > sw - 10 or alto > sh - 80):
        try:
            win.state("zoomed")
        except Exception:
            pass
