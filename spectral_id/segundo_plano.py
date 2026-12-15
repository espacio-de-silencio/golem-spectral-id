from __future__ import annotations

import gc
import queue
import threading

_EN_CURSO = [0]


def _gc_pausar():
    if _EN_CURSO[0] == 0:
        gc.collect()
        gc.disable()
    _EN_CURSO[0] += 1


def _gc_reanudar():
    _EN_CURSO[0] = max(_EN_CURSO[0] - 1, 0)
    if _EN_CURSO[0] == 0:
        gc.enable()
        gc.collect()


def _existe(w) -> bool:
    try:
        return bool(w.winfo_exists())
    except Exception:
        return False


def en_segundo_plano(root, funcion, al_terminar, al_fallar=None, cada_ms: int = 200):
    cola: queue.Queue = queue.Queue()
    raiz = root._root() if hasattr(root, "_root") else root
    _gc_pausar()

    def trabajo():
        try:
            cola.put(("ok", funcion()))
        except BaseException as e:
            cola.put(("error", e))

    def revisar():
        try:
            tipo, x = cola.get_nowait()
        except queue.Empty:
            try:
                raiz.after(cada_ms, revisar)
            except Exception:
                _gc_reanudar()
            return
        _gc_reanudar()
        if root is not raiz and not _existe(root):
            return
        try:
            if tipo == "ok":
                al_terminar(x)
            elif al_fallar is not None:
                al_fallar(x)
            else:
                print(f"Error en el cálculo en segundo plano: {x}")
        except Exception as e:
            print(f"Error al mostrar el resultado: {e}")

    threading.Thread(target=trabajo, daemon=True).start()
    raiz.after(cada_ms, revisar)
