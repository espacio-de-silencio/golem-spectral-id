__version__ = "1.2 · 22-nov-2026"

_NOMBRES_VIEJOS = {"completo": "analisis_shot", "hilos": "segundo_plano"}


def __getattr__(nombre):
    if nombre in _NOMBRES_VIEJOS:
        import importlib
        return importlib.import_module(f"{__name__}.{_NOMBRES_VIEJOS[nombre]}")
    raise AttributeError(f"module {__name__!r} has no attribute {nombre!r}")
