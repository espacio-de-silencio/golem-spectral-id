# golem-spectral-id

Identificación espectral de las descargas del tokamak GOLEM (FJFI ČVUT, Praga) con sus cinco espectrómetros
(UV, VIS, IRVISUV, Halpha, IR).

## Instalar

Python 3.10 o más nuevo, con Tkinter.

```
pip install git+https://github.com/<usuario>/golem-spectral-id
```

o, con el repositorio descargado:

```
pip install -r requirements.txt
```

## Usar

```
python -m spectral_id            # ventana de inicio: número de shot, gas, carpeta de datos
python -m spectral_id 46484      # abre directo ese shot
```

Si se instaló con pip, también: `golem-spectral-id`.

Los datos de cada shot se bajan de GOLEM a `<carpeta>/shot_<N>/` la primera vez (~30–60 s) y después se leen del disco.

Desde Python:

```python
from spectral_id import analisis_shot

res = analisis_shot.correr(46484, carpeta=".", gas="H")
print(res.asignaciones[["rotulo", "nivel"]])
```


