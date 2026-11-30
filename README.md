# fmplanner

Planificación de caminos con Fast Marching y métodos afines, en Python.

Python 3.11. Instalación: `py -3.11 -m pip install -r requirements.txt`
(scipy solo hace falta para el método del calor).

## Estructura

```
fmplanner/
  maps.py         mapa, validación de puntos, distancia a obstáculos, velocidad FM²
  fm.py           Fast Marching (1.er/2.º orden, 4/8 vecinos, FM*) y Fast Sweeping
  anisotropic.py  FM anisótropo (métrica de Riemann, Hopf-Lax en 8 triángulos)
  heat.py         método del calor (distancias con dos sistemas lineales)
  paths.py        extracción del camino: discreto, Euler, Heun, RK4, RK45;
                  métrica anisótropa; atajos por línea de vista; estadísticas
  planner.py      plan(...): cálculo + camino en una llamada
  plotting.py     figuras y selección de puntos con el ratón
  cli.py          opciones comunes de los programas principales
fm_tuto.py        programa principal FM   (equivalente a FM_tuto.m)
fm2_tuto.py       programa principal FM²  (equivalente a FM2_tuto.m)
benchmark.py      genera tablas y figuras de docs/
docs/             fm_teoria.tex (+ tablas), fm_teoria_completo.tex (todo en
                  un archivo), fm_teoria.pdf, figs/
```

## Teoría

```
Para una revisión teórica profunda sobre las posibles implementaciones de FMM se recomiendad mirar: 
[Fast Methods for Eikonal Equations: An Experimental Survey](https://ieeexplore.ieee.org/document/8672778)

Para una revisión explicativa para el uso de FMM, FM2 y FM Anisotrópico como algoritmo de cálculos de trayectrias en mapas 2D o 2,5D, se recomienda mirar: 
- [The Path to Efficiency: Fast Marching Method for Safer, More Efficient Mobile Robot Trajectories](https://ieeexplore.ieee.org/document/6582543)
- [An Anisotropic Fast Marching Method Applied to Path Planning for Mars Rovers](https://ieeexplore.ieee.org/abstract/document/8792479)

El documento que acompaña a este repositorio, fm_teoria.pdf es meramente explicativo sobre los métodos que se encuentran en esta biblioteca. Las explicaciones que ahí se encuentras son muy someras y no pretenden ser educativas, simplemente informativas. Para una buena comprensión, sería altamente recomendable ampliar esta información. 

```

## Uso rápido

```
python fm_tuto.py                                    # puntos con el ratón
python fm_tuto.py --start 100 300 --goal 440 300     # (x, y) en píxeles
python fm_tuto.py ... --order 2 --neighbors 8        # variante de FM
python fm_tuto.py ... --fmstar                       # FM* (heurística)
python fm_tuto.py ... --solver sweeping|heat         # otros métodos
python fm_tuto.py ... --solver anisotropic --aniso-ratio 2 --aniso-angle 0
python fm_tuto.py ... --extractor rk45 --shortcut    # otra extracción
python fm_tuto.py ... --compare                      # todos los métodos
python fm_tuto.py ... --compare-extractors           # todos los integradores

python fm2_tuto.py --start 100 300 --goal 440 300 --saturation 20
python fm2_tuto.py ... --wall-ratio 3                # FM² anisótropo
python fm2_tuto.py ... --compare                     # FM frente a FM²
```

Desde código:

```python
from fmplanner import load_map, plan, fm2_speed

free = load_map("room_test.png")
start, goal = (300, 100), (300, 440)                 # (fila, columna)
r = plan(free, start, goal, speed=fm2_speed(free, saturation=20),
         order=2, neighbors=8, extractor="rk45")
print(r.stats)                                       # longitud, coste, giros...
```

Convención: dentro de la biblioteca los puntos son `(fila, columna)`; en la
línea de comandos y con el ratón, `(x, y)` como en la imagen.

Para regenerar la documentación: `python benchmark.py` (unos minutos) y
compilar `docs/fm_teoria.tex` con pdflatex o latexmk.
