"""
maps.py - Carga del mapa y utilidades sobre la rejilla.

Convenciones de toda la biblioteca:
  * El mapa es una matriz booleana `free` (True = celda libre).
  * Los puntos se expresan como (fila, columna) = (i, j).
  * Al interactuar con el usuario (clics, linea de comandos) se usa (x, y)
    = (columna, fila), como en una imagen.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def load_map(path: str | Path, threshold: float = 0.5) -> np.ndarray:
    """Lee una imagen y devuelve `free` (True = libre, False = obstaculo)."""
    img = Image.open(path).convert("L")
    a = np.asarray(img, dtype=float) / 255.0
    return a > threshold


def xy_to_ij(p_xy) -> tuple[int, int]:
    """(x, y) de imagen -> (fila, columna)."""
    return int(round(p_xy[1])), int(round(p_xy[0]))


def in_bounds(shape, i: int, j: int) -> bool:
    return 0 <= i < shape[0] and 0 <= j < shape[1]


def check_point(free: np.ndarray, p_ij, name: str = "punto") -> None:
    """Lanza ValueError si el punto esta fuera del mapa o en un obstaculo."""
    i, j = p_ij
    if not in_bounds(free.shape, i, j):
        raise ValueError(f"El {name} {p_ij} esta fuera del mapa.")
    if not free[i, j]:
        raise ValueError(f"El {name} {p_ij} esta dentro de un obstaculo.")


def segment_is_free(free: np.ndarray, p, q, samples_per_px: int = 4) -> bool:
    """True si el segmento p-q (en (fila, col), coordenadas reales) solo pasa
    por celdas libres. Se muestrea el segmento y se mira la celda mas cercana."""
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    n = max(2, int(np.ceil(np.hypot(*(q - p)) * samples_per_px)) + 1)
    for t in np.linspace(0.0, 1.0, n):
        i, j = np.rint(p + t * (q - p)).astype(int)
        if not in_bounds(free.shape, i, j) or not free[i, j]:
            return False
    return True


def uniform_speed(free: np.ndarray, value: float = 1.0) -> np.ndarray:
    """Mapa de velocidades constante (FM basico). FM^2 sustituira esto por
    una velocidad que crece con la distancia a los obstaculos."""
    return np.where(free, value, 0.0)


# ---------------------------------------------------------------------------
# FM^2: velocidad a partir de la distancia a los obstaculos
# ---------------------------------------------------------------------------
def obstacle_boundary(free: np.ndarray) -> np.ndarray:
    """Celdas de obstaculo con algun vecino (4-vecindad) libre."""
    occ = ~free
    P = np.pad(free, 1, constant_values=False)
    touches = P[:-2, 1:-1] | P[2:, 1:-1] | P[1:-1, :-2] | P[1:-1, 2:]
    return occ & touches


def distance_to_obstacles(free: np.ndarray, method: str = "sweeping",
                          order: int = 1, neighbors: int = 4) -> np.ndarray:
    """Distancia (en pixeles) de cada celda al obstaculo mas cercano.

    Es la primera pasada de FM^2: un Fast Marching con velocidad 1 en todo
    el mapa cuyas fuentes son las celdas de obstaculo del borde (dentro de
    los obstaculos no hace falta). En celdas de obstaculo vale 0.
    method: "sweeping" (rapido) o "fm" (con order/neighbors a elegir).
    """
    from .fm import arrival_time, fast_sweeping   # evita import circular

    border = obstacle_boundary(free)
    sources = list(zip(*np.nonzero(border)))
    if not sources:
        raise ValueError("El mapa no tiene obstaculos.")
    everything = np.ones(free.shape, dtype=bool)
    if method == "sweeping":
        D = fast_sweeping(everything, sources, init_radius=0.0)
    elif method == "fm":
        D = arrival_time(everything, sources, order=order, neighbors=neighbors,
                         init_radius=0.0)
    else:
        raise ValueError('method debe ser "sweeping" o "fm"')
    D[~free] = 0.0
    return D


def fm2_speed(free: np.ndarray, saturation: float | None = None,
              distance: np.ndarray | None = None, **kw) -> np.ndarray:
    """Mapa de velocidades de FM^2 (Fast Marching Square).

    F(x) = min(D(x), d_sat) / d_sat, con D la distancia a los obstaculos.
      saturation=None : d_sat = max(D)  (como rescale(D) en FM2_tuto.m)
      saturation=s    : a mas de s pixeles de una pared la velocidad es 1;
                        el camino se separa de las paredes hasta s pixeles
                        y no se desvia innecesariamente en zonas amplias.
    En celdas libres F >= 1/d_sat > 0; en obstaculos F = 0.
    `kw` se pasa a distance_to_obstacles.
    """
    D = distance_to_obstacles(free, **kw) if distance is None else distance
    d_sat = float(D[free].max()) if saturation is None else float(saturation)
    if d_sat <= 0:
        raise ValueError("saturation debe ser > 0")
    F = np.minimum(D, d_sat) / d_sat
    F[~free] = 0.0
    return F
