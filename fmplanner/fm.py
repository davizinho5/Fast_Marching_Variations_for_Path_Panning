"""
fm.py - Resolucion de la ecuacion eikonal |grad T| = 1/F con Fast Marching.

Todo esta escrito en Python puro (listas + heapq) a proposito: el objetivo
es que el codigo se pueda leer junto a la documentacion teorica
(docs/fm_teoria.tex). Variantes disponibles, combinables entre si:

  order=1, neighbors=4   FM clasico de primer orden (Sethian).
  order=2, neighbors=4   Segundo orden: diferencias regresivas de 2 puntos
                         cuando hay dos vecinos aguas arriba conocidos.
  order=1|2, neighbors=8 Multiplantilla (idea de MSFM, Hassouna y Farag
                         2007): ademas de la plantilla de ejes se usa la
                         girada 45 grados (diagonales). Se combinan con el
                         minimo (1er orden) o la media (2o orden).
  goal=(i, j)            Parada temprana al aceptar el destino.
  heuristic=True         FM*: la cola se ordena por T + h, con h una cota
                         inferior del tiempo hasta el destino (como A*).

Funcion principal: arrival_time(...). El resto son piezas internas que se
explican en la documentacion.
"""
from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass, field

import numpy as np

from .maps import check_point, segment_is_free

INF = math.inf

# Vecindades para propagar el frente.
N4 = ((1, 0), (-1, 0), (0, 1), (0, -1))
N8 = N4 + ((1, 1), (1, -1), (-1, 1), (-1, -1))

# Plantillas (stencils): cada una es un par de direcciones ortogonales.
AXES = ((1, 0), (0, 1))        # plantilla 1: ejes, separacion h
DIAGONALS = ((1, 1), (1, -1))  # plantilla 2: diagonales, separacion h*sqrt(2)


@dataclass
class FMInfo:
    """Informacion de una ejecucion (para comparar metodos)."""
    order: int
    neighbors: int
    heuristic: bool
    accepted: int = 0          # nodos aceptados (congelados)
    seconds: float = 0.0
    reached_goal: bool = False
    accepted_mask: np.ndarray | None = field(default=None, repr=False)


# ---------------------------------------------------------------------------
# Resolucion local: suma de terminos cuadraticos
# ---------------------------------------------------------------------------
def solve_upwind(terms, f: float) -> float:
    """Resuelve  sum_k alpha_k (T - beta_k)^2 = f^2  con causalidad.

    terms : lista de (alpha, beta, t1), uno por direccion de la plantilla.
            t1 es el valor del vecino aguas arriba usado en esa direccion.
    f     : 1 / F (inverso de la velocidad) en la celda.

    Se prueba primero con todas las direcciones; si no hay solucion real o
    la solucion no es mayor que todos los t1 usados (la informacion debe
    venir de valores mas pequenos), se descarta la direccion con mayor t1
    y se repite. Con una sola direccion la solucion es beta + f/sqrt(alpha).
    """
    terms = sorted(terms, key=lambda t: t[2])
    for k in range(len(terms), 0, -1):
        A = B = C = 0.0
        for alpha, beta, _ in terms[:k]:
            A += alpha
            B += alpha * beta
            C += alpha * beta * beta
        C -= f * f
        disc = B * B - A * C
        if disc < 0.0:
            continue
        T = (B + math.sqrt(disc)) / A
        if T >= terms[k - 1][2]:
            return T
    return INF


# ---------------------------------------------------------------------------
# Rejilla de trabajo (listas planas: mucho mas rapido que indexar numpy)
# ---------------------------------------------------------------------------
class _Grid:
    def __init__(self, free: np.ndarray, speed: np.ndarray):
        self.n, self.m = free.shape
        self.free = free.ravel().tolist()
        self.inv_f = (1.0 / np.where(free, speed, 1.0)).ravel().tolist()
        self.T = [INF] * (self.n * self.m)
        self.known = [False] * (self.n * self.m)

    def ok(self, i, j):
        """Dentro del mapa y libre."""
        return 0 <= i < self.n and 0 <= j < self.m and self.free[i * self.m + j]

    def diag_open(self, i, j, di, dj):
        """Un paso diagonal (di, dj) desde (i, j) no atraviesa una pared en
        diagonal: al menos una de las dos celdas intermedias es libre."""
        return self.ok(i + di, j) or self.ok(i, j + dj)

    def val(self, i, j):
        """T del vecino si ya es conocido (aceptado); si no, infinito."""
        if 0 <= i < self.n and 0 <= j < self.m:
            k = i * self.m + j
            if self.known[k]:
                return self.T[k]
        return INF


def _direction_terms(g: _Grid, a, b, di, dj, order):
    """Terminos (1er orden, 2o orden) para la direccion (di, dj) en (a, b).

    Se escoge el vecino aguas arriba de menor T entre (a+di, b+dj) y
    (a-di, b-dj). Con separacion h = sqrt(di^2 + dj^2):
      1er orden: ((T - t1)/h)^2            -> alpha = 1/h^2,     beta = t1
      2o  orden: ((3T - 4t1 + t2)/(2h))^2  -> alpha = 9/(4h^2),  beta = (4t1 - t2)/3
    El 2o orden solo se usa si el vecino t2 (dos pasos) es conocido y t2 <= t1.
    """
    diag = di != 0 and dj != 0
    best_s, t1 = 0, INF
    for s in (1, -1):
        if diag and not g.diag_open(a, b, s * di, s * dj):
            continue
        t = g.val(a + s * di, b + s * dj)
        if t < t1:
            best_s, t1 = s, t
    if t1 == INF:
        return None, None
    h2 = float(di * di + dj * dj)
    first = (1.0 / h2, t1, t1)
    second = None
    if order == 2:
        i1, j1 = a + best_s * di, b + best_s * dj
        if not diag or g.diag_open(i1, j1, best_s * di, best_s * dj):
            t2 = g.val(i1 + best_s * di, j1 + best_s * dj)
            if t2 <= t1:
                second = (9.0 / (4.0 * h2), (4.0 * t1 - t2) / 3.0, t1)
    return first, second


def _stencil_value(g: _Grid, a, b, dirs, order, f):
    firsts, mixed, any_second = [], [], False
    for di, dj in dirs:
        fo, so = _direction_terms(g, a, b, di, dj, order)
        if fo is None:
            continue
        firsts.append(fo)
        mixed.append(so if so is not None else fo)
        any_second |= so is not None
    if not firsts:
        return INF
    if any_second:
        T = solve_upwind(mixed, f)
        if T < INF:
            return T
    return solve_upwind(firsts, f)  # respaldo de 1er orden


def local_update(g: _Grid, a, b, order, neighbors, combine="min"):
    """Nuevo valor tentativo de T en la celda (a, b).

    Con 8 vecinos hay dos estimaciones (plantilla de ejes y diagonal):
      combine="min"  : minimo (MSFM). Adecuado en 1er orden, donde ambas
                       plantillas sobrestiman la distancia.
      combine="mean" : media. Adecuado en 2o orden, donde el error local
                       puede ser negativo y el minimo acumularia ese sesgo.
    Si solo una plantilla tiene vecinos conocidos, se usa esa.
    """
    f = g.inv_f[a * g.m + b]
    T = _stencil_value(g, a, b, AXES, order, f)
    if neighbors == 8:
        Td = _stencil_value(g, a, b, DIAGONALS, order, f)
        if combine == "mean" and T < INF and Td < INF:
            T = 0.5 * (T + Td)
        else:
            T = min(T, Td)
    return T


# ---------------------------------------------------------------------------
# Bucle principal
# ---------------------------------------------------------------------------
def arrival_time(free: np.ndarray, sources, speed: np.ndarray | None = None,
                 order: int = 1, neighbors: int = 4, goal=None,
                 heuristic: bool = False, init_radius: float = 3.0,
                 combine: str = "auto", heuristic_weight: float = 1.0,
                 return_info: bool = False):
    """Tiempo de llegada T desde `sources` resolviendo |grad T| F = 1.

    free        : matriz booleana (True = libre). Los obstaculos quedan fuera
                  del calculo: la onda no entra en ellos.
    sources     : (i, j) o lista de (i, j). Celdas con T = 0.
    speed       : velocidad F > 0 en celdas libres (por defecto 1).
    order       : 1 o 2.
    neighbors   : 4 (plantilla de ejes) u 8 (ejes + diagonales, MSFM).
    goal        : (i, j). Si se da, se para al aceptar el destino.
    heuristic   : FM*: ordena la cola por T + w*h (requiere goal).
    heuristic_weight : w en [0, 1]. 1 = FM* puro; valores algo menores
                  (0.9) exploran mas pero el resultado es mucho mas preciso.
    init_radius : las celdas a distancia <= init_radius de una fuente, y con
                  linea de vista, se inicializan con la distancia exacta
                  (multiplicada por 1/F) y quedan fijas. 0 = solo la fuente.
                  Es clave para el 2o orden (la fuente puntual es singular).
    combine     : con 8 vecinos, como combinar las dos plantillas:
                  "min", "mean" o "auto" (min en 1er orden, mean en 2o).

    Devuelve T (np.inf en obstaculos y en celdas no aceptadas) y, si
    return_info=True, tambien un FMInfo.
    """
    if order not in (1, 2):
        raise ValueError("order debe ser 1 o 2")
    if neighbors not in (4, 8):
        raise ValueError("neighbors debe ser 4 u 8")
    if heuristic and goal is None:
        raise ValueError("FM* (heuristic=True) necesita goal")
    if combine == "auto":
        combine = "min" if order == 1 else "mean"
    if combine not in ("min", "mean"):
        raise ValueError('combine debe ser "auto", "min" o "mean"')

    free = np.asarray(free, dtype=bool)
    if speed is None:
        speed = np.ones(free.shape, dtype=float)
    if np.any(speed[free] <= 0):
        raise ValueError("La velocidad debe ser > 0 en las celdas libres.")
    if isinstance(sources, tuple) and len(sources) == 2 and np.isscalar(sources[0]):
        sources = [sources]
    sources = [tuple(map(int, s)) for s in sources]
    for s in sources:
        check_point(free, s, "punto de inicio")
    if goal is not None:
        goal = tuple(map(int, goal))
        check_point(free, goal, "destino")

    t0 = time.perf_counter()
    g = _Grid(free, speed)
    n, m = g.n, g.m
    T, known, inv_f = g.T, g.known, g.inv_f

    # Heuristica de FM*: distancia euclidea / velocidad maxima (cota inferior).
    if heuristic:
        gi, gj = goal
        fmin = heuristic_weight * float(np.min(1.0 / speed[free]))
        h = lambda k: fmin * math.hypot(k // m - gi, k % m - gj)  # noqa: E731
    else:
        h = lambda k: 0.0  # noqa: E731

    heap = []
    locked = [False] * (n * m)   # valores exactos de la inicializacion

    def push(k, t):
        T[k] = t
        heapq.heappush(heap, (t + h(k), k))

    # --- Inicializacion -----------------------------------------------------
    R = int(math.floor(init_radius))
    for si, sj in sources:
        push(si * m + sj, 0.0)
        locked[si * m + sj] = True
        for di in range(-R, R + 1):
            for dj in range(-R, R + 1):
                d = math.hypot(di, dj)
                if d == 0 or d > init_radius:
                    continue
                a, b = si + di, sj + dj
                if not g.ok(a, b) or not segment_is_free(free, (si, sj), (a, b)):
                    continue
                k = a * m + b
                t = d * 0.5 * (inv_f[si * m + sj] + inv_f[k])
                if t < T[k]:
                    push(k, t)
                    locked[k] = True

    # --- Marcha ---------------------------------------------------------------
    nbrs = N8 if neighbors == 8 else N4
    stop = goal[0] * m + goal[1] if goal is not None else -1
    accepted = 0
    reached = False
    while heap:
        _, k = heapq.heappop(heap)
        if known[k]:
            continue                      # entrada obsoleta de la cola
        known[k] = True
        accepted += 1
        if k == stop:
            reached = True
            break
        i, j = divmod(k, m)
        for di, dj in nbrs:
            a, b = i + di, j + dj
            if not g.ok(a, b):
                continue
            q = a * m + b
            if known[q] or locked[q]:
                continue
            if di and dj and not g.diag_open(i, j, di, dj):
                continue
            t = local_update(g, a, b, order, neighbors, combine)
            if t < T[q]:
                push(q, t)

    known_arr = np.array(known, dtype=bool).reshape(n, m)
    T_arr = np.array(T, dtype=float).reshape(n, m)
    T_arr[~known_arr] = INF        # solo son definitivos los aceptados

    if not return_info:
        return T_arr
    info = FMInfo(order=order, neighbors=neighbors, heuristic=heuristic,
                  accepted=accepted, seconds=time.perf_counter() - t0,
                  reached_goal=reached if goal is not None else True,
                  accepted_mask=known_arr)
    return T_arr, info


# Atajos con nombre, por comodidad y para la documentacion.
def fm_first_order(free, sources, **kw):
    return arrival_time(free, sources, order=1, neighbors=4, **kw)


def fm_second_order(free, sources, **kw):
    return arrival_time(free, sources, order=2, neighbors=4, **kw)


def fm_eight_neighbors(free, sources, order=1, **kw):
    return arrival_time(free, sources, order=order, neighbors=8, **kw)


def fm_star(free, sources, goal, order=1, neighbors=8,
            heuristic_weight=0.9, **kw):
    """FM* con los valores recomendados (ver docs): 8 vecinos y peso 0.9."""
    return arrival_time(free, sources, order=order, neighbors=neighbors,
                        goal=goal, heuristic=True,
                        heuristic_weight=heuristic_weight, **kw)


# ---------------------------------------------------------------------------
# Fast Sweeping (Zhao 2005): otra familia de metodos, sin cola de prioridad
# ---------------------------------------------------------------------------
def _exact_init(free, sources, inv_f, init_radius):
    """Valores exactos alrededor de las fuentes (mismo criterio que en FM)."""
    n, m = free.shape
    T0 = np.full((n, m), INF)
    R = int(math.floor(init_radius))
    for si, sj in sources:
        T0[si, sj] = 0.0
        for di in range(-R, R + 1):
            for dj in range(-R, R + 1):
                d = math.hypot(di, dj)
                a, b = si + di, sj + dj
                if (d == 0 or d > init_radius or not (0 <= a < n and 0 <= b < m)
                        or not free[a, b]
                        or not segment_is_free(free, (si, sj), (a, b))):
                    continue
                T0[a, b] = min(T0[a, b], d * 0.5 * (inv_f[si, sj] + inv_f[a, b]))
    return T0


def fast_sweeping(free: np.ndarray, sources, speed: np.ndarray | None = None,
                  init_radius: float = 3.0, tol: float = 1e-9,
                  max_iter: int = 200, return_info: bool = False):
    """Fast Sweeping de 1er orden, 4 vecinos (Zhao 2005).

    Resuelve exactamente el mismo sistema discreto que FM de 1er orden con
    4 vecinos, pero en lugar de ordenar los nodos con una cola, aplica
    iteraciones de Gauss-Seidel con cuatro ordenes de barrido alternos:
    (+i,+j), (+i,-j), (-i,+j), (-i,-j). Cada barrido propaga correctamente
    las caracteristicas cuya direccion cae en su cuadrante.

    Vectorizacion: en un barrido (+i,+j) la celda (i,j) solo necesita las
    celdas (i-1,j) e (i,j-1) ya actualizadas, que estan en la antidiagonal
    anterior (i+j-1). Las celdas de una misma antidiagonal no son vecinas
    entre si, asi que se actualizan todas a la vez con NumPy. Los otros
    tres barridos se obtienen invirtiendo ejes (vistas de numpy).
    """
    free = np.asarray(free, dtype=bool)
    if speed is None:
        speed = np.ones(free.shape, dtype=float)
    if isinstance(sources, tuple) and len(sources) == 2 and np.isscalar(sources[0]):
        sources = [sources]
    sources = [tuple(map(int, s)) for s in sources]
    for s in sources:
        check_point(free, s, "punto de inicio")

    t0 = time.perf_counter()
    n, m = free.shape
    inv_f = 1.0 / np.where(free, speed, 1.0)
    T0 = _exact_init(free, sources, inv_f, init_radius)
    fixed = np.isfinite(T0)

    # Rejilla con borde de infinitos para no comprobar limites.
    Tp = np.full((n + 2, m + 2), INF)
    Tp[1:-1, 1:-1] = T0
    Fp = np.zeros((n + 2, m + 2))
    Fp[1:-1, 1:-1] = inv_f
    Up = np.zeros((n + 2, m + 2), dtype=bool)        # celdas que se actualizan
    Up[1:-1, 1:-1] = free & ~fixed

    # Indices (en coordenadas con borde) de cada antidiagonal k = i + j.
    diags = []
    for k in range(n + m - 1):
        i = np.arange(max(0, k - m + 1), min(n, k + 1))
        diags.append((i + 1, k - i + 1))

    it = 0
    for it in range(1, max_iter + 1):
        change = 0.0
        for si, sj in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            T = Tp[::si, ::sj]          # vistas: escribir en T escribe en Tp
            F = Fp[::si, ::sj]
            U = Up[::si, ::sj]
            for I, J in diags:
                sel = U[I, J]
                if not sel.any():
                    continue
                I2, J2 = I[sel], J[sel]
                a = np.minimum(T[I2 - 1, J2], T[I2 + 1, J2])
                b = np.minimum(T[I2, J2 - 1], T[I2, J2 + 1])
                f = F[I2, J2]
                lo, hi = np.minimum(a, b), np.maximum(a, b)
                with np.errstate(invalid="ignore"):
                    gap = hi - lo                      # inf - inf -> nan
                    two = 0.5 * (lo + hi + np.sqrt(np.maximum(2 * f * f - gap ** 2, 0.0)))
                    new = np.where(gap >= f, lo + f, two)
                    new = np.where(np.isnan(gap), lo + f, new)  # ambos inf
                old = T[I2, J2]
                better = new < old
                if better.any():
                    d = old[better] - new[better]
                    d = d[np.isfinite(d)]
                    if d.size:
                        change = max(change, float(d.max()))
                    else:
                        change = INF
                    T[I2[better], J2[better]] = new[better]
        if change <= tol:
            break

    T_arr = Tp[1:-1, 1:-1].copy()
    T_arr[~free] = INF
    if not return_info:
        return T_arr
    info = FMInfo(order=1, neighbors=4, heuristic=False,
                  accepted=int(np.isfinite(T_arr).sum()),
                  seconds=time.perf_counter() - t0, reached_goal=True,
                  accepted_mask=np.isfinite(T_arr))
    info.iterations = it
    return T_arr, info
