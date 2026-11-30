"""
anisotropic.py - Fast Marching anisotropo (metrica de Riemann).

En el caso isotropo el coste de moverse depende solo del punto: tiempo =
longitud / F(x). En el anisotropo depende tambien de la DIRECCION. Se
describe con un tensor metrico M(x) (matriz 2x2 simetrica definida
positiva): el tiempo de recorrer un desplazamiento pequeno v es

      |v|_M = sqrt(v^T M(x) v).

La ecuacion eikonal pasa a ser  sqrt(grad T^T M^{-1} grad T) = 1.

Discretizacion (Hopf-Lax / semi-lagrangiana): en la celda x se consideran
los 8 triangulos formados por dos vecinos consecutivos y1, y2 de la
8-vecindad (uno de eje y uno diagonal). Si el camino optimo llega a x
desde un punto y del lado y1-y2, y T es lineal en ese lado:

      T(x) = min_{0<=l<=1} [ (1-l) T1 + l T2 + |x - y(l)|_M ].

El minimo tiene forma cerrada (ver docs). Con M = I/F^2 se recupera el
caso isotropo.

Limitacion conocida: Fast Marching acepta los nodos en orden de T, lo que
solo es correcto si la direccion optima cae dentro del triangulo usado.
Con anisotropia moderada (cociente de velocidades hasta ~2-3) el error es
pequeno; para anisotropias fuertes existen metodos especificos (Ordered
Upwind Methods, FM-ASR), fuera del alcance de esta biblioteca.

Convencion de M: array (n, m, 3) con (M_ii, M_ij, M_jj) en coordenadas
(fila, columna).
"""
from __future__ import annotations

import heapq
import math
import time

import numpy as np

from .fm import FMInfo, INF, _Grid
from .maps import check_point, segment_is_free

# 8-vecindad en orden circular: cada par consecutivo forma un triangulo.
RING = ((0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1))


# ---------------------------------------------------------------------------
# Construccion de metricas
# ---------------------------------------------------------------------------
def metric_from_directions(theta: np.ndarray, f_par: np.ndarray,
                           f_perp: np.ndarray) -> np.ndarray:
    """Tensor metrico con velocidad f_par en la direccion `theta` y f_perp
    en la perpendicular.

    theta : angulo en radianes medido en la IMAGEN (x a la derecha, y hacia
            abajo) desde el eje x. Escalar o array.
    f_par, f_perp : velocidades (> 0), escalares o arrays.
    M = e e^T / f_par^2 + n n^T / f_perp^2, con e el vector unitario de la
    direccion (en (fila, col) = (sin theta, cos theta)) y n su normal.
    """
    theta, f_par, f_perp = np.broadcast_arrays(np.asarray(theta, float),
                                               np.asarray(f_par, float),
                                               np.asarray(f_perp, float))
    ei, ej = np.sin(theta), np.cos(theta)          # e en (fila, col)
    ni, nj = ej, -ei                                # normal
    a, b = 1.0 / f_par ** 2, 1.0 / f_perp ** 2
    M = np.empty(theta.shape + (3,))
    M[..., 0] = a * ei * ei + b * ni * ni
    M[..., 1] = a * ei * ej + b * ni * nj
    M[..., 2] = a * ej * ej + b * nj * nj
    return M


def constant_metric(shape, angle_deg: float, f_par: float, f_perp: float):
    """Metrica igual en todo el mapa (p. ej. corriente o viento constante,
    o un robot que avanza mas rapido en una direccion)."""
    theta = np.full(shape, math.radians(angle_deg))
    return metric_from_directions(theta, f_par, f_perp)


def isotropic_metric(speed: np.ndarray) -> np.ndarray:
    """M = I / F^2 (caso isotropo, para comprobaciones)."""
    s = np.where(speed > 0, speed, 1.0)
    M = np.zeros(speed.shape + (3,))
    M[..., 0] = M[..., 2] = 1.0 / s ** 2
    return M


def wall_aligned_metric(free: np.ndarray, speed: np.ndarray,
                        distance: np.ndarray, ratio: float = 2.0,
                        blend: float = 2.0) -> np.ndarray:
    """FM^2 anisotropo: moverse PARALELO a las paredes cuesta lo que indica
    `speed` (p. ej. la velocidad de FM^2); acercarse o alejarse de ellas es
    `ratio` veces mas lento.

    La direccion de las paredes es la perpendicular a grad D (D = distancia
    a obstaculos). Donde grad D no esta bien definido (eje medial, donde se
    juntan dos paredes) la metrica vuelve suavemente a ser isotropa:
    el cociente efectivo es 1 + (ratio - 1) * min(|grad D| , 1)^blend.
    """
    gi, gj = np.gradient(distance)
    norm = np.hypot(gi, gj)
    theta = np.arctan2(gi, gj) + np.pi / 2        # tangente a las paredes
    strength = np.clip(norm, 0.0, 1.0) ** blend
    eff = 1.0 + (ratio - 1.0) * strength
    F = np.where(free, speed, 1.0)
    return metric_from_directions(theta, F, F / eff)


def metric_norm(M: np.ndarray, vi, vj) -> float:
    return math.sqrt(M[0] * vi * vi + 2 * M[1] * vi * vj + M[2] * vj * vj)


# ---------------------------------------------------------------------------
# Actualizacion local de Hopf-Lax en un triangulo
# ---------------------------------------------------------------------------
def hopf_lax_triangle(T1, T2, a, e, Mxx, Mxy, Myy):
    """min_{0<=l<=1} T1 + l (T2 - T1) + |a - l e|_M.

    a = x - y1 (vector del vecino 1 a la celda), e = y2 - y1.
    Con q(l) = A - 2 B l + C l^2 (A = a'Ma, B = a'Me, C = e'Me) y
    d = T2 - T1, el punto estacionario es
        l* = (B - d * sqrt((A C - B^2) / (C - d^2))) / C ,
    valido si C > d^2 (la diferencia de tiempos no supera el coste de
    recorrer la arista). Se compara con los extremos l = 0 y l = 1.
    """
    ai, aj = a
    ei, ej = e
    A = Mxx * ai * ai + 2 * Mxy * ai * aj + Myy * aj * aj
    B = Mxx * ai * ei + Mxy * (ai * ej + aj * ei) + Myy * aj * ej
    C = Mxx * ei * ei + 2 * Mxy * ei * ej + Myy * ej * ej
    best = min(T1 + math.sqrt(A), T2 + math.sqrt(max(A - 2 * B + C, 0.0)))
    d = T2 - T1
    if C > d * d:
        det = A * C - B * B
        if det > 0:
            lam = (B - d * math.sqrt(det / (C - d * d))) / C
            if 0.0 < lam < 1.0:
                q = A - 2 * B * lam + C * lam * lam
                best = min(best, T1 + lam * d + math.sqrt(max(q, 0.0)))
    return best


# ---------------------------------------------------------------------------
# Bucle principal
# ---------------------------------------------------------------------------
def anisotropic_arrival_time(free: np.ndarray, sources, metric: np.ndarray,
                             goal=None, heuristic: bool = False,
                             heuristic_weight: float = 0.9,
                             init_radius: float = 3.0,
                             return_info: bool = False):
    """Tiempo de llegada con metrica de Riemann M(x) (ver modulo).

    free, sources, goal, heuristic, init_radius: como en fm.arrival_time.
    metric : array (n, m, 3) con (M_ii, M_ij, M_jj).
    Para FM* la cota inferior usa el menor coste por unidad de longitud
    (raiz del menor autovalor de M en el mapa).
    """
    free = np.asarray(free, dtype=bool)
    if metric.shape != free.shape + (3,):
        raise ValueError("metric debe tener forma (n, m, 3)")
    if isinstance(sources, tuple) and len(sources) == 2 and np.isscalar(sources[0]):
        sources = [sources]
    sources = [tuple(map(int, s)) for s in sources]
    for s in sources:
        check_point(free, s, "punto de inicio")
    if goal is not None:
        goal = tuple(map(int, goal))
        check_point(free, goal, "destino")
    if heuristic and goal is None:
        raise ValueError("FM* (heuristic=True) necesita goal")

    t0 = time.perf_counter()
    n, m = free.shape
    g = _Grid(free, np.ones(free.shape))
    T, known = g.T, g.known
    Mxx = metric[..., 0].ravel().tolist()
    Mxy = metric[..., 1].ravel().tolist()
    Myy = metric[..., 2].ravel().tolist()

    if heuristic:
        tr = metric[..., 0] + metric[..., 2]
        det = metric[..., 0] * metric[..., 2] - metric[..., 1] ** 2
        lam_min = 0.5 * (tr - np.sqrt(np.maximum(tr * tr - 4 * det, 0)))
        cmin = heuristic_weight * float(np.sqrt(lam_min[free].min()))
        gi, gj = goal
        h = lambda k: cmin * math.hypot(k // m - gi, k % m - gj)  # noqa: E731
    else:
        h = lambda k: 0.0  # noqa: E731

    heap = []
    locked = [False] * (n * m)

    def push(k, t):
        T[k] = t
        heapq.heappush(heap, (t + h(k), k))

    R = int(math.floor(init_radius))
    for si, sj in sources:
        k0 = si * m + sj
        push(k0, 0.0)
        locked[k0] = True
        M0 = (Mxx[k0], Mxy[k0], Myy[k0])
        for di in range(-R, R + 1):
            for dj in range(-R, R + 1):
                d = math.hypot(di, dj)
                if d == 0 or d > init_radius:
                    continue
                a, b = si + di, sj + dj
                if not g.ok(a, b) or not segment_is_free(free, (si, sj), (a, b)):
                    continue
                k = a * m + b
                t = metric_norm(M0, di, dj)
                if t < T[k]:
                    push(k, t)
                    locked[k] = True

    def update(a, b):
        k = a * m + b
        mxx, mxy, myy = Mxx[k], Mxy[k], Myy[k]
        vals = []
        for di, dj in RING:
            if di and dj and not g.diag_open(a, b, di, dj):
                vals.append(INF)
            else:
                vals.append(g.val(a + di, b + dj))
        best = INF
        for idx in range(8):
            t1 = vals[idx]
            if t1 == INF:
                continue
            di, dj = RING[idx]
            # arista sola: llegar desde el vecino en linea recta
            c = t1 + math.sqrt(mxx * di * di + 2 * mxy * di * dj + myy * dj * dj)
            if c < best:
                best = c
            nxt = (idx + 1) % 8
            t2 = vals[nxt]
            if t2 == INF:
                continue
            ei, ej = RING[nxt][0] - di, RING[nxt][1] - dj
            c = hopf_lax_triangle(t1, t2, (-di, -dj), (ei, ej), mxx, mxy, myy)
            if c < best:
                best = c
        return best

    stop = goal[0] * m + goal[1] if goal is not None else -1
    accepted, reached = 0, False
    while heap:
        _, k = heapq.heappop(heap)
        if known[k]:
            continue
        known[k] = True
        accepted += 1
        if k == stop:
            reached = True
            break
        i, j = divmod(k, m)
        for di, dj in RING:
            a, b = i + di, j + dj
            if not g.ok(a, b):
                continue
            q = a * m + b
            if known[q] or locked[q]:
                continue
            if di and dj and not g.diag_open(i, j, di, dj):
                continue
            t = update(a, b)
            if t < T[q]:
                push(q, t)

    known_arr = np.array(known, dtype=bool).reshape(n, m)
    T_arr = np.array(T, dtype=float).reshape(n, m)
    T_arr[~known_arr] = INF
    if not return_info:
        return T_arr
    info = FMInfo(order=1, neighbors=8, heuristic=heuristic, accepted=accepted,
                  seconds=time.perf_counter() - t0,
                  reached_goal=reached if goal is not None else True,
                  accepted_mask=known_arr)
    return T_arr, info


def exact_constant_metric_distance(shape, source, metric_cell) -> np.ndarray:
    """Solucion exacta con metrica constante y sin obstaculos: |x - x0|_M."""
    ii, jj = np.indices(shape)
    vi, vj = ii - source[0], jj - source[1]
    a, b, c = metric_cell
    return np.sqrt(a * vi * vi + 2 * b * vi * vj + c * vj * vj)
