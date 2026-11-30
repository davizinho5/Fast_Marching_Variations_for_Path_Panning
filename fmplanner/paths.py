"""
paths.py - Extraccion del camino a partir del tiempo de llegada T.

El camino optimo resuelve, desde el destino hacia la fuente,

    dx/ds = - V(x) / |V(x)|,   V = grad T          (isotropo)
                               V = M^{-1} grad T   (anisotropo, metrica M)

Metodos disponibles (parametro `method` de extract_path):
  "discrete" : descenso discreto al vecino de menor T (referencia; zigzag).
  "euler"    : Euler explicito, paso fijo.
  "heun"     : Heun (Runge-Kutta de orden 2), paso fijo.
  "rk4"      : Runge-Kutta clasico de orden 4, paso fijo (por defecto).
  "rk45"     : Dormand-Prince 5(4) con paso adaptativo: pasos largos en los
               tramos rectos y cortos en las curvas.

Postproceso:
  shortcut_path : atajos por linea de vista (solo valido con velocidad
                  uniforme: el camino mas corto entre dos puntos visibles es
                  el segmento recto).
  resample_path : remuestreo a paso constante.
"""
from __future__ import annotations

import math

import numpy as np

from .maps import segment_is_free


# ---------------------------------------------------------------------------
# Gradiente
# ---------------------------------------------------------------------------
def _axis_gradient(T: np.ndarray, axis: int) -> np.ndarray:
    """Derivada de T a lo largo de `axis` sin usar celdas no finitas.

    - Centrada si las dos diferencias existen y tienen el mismo signo.
    - Si no (cresta, borde de obstaculo o del mapa): diferencia hacia el
      vecino de menor T (upwind), que es la util para descender.
    - 0 si ningun vecino es menor (minimo local en ese eje).
    """
    pad = [(1, 1) if ax == axis else (0, 0) for ax in range(T.ndim)]
    P = np.pad(T, pad, constant_values=np.inf)
    n = T.shape[axis]
    prev = np.take(P, np.arange(0, n), axis=axis)
    nxt = np.take(P, np.arange(2, n + 2), axis=axis)

    with np.errstate(invalid="ignore"):
        fwd = nxt - T
        bwd = T - prev
        g = np.zeros_like(T)
        use_fwd = (nxt < prev) & (nxt < T)
        use_bwd = (prev <= nxt) & (prev < T)
        g[use_fwd] = fwd[use_fwd]
        g[use_bwd] = bwd[use_bwd]
        central = np.isfinite(fwd) & np.isfinite(bwd) & (fwd * bwd > 0)
        g[central] = 0.5 * (fwd[central] + bwd[central])
    g[~np.isfinite(T)] = 0.0
    g[~np.isfinite(g)] = 0.0
    return g


def masked_gradient(T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(dT/di, dT/dj) respetando obstaculos."""
    return _axis_gradient(T, 0), _axis_gradient(T, 1)


def bilinear(A: np.ndarray, r: float, c: float):
    """Interpolacion bilineal; A puede tener canales extra (n, m, k)."""
    n, m = A.shape[:2]
    r = min(max(r, 0.0), n - 1.0)
    c = min(max(c, 0.0), m - 1.0)
    r0, c0 = int(r), int(c)
    r1, c1 = min(r0 + 1, n - 1), min(c0 + 1, m - 1)
    fr, fc = r - r0, c - c0
    return ((1 - fr) * (1 - fc) * A[r0, c0] + fr * (1 - fc) * A[r1, c0]
            + (1 - fr) * fc * A[r0, c1] + fr * fc * A[r1, c1])


# ---------------------------------------------------------------------------
# Integradores (un paso de longitud h a lo largo del campo unitario d(x))
# ---------------------------------------------------------------------------
def _unit(v):
    nv = math.hypot(v[0], v[1])
    return None if nv < 1e-12 else v / nv


def _euler(d, p, h):
    k1 = d(p)
    return None if k1 is None else p + h * k1


def _heun(d, p, h):
    k1 = d(p)
    if k1 is None:
        return None
    k2 = d(p + h * k1)
    if k2 is None:
        return None
    v = _unit(k1 + k2)
    return None if v is None else p + h * v


def _rk4(d, p, h):
    k1 = d(p)
    if k1 is None:
        return None
    k2 = d(p + 0.5 * h * k1)
    if k2 is None:
        return None
    k3 = d(p + 0.5 * h * k2)
    if k3 is None:
        return None
    k4 = d(p + h * k3)
    if k4 is None:
        return None
    v = _unit(k1 + 2 * k2 + 2 * k3 + k4)
    return None if v is None else p + h * v


# Tabla de Butcher de Dormand-Prince 5(4)
_DP_C = (0, 1 / 5, 3 / 10, 4 / 5, 8 / 9, 1, 1)
_DP_A = (
    (),
    (1 / 5,),
    (3 / 40, 9 / 40),
    (44 / 45, -56 / 15, 32 / 9),
    (19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729),
    (9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656),
    (35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84),
)
_DP_B5 = (35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84, 0)
_DP_B4 = (5179 / 57600, 0, 7571 / 16695, 393 / 640, -92097 / 339200,
          187 / 2100, 1 / 40)


def _dopri(d, p, h):
    """Un paso de Dormand-Prince. Devuelve (x5, error estimado) o None."""
    ks = []
    for s in range(7):
        x = p.copy()
        for a, k in zip(_DP_A[s], ks):
            x = x + h * a * k
        k = d(x)
        if k is None:
            return None
        ks.append(k)
    x5 = p + h * sum(b * k for b, k in zip(_DP_B5, ks))
    x4 = p + h * sum(b * k for b, k in zip(_DP_B4, ks))
    return x5, float(np.hypot(*(x5 - x4)))


_FIXED = {"euler": _euler, "heun": _heun, "rk4": _rk4}
METHODS = ("discrete", "euler", "heun", "rk4", "rk45")


# ---------------------------------------------------------------------------
# Extraccion
# ---------------------------------------------------------------------------
def extract_path(T: np.ndarray, free: np.ndarray, start, goal,
                 method: str = "rk4", step: float = 0.5,
                 metric: np.ndarray | None = None,
                 tol: float = 1e-3, max_step: float = 4.0,
                 min_step: float = 0.05, max_steps: int | None = None,
                 stall_length: float = 3.0, return_info: bool = False):
    """Camino de `start` a `goal` por descenso sobre T.

    method   : ver METHODS. "rk45" usa paso adaptativo entre min_step y
               max_step con tolerancia `tol` (pixeles por paso).
    step     : paso para los metodos de paso fijo (y paso inicial de rk45).
    metric   : (n, m, 3) para el caso anisotropo; la direccion de avance es
               M^{-1} grad T en lugar de grad T.
    stall_length : si tras recorrer esta longitud (pixeles) no ha bajado T
               en la celda actual, se considera atascado y se da un paso
               discreto de respaldo.

    Devuelve (path, n_fallbacks) o, con return_info=True,
    (path, {"fallbacks", "nfev", "steps"}). `path` es (N, 2) en
    (fila, col), de inicio a destino. n_fallbacks cuenta los pasos
    discretos de respaldo; nfev, las evaluaciones del campo de direcciones.
    """
    if method not in METHODS:
        raise ValueError(f"method debe ser uno de {METHODS}")
    goal = tuple(map(int, goal))
    if not np.isfinite(T[goal]):
        raise RuntimeError("El destino no es alcanzable (T infinito).")

    gr, gc = masked_gradient(T)
    G = np.stack([gr, gc], axis=-1)
    n, m = T.shape
    start_f = np.array(start, dtype=float)
    nfev = [0]

    def direction(p):
        nfev[0] += 1
        g = bilinear(G, p[0], p[1])
        if metric is not None:
            a, b, c = bilinear(metric, p[0], p[1])
            det = a * c - b * b
            g = np.array([c * g[0] - b * g[1], -b * g[0] + a * g[1]]) / det
        v = _unit(g)
        return None if v is None else -v

    def cell(p):
        return int(round(p[0])), int(round(p[1]))

    def is_free(p):
        i, j = cell(p)
        return 0 <= i < n and 0 <= j < m and free[i, j] and np.isfinite(T[i, j])

    def discrete_step(p):
        i, j = cell(p)
        best, best_t = None, T[i, j]
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                a, b = i + di, j + dj
                if (di or dj) and 0 <= a < n and 0 <= b < m and T[a, b] < best_t:
                    if di and dj and not (free[i, b] and free[a, j]):
                        continue                    # no cortar esquinas
                    best, best_t = (a, b), T[a, b]
        return None if best is None else np.array(best, dtype=float)

    def valid(p, q):
        if q is None or not is_free(q):
            return False
        # con pasos largos hay que comprobar el segmento entero
        return math.hypot(*(q - p)) <= 1.0 or segment_is_free(free, p, q)

    if max_steps is None:
        max_steps = int(8 * T[goal] / min(step, min_step if method == "rk45" else step)) + 1000

    p = np.array(goal, dtype=float)
    path = [p.copy()]
    best_T = T[cell(p)]
    stall = 0.0
    fallbacks = 0
    h = step
    for _ in range(max_steps):
        if math.hypot(*(p - start_f)) <= max(1.0, h if method == "rk45" else 1.0):
            if segment_is_free(free, p, start_f):
                path.append(start_f.copy())
                break
        q, ok = None, False
        if method == "discrete":
            q = discrete_step(p)
            ok = q is not None
        elif method == "rk45":
            while True:
                res = _dopri(direction, p, h)
                if res is None:
                    break
                q, err = res
                # control del paso: h_nuevo = h * 0.9 * (tol/err)^(1/5)
                fac = 0.9 * (tol / max(err, 1e-14)) ** 0.2
                if err <= tol and valid(p, q):
                    ok = True
                    h = min(max_step, h * min(fac, 4.0))
                    break
                h_new = h * max(min(fac, 0.5), 0.1) if err > tol else h / 2
                if h_new < min_step:
                    if valid(p, q):
                        ok = True
                    break
                h = h_new
        else:
            integ = _FIXED[method]
            # si un paso cae en un obstaculo (tipico al rodear una esquina
            # convexa) se reintenta con h/2 y h/4
            for hh in (step, step / 2, step / 4):
                q = integ(direction, p, hh)
                if valid(p, q):
                    ok = True
                    break
        if ok and method != "discrete":
            tq = T[cell(q)]
            if tq < best_T:
                best_T, stall = tq, 0.0
            else:
                stall += math.hypot(*(q - p))
                ok = stall <= stall_length
        if not ok:
            q = discrete_step(p)
            fallbacks += 1
            stall = 0.0
            h = step
            if q is None:
                raise RuntimeError(f"Descenso atascado en {cell(p)}.")
            best_T = min(best_T, T[cell(q)])
        p = q
        path.append(p.copy())
    else:
        raise RuntimeError("No se alcanzo el inicio (max_steps agotado).")

    path = np.array(path[::-1])
    if method == "discrete":
        fallbacks = 0
    if return_info:
        return path, {"fallbacks": fallbacks, "nfev": nfev[0],
                      "steps": len(path) - 1}
    return path, fallbacks


# ---------------------------------------------------------------------------
# Postproceso
# ---------------------------------------------------------------------------
def shortcut_path(path: np.ndarray, free: np.ndarray) -> np.ndarray:
    """Atajos por linea de vista ("string pulling"): desde cada vertice se
    salta al vertice mas lejano visible en linea recta. Resultado: una
    poligonal con vertices en las esquinas de los obstaculos.

    Solo es correcto con velocidad UNIFORME (FM basico). Con FM^2 o con
    metrica anisotropa el segmento recto no es el camino de menor tiempo.
    """
    out = [path[0]]
    i, N = 0, len(path)
    while i < N - 1:
        lo, hi = i + 1, N - 1
        # busqueda binaria del ultimo vertice visible (aprox. monotona)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if segment_is_free(free, path[i], path[mid]):
                lo = mid
            else:
                hi = mid - 1
        # por si la visibilidad no es monotona, retrocede hasta uno visible
        while lo > i + 1 and not segment_is_free(free, path[i], path[lo]):
            lo -= 1
        out.append(path[lo])
        i = lo
    return np.array(out)


def resample_path(path: np.ndarray, spacing: float = 0.5) -> np.ndarray:
    """Remuestrea el camino con puntos equiespaciados `spacing` pixeles."""
    seg = np.hypot(*np.diff(path, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    t = np.arange(0.0, s[-1], spacing)
    t = np.append(t, s[-1])
    return np.stack([np.interp(t, s, path[:, 0]), np.interp(t, s, path[:, 1])],
                    axis=1)


def path_stats(path: np.ndarray, free_distance: np.ndarray | None = None) -> dict:
    """Longitud, giros entre pasos (grados) y, si se da la distancia a los
    obstaculos, la holgura minima del camino."""
    seg = np.diff(path, axis=0)
    length = float(np.hypot(seg[:, 0], seg[:, 1]).sum())
    ang = np.arctan2(seg[:, 0], seg[:, 1])
    turn = np.degrees(np.abs((np.diff(ang) + np.pi) % (2 * np.pi) - np.pi))
    st = {"length": length,
          "points": len(path),
          "max_turn_deg": float(turn.max()) if turn.size else 0.0,
          "mean_turn_deg": float(turn.mean()) if turn.size else 0.0,
          "frac_turn_gt5": float((turn > 5).mean()) if turn.size else 0.0}
    if free_distance is not None:
        st["min_clearance"] = float(min(bilinear(free_distance, p[0], p[1])
                                        for p in path))
    return st


def path_deviation(path: np.ndarray, reference: np.ndarray) -> float:
    """Maxima distancia de los puntos de `path` a la poligonal `reference`
    (aprox. de la distancia de Hausdorff en un sentido)."""
    ref = resample_path(reference, 0.25)
    best = 0.0
    for p in resample_path(path, 0.5):
        d = np.hypot(ref[:, 0] - p[0], ref[:, 1] - p[1]).min()
        best = max(best, float(d))
    return best


def path_cost(path: np.ndarray, speed: np.ndarray | None = None,
              metric: np.ndarray | None = None) -> float:
    """Tiempo de recorrido del camino: suma de |dx|/F o |dx|_M, evaluando
    la velocidad o la metrica en el punto medio de cada segmento."""
    total = 0.0
    for p, q in zip(path[:-1], path[1:]):
        v = q - p
        mid = 0.5 * (p + q)
        if metric is not None:
            a, b, c = bilinear(metric, mid[0], mid[1])
            total += math.sqrt(a * v[0] ** 2 + 2 * b * v[0] * v[1] + c * v[1] ** 2)
        else:
            F = 1.0 if speed is None else bilinear(speed, mid[0], mid[1])
            total += math.hypot(v[0], v[1]) / max(F, 1e-12)
    return total
