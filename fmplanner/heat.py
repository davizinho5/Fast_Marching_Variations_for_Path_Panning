"""
heat.py - Metodo del calor para distancias geodesicas
(Crane, Weischedel y Wardetzky, 2013).

Idea (formula de Varadhan): si u_t es el calor que difunde desde la fuente
durante un tiempo t, entonces  d(x) = lim_{t->0} sqrt(-4 t log u_t(x)).
Usar esa formula directamente es inestable, pero de u_t se puede extraer
con mucha fiabilidad la DIRECCION del gradiente de la distancia. El metodo
tiene tres pasos, todos lineales:

  1. Calor:      (I + t L) u = delta_fuente          (un paso de Euler implicito)
  2. Direccion:  X = - grad u / |grad u|             (campo unitario)
  3. Poisson:    L phi = - div X                     (phi con |grad phi| ~ 1)

L es el laplaciano discreto (positivo) con condicion de Neumann en las
paredes: el calor no atraviesa los obstaculos. phi se desplaza para que
valga 0 en la fuente.

Caracteristicas frente a Fast Marching:
  * No hay frente ni orden de aceptacion: dos sistemas lineales dispersos.
    La factorizacion se puede reutilizar para muchas fuentes.
  * Solo da distancias (velocidad uniforme). No sirve para FM^2 tal cual.
  * El resultado es suave (bueno para el descenso de gradiente), pero
    redondea ligeramente las esquinas: t controla ese suavizado.

Requiere scipy.
"""
from __future__ import annotations

import time

import numpy as np

from .fm import FMInfo
from .maps import check_point

try:
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
    from scipy.ndimage import label
except ImportError:  # pragma: no cover
    sp = None


def _laplacian(free: np.ndarray):
    """Laplaciano de grafo (5 puntos) sobre las celdas libres, Neumann en
    paredes y bordes. Devuelve (L, indice de cada celda o -1)."""
    n, m = free.shape
    idx = -np.ones((n, m), dtype=np.int64)
    idx[free] = np.arange(int(free.sum()))
    rows, cols = [], []
    for di, dj in ((1, 0), (0, 1)):
        a = free[: n - di, : m - dj] & free[di:, dj:]
        p = idx[: n - di, : m - dj][a]
        q = idx[di:, dj:][a]
        rows += [p, q]
        cols += [q, p]
    r = np.concatenate(rows)
    c = np.concatenate(cols)
    N = int(free.sum())
    A = sp.csr_matrix((np.ones(r.size), (r, c)), shape=(N, N))
    deg = np.asarray(A.sum(axis=1)).ravel()
    L = sp.diags(deg) - A
    return L.tocsc(), idx


def _cell_gradient(u: np.ndarray, free: np.ndarray):
    """Gradiente por celdas: centrado si los dos vecinos son libres,
    lateral si solo uno, 0 si ninguno."""
    out = []
    for axis in (0, 1):
        U = np.where(free, u, np.nan)
        pad = [(1, 1) if ax == axis else (0, 0) for ax in range(2)]
        P = np.pad(U, pad, constant_values=np.nan)
        n = u.shape[axis]
        prev = np.take(P, np.arange(0, n), axis=axis)
        nxt = np.take(P, np.arange(2, n + 2), axis=axis)
        g = np.where(np.isfinite(prev) & np.isfinite(nxt), 0.5 * (nxt - prev),
                     np.where(np.isfinite(nxt), nxt - U,
                              np.where(np.isfinite(prev), U - prev, 0.0)))
        g[~free] = 0.0
        out.append(np.nan_to_num(g))
    return out


def _divergence(Xi: np.ndarray, Xj: np.ndarray, free: np.ndarray):
    """Divergencia por flujos en las caras entre celdas libres (adjunta del
    gradiente por caras, coherente con el laplaciano de grafo)."""
    div = np.zeros(free.shape)
    for axis, X in ((0, Xi), (1, Xj)):
        if axis == 0:
            both = free[:-1, :] & free[1:, :]
            flux = 0.5 * (X[:-1, :] + X[1:, :]) * both
            div[:-1, :] += flux
            div[1:, :] -= flux
        else:
            both = free[:, :-1] & free[:, 1:]
            flux = 0.5 * (X[:, :-1] + X[:, 1:]) * both
            div[:, :-1] += flux
            div[:, 1:] -= flux
    return div


def heat_distance(free: np.ndarray, sources, t: float | None = None,
                  m: float = 1.0, auto_t: bool = True,
                  return_info: bool = False):
    """Distancia geodesica por el metodo del calor.

    free    : matriz booleana (True = libre).
    sources : (i, j) o lista de (i, j).
    t       : tiempo de difusion. Por defecto t = m * h^2 con h = 1 pixel
              (Crane et al. proponen m = 1). Mas grande = mas suave y mas
              robusto, pero redondea mas las esquinas.
    auto_t  : el calor decae como exp(-d / sqrt(t)); en mapas grandes con t
              pequeno llega a valer 0 en coma flotante (< 1e-300) y alli
              la direccion queda indefinida. Si ocurre, se duplica t y se
              repite (info.t guarda el valor usado).
    Devuelve T (np.inf en obstaculos y zonas no conectadas con la fuente).
    """
    if sp is None:
        raise ImportError("heat_distance necesita scipy (pip install scipy)")
    free = np.asarray(free, dtype=bool)
    if isinstance(sources, tuple) and len(sources) == 2 and np.isscalar(sources[0]):
        sources = [sources]
    sources = [tuple(map(int, s)) for s in sources]
    for s in sources:
        check_point(free, s, "punto de inicio")
    t0 = time.perf_counter()
    if t is None:
        t = m * 1.0

    # Solo la componente conexa de las fuentes (4-conectividad).
    lab, _ = label(free)
    comp = np.isin(lab, [lab[s] for s in sources])
    L, idx = _laplacian(comp)
    N = L.shape[0]
    src = np.array([idx[s] for s in sources])

    # 1. Calor
    delta = np.zeros(N)
    delta[src] = 1.0
    I = sp.identity(N, format="csc")
    while True:
        u_vec = spla.spsolve((I + t * L).tocsc(), delta)
        if not auto_t or u_vec.min() > 1e-280 or t > 1e6:
            break
        t *= 2.0
    u = np.zeros(free.shape)
    u[comp] = u_vec

    # 2. Campo de direcciones unitario
    gi, gj = _cell_gradient(u, comp)
    norm = np.hypot(gi, gj)
    with np.errstate(invalid="ignore", divide="ignore"):
        Xi = np.where(norm > 0, -gi / norm, 0.0)
        Xj = np.where(norm > 0, -gj / norm, 0.0)

    # 3. Poisson: L phi = -div X, fijando phi = 0 en una fuente
    div = _divergence(Xi, Xj, comp)[comp]
    rhs = -div
    k0 = src[0]
    L = L.tolil()
    L[k0, :] = 0
    L[k0, k0] = 1.0
    rhs[k0] = 0.0
    phi = spla.spsolve(L.tocsc(), rhs)
    phi -= phi[src].min()

    T = np.full(free.shape, np.inf)
    T[comp] = phi
    if not return_info:
        return T
    info = FMInfo(order=0, neighbors=4, heuristic=False,
                  accepted=int(comp.sum()), seconds=time.perf_counter() - t0,
                  reached_goal=True, accepted_mask=comp)
    info.min_u = float(u_vec.min())
    info.t = t
    return T, info
