"""
plotting.py - Funciones de dibujo (matplotlib).

Todas devuelven la figura para poder guardarla con fig.savefig(...).
"""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from .maps import in_bounds


def _masked(T):
    return np.ma.masked_invalid(np.where(np.isfinite(T), T, np.nan))


def _jet_with_walls():
    cmap = plt.get_cmap("jet").copy()
    cmap.set_bad("black")
    return cmap


def pick_points(free: np.ndarray):
    """Pide con el raton inicio y destino. Devuelve ((i, j), (i, j)).
    Rechaza clics en obstaculos o fuera del mapa."""
    fig, ax = plt.subplots()
    ax.imshow(free, cmap="gray")
    ax.set_axis_off()
    pts = []
    for label, style in (("inicio", "r."), ("destino", "b.")):
        while True:
            ax.set_title(f"Haz clic en el punto de {label}")
            fig.canvas.draw()
            click = plt.ginput(1, timeout=0)
            if not click:
                plt.close(fig)
                raise SystemExit("Seleccion cancelada.")
            x, y = click[0]
            i, j = int(round(y)), int(round(x))
            if in_bounds(free.shape, i, j) and free[i, j]:
                break
            print("Ese punto esta en un obstaculo o fuera del mapa; elige otro.")
        ax.plot(j, i, style, markersize=15)
        pts.append((i, j))
    plt.close(fig)
    return pts[0], pts[1]


def plot_arrival(T, path=None, start=None, goal=None, free=None,
                 title="Tiempo de llegada y camino", ax=None):
    """Mapa de T con el camino, inicio y destino.

    Si se pasa `free`, las paredes se dibujan en negro y las celdas libres
    sin T (no exploradas, p. ej. con FM* o parada en destino) en gris claro.
    Sin `free`, todo lo que no tiene T sale en negro."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(9, 6))
    else:
        fig = ax.figure
    cmap = _jet_with_walls()
    if free is not None:
        ax.imshow(np.where(free, 0.85, 0.0), cmap="gray", vmin=0, vmax=1)
        cmap.set_bad(alpha=0.0)
    im = ax.imshow(_masked(T), cmap=cmap)
    if path is not None:
        ax.plot(path[:, 1], path[:, 0], "k", linewidth=3)
    if goal is not None:
        ax.plot(goal[1], goal[0], ".b", markersize=30)
    if start is not None:
        ax.plot(start[1], start[0], ".r", markersize=30)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, shrink=0.8)
    return fig


def plot_arrival_3d(T, levels: int = 80, title="Tiempo de llegada como eje Z"):
    """Equivalente a contour3(D, 250) de Matlab."""
    fig = plt.figure(figsize=(9, 6))
    ax = fig.add_subplot(projection="3d")
    rr, cc = np.indices(T.shape)
    Z = np.where(np.isfinite(T), T, np.nan)
    ax.contour(cc, rr, Z, levels=levels, cmap="jet")
    ax.invert_yaxis()
    ax.set_title(title)
    return fig


def plot_paths(free, paths: dict, start=None, goal=None,
               title="Comparacion de caminos"):
    """Varios caminos sobre el mapa. `paths` = {etiqueta: path}."""
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.imshow(free, cmap="gray")
    styles = ["-", "--", "-.", ":", (0, (5, 1)), (0, (1, 1, 3, 1))]
    for k, (label, p) in enumerate(paths.items()):
        ax.plot(p[:, 1], p[:, 0], linestyle=styles[k % len(styles)], linewidth=2,
                label=label)
    if goal is not None:
        ax.plot(goal[1], goal[0], ".b", markersize=20)
    if start is not None:
        ax.plot(start[1], start[0], ".r", markersize=20)
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title(title)
    ax.set_axis_off()
    return fig


def plot_error_maps(errors: dict, vmax=None, title="Error |T - distancia exacta|"):
    """Mapas de error de varios metodos con la misma escala de color."""
    k = len(errors)
    fig, axes = plt.subplots(1, k, figsize=(3.2 * k, 3.4), squeeze=False)
    if vmax is None:
        vmax = max(float(np.nanmax(e)) for e in errors.values())
    for ax, (label, E) in zip(axes[0], errors.items()):
        im = ax.imshow(E, cmap="magma", vmin=0, vmax=vmax)
        ax.set_title(label, fontsize=10)
        ax.set_axis_off()
    fig.colorbar(im, ax=list(axes[0]), shrink=0.8)
    fig.suptitle(title)
    return fig


def plot_speed(speed, free=None, title="Mapa de velocidades F"):
    """Mapa de velocidades (p. ej. el de FM^2)."""
    fig, ax = plt.subplots(figsize=(9, 6))
    S = np.where(free, speed, np.nan) if free is not None else speed
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("black")
    im = ax.imshow(np.ma.masked_invalid(S), cmap=cmap)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, shrink=0.8)
    return fig


def plot_metric(metric, free, every: int = 18, path=None,
                title="Direccion rapida de la metrica"):
    """Flechas con la direccion de maxima velocidad (autovector del menor
    autovalor de M) y longitud proporcional a la anisotropia."""
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.imshow(free, cmap="gray")
    a, b, c = metric[..., 0], metric[..., 1], metric[..., 2]
    tr, det = a + c, a * c - b * b
    disc = np.sqrt(np.maximum(tr * tr / 4 - det, 0))
    lmin, lmax = tr / 2 - disc, tr / 2 + disc
    # autovector de lmin: (b, lmin - a) en (fila, col); si b ~ 0, eje
    vi = np.where(np.abs(b) > 1e-12, b, np.where(a <= c, 1.0, 0.0))
    vj = np.where(np.abs(b) > 1e-12, lmin - a, np.where(a <= c, 0.0, 1.0))
    nv = np.hypot(vi, vj) + 1e-12
    aniso = np.sqrt(lmax / np.maximum(lmin, 1e-12))      # cociente de velocidades
    s = (aniso - 1) / max(float(np.nanmax(aniso[free]) - 1), 1e-9)
    ii, jj = np.mgrid[0:free.shape[0]:every, 0:free.shape[1]:every]
    sel = free[ii, jj]
    U = (vj / nv * s)[ii, jj][sel]
    V = (vi / nv * s)[ii, jj][sel]
    ax.quiver(jj[sel], ii[sel], U, -V, angles="xy", pivot="middle",
              headwidth=0, headlength=0, headaxislength=0, color="tab:blue",
              scale=1.0 / (0.8 * every), scale_units="xy")
    if path is not None:
        ax.plot(path[:, 1], path[:, 0], "r", linewidth=2)
    ax.set_title(title)
    ax.set_axis_off()
    return fig
