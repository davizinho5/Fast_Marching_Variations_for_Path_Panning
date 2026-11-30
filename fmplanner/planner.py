"""
planner.py - Interfaz de alto nivel: tiempo de llegada + camino en una
llamada, con cualquier combinacion de calculo y de extraccion.

    from fmplanner import load_map, plan
    from fmplanner.maps import fm2_speed
    free = load_map("room_test.png")
    r = plan(free, (300, 100), (300, 440), speed=fm2_speed(free, 20),
             order=2, neighbors=8, extractor="rk45")
    r.path, r.T, r.stats
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .anisotropic import anisotropic_arrival_time
from .fm import FMInfo, arrival_time, fast_sweeping
from .paths import extract_path, path_cost, path_stats, shortcut_path

SOLVERS = ("fm", "sweeping", "anisotropic", "heat")


@dataclass
class PlanResult:
    T: np.ndarray
    path: np.ndarray
    info: FMInfo
    stats: dict
    path_info: dict
    label: str = ""
    extras: dict = field(default_factory=dict)


def describe(solver="fm", order=1, neighbors=4, fmstar=False, **_):
    if solver == "sweeping":
        return "Fast Sweeping (1er orden, 4 vec.)"
    if solver == "heat":
        return "Metodo del calor"
    if solver == "anisotropic":
        base = "FM anisotropo (Hopf-Lax, 8 vec.)"
    else:
        base = ("FM 1er orden" if order == 1 else "FM 2o orden") + f", {neighbors} vec."
    return f"FM* ({base})" if fmstar else base


def compute_T(free, start, goal=None, *, solver="fm", speed=None, metric=None,
              order=1, neighbors=4, fmstar=False, heuristic_weight=0.9,
              stop_at_goal=False, init_radius=3.0, heat_m=1.0):
    """Tiempo de llegada con el metodo elegido. Devuelve (T, info)."""
    if solver not in SOLVERS:
        raise ValueError(f"solver debe ser uno de {SOLVERS}")
    partial_goal = goal if (fmstar or stop_at_goal) else None
    if solver == "fm":
        return arrival_time(free, start, speed=speed, order=order,
                            neighbors=neighbors, goal=partial_goal,
                            heuristic=fmstar, heuristic_weight=heuristic_weight,
                            init_radius=init_radius, return_info=True)
    if solver == "sweeping":
        return fast_sweeping(free, start, speed=speed, init_radius=init_radius,
                             return_info=True)
    if solver == "anisotropic":
        if metric is None:
            raise ValueError("solver='anisotropic' necesita metric")
        return anisotropic_arrival_time(free, start, metric, goal=partial_goal,
                                        heuristic=fmstar,
                                        heuristic_weight=heuristic_weight,
                                        init_radius=init_radius,
                                        return_info=True)
    # heat
    if speed is not None and np.ptp(speed[free]) > 1e-12:
        raise ValueError("El metodo del calor solo calcula distancias "
                         "(velocidad uniforme).")
    from .heat import heat_distance
    return heat_distance(free, start, m=heat_m, return_info=True)


def plan(free, start, goal, *, extractor="rk4", step=0.5, shortcut=False,
         distance=None, **solver_kw) -> PlanResult:
    """Calcula T y extrae el camino.

    extractor : "discrete", "euler", "heun", "rk4" o "rk45".
    shortcut  : atajos por linea de vista (solo con velocidad uniforme e
                isotropa).
    distance  : distancia a obstaculos, opcional, para medir la holgura.
    solver_kw : argumentos de compute_T (solver, speed, metric, order, ...).
    """
    T, info = compute_T(free, start, goal, **solver_kw)
    metric = solver_kw.get("metric") if solver_kw.get("solver") == "anisotropic" else None
    path, pinfo = extract_path(T, free, start, goal, method=extractor,
                               step=step, metric=metric, return_info=True)
    speed = solver_kw.get("speed")
    if shortcut:
        if metric is not None or (speed is not None and np.ptp(speed[free]) > 1e-12):
            raise ValueError("shortcut solo es valido con velocidad uniforme")
        path = shortcut_path(path, free)
    st = path_stats(path, distance)
    st["cost"] = path_cost(path, speed=speed, metric=metric)
    st["T_goal"] = float(T[tuple(goal)])
    label = describe(**solver_kw)
    return PlanResult(T=T, path=path, info=info, stats=st, path_info=pinfo,
                      label=label)


def summary_line(r: PlanResult) -> str:
    s = r.stats
    line = (f"{r.label:38s} T(destino)={s['T_goal']:8.2f}  coste={s['cost']:8.2f}  "
            f"longitud={s['length']:7.2f}  nodos={r.info.accepted:6d}  "
            f"t={r.info.seconds:5.2f}s  respaldo={r.path_info['fallbacks']}")
    if "min_clearance" in s:
        line += f"  holgura={s['min_clearance']:.1f}"
    return line
