"""
fmplanner - Planificacion de caminos con Fast Marching, en Python.

Modulos:
  maps         carga del mapa, validacion de puntos, velocidad de FM^2
  fm           Fast Marching (1er/2o orden, 4/8 vecinos, FM*) y Fast Sweeping
  anisotropic  Fast Marching anisotropo (metrica de Riemann, Hopf-Lax)
  heat         metodo del calor (distancias geodesicas con sistemas lineales)
  paths        gradiente, extraccion del camino (Euler, Heun, RK4, RK45),
               atajos por linea de vista, estadisticas
  planner      interfaz de alto nivel: plan(...)
  plotting     dibujo con matplotlib
  cli          opciones comunes de los programas principales
"""
from .maps import (load_map, check_point, xy_to_ij, uniform_speed,
                   distance_to_obstacles, fm2_speed)
from .fm import (arrival_time, fm_first_order, fm_second_order,
                 fm_eight_neighbors, fm_star, fast_sweeping, FMInfo)
from .anisotropic import (anisotropic_arrival_time, constant_metric,
                          wall_aligned_metric, metric_from_directions)
from .paths import (extract_path, masked_gradient, path_stats, path_cost,
                    shortcut_path, resample_path)
from .planner import plan, compute_T, PlanResult


def heat_distance(*args, **kwargs):
    """Metodo del calor (importa scipy solo si se usa)."""
    from .heat import heat_distance as _hd
    return _hd(*args, **kwargs)


__all__ = [
    "load_map", "check_point", "xy_to_ij", "uniform_speed",
    "distance_to_obstacles", "fm2_speed",
    "arrival_time", "fm_first_order", "fm_second_order",
    "fm_eight_neighbors", "fm_star", "fast_sweeping", "FMInfo",
    "anisotropic_arrival_time", "constant_metric", "wall_aligned_metric",
    "metric_from_directions", "heat_distance",
    "extract_path", "masked_gradient", "path_stats", "path_cost",
    "shortcut_path", "resample_path",
    "plan", "compute_T", "PlanResult",
]
