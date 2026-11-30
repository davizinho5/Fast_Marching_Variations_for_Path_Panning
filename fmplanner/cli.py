"""
cli.py - Opciones de linea de comandos comunes a fm_tuto.py y fm2_tuto.py.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from . import plotting
from .maps import check_point, load_map, xy_to_ij
from .paths import METHODS


def base_parser(description: str, default_map: Path) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--map", default=str(default_map))
    ap.add_argument("--start", nargs=2, type=float, metavar=("X", "Y"),
                    help="inicio en pixeles de la imagen (x, y)")
    ap.add_argument("--goal", nargs=2, type=float, metavar=("X", "Y"))

    g = ap.add_argument_group("calculo del tiempo de llegada")
    g.add_argument("--solver", choices=("fm", "sweeping", "anisotropic", "heat"),
                   default="fm")
    g.add_argument("--order", type=int, choices=(1, 2), default=1)
    g.add_argument("--neighbors", type=int, choices=(4, 8), default=None,
                   help="4 u 8 (por defecto 4, u 8 con --fmstar)")
    g.add_argument("--fmstar", action="store_true",
                   help="FM*: heuristica tipo A*, explora solo lo necesario")
    g.add_argument("--heuristic-weight", type=float, default=0.9)
    g.add_argument("--stop-at-goal", action="store_true")
    g.add_argument("--init-radius", type=float, default=3.0)
    g.add_argument("--heat-m", type=float, default=1.0,
                   help="metodo del calor: t = m * h^2")

    e = ap.add_argument_group("extraccion del camino")
    e.add_argument("--extractor", choices=METHODS, default="rk4")
    e.add_argument("--step", type=float, default=0.5)
    e.add_argument("--shortcut", action="store_true",
                   help="atajos por linea de vista (solo velocidad uniforme)")

    o = ap.add_argument_group("salida")
    o.add_argument("--save", help="prefijo para guardar las figuras en PNG")
    o.add_argument("--no-show", action="store_true")
    return ap


def solver_kwargs(args) -> dict:
    nb = args.neighbors if args.neighbors is not None else (8 if args.fmstar else 4)
    return dict(solver=args.solver, order=args.order, neighbors=nb,
                fmstar=args.fmstar, heuristic_weight=args.heuristic_weight,
                stop_at_goal=args.stop_at_goal, init_radius=args.init_radius,
                heat_m=args.heat_m)


def load_and_pick(args):
    free = load_map(args.map)
    if args.start and args.goal:
        start, goal = xy_to_ij(args.start), xy_to_ij(args.goal)
    else:
        start, goal = plotting.pick_points(free)
    check_point(free, start, "punto de inicio")
    check_point(free, goal, "destino")
    return free, start, goal


def finish(args, figs: dict):
    if args.save:
        for name, fig in figs.items():
            fig.savefig(f"{args.save}_{name}.png", dpi=120, bbox_inches="tight")
    if not args.no_show:
        plt.show()
