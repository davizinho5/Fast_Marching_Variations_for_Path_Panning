"""
fm2_tuto.py - Planificador con Fast Marching Square (FM^2). Programa principal.

Port de FM2_tuto.m usando la biblioteca `fmplanner`:
  1. Primera pasada: distancia de cada celda a los obstaculos.
  2. Mapa de velocidades F = min(D, d_sat) / d_sat (lento junto a las paredes).
  3. Segunda pasada: Fast Marching desde el inicio con esa velocidad.
  4. Extraccion del camino.

Ejemplos:
  python fm2_tuto.py                                   # puntos con el raton
  python fm2_tuto.py --start 100 300 --goal 440 300
  python fm2_tuto.py ... --saturation 20               # saturacion en pixeles
  python fm2_tuto.py ... --order 2 --neighbors 8 --extractor rk45
  python fm2_tuto.py ... --fmstar                      # FM^2*
  python fm2_tuto.py ... --wall-ratio 3                # FM^2 anisotropo
  python fm2_tuto.py ... --compare                     # FM, FM^2 y variantes
"""
from __future__ import annotations

from pathlib import Path

from fmplanner import plotting
from fmplanner.anisotropic import wall_aligned_metric
from fmplanner.cli import base_parser, finish, load_and_pick, solver_kwargs
from fmplanner.maps import distance_to_obstacles, fm2_speed
from fmplanner.planner import plan, summary_line


def main(argv=None):
    here = Path(__file__).resolve().parent
    ap = base_parser("Planificador Fast Marching Square (FM^2)",
                     here / "room_test.png")
    f = ap.add_argument_group("FM^2")
    f.add_argument("--saturation", type=float, default=None,
                   help="distancia (px) a partir de la cual la velocidad es "
                        "maxima; por defecto la maxima del mapa, como en Matlab")
    f.add_argument("--wall-ratio", type=float, default=None,
                   help="FM^2 anisotropo: acercarse a las paredes es este "
                        "numero de veces mas lento que moverse paralelo a ellas")
    ap.add_argument("--compare", action="store_true",
                    help="compara FM, FM^2 (sin y con saturacion) y FM^2 anisotropo")
    args = ap.parse_args(argv)
    if args.shortcut:
        ap.error("--shortcut solo es valido con velocidad uniforme (fm_tuto.py)")

    free, start, goal = load_and_pick(args)
    print("Primera pasada: distancia a los obstaculos")
    D = distance_to_obstacles(free)
    speed = fm2_speed(free, saturation=args.saturation, distance=D)
    figs = {"speed": plotting.plot_speed(speed, free,
                                         title="FM^2: mapa de velocidades")}

    if args.compare:
        sat = args.saturation or 20.0
        ratio = args.wall_ratio or 3.0
        s_sat = fm2_speed(free, saturation=sat, distance=D)
        runs = [("FM", dict(solver="fm", order=2, neighbors=8)),
                ("FM2", dict(solver="fm", order=2, neighbors=8,
                             speed=fm2_speed(free, distance=D))),
                (f"FM2 sat. {sat:g} px", dict(solver="fm", order=2, neighbors=8,
                                              speed=s_sat)),
                (f"FM2 sat. {sat:g} px, anisotropo r={ratio:g}",
                 dict(solver="anisotropic",
                      metric=wall_aligned_metric(free, s_sat, D, ratio=ratio)))]
        paths = {}
        for label, kw in runs:
            r = plan(free, start, goal, extractor=args.extractor,
                     step=args.step, distance=D, **kw)
            r.label = label
            print(summary_line(r))
            paths[label] = r.path
        figs["compare"] = plotting.plot_paths(free, paths, start, goal,
                                              title="FM frente a FM^2")
    else:
        kw = solver_kwargs(args)
        if args.wall_ratio:
            kw["solver"] = "anisotropic"
            kw["metric"] = wall_aligned_metric(free, speed, D, ratio=args.wall_ratio)
        else:
            if args.solver in ("anisotropic", "heat"):
                ap.error("FM^2 usa --solver fm o sweeping (o --wall-ratio)")
            kw["speed"] = speed
        print("Segunda pasada: Fast Marching desde el inicio")
        r = plan(free, start, goal, extractor=args.extractor, step=args.step,
                 distance=D, **kw)
        print(summary_line(r))
        figs["path"] = plotting.plot_arrival(r.T, r.path, start, goal,
                                             free=free, title="FM^2: " + r.label)
        figs["3d"] = plotting.plot_arrival_3d(r.T)
        if args.wall_ratio:
            figs["metric"] = plotting.plot_metric(kw["metric"], free, path=r.path)

    finish(args, figs)


if __name__ == "__main__":
    main()
