"""
fm_tuto.py - Planificador con Fast Marching (FM) basico. Programa principal.

Port de FM_tuto.m usando la biblioteca `fmplanner`.

Ejemplos:
  python fm_tuto.py                                   # puntos con el raton
  python fm_tuto.py --start 100 300 --goal 440 300    # (x, y) en pixeles
  python fm_tuto.py --order 2 --neighbors 8 ...       # variante de FM
  python fm_tuto.py --fmstar ...                      # FM* (heuristica)
  python fm_tuto.py --solver sweeping ...             # Fast Sweeping
  python fm_tuto.py --solver heat ...                 # metodo del calor
  python fm_tuto.py --solver anisotropic --aniso-ratio 2 --aniso-angle 0 ...
  python fm_tuto.py --extractor rk45 --shortcut ...   # otra extraccion
  python fm_tuto.py --compare ...                     # todos los metodos
  python fm_tuto.py --compare-extractors ...          # todos los integradores
  python fm_tuto.py ... --save salida --no-show       # guarda PNG sin ventanas
"""
from __future__ import annotations

from pathlib import Path

from fmplanner import plotting
from fmplanner.anisotropic import constant_metric
from fmplanner.cli import base_parser, finish, load_and_pick, solver_kwargs
from fmplanner.paths import METHODS
from fmplanner.planner import plan, summary_line


def main(argv=None):
    here = Path(__file__).resolve().parent
    ap = base_parser("Planificador Fast Marching (FM)", here / "room_test.png")
    a = ap.add_argument_group("metrica anisotropa constante (--solver anisotropic)")
    a.add_argument("--aniso-ratio", type=float, default=2.0,
                   help="cociente velocidad rapida / lenta")
    a.add_argument("--aniso-angle", type=float, default=0.0,
                   help="direccion rapida en grados (0 = derecha, 90 = abajo)")
    ap.add_argument("--compare", action="store_true",
                    help="compara todos los metodos de calculo")
    ap.add_argument("--compare-extractors", action="store_true",
                    help="compara los metodos de extraccion del camino")
    args = ap.parse_args(argv)

    free, start, goal = load_and_pick(args)
    metric = constant_metric(free.shape, args.aniso_angle, 1.0,
                             1.0 / args.aniso_ratio)
    figs = {}

    if args.compare:
        configs = [dict(solver="fm", order=o, neighbors=nb)
                   for o, nb in ((1, 4), (2, 4), (1, 8), (2, 8))]
        configs += [dict(solver="fm", order=1, neighbors=8, fmstar=True),
                    dict(solver="sweeping"), dict(solver="heat")]
        paths = {}
        for cfg in configs:
            r = plan(free, start, goal, extractor=args.extractor,
                     step=args.step, **cfg)
            print(summary_line(r))
            paths[r.label] = r.path
        figs["compare"] = plotting.plot_paths(free, paths, start, goal)
    elif args.compare_extractors:
        kw = solver_kwargs(args)
        if args.solver == "anisotropic":
            kw["metric"] = metric
        paths = {}
        for meth in METHODS:
            r = plan(free, start, goal, extractor=meth, step=args.step, **kw)
            pi = r.path_info
            print(f"{meth:9s} longitud={r.stats['length']:8.2f} "
                  f"coste={r.stats['cost']:8.2f} puntos={len(r.path):5d} "
                  f"evaluaciones={pi['nfev']:6d} respaldo={pi['fallbacks']}")
            paths[meth] = r.path
        figs["extractors"] = plotting.plot_paths(free, paths, start, goal,
                                                 title="Metodos de extraccion")
    else:
        kw = solver_kwargs(args)
        if args.solver == "anisotropic":
            kw["metric"] = metric
        r = plan(free, start, goal, extractor=args.extractor, step=args.step,
                 shortcut=args.shortcut, **kw)
        print(summary_line(r))
        figs["path"] = plotting.plot_arrival(r.T, r.path, start, goal,
                                             free=free, title=r.label)
        figs["3d"] = plotting.plot_arrival_3d(r.T)
        if args.solver == "anisotropic":
            figs["metric"] = plotting.plot_metric(metric, free, path=r.path)

    finish(args, figs)


if __name__ == "__main__":
    main()
