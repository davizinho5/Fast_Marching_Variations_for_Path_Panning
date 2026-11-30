"""
benchmark.py - Compara los metodos de la biblioteca y genera las tablas y
figuras que usa la documentacion (docs/).

Secciones:
  1. Precision de FM (orden, vecinos, inicializacion, combinacion).
  2. FM* (peso de la heuristica y vecindad) y Fast Sweeping.
  3. Planificacion con FM en room_test.png.
  4. FM^2 (sin saturacion, con saturacion, anisotropo).
  5. FM anisotropo: precision con metrica constante y efecto de la
     direccion de descenso.
  6. Metodo del calor.
  7. Metodos de extraccion del camino.

Uso:  python benchmark.py          (unos minutos; Python puro)
"""
from __future__ import annotations

import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from fmplanner import (arrival_time, distance_to_obstacles, extract_path,  # noqa: E402
                       fast_sweeping, fm2_speed, load_map, path_stats)
from fmplanner import plotting  # noqa: E402
from fmplanner.anisotropic import (anisotropic_arrival_time, constant_metric,  # noqa: E402
                                   exact_constant_metric_distance,
                                   isotropic_metric, wall_aligned_metric)
from fmplanner.heat import heat_distance  # noqa: E402
from fmplanner.paths import (METHODS, path_cost, path_deviation,  # noqa: E402
                             resample_path, shortcut_path)
from fmplanner.planner import plan  # noqa: E402

HERE = Path(__file__).resolve().parent
DOCS = HERE / "docs"
FIGS = DOCS / "figs"
FREE = load_map(HERE / "room_test.png")
CASE1 = ((300, 100), (300, 440))
CASE2 = ((40, 60), (380, 580))

VARIANTS = [  # (etiqueta, order, neighbors)
    ("1er orden, 4 vec.", 1, 4),
    ("2o orden, 4 vec.", 2, 4),
    ("1er orden, 8 vec.", 1, 8),
    ("2o orden, 8 vec.", 2, 8),
]


def write_table(name, header, rows, cols, groups=None):
    """Escribe docs/<name>.tex. `groups`: indices de fila antes de los que
    se pone \\midrule."""
    groups = set(groups or [])
    with open(DOCS / f"{name}.tex", "w", encoding="utf-8") as fh:
        fh.write("% Generado por benchmark.py\n")
        fh.write(f"\\begin{{tabular}}{{{cols}}}\n\\toprule\n{header}\\\\\n\\midrule\n")
        for k, r in enumerate(rows):
            if k in groups:
                fh.write("\\midrule\n")
            fh.write(" & ".join(r) + "\\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}\n")


def free_grid(N=201):
    c = N // 2
    free = np.ones((N, N), dtype=bool)
    ii, jj = np.indices((N, N))
    return free, (c, c), np.hypot(ii - c, jj - c)


# ---------------------------------------------------------------------------
# 1. Precision de FM
# ---------------------------------------------------------------------------
def fm_accuracy():
    free, src, D = free_grid()
    rows, groups = [], []
    for r in (0.0, 1.5, 3.0, 5.0):
        groups.append(len(rows))
        for label, o, nb in VARIANTS:
            E = arrival_time(free, src, order=o, neighbors=nb, init_radius=r) - D
            rows.append([f"{r:g}", label, f"{np.abs(E).mean():.3f}",
                         f"{np.abs(E).max():.3f}", f"{E.mean():+.3f}"])
    write_table("tabla_errores", "$r_0$ & Variante & $\\overline{|e|}$ & "
                "$\\max|e|$ & $\\overline{e}$", rows, "rlrrr", groups[1:])

    rows = []
    for o in (1, 2):
        for comb in ("min", "mean"):
            E = arrival_time(free, src, order=o, neighbors=8, combine=comb) - D
            rows.append([str(o), "m\\'inimo" if comb == "min" else "media",
                         f"{np.abs(E).mean():.3f}", f"{np.abs(E).max():.3f}",
                         f"{E.mean():+.3f}"])
    write_table("tabla_combinar", "Orden & Combinaci\\'on & $\\overline{|e|}$ & "
                "$\\max|e|$ & $\\overline{e}$", rows, "clrrr")

    errors, by_angle = {}, {}
    ii, jj = np.indices(D.shape)
    ang = np.degrees(np.arctan2(ii - src[0], jj - src[1]))
    ring = (D > 75) & (D < 85) & (ang >= 0) & (ang <= 90)
    for label, o, nb in VARIANTS:
        E = arrival_time(free, src, order=o, neighbors=nb) - D
        errors[label] = np.abs(E)
        by_angle[label] = (ang[ring], E[ring] / D[ring] * 100)
    T = anisotropic_arrival_time(free, src, isotropic_metric(np.ones(D.shape)))
    by_angle["Hopf-Lax, 8 vec."] = (ang[ring], (T - D)[ring] / D[ring] * 100)
    T = heat_distance(free, src)
    by_angle["M\u00e9todo del calor"] = (ang[ring], (T - D)[ring] / D[ring] * 100)

    fig = plotting.plot_error_maps(errors, title="Error |T - d| sin obstaculos (px)")
    fig.savefig(FIGS / "error_maps.png", dpi=130, bbox_inches="tight")
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for label, (a, e) in by_angle.items():
        k = np.argsort(a)
        ax.plot(a[k], e[k], ".", markersize=3, label=label)
    ax.axhline(0, color="k", linewidth=0.6)
    ax.set_xlabel("direccion del frente (grados)")
    ax.set_ylabel("error relativo (%)")
    ax.set_xticks([0, 22.5, 45, 67.5, 90])
    ax.legend(fontsize=7, markerscale=3, ncol=2)
    ax.set_title("Error a distancia ~80 px segun la direccion")
    fig.savefig(FIGS / "error_angle.png", dpi=130, bbox_inches="tight")
    plt.close("all")


# ---------------------------------------------------------------------------
# 2. FM* y Fast Sweeping
# ---------------------------------------------------------------------------
def fmstar_and_sweeping():
    cases = [CASE1, CASE2, ((120, 250), (260, 560)), ((380, 30), (30, 600))]
    total = int(FREE.sum())
    ref = {}
    for s, g in cases:
        ref[(s, g)] = path_stats(extract_path(arrival_time(FREE, s), FREE, s, g)[0])["length"]
    rows = []
    for w in (1.0, 0.9, 0.75, 0.5):
        for nb in (4, 8):
            errs, nodes = [], []
            for s, g in cases:
                T, info = arrival_time(FREE, s, neighbors=nb, goal=g, heuristic=True,
                                       heuristic_weight=w, return_info=True)
                L = path_stats(extract_path(T, FREE, s, g)[0])["length"]
                errs.append(100 * (L / ref[(s, g)] - 1))
                nodes.append(100 * info.accepted / total)
            rows.append([f"{w:g}", str(nb), f"{max(errs):+.2f}",
                         f"{min(nodes):.0f}--{max(nodes):.0f}"])
    write_table("tabla_fmstar", "$w$ & Vecinos & Peor exceso de longitud (\\%) & "
                "Nodos explorados (\\%)", rows, "ccrr")

    out = []
    for s, _ in (CASE1, CASE2):
        T1, i1 = arrival_time(FREE, s, return_info=True)
        T2, i2 = fast_sweeping(FREE, s, return_info=True)
        f = np.isfinite(T1)
        out.append((float(np.abs(T1[f] - T2[f]).max()), i2.iterations))
    print("Fast Sweeping vs FM:", out)


# ---------------------------------------------------------------------------
# 3. Planificacion con FM
# ---------------------------------------------------------------------------
def map_benchmark():
    configs = [(lbl, dict(solver="fm", order=o, neighbors=nb)) for lbl, o, nb in VARIANTS]
    configs += [("FM* ($w=0{,}9$), 1er orden, 8 vec.",
                 dict(solver="fm", neighbors=8, fmstar=True)),
                ("Fast Sweeping", dict(solver="sweeping")),
                ("M\\'etodo del calor", dict(solver="heat")),
                ("Hopf-Lax isotropo, 8 vec.",
                 dict(solver="anisotropic", metric=isotropic_metric(np.ones(FREE.shape))))]
    rows, groups = [], []
    for ci, (s, g) in enumerate((CASE1, CASE2)):
        groups.append(len(rows))
        paths = {}
        for label, kw in configs:
            r = plan(FREE, s, g, **kw)
            rows.append([str(ci + 1), label, f"{r.stats['T_goal']:.2f}",
                         f"{r.stats['length']:.2f}", str(r.info.accepted),
                         f"{r.info.seconds:.2f}", str(r.path_info["fallbacks"])])
            if ci == 0 and not label.startswith("Hopf"):
                paths[label.replace("$w=0{,}9$", "w=0.9").replace("M\\'etodo", "Metodo")] = r.path
            if ci == 1 and kw.get("fmstar"):
                fig = plotting.plot_arrival(r.T, r.path, s, g, free=FREE,
                                            title=f"FM*: {r.info.accepted} nodos aceptados")
                fig.savefig(FIGS / "fmstar.png", dpi=110, bbox_inches="tight")
        if ci == 0:
            fig = plotting.plot_paths(FREE, paths, s, g)
            fig.savefig(FIGS / "compare_paths.png", dpi=110, bbox_inches="tight")
    write_table("tabla_mapa", "Caso & M\\'etodo & $T(\\mathbf{x}_g)$ & Longitud & "
                "Nodos & Tiempo (s) & Respaldo", rows, "clrrrrr", groups[1:])
    plt.close("all")


# ---------------------------------------------------------------------------
# 4. FM^2
# ---------------------------------------------------------------------------
def fm2_benchmark():
    D = distance_to_obstacles(FREE)
    s20 = fm2_speed(FREE, 20, distance=D)
    runs = [("FM (velocidad 1)", dict(solver="fm", order=2, neighbors=8)),
            ("FM$^2$ sin saturaci\\'on",
             dict(solver="fm", order=2, neighbors=8, speed=fm2_speed(FREE, distance=D))),
            ("FM$^2$, $d_{\\rm sat}=20$",
             dict(solver="fm", order=2, neighbors=8, speed=s20)),
            ("FM$^2$, $d_{\\rm sat}=20$, anis\\'otropo $r=3$",
             dict(solver="anisotropic", metric=wall_aligned_metric(FREE, s20, D, 3.0))),
            ("FM$^{2*}$, $d_{\\rm sat}=20$",
             dict(solver="fm", neighbors=8, fmstar=True, speed=s20))]
    rows, groups = [], []
    for ci, (s, g) in enumerate((CASE1, CASE2)):
        groups.append(len(rows))
        paths = {}
        for label, kw in runs:
            r = plan(FREE, s, g, distance=D, **kw)
            rows.append([str(ci + 1), label, f"{r.stats['length']:.1f}",
                         f"{r.stats['min_clearance']:.1f}",
                         f"{r.stats['max_turn_deg']:.1f}", str(r.info.accepted),
                         f"{r.info.seconds:.2f}"])
            short = (label.replace("$^2$", "2").replace("$^{2*}$", "2*")
                     .replace("$d_{\\rm sat}=20$", "sat. 20").replace("\\'", "")
                     .replace("$r=3$", "r=3"))
            paths[short] = r.path
            if ci == 0 and "anis" in label:
                fig = plotting.plot_metric(kw["metric"], FREE, path=r.path,
                                           title="FM2 anisotropo: direccion rapida")
                fig.savefig(FIGS / "fm2_metric.png", dpi=110, bbox_inches="tight")
        if ci == 0:
            fig = plotting.plot_paths(FREE, paths, s, g, title="FM frente a FM2")
            fig.savefig(FIGS / "fm2_paths.png", dpi=110, bbox_inches="tight")
    write_table("tabla_fm2", "Caso & M\\'etodo & Longitud & Holgura m\\'in. & "
                "Giro m\\'ax. ($^\\circ$) & Nodos & Tiempo (s)", rows, "clrrrrr",
                groups[1:])
    fig = plotting.plot_speed(fm2_speed(FREE, distance=D), FREE,
                              title="FM2: velocidad sin saturacion")
    fig.savefig(FIGS / "fm2_speed.png", dpi=110, bbox_inches="tight")
    fig = plotting.plot_speed(s20, FREE, title="FM2: velocidad con saturacion 20 px")
    fig.savefig(FIGS / "fm2_speed_sat.png", dpi=110, bbox_inches="tight")
    plt.close("all")


# ---------------------------------------------------------------------------
# 5. Anisotropo
# ---------------------------------------------------------------------------
def anisotropic_benchmark():
    N, c = 101, 50
    free = np.ones((N, N), dtype=bool)
    rows = []
    for ratio in (1, 1.5, 2, 3, 5):
        for ang in (0, 30):
            M = constant_metric((N, N), ang, 1.0, 1.0 / ratio)
            T = anisotropic_arrival_time(free, (c, c), M)
            Ex = exact_constant_metric_distance((N, N), (c, c), M[0, 0])
            E = np.abs(T - Ex) / np.maximum(Ex, 1e-9)
            E[c, c] = 0
            rows.append([f"{ratio:g}", f"{ang}", f"{E.mean() * 100:.2f}",
                         f"{E.max() * 100:.2f}"])
    write_table("tabla_aniso", "Cociente $F_1/F_2$ & \\'Angulo ($^\\circ$) & "
                "Error relativo medio (\\%) & M\\'aximo (\\%)", rows, "cccc")

    s, g = CASE1
    D = distance_to_obstacles(FREE)
    metrics = [("Constante, $r=2$, $0^\\circ$", constant_metric(FREE.shape, 0, 1.0, 0.5)),
               ("Constante, $r=3$, $45^\\circ$", constant_metric(FREE.shape, 45, 1.0, 1 / 3)),
               ("FM$^2$ paralelo a paredes, $r=3$",
                wall_aligned_metric(FREE, fm2_speed(FREE, 20, distance=D), D, 3.0))]
    rows, figpaths = [], {}
    for k, (label, M) in enumerate(metrics):
        T = anisotropic_arrival_time(FREE, s, M)
        p1, i1 = extract_path(T, FREE, s, g, metric=M, return_info=True)
        try:
            p0, i0 = extract_path(T, FREE, s, g, return_info=True)
            c0 = f"{path_cost(p0, metric=M):.1f}"
        except RuntimeError:
            p0, c0 = None, "no llega"
        rows.append([label, f"{T[g]:.1f}", f"{path_cost(p1, metric=M):.1f}", c0])
        if k == 0:
            figpaths = {"M^-1 grad T": p1, "grad T": p0}
    write_table("tabla_aniso_desc", "M\\'etrica & $T(\\mathbf{x}_g)$ & Coste con "
                "$-M^{-1}\\nabla T$ & Coste con $-\\nabla T$", rows, "lrrr")
    fig = plotting.plot_paths(FREE, figpaths, s, g,
                              title="Metrica constante (horizontal 2 veces mas rapido)")
    fig.savefig(FIGS / "aniso_paths.png", dpi=110, bbox_inches="tight")
    plt.close("all")


# ---------------------------------------------------------------------------
# 6. Metodo del calor
# ---------------------------------------------------------------------------
def heat_benchmark():
    free, src, D = free_grid()
    s, g = CASE1
    Tf = arrival_time(FREE, s, order=2, neighbors=8)
    f = np.isfinite(Tf)
    rows = []
    for m in (1, 2, 4, 16, 64):
        E = heat_distance(free, src, m=m) - D
        T, info = heat_distance(FREE, s, m=m, return_info=True)
        L = path_stats(extract_path(T, FREE, s, g)[0])["length"]
        rows.append([f"{m:g}", f"{info.t:g}", f"{np.abs(E).mean():.3f}",
                     f"{np.abs(T - Tf)[f].mean():.2f}", f"{T[g]:.2f}", f"{L:.2f}",
                     f"{info.seconds:.2f}"])
    write_table("tabla_calor", "$m$ & $t$ usado & $\\overline{|e|}$ rejilla & "
                "$\\overline{|T-T_{FM}|}$ mapa & $T(\\mathbf{x}_g)$ & Longitud & "
                "Tiempo (s)", rows, "rrrrrrr")


# ---------------------------------------------------------------------------
# 7. Extraccion del camino
# ---------------------------------------------------------------------------
def extraction_benchmark():
    D = distance_to_obstacles(FREE)
    s, g = CASE1
    fields = [("FM", None), ("FM$^2$ ($d_{\\rm sat}=20$)", fm2_speed(FREE, 20, distance=D))]
    rows, groups = [], []
    for label, F in fields:
        groups.append(len(rows))
        T = arrival_time(FREE, s, speed=F, order=2, neighbors=8)
        ref = extract_path(T, FREE, s, g, method="rk4", step=0.1)[0]
        configs = [("discreto", "discrete", {}), ("Euler, $h=0{,}5$", "euler", {}),
                   ("Euler, $h=2$", "euler", {"step": 2.0}),
                   ("Heun, $h=0{,}5$", "heun", {}), ("RK4, $h=0{,}5$", "rk4", {}),
                   ("RK4, $h=2$", "rk4", {"step": 2.0}),
                   ("RK45 adaptativo", "rk45", {})]
        keep = {}
        for name, meth, kw in configs:
            p, info = extract_path(T, FREE, s, g, method=meth, return_info=True, **kw)
            st = path_stats(resample_path(p, 0.5))
            rows.append([label, name, f"{path_cost(p, speed=F):.2f}", str(len(p)),
                         str(info["nfev"]), f"{st['max_turn_deg']:.0f}",
                         f"{path_deviation(p, ref):.2f}", str(info["fallbacks"])])
            keep[name] = p
        if F is None:
            sc = shortcut_path(ref, FREE)
            rows.append([label, "RK4 + atajos", f"{path_cost(sc):.2f}", str(len(sc)),
                         "--", "--", f"{path_deviation(sc, ref):.2f}", "--"])
            # figura: zoom cerca del destino
            fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
            for ax, (i0, i1, j0, j1) in zip(axes, ((190, 260, 30, 110), (215, 315, 380, 460))):
                ax.imshow(FREE, cmap="gray")
                for nm, st_ in (("discreto", "-"), ("Euler, $h=2$", "-"),
                                ("RK4, $h=0{,}5$", "-"), ("RK45 adaptativo", "o-")):
                    p = keep[nm]
                    ax.plot(p[:, 1], p[:, 0], st_, markersize=3, linewidth=1.3,
                            label=nm.replace("{,}", "."))
                ax.plot(sc[:, 1], sc[:, 0], "k--", linewidth=1, label="atajos")
                ax.set_xlim(j0, j1)
                ax.set_ylim(i1, i0)
                ax.set_xticks([])
                ax.set_yticks([])
            axes[0].legend(fontsize=8, loc="lower right")
            fig.suptitle("Detalle de los caminos (FM, caso 1)")
            fig.savefig(FIGS / "extract_zoom.png", dpi=130, bbox_inches="tight")
    write_table("tabla_extraccion", "Campo & M\\'etodo & Coste & Puntos & "
                "Evaluaciones & Giro m\\'ax. & Desviaci\\'on & Respaldo", rows,
                "llrrrrrr", groups[1:])
    plt.close("all")


if __name__ == "__main__":
    FIGS.mkdir(parents=True, exist_ok=True)
    for fn in (fm_accuracy, fmstar_and_sweeping, map_benchmark, fm2_benchmark,
               anisotropic_benchmark, heat_benchmark, extraction_benchmark):
        t0 = time.perf_counter()
        fn()
        print(f"{fn.__name__}: {time.perf_counter() - t0:.0f}s")
    print("Tablas y figuras en", DOCS)
