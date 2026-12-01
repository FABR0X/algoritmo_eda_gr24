"""Command line interface for the Team 5 EDA (EHBSA) on symmetric TSP.

Examples
--------
Run the tuned configuration on the assigned instance:

    python cli.py gr24.tsp --opt gr24.opt.tour

Fast demonstration preset (about 10 s):

    python cli.py gr24.tsp --opt gr24.opt.tour --preset fast

Several independent runs, keeping the best:

    python cli.py gr24.tsp --opt gr24.opt.tour --runs 3
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict, replace

from tsp import TSPLIBError, load_tour, load_tsp
from tsp.eda import EDAParams, EDAResult, run_eda

PRESETS = {
    "thorough": dict(
        pop_size=1000, max_gen=5000, delta=0.1, floor=0.005,
        stall_limit=600,
    ),
    "fast": dict(
        pop_size=200, max_gen=3000, delta=0.1, floor=0.02,
        stall_limit=400,
    ),
}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="EDA (EHBSA) para el TSP simetrico - Equipo 5",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("instance", help="Archivo .tsp en formato TSPLIB95")
    p.add_argument("--opt", help="Archivo .opt.tour con el optimo conocido")
    p.add_argument("--preset", choices=sorted(PRESETS), default="thorough",
                   help="Configuracion predefinida de parametros")
    p.add_argument("--pop", type=int, help="Tamano de poblacion")
    p.add_argument("--gens", type=int, help="Maximo de generaciones")
    p.add_argument("--delta", type=float, help="Refuerzo/penalizacion del histograma")
    p.add_argument("--floor", type=float, help="Piso de exploracion")
    p.add_argument("--stall", type=int, help="Generaciones sin mejora antes de parar")
    p.add_argument("--seed", type=int, help="Semilla aleatoria")
    p.add_argument("--topk", type=int, help="Mejores tours reforzados por generacion")
    p.add_argument("--botk", type=int, help="Peores tours penalizados por generacion")
    p.add_argument("--init", type=float, help="Valor inicial del histograma")
    p.add_argument("--fixed-start", action="store_true",
                   help="Iniciar todos los tours en la ciudad 1 (por defecto es aleatorio)")
    p.add_argument("--no-first-uniform", action="store_true",
                   help="No elegir la primera arista de forma uniforme")
    p.add_argument("--runs", type=int, default=1, help="Numero de corridas independientes")
    p.add_argument("--out", default="results", help="Directorio de salida")
    p.add_argument("--no-plot", action="store_true", help="No generar graficas")
    p.add_argument("--progress-every", type=int, default=100,
                   help="Imprimir progreso cada N generaciones (0 = silencioso)")
    return p


def make_params(args: argparse.Namespace) -> EDAParams:
    kw = dict(PRESETS[args.preset])
    overrides = {
        "pop_size": args.pop,
        "max_gen": args.gens,
        "delta": args.delta,
        "floor": args.floor,
        "stall_limit": args.stall,
        "seed": args.seed,
        "topk": args.topk,
        "botk": args.botk,
        "init": args.init,
    }
    for key, value in overrides.items():
        if value is not None:
            kw[key] = value
    if args.fixed_start:
        kw["random_start"] = False
    if args.no_first_uniform:
        kw["first_uniform"] = False
    return EDAParams(**kw)


def save_csv(result: EDAResult, path: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("generacion,mejor,promedio\n")
        for i, (b, a) in enumerate(zip(result.history_best, result.history_avg), 1):
            fh.write(f"{i},{b:.6f},{a:.6f}\n")


def print_summary(instance, result, opt_cost, run_idx) -> None:
    n = instance.dimension
    print()
    print("=" * 62)
    print(f"Instancia        : {instance.name}  (n={n}, {instance.edge_weight_type}"
          f"{'/' + instance.edge_weight_format if instance.edge_weight_format else ''})")
    print(f"Corrida          : {run_idx}")
    seed_txt = "aleatoria" if result.params.seed is None else result.params.seed
    print(f"Semilla          : {seed_txt}")
    print(f"Poblacion        : {result.params.pop_size}")
    print(f"Generaciones     : {result.generations}")
    print(f"Tiempo           : {result.elapsed:.2f} s")
    print(f"Mejor costo      : {instance.format_cost(result.best_cost)}")
    if opt_cost is not None:
        gap = 100.0 * (result.best_cost - opt_cost) / opt_cost
        print(f"Optimo conocido  : {instance.format_cost(opt_cost)}  (gap {gap:+.2f}%)")
    print(f"Tour (1-index)   : " + " ".join(str(c + 1) for c in result.best_tour))
    print("=" * 62)


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    args = build_parser().parse_args(argv)

    try:
        instance = load_tsp(args.instance)
    except (OSError, TSPLIBError) as exc:
        print(f"Error al leer la instancia: {exc}", file=sys.stderr)
        return 2

    opt_cost = None
    if args.opt:
        try:
            opt_tour = load_tour(args.opt)
            if len(opt_tour) == instance.dimension:
                opt_cost = instance.tour_cost(opt_tour)
            else:
                print("Aviso: el .opt.tour no coincide con la dimension; se ignora.",
                      file=sys.stderr)
        except (OSError, TSPLIBError) as exc:
            print(f"Aviso: no se pudo leer el optimo: {exc}", file=sys.stderr)

    params = make_params(args)
    os.makedirs(args.out, exist_ok=True)

    best_result = None
    best_run = 0
    for run_idx in range(args.runs):
        seed = None if params.seed is None else params.seed + run_idx
        run_params = replace(params, seed=seed)

        callback = None
        if args.progress_every > 0:
            every = max(1, args.progress_every)

            def callback(gen, best, avg, _every=every):
                if gen % _every == 0:
                    print(f"  gen {gen:5d}  mejor {instance.format_cost(best):>8}  "
                          f"promedio {avg:10.2f}")

        if args.runs > 1:
            seed_txt = "aleatoria" if seed is None else seed
            print(f"--- Corrida {run_idx + 1}/{args.runs} (semilla {seed_txt}) ---")

        result = run_eda(instance, run_params, callback=callback)
        if best_result is None or result.best_cost < best_result.best_cost:
            best_result = result
            best_run = run_idx

    assert best_result is not None
    print_summary(instance, best_result, opt_cost, best_run + 1)

    base = instance.name.replace(" ", "_") or "tsp"
    csv_path = os.path.join(args.out, f"{base}_convergence.csv")
    try:
        save_csv(best_result, csv_path)
        print(f"Convergencia CSV : {csv_path}")
    except OSError as exc:
        print(f"Aviso: no se pudo escribir {csv_path} ({exc}). "
              "Cierra el archivo si esta abierto.", file=sys.stderr)

    if not args.no_plot:
        try:
            import matplotlib

            matplotlib.use("Agg")
            from tsp import viz

            conv_png = os.path.join(args.out, f"{base}_convergence.png")
            tour_png = os.path.join(args.out, f"{base}_tour.png")
            viz.plot_convergence(best_result, opt_cost, conv_png,
                                 title=f"Convergencia EDA - {instance.name}")
            viz.plot_tour(instance, best_result.best_tour, tour_png,
                          title=f"Mejor tour ({instance.format_cost(best_result.best_cost)}) - {instance.name}")
            print(f"Grafica conv.    : {conv_png}")
            print(f"Grafica tour     : {tour_png}")
        except Exception as exc:  # pragma: no cover - plotting is optional
            print(f"Aviso: no se generaron graficas: {exc}", file=sys.stderr)

    summary = {
        "instance": instance.name,
        "dimension": instance.dimension,
        "edge_weight_type": instance.edge_weight_type,
        "edge_weight_format": instance.edge_weight_format,
        "best_cost": best_result.best_cost,
        "opt_cost": opt_cost,
        "gap_percent": None if opt_cost is None else
        100.0 * (best_result.best_cost - opt_cost) / opt_cost,
        "generations": best_result.generations,
        "elapsed_seconds": best_result.elapsed,
        "tour": [c + 1 for c in best_result.best_tour],
        "params": asdict(best_result.params),
    }
    json_path = os.path.join(args.out, f"{base}_result.json")
    try:
        with open(json_path, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2, ensure_ascii=False)
        print(f"Resumen JSON     : {json_path}")
    except OSError as exc:
        print(f"Aviso: no se pudo escribir {json_path} ({exc}). "
              "Cierra el archivo si esta abierto.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
