"""Visualisation helpers for the EDA results.

The drawing logic is exposed through ``draw_convergence`` / ``draw_tour`` so
that the same code can be reused in two contexts:

* the command line interface, which saves figures with :func:`plot_convergence`
  and :func:`plot_tour`;
* the Tkinter GUI, which renders the figures on an embedded canvas.

The module deliberately does **not** force a matplotlib backend: the caller
chooses it (``Agg`` for the CLI, ``TkAgg`` for the GUI) before importing this
module.

Two figures are produced:

* a convergence curve (best and average cost per generation);
* the best tour, drawn on real coordinates when the instance provides them
  or on a 2-D classical-MDS layout derived from the distance matrix
  (necessary for EXPLICIT instances such as ``gr24``).
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

from .eda import EDAResult
from .instance import Instance


def draw_convergence(
    ax,
    result: EDAResult,
    opt_cost: Optional[float] = None,
    title: Optional[str] = None,
) -> None:
    """Draw the best/average convergence curve on an existing axes."""
    ax.clear()
    gens = range(1, len(result.history_best) + 1)
    ax.plot(gens, result.history_avg, color="#9aa5b1", lw=1.0,
            label="Promedio de la poblacion")
    ax.plot(gens, result.history_best, color="#1f6feb", lw=2.0, label="Mejor")
    if opt_cost is not None:
        ax.axhline(opt_cost, color="#2ea043", ls="--", lw=1.5,
                   label=f"Optimo conocido ({Instance.format_cost(opt_cost)})")
    ax.set_xlabel("Generacion")
    ax.set_ylabel("Costo del tour")
    ax.set_title(title or "Convergencia del EDA (EHBSA)")
    ax.xaxis.set_major_locator(MultipleLocator(200))
    ax.xaxis.set_minor_locator(MultipleLocator(100))
    ax.yaxis.set_major_locator(MultipleLocator(500))
    ax.yaxis.set_minor_locator(MultipleLocator(100))
    ax.grid(which="major", alpha=0.3)
    ax.grid(which="minor", alpha=0.15, linewidth=0.5)
    ax.tick_params(axis="both", which="minor", length=3)
    ax.legend(loc="upper right")


def plot_convergence(
    result: EDAResult,
    opt_cost: Optional[float] = None,
    path: str = "convergence.png",
    title: Optional[str] = None,
) -> str:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    draw_convergence(ax, result, opt_cost, title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def layout(instance: Instance) -> np.ndarray:
    n = instance.dimension
    if instance.coords is not None:
        return np.asarray(instance.coords, dtype=float)

    if instance.matrix is None:
        instance.ensure_matrix()
    if instance.matrix is None:
        angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
        return np.column_stack([np.cos(angles), np.sin(angles)])

    D = np.asarray(instance.matrix, dtype=float)
    D2 = D * D
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J.dot(D2).dot(J)
    w, V = np.linalg.eigh(B)
    order = np.argsort(w)[::-1][:2]
    w = np.clip(w[order], 0.0, None)
    return V[:, order] * np.sqrt(w)


def draw_tour(
    ax,
    instance: Instance,
    tour: List[int],
    title: Optional[str] = None,
) -> None:
    """Draw a tour on an existing axes."""
    ax.clear()
    pts = layout(instance)
    order = list(tour) + [tour[0]]
    ax.plot(pts[order, 0], pts[order, 1], "-", color="#1f6feb", lw=1.6, zorder=1)

    span = float(max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1])))
    min_len = 0.03 * span if span > 0 else 0.0
    for a, b in zip(order[:-1], order[1:]):
        x1, y1 = pts[a]
        x2, y2 = pts[b]
        if float(np.hypot(x2 - x1, y2 - y1)) < min_len:
            continue
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(
                arrowstyle="-|>",
                color="#1f6feb",
                lw=1.6,
                mutation_scale=9,
                shrinkA=0,
                shrinkB=8,
            ),
            zorder=2,
        )

    ax.scatter(pts[:, 0], pts[:, 1], s=45, color="#d1242f", zorder=3)
    start = tour[0]
    ax.scatter([pts[start, 0]], [pts[start, 1]], s=70,
               color="#2ea043", zorder=4)
    for idx, (x, y) in enumerate(pts):
        ax.annotate(str(idx + 1), (x, y), fontsize=7,
                    xytext=(3, 3), textcoords="offset points", zorder=5)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title or f"Mejor tour: {instance.name}")


def plot_tour(
    instance: Instance,
    tour: List[int],
    path: str = "tour.png",
    title: Optional[str] = None,
) -> str:
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    draw_tour(ax, instance, tour, title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
