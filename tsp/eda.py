"""Estimation of Distribution Algorithm (EDA) for the symmetric TSP.

Implementation of an **Edge Histogram Based Sampling Algorithm (EHBSA)**,
a well known EDA for the TSP (Tsutsui). It is a *pure* EDA: there is no
crossover, mutation or local search. Instead:

1. A symmetric ``n x n`` edge histogram ``H`` is the probabilistic model.
   ``H[i][j]`` estimates how promising edge ``(i, j)`` is.
2. Each generation samples ``pop_size`` tours from ``H``. A tour is built
   city by city: from the current city, the next unvisited city is chosen
   with probability proportional to ``H[current][next] + floor``.
3. The population is evaluated and sorted.
4. The model is re-estimated by reinforcing the edges of the best tour(s)
   and penalising the edges of the worst tour(s):

       H[a][b] += delta   for edges of the best tours
       H[a][b] -= delta   for edges of the worst tours
       H[a][b]  is clamped to [0, 1]

This positive/negative reinforcement lets the algorithm escape local
optima that a purely additive model cannot. The best tour found is kept.

Optional stabilisers (disabled by default, so the baseline is unchanged)
can improve consistency: elitism, an asymmetric penalty
(``delta_neg_factor``), a linear decay of ``delta`` (``delta_min``) and
internal restarts when the search stalls (``restart_stall`` /
``max_restarts``).

The tour start city is chosen at random for every sampled individual
(the tour is a cycle, so its start does not change its cost); this keeps
diversity. The reported best tour keeps the start and orientation of the
best sampled tour, so the same cycle may appear rotated or reversed
between runs.
"""

from __future__ import annotations

from bisect import bisect_left
import math
import random
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence

from .instance import Instance

Tour = List[int]
ProgressCallback = Callable[[int, float, float], None]
StopCheck = Callable[[], bool]


@dataclass
class EDAParams:
    """Parameters of the EHBSA.

    The defaults are the values obtained by empirical tuning on ``gr24``.
    With a fixed ``seed`` the search can reach the known optimum (1272).
    By default ``seed`` is ``None``, so every run is non-reproducible.
    """

    pop_size: int = 1000
    max_gen: int = 5000
    delta: float = 0.1            # reinforcement / penalty step
    floor: float = 0.005          # exploration floor added to H
    stall_limit: int = 600        # stop after this many generations without improvement
    seed: Optional[int] = None    # None = non-reproducible (system entropy)
    topk: int = 1                 # best tours reinforced each generation
    botk: int = 1                 # worst tours penalised each generation
    init: float = 0.5             # initial value of every histogram entry
    first_uniform: bool = True    # first edge chosen uniformly (diversity)
    start: int = 0                # fixed start city when random_start is False
    random_start: bool = True     # each individual starts at a random city

    # Optional stabilisers (default = original behaviour)
    elitism: bool = False         # reinforce the global best every generation
    elite_weight: float = 1.0     # fraction of delta used for the elite
    delta_neg_factor: float = 1.0 # penalty step = delta * this factor
    delta_min: Optional[float] = None  # linear decay of delta down to this value
    restart_stall: Optional[int] = None  # restart H after this many stalled gens
    max_restarts: int = 0         # maximum number of internal restarts
    restart_blend: float = 1.0    # 1.0 = reset H to init, 0.0 = keep H

    def validate(self) -> None:
        if self.pop_size < 2:
            raise ValueError("pop_size must be >= 2.")
        if self.max_gen < 1:
            raise ValueError("max_gen must be >= 1.")
        if not (0.0 < self.delta <= 1.0):
            raise ValueError("delta must be in (0, 1].")
        if self.floor < 0.0:
            raise ValueError("floor must be >= 0.")
        if self.stall_limit < 1:
            raise ValueError("stall_limit must be >= 1.")
        if not (1 <= self.topk <= self.pop_size):
            raise ValueError("topk must be in [1, pop_size].")
        if not (1 <= self.botk <= self.pop_size):
            raise ValueError("botk must be in [1, pop_size].")
        if not (0.0 <= self.init <= 1.0):
            raise ValueError("init must be in [0, 1].")
        if self.start < 0:
            raise ValueError("start must be non-negative.")
        if self.elite_weight < 0.0:
            raise ValueError("elite_weight must be >= 0.")
        if self.delta_neg_factor < 0.0:
            raise ValueError("delta_neg_factor must be >= 0.")
        if self.delta_min is not None and not (0.0 <= self.delta_min <= self.delta):
            raise ValueError("delta_min must be in [0, delta].")
        if self.restart_stall is not None and self.restart_stall < 1:
            raise ValueError("restart_stall must be >= 1 or None.")
        if self.max_restarts < 0:
            raise ValueError("max_restarts must be >= 0.")
        if not (0.0 <= self.restart_blend <= 1.0):
            raise ValueError("restart_blend must be in [0, 1].")


@dataclass
class EDAResult:
    best_tour: Tour
    best_cost: float
    history_best: List[float] = field(default_factory=list)
    history_avg: List[float] = field(default_factory=list)
    generations: int = 0
    elapsed: float = 0.0
    restarts: int = 0
    params: Optional[EDAParams] = None


# ----------------------------------------------------------------------
# Internal helpers
# ----------------------------------------------------------------------
def _sample_tour(
    H: List[List[float]],
    n: int,
    rng: random.Random,
    floor: float,
    first_uniform: bool,
    fixed_start: bool,
    start: int,
) -> Tour:
    st = start if fixed_start else rng.randrange(n)
    tour: List[int] = [st]
    available = [c for c in range(n) if c != st]
    cumulative = [0.0] * n
    current = st

    for step in range(1, n):
        row = H[current]
        cnt = len(available)
        running = 0.0
        for k in range(cnt):
            running += row[available[k]] + floor
            cumulative[k] = running

        if step == 1 and first_uniform:
            idx = rng.randrange(cnt)
        else:
            r = rng.random() * running
            idx = bisect_left(cumulative, r, 0, cnt)
            if idx == cnt:
                idx = cnt - 1

        chosen = available[idx]
        tour.append(chosen)
        available.pop(idx)
        current = chosen

    return tour


def _tour_cost(matrix: List[List[float]], tour: Tour) -> float:
    total = 0.0
    prev = tour[-1]
    for c in tour:
        total += matrix[prev][c]
        prev = c
    return total


def _reinforce(
    H: List[List[float]], tour: Tour, delta: float, n: int, sign: int
) -> None:
    for p in range(n):
        a = tour[p]
        b = tour[(p + 1) % n]
        v = H[a][b] + sign * delta
        if v < 0.0:
            v = 0.0
        elif v > 1.0:
            v = 1.0
        H[a][b] = v
        H[b][a] = v


def _restart_histogram(
    H: List[List[float]], n: int, init: float, blend: float
) -> None:
    """Partially (or fully) reset the histogram towards its initial value."""
    if blend <= 0.0:
        return
    if blend >= 1.0:
        for i in range(n):
            row = H[i]
            for j in range(n):
                row[j] = 0.0 if i == j else init
        return
    keep = 1.0 - blend
    for i in range(n):
        row = H[i]
        for j in range(n):
            if i == j:
                row[j] = 0.0
            else:
                row[j] = keep * row[j] + blend * init


# ----------------------------------------------------------------------
# Main algorithm
# ----------------------------------------------------------------------
def run_eda(
    instance: Instance,
    params: Optional[EDAParams] = None,
    callback: Optional[ProgressCallback] = None,
    stop_check: Optional[StopCheck] = None,
) -> EDAResult:
    """Run the EHBSA on ``instance`` and return the best tour found."""
    params = params or EDAParams()
    params.validate()
    n = instance.dimension
    if instance.matrix is not None:
        matrix = instance.matrix
    else:  # pragma: no cover - coordinate instances build the matrix on load
        instance.ensure_matrix()
        matrix = instance.matrix
        assert matrix is not None

    rng = random.Random(params.seed)

    H: List[List[float]] = [[params.init] * n for _ in range(n)]
    for d in range(n):
        H[d][d] = 0.0

    best_cost = math.inf
    best_tour: Optional[Tour] = None
    history_best: List[float] = []
    history_avg: List[float] = []

    started = time.perf_counter()
    stall = 0
    restarts = 0
    gen = 0

    for gen in range(1, params.max_gen + 1):
        if stop_check is not None and stop_check():
            break

        population: List[tuple] = []
        total = 0.0
        for _ in range(params.pop_size):
            tour = _sample_tour(
                H,
                n,
                rng,
                params.floor,
                params.first_uniform,
                not params.random_start,
                params.start,
            )
            cost = _tour_cost(matrix, tour)
            population.append((cost, tour))
            total += cost

        population.sort(key=lambda item: item[0])
        gen_best_cost, gen_best_tour = population[0]
        avg_cost = total / params.pop_size

        if gen_best_cost < best_cost - 1e-9:
            best_cost = gen_best_cost
            best_tour = list(gen_best_tour)
            stall = 0
        else:
            stall += 1

        history_best.append(best_cost)
        history_avg.append(avg_cost)

        if params.delta_min is None:
            d_pos = params.delta
        else:
            progress = (gen - 1) / max(1, params.max_gen - 1)
            d_pos = params.delta + (params.delta_min - params.delta) * progress
        d_neg = d_pos * params.delta_neg_factor

        for k in range(params.topk):
            _reinforce(H, population[k][1], d_pos, n, +1)
        for k in range(params.botk):
            _reinforce(H, population[-(k + 1)][1], d_neg, n, -1)
        if params.elitism and best_tour is not None and params.elite_weight > 0.0:
            _reinforce(H, best_tour, d_pos * params.elite_weight, n, +1)

        if callback is not None:
            callback(gen, best_cost, avg_cost)

        if (
            params.restart_stall is not None
            and restarts < params.max_restarts
            and stall >= params.restart_stall
        ):
            restarts += 1
            stall = 0
            _restart_histogram(H, n, params.init, params.restart_blend)

        if stall >= params.stall_limit:
            break

    elapsed = time.perf_counter() - started
    assert best_tour is not None
    return EDAResult(
        best_tour=best_tour,
        best_cost=best_cost,
        history_best=history_best,
        history_avg=history_avg,
        generations=gen,
        elapsed=elapsed,
        restarts=restarts,
        params=params,
    )
