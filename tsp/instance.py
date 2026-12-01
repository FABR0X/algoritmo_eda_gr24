"""Core TSP instance representation and distance functions.

Supports the distance conventions used by TSPLIB95 for the symmetric TSP:
EXPLICIT matrices (pre-parsed), and the EUC_2D, CEIL_2D, MAN_2D, MAX_2D,
ATT and GEO coordinate conventions.
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple


def nint(x: float) -> int:
    """Nearest integer as defined by TSPLIB ((int)(x + 0.5))."""
    return int(x + 0.5)


def geo_radians(value: float) -> float:
    """Convert a TSPLIB geographical coordinate (DD.MM) to radians."""
    deg = int(value)
    minutes = value - deg
    return math.pi * (deg + 5.0 * minutes / 3.0) / 180.0


class Instance:
    """A symmetric TSP instance.

    Attributes
    ----------
    name, dimension, edge_weight_type, edge_weight_format, comment
        TSPLIB metadata.
    coords
        ``[(x, y), ...]`` for coordinate based instances (raw values).
    matrix
        Full ``n x n`` symmetric distance matrix when available.
    """

    def __init__(
        self,
        name: str,
        dimension: int,
        edge_weight_type: str,
        edge_weight_format: Optional[str] = None,
        comment: str = "",
        coords: Optional[List[Tuple[float, float]]] = None,
        matrix: Optional[List[List[float]]] = None,
    ) -> None:
        self.name = name
        self.dimension = dimension
        self.edge_weight_type = edge_weight_type.upper()
        self.edge_weight_format = (
            edge_weight_format.upper() if edge_weight_format else None
        )
        self.comment = comment
        self.coords = coords
        self.matrix = matrix
        self._geo_cache: Optional[List[Tuple[float, float]]] = None

    # ------------------------------------------------------------------
    # Distance
    # ------------------------------------------------------------------
    def dist(self, i: int, j: int) -> float:
        """Distance between nodes ``i`` and ``j`` (0-indexed)."""
        if self.matrix is not None:
            return self.matrix[i][j]
        return self._coord_dist(i, j)

    def _coord_dist(self, i: int, j: int) -> float:
        if self.coords is None:
            raise ValueError(
                f"Instance '{self.name}' has no coordinates and no matrix."
            )
        ewt = self.edge_weight_type

        if ewt in ("EUC_2D", "CEIL_2D", "MAN_2D", "MAX_2D", "ATT"):
            xi, yi = self.coords[i]
            xj, yj = self.coords[j]
            dx = xi - xj
            dy = yi - yj
            if ewt == "EUC_2D":
                return float(nint(math.hypot(dx, dy)))
            if ewt == "CEIL_2D":
                return float(math.ceil(math.hypot(dx, dy)))
            if ewt == "MAN_2D":
                return float(abs(dx) + abs(dy))
            if ewt == "MAX_2D":
                return float(max(abs(dx), abs(dy)))
            # ATT: pseudo-euclidean
            r = math.sqrt((dx * dx + dy * dy) / 10.0)
            t = nint(r)
            return float(t + 1 if t < r else t)

        if ewt == "GEO":
            if self._geo_cache is None:
                self._geo_cache = [
                    (geo_radians(lat), geo_radians(lon))
                    for lat, lon in self.coords
                ]
            lat_i, lon_i = self._geo_cache[i]
            lat_j, lon_j = self._geo_cache[j]
            q1 = math.cos(lon_i - lon_j)
            q2 = math.cos(lat_i - lat_j)
            q3 = math.cos(lat_i + lat_j)
            arg = 0.5 * ((1.0 + q1) * q2 - (1.0 - q1) * q3)
            arg = max(-1.0, min(1.0, arg))
            return float(int(6378.388 * math.acos(arg) + 1.0))

        raise ValueError(f"Unsupported EDGE_WEIGHT_TYPE: {ewt}")

    def ensure_matrix(self, limit: int = 4000) -> None:
        """Materialise the distance matrix for coordinate based instances."""
        if self.matrix is not None:
            return
        n = self.dimension
        if n > limit:
            return  # keep computing distances on demand for huge instances
        mat: List[List[float]] = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                d = self._coord_dist(i, j)
                mat[i][j] = d
                mat[j][i] = d
        self.matrix = mat

    # ------------------------------------------------------------------
    # Tour helpers
    # ------------------------------------------------------------------
    def tour_cost(self, tour: Sequence[int]) -> float:
        """Cost of a cyclic tour given as a sequence of 0-indexed nodes."""
        n = len(tour)
        if n != self.dimension:
            raise ValueError(
                f"Tour has {n} nodes but instance has {self.dimension}."
            )
        total = 0.0
        for k in range(n):
            total += self.dist(tour[k], tour[(k + 1) % n])
        return total

    @staticmethod
    def format_cost(value: float) -> str:
        """Render a cost without a spurious decimal part."""
        if float(value).is_integer():
            return str(int(round(value)))
        return f"{value:.3f}"

    def __repr__(self) -> str:  # pragma: no cover - debug helper
        return (
            f"Instance(name={self.name!r}, n={self.dimension}, "
            f"type={self.edge_weight_type}, format={self.edge_weight_format})"
        )
