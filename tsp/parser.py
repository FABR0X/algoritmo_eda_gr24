"""TSPLIB95 parser for symmetric TSP instances and tour files.

The parser reads the raw file exactly as distributed by TSPLIB and never
requires pre-processing by hand. It supports the EXPLICIT matrix formats
and the coordinate based distance conventions implemented in
:mod:`tsp.instance`.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from .instance import Instance

SECTION_KEYS = {
    "NODE_COORD_SECTION",
    "DEPOT_SECTION",
    "DEMAND_SECTION",
    "EDGE_DATA_SECTION",
    "FIXED_EDGES_SECTION",
    "DISPLAY_DATA_SECTION",
    "TOUR_SECTION",
    "EDGE_WEIGHT_SECTION",
}

MATRIX_FORMATS = {
    "FULL_MATRIX",
    "UPPER_ROW",
    "LOWER_ROW",
    "UPPER_DIAG_ROW",
    "LOWER_DIAG_ROW",
    "UPPER_COL",
    "LOWER_COL",
    "UPPER_DIAG_COL",
    "LOWER_DIAG_COL",
}


class TSPLIBError(ValueError):
    """Raised when a TSPLIB file cannot be interpreted."""


def _parse_file(path: str) -> Tuple[Dict[str, str], Dict[str, List[str]]]:
    header: Dict[str, str] = {}
    sections: Dict[str, List[str]] = {}
    current: Optional[str] = None
    buf: List[str] = []

    with open(path, "r", encoding="utf-8-sig", errors="ignore") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            upper = line.upper()
            if upper == "EOF":
                break
            if upper in SECTION_KEYS or (
                upper.endswith("_SECTION") and ":" not in line
            ):
                if current is not None:
                    sections[current] = buf
                current = upper
                buf = []
                continue
            if current is not None:
                buf.extend(line.split())
            elif ":" in line:
                key, value = line.split(":", 1)
                header[key.strip().upper()] = value.strip()

    if current is not None:
        sections[current] = buf
    return header, sections


def _parse_coords(tokens: List[str], n: int) -> List[Tuple[float, float]]:
    coords: List[Optional[Tuple[float, float]]] = [None] * n
    it = iter(tokens)
    for _ in range(n):
        try:
            idx = int(float(next(it)))
            x = float(next(it))
            y = float(next(it))
        except StopIteration as exc:  # pragma: no cover - malformed file
            raise TSPLIBError("Unexpected end of NODE_COORD_SECTION.") from exc
        coords[idx - 1] = (x, y)
    if any(c is None for c in coords):
        raise TSPLIBError("NODE_COORD_SECTION is missing some nodes.")
    return coords  # type: ignore[return-value]


def _parse_explicit(
    tokens: List[str], n: int, fmt: Optional[str]
) -> List[List[float]]:
    if fmt is None:
        raise TSPLIBError("EXPLICIT instance without EDGE_WEIGHT_FORMAT.")
    fmt = fmt.upper()
    if fmt not in MATRIX_FORMATS:
        raise TSPLIBError(f"Unsupported EDGE_WEIGHT_FORMAT: {fmt}")

    try:
        vals = [float(t) for t in tokens]
    except ValueError as exc:  # pragma: no cover - malformed file
        raise TSPLIBError("Non numeric value in EDGE_WEIGHT_SECTION.") from exc

    expected = {
        "FULL_MATRIX": n * n,
        "UPPER_ROW": n * (n - 1) // 2,
        "LOWER_ROW": n * (n - 1) // 2,
        "UPPER_DIAG_ROW": n * (n + 1) // 2,
        "LOWER_DIAG_ROW": n * (n + 1) // 2,
        "UPPER_COL": n * (n - 1) // 2,
        "LOWER_COL": n * (n - 1) // 2,
        "UPPER_DIAG_COL": n * (n + 1) // 2,
        "LOWER_DIAG_COL": n * (n + 1) // 2,
    }[fmt]
    if len(vals) < expected:
        raise TSPLIBError(
            f"EDGE_WEIGHT_SECTION has {len(vals)} values, expected {expected}."
        )

    mat: List[List[float]] = [[0.0] * n for _ in range(n)]
    k = 0

    if fmt == "FULL_MATRIX":
        for i in range(n):
            for j in range(n):
                mat[i][j] = vals[k]
                k += 1
    elif fmt == "UPPER_ROW":
        for i in range(n):
            for j in range(i + 1, n):
                mat[i][j] = mat[j][i] = vals[k]
                k += 1
    elif fmt == "LOWER_ROW":
        for i in range(1, n):
            for j in range(i):
                mat[i][j] = mat[j][i] = vals[k]
                k += 1
    elif fmt == "UPPER_DIAG_ROW":
        for i in range(n):
            for j in range(i, n):
                mat[i][j] = mat[j][i] = vals[k]
                k += 1
    elif fmt == "LOWER_DIAG_ROW":
        for i in range(n):
            for j in range(i + 1):
                mat[i][j] = mat[j][i] = vals[k]
                k += 1
    elif fmt == "UPPER_COL":
        for j in range(1, n):
            for i in range(j):
                mat[i][j] = mat[j][i] = vals[k]
                k += 1
    elif fmt == "LOWER_COL":
        for j in range(n):
            for i in range(j + 1, n):
                mat[i][j] = mat[j][i] = vals[k]
                k += 1
    elif fmt == "UPPER_DIAG_COL":
        for j in range(n):
            for i in range(j + 1):
                mat[i][j] = mat[j][i] = vals[k]
                k += 1
    elif fmt == "LOWER_DIAG_COL":
        for j in range(n):
            for i in range(j, n):
                mat[i][j] = mat[j][i] = vals[k]
                k += 1

    return mat


def load_tsp(path: str) -> Instance:
    """Load a symmetric TSP instance from a TSPLIB ``.tsp`` file."""
    header, sections = _parse_file(path)

    if "DIMENSION" not in header:
        raise TSPLIBError(f"Missing DIMENSION in '{path}'.")
    n = int(float(header["DIMENSION"]))
    name = header.get("NAME", path)
    ewt = header.get("EDGE_WEIGHT_TYPE", "EUC_2D")
    ewf = header.get("EDGE_WEIGHT_FORMAT")
    comment = header.get("COMMENT", "")

    coords: Optional[List[Tuple[float, float]]] = None
    matrix: Optional[List[List[float]]] = None

    if "NODE_COORD_SECTION" in sections:
        coords = _parse_coords(sections["NODE_COORD_SECTION"], n)

    if ewt.upper() == "EXPLICIT":
        if "EDGE_WEIGHT_SECTION" not in sections:
            raise TSPLIBError("EXPLICIT instance without EDGE_WEIGHT_SECTION.")
        matrix = _parse_explicit(sections["EDGE_WEIGHT_SECTION"], n, ewf)

    inst = Instance(
        name=name,
        dimension=n,
        edge_weight_type=ewt,
        edge_weight_format=ewf,
        comment=comment,
        coords=coords,
        matrix=matrix,
    )
    if inst.matrix is None:
        inst.ensure_matrix()
    return inst


def load_tour(path: str) -> List[int]:
    """Load a TSPLIB ``.opt.tour`` file and return a 0-indexed tour."""
    _header, sections = _parse_file(path)
    if "TOUR_SECTION" not in sections:
        raise TSPLIBError(f"No TOUR_SECTION in '{path}'.")
    tour: List[int] = []
    for token in sections["TOUR_SECTION"]:
        value = int(float(token))
        if value == -1:
            break
        tour.append(value - 1)
    return tour
