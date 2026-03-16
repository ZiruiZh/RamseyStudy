from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .types import Color


AdjColors = np.ndarray  # shape (n, n), dtype=int, entries 0..colors-1, diag ignored


@dataclass(frozen=True)
class CliqueCounts:
    """Counts of monochromatic K_k cliques per color."""

    per_color: Dict[Color, int]

    @property
    def total(self) -> int:
        return sum(self.per_color.values())

    def colors_present(self) -> List[Color]:
        return [c for c, cnt in self.per_color.items() if cnt > 0]


def _neighbors_of_color(adj: AdjColors, color: Color) -> List[np.ndarray]:
    """
    Precompute neighbors masks per vertex for a given color.
    Returns list of boolean arrays of length n.
    """
    n = adj.shape[0]
    neigh = []
    for v in range(n):
        mask = adj[v] == color
        mask[v] = False
        neigh.append(mask)
    return neigh


def count_monochromatic_k_cliques_branch_and_bound(
    adj: AdjColors,
    k: int,
    colors: int = 2,
) -> CliqueCounts:
    """
    Branch-and-bound clique counting:
    For each color c, count K_k cliques in the monochromatic subgraph of edges with color=c.

    This avoids brute-force C(n,k) subset enumeration and prunes branches early by maintaining
    the candidate set as an intersection of same-color neighbors.
    """
    n = adj.shape[0]
    if k <= 1:
        return CliqueCounts(per_color={c: 0 for c in range(colors)})
    if k > n:
        return CliqueCounts(per_color={c: 0 for c in range(colors)})

    per_color: Dict[Color, int] = {}
    vertices = np.arange(n, dtype=int)

    for color in range(colors):
        neigh = _neighbors_of_color(adj, color)

        # Recursive search: build clique incrementally, maintaining a candidate set.
        # Standard backtracking for k-cliques in a graph with pruning by candidate size.
        count = 0

        def expand(start_vertices: np.ndarray, depth: int) -> None:
            nonlocal count
            # Need to pick (k-depth) more vertices from candidates
            need = k - depth
            if need == 0:
                count += 1
                return
            if start_vertices.size < need:
                return

            # Iterate in increasing order to avoid duplicates
            for i in range(start_vertices.size):
                v = int(start_vertices[i])
                # Next candidates are those after v (in this ordering) that are neighbors of v
                cand_mask = neigh[v][start_vertices]
                next_cands = start_vertices[i + 1 :][cand_mask[i + 1 :]]
                expand(next_cands, depth + 1)

        expand(vertices, 0)
        per_color[color] = count

    return CliqueCounts(per_color=per_color)


def coloring_failure_attribution(counts: CliqueCounts) -> Tuple[Dict[Color, bool], bool]:
    """
    For a single coloring, return:
    - per_color_has_clique[color] = True if that color produced at least one K_k
    - both_or_multi = True if >=2 colors produced at least one K_k
    """
    per = {c: (cnt > 0) for c, cnt in counts.per_color.items()}
    num = sum(1 for v in per.values() if v)
    return per, num >= 2

