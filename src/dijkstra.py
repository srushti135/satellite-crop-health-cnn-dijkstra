"""Manual implementation of Dijkstra's shortest-path algorithm for field zone routing.

Algorithm Overview:
    1. Model the agricultural field grid as a weighted graph G = (V, E), where each
       non-blocked cell (row, col) is a node.
    2. Connect each traversable node to its 4 orthogonal neighbors (cost = 1.0) and,
       when enabled, 4 diagonal neighbors (cost = sqrt(2)). Optional zone penalty
       weights allow modeling higher traversal cost through stressed areas.
    3. Use a min-heap priority queue (`heapq`) initialized with (0.0, start_node)
       to always expand the unvisited node with the lowest cumulative path cost.
    4. Terminate early as soon as the priority queue pops any candidate HEALTHY cell,
       guaranteeing it is the nearest reachable healthy zone by total cost.
    5. Reconstruct the optimal path via parent pointers.

Prototype Disclaimer:
    This module is a grid-based route-planning prototype. It does NOT represent
    real-world GPS turn-by-turn navigation or verified physical traversability unless
    real geospatial coordinates and field obstacle maps are provided.
"""

import heapq
import math
from typing import Any, Dict, List, Optional, Set, Tuple

from config import (
    DEFAULT_ZONE_PENALTIES,
    DIAGONAL_STEP_COST,
    ORTHOGONAL_STEP_COST,
)
from src.healthy_zone import ZONE_BLOCKED, ZONE_HEALTHY

GridCoord = Tuple[int, int]


def build_weighted_graph(
    zone_matrix: List[List[str]],
    allow_diagonal: bool = True,
    zone_penalties: Optional[Dict[str, float]] = None,
) -> Dict[GridCoord, List[Tuple[GridCoord, float]]]:
    """Convert a 2D zone grid into an explicit weighted adjacency list.

    Each traversable cell (row, col) maps to a list of (neighbor_coord, edge_weight).
    Blocked cells have no outgoing or incoming edges.
    """
    if not zone_matrix or not zone_matrix[0]:
        return {}

    rows = len(zone_matrix)
    cols = len(zone_matrix[0])
    penalties = zone_penalties if zone_penalties is not None else DEFAULT_ZONE_PENALTIES

    # Orthogonal offsets: Up, Down, Left, Right
    directions: List[Tuple[int, int, float]] = [
        (-1, 0, ORTHOGONAL_STEP_COST),
        (1, 0, ORTHOGONAL_STEP_COST),
        (0, -1, ORTHOGONAL_STEP_COST),
        (0, 1, ORTHOGONAL_STEP_COST),
    ]
    if allow_diagonal:
        directions.extend(
            [
                (-1, -1, DIAGONAL_STEP_COST),
                (-1, 1, DIAGONAL_STEP_COST),
                (1, -1, DIAGONAL_STEP_COST),
                (1, 1, DIAGONAL_STEP_COST),
            ]
        )

    graph: Dict[GridCoord, List[Tuple[GridCoord, float]]] = {}

    for r in range(rows):
        if len(zone_matrix[r]) != cols:
            raise ValueError("All rows in zone_matrix must have equal length.")
        for c in range(cols):
            if zone_matrix[r][c] == ZONE_BLOCKED:
                continue

            neighbors: List[Tuple[GridCoord, float]] = []
            for dr, dc, base_cost in directions:
                nr, nc = r + dr, c + dc
                if not (0 <= nr < rows and 0 <= nc < cols):
                    continue
                target_zone = zone_matrix[nr][nc]
                if target_zone == ZONE_BLOCKED:
                    continue

                # Prevent corner-cutting diagonally across two adjacent blocked cells
                if dr != 0 and dc != 0:
                    if (
                        zone_matrix[r + dr][c] == ZONE_BLOCKED
                        and zone_matrix[r][c + dc] == ZONE_BLOCKED
                    ):
                        continue

                multiplier = float(penalties.get(target_zone, 1.0))
                edge_weight = base_cost * multiplier
                neighbors.append(((nr, nc), edge_weight))

            graph[(r, c)] = neighbors

    return graph


def find_nearest_healthy_zone(
    zone_matrix: List[List[str]],
    start: GridCoord,
    allow_diagonal: bool = True,
    zone_penalties: Optional[Dict[str, float]] = None,
    healthy_label: str = ZONE_HEALTHY,
) -> Dict[str, Any]:
    """Run Dijkstra's algorithm from `start` to find the nearest reachable healthy cell.

    Args:
        zone_matrix: 2D list of zone labels ('HEALTHY', 'MODERATE', 'STRESSED', 'BLOCKED').
        start: (row, col) starting coordinate (e.g., a stressed agricultural cell).
        allow_diagonal: Whether 8-directional diagonal movement is permitted.
        zone_penalties: Optional weight multipliers per zone type. Defaults to uniform
                        geometric costs if set to {'HEALTHY': 1.0, 'MODERATE': 1.0, 'STRESSED': 1.0}.
        healthy_label: Label identifying valid healthy destination cells.

    Returns:
        Result dictionary containing:
            - found (bool): Whether a reachable healthy destination was found.
            - status (str): 'SUCCESS', 'EMPTY_GRID', 'INVALID_START',
                            'BLOCKED_START', 'NO_HEALTHY_ZONES', or 'UNREACHABLE'.
            - message (str): Human-readable explanation.
            - start (GridCoord): Starting cell.
            - destination (Optional[GridCoord]): Nearest healthy cell reached.
            - path (List[GridCoord]): Ordered list of cells from start to destination.
            - total_cost (Optional[float]): Minimum cumulative path cost.
            - cells_traversed (int): Number of cells in the path (including start/end).
            - steps_taken (int): Number of movement edges (len(path) - 1).
            - candidate_healthy_zones (List[GridCoord]): All healthy cells in grid.
            - visited_count (int): Number of nodes popped and finalized by Dijkstra.
    """
    # 1. Validate non-empty grid
    if not zone_matrix or not zone_matrix[0]:
        return {
            "found": False,
            "status": "EMPTY_GRID",
            "message": "Cannot run Dijkstra's algorithm on an empty grid.",
            "start": start,
            "destination": None,
            "path": [],
            "total_cost": None,
            "cells_traversed": 0,
            "steps_taken": 0,
            "candidate_healthy_zones": [],
            "visited_count": 0,
        }

    rows = len(zone_matrix)
    cols = len(zone_matrix[0])
    sr, sc = start

    # 2. Validate starting coordinate bounds
    if not (0 <= sr < rows and 0 <= sc < cols):
        return {
            "found": False,
            "status": "INVALID_START",
            "message": f"Starting cell {start} is outside grid bounds ({rows}x{cols}).",
            "start": start,
            "destination": None,
            "path": [],
            "total_cost": None,
            "cells_traversed": 0,
            "steps_taken": 0,
            "candidate_healthy_zones": [],
            "visited_count": 0,
        }

    # Collect all candidate healthy zones
    healthy_targets: Set[GridCoord] = set()
    for r in range(rows):
        for c in range(cols):
            if zone_matrix[r][c] == healthy_label:
                healthy_targets.add((r, c))

    # 3. Validate start is not blocked
    if zone_matrix[sr][sc] == ZONE_BLOCKED:
        return {
            "found": False,
            "status": "BLOCKED_START",
            "message": f"Starting cell {start} is BLOCKED and cannot be traversed.",
            "start": start,
            "destination": None,
            "path": [],
            "total_cost": None,
            "cells_traversed": 0,
            "steps_taken": 0,
            "candidate_healthy_zones": sorted(healthy_targets),
            "visited_count": 0,
        }

    # 4. Ensure at least one healthy zone exists in the grid
    if not healthy_targets:
        return {
            "found": False,
            "status": "NO_HEALTHY_ZONES",
            "message": "No candidate healthy zones exist in the current grid.",
            "start": start,
            "destination": None,
            "path": [],
            "total_cost": None,
            "cells_traversed": 0,
            "steps_taken": 0,
            "candidate_healthy_zones": [],
            "visited_count": 0,
        }

    # 5. Build weighted adjacency graph
    graph = build_weighted_graph(
        zone_matrix=zone_matrix,
        allow_diagonal=allow_diagonal,
        zone_penalties=zone_penalties,
    )

    # 6. Initialize Dijkstra's structures
    # dist[node] stores the best-known shortest cost from `start` to `node`
    dist: Dict[GridCoord, float] = {start: 0.0}
    # parent[node] stores the predecessor cell along the shortest path
    parent: Dict[GridCoord, Optional[GridCoord]] = {start: None}
    # Min-heap priority queue storing tuples: (cumulative_cost, (row, col))
    priority_queue: List[Tuple[float, GridCoord]] = [(0.0, start)]
    finalized: Set[GridCoord] = set()

    nearest_destination: Optional[GridCoord] = None

    # 7. Core Dijkstra loop
    while priority_queue:
        current_cost, current_node = heapq.heappop(priority_queue)

        # Skip stale priority queue entries that were superseded by a shorter path
        if current_node in finalized:
            continue
        if current_cost > dist.get(current_node, math.inf):
            continue

        finalized.add(current_node)

        # Because Dijkstra expands nodes in non-decreasing order of total cost,
        # the first healthy target popped from the heap is guaranteed optimal.
        if current_node in healthy_targets:
            nearest_destination = current_node
            break

        # Relax all outgoing edges from current_node
        for neighbor, edge_weight in graph.get(current_node, []):
            if neighbor in finalized:
                continue
            candidate_cost = current_cost + edge_weight
            if candidate_cost < dist.get(neighbor, math.inf):
                dist[neighbor] = candidate_cost
                parent[neighbor] = current_node
                heapq.heappush(priority_queue, (candidate_cost, neighbor))

    # 8. Handle unreachable destination
    if nearest_destination is None:
        return {
            "found": False,
            "status": "UNREACHABLE",
            "message": (
                f"No reachable healthy zone could be found from start {start}; "
                "all candidate healthy cells are separated by blocked cells."
            ),
            "start": start,
            "destination": None,
            "path": [],
            "total_cost": None,
            "cells_traversed": 0,
            "steps_taken": 0,
            "candidate_healthy_zones": sorted(healthy_targets),
            "visited_count": len(finalized),
        }

    # 9. Reconstruct path backwards from destination to start
    path: List[GridCoord] = []
    cursor: Optional[GridCoord] = nearest_destination
    while cursor is not None:
        path.append(cursor)
        cursor = parent.get(cursor)
    path.reverse()

    total_cost = round(float(dist[nearest_destination]), 4)
    return {
        "found": True,
        "status": "SUCCESS",
        "message": (
            f"Found nearest reachable healthy zone at {nearest_destination} "
            f"with total route cost {total_cost:.2f} across {len(path)} cells."
        ),
        "start": start,
        "destination": nearest_destination,
        "path": path,
        "total_cost": total_cost,
        "cells_traversed": len(path),
        "steps_taken": max(0, len(path) - 1),
        "candidate_healthy_zones": sorted(healthy_targets),
        "visited_count": len(finalized),
        "prototype_note": (
            "Grid-based route-planning prototype; does not represent physical GPS "
            "navigation without geo-referenced terrain and obstacle surveys."
        ),
    }
