"""Unit tests for manual Dijkstra shortest-path algorithm and edge cases."""

import math
import pytest

from src.dijkstra import find_nearest_healthy_zone
from src.healthy_zone import ZONE_BLOCKED, ZONE_HEALTHY, ZONE_MODERATE, ZONE_STRESSED


UNIFORM_PENALTIES = {
    ZONE_HEALTHY: 1.0,
    ZONE_MODERATE: 1.0,
    ZONE_STRESSED: 1.0,
}


def test_dijkstra_orthogonal_known_shortest_path():
    grid = [
        [ZONE_STRESSED, ZONE_MODERATE, ZONE_HEALTHY],
        [ZONE_MODERATE, ZONE_MODERATE, ZONE_MODERATE],
        [ZONE_MODERATE, ZONE_MODERATE, ZONE_HEALTHY],
    ]
    res = find_nearest_healthy_zone(
        zone_matrix=grid,
        start=(0, 0),
        allow_diagonal=False,
        zone_penalties=UNIFORM_PENALTIES,
    )
    assert res["found"] is True
    assert res["destination"] == (0, 2)
    assert res["path"] == [(0, 0), (0, 1), (0, 2)]
    assert math.isclose(res["total_cost"], 2.0, rel_tol=1e-5)
    assert res["cells_traversed"] == 3


def test_dijkstra_selects_nearest_among_multiple_healthy_zones():
    # Two healthy destinations: (0, 4) at distance 4, and (2, 1) at diagonal distance sqrt(2)+1
    grid = [
        [ZONE_STRESSED, ZONE_MODERATE, ZONE_MODERATE, ZONE_MODERATE, ZONE_HEALTHY],
        [ZONE_MODERATE, ZONE_MODERATE, ZONE_MODERATE, ZONE_MODERATE, ZONE_MODERATE],
        [ZONE_MODERATE, ZONE_HEALTHY, ZONE_MODERATE, ZONE_MODERATE, ZONE_MODERATE],
    ]
    res = find_nearest_healthy_zone(
        zone_matrix=grid,
        start=(0, 0),
        allow_diagonal=True,
        zone_penalties=UNIFORM_PENALTIES,
    )
    assert res["found"] is True
    assert res["destination"] == (2, 1)
    expected_cost = 1.0 + math.sqrt(2.0)
    assert math.isclose(res["total_cost"], expected_cost, rel_tol=1e-4)


def test_dijkstra_avoids_blocked_barrier():
    grid = [
        [ZONE_STRESSED, ZONE_BLOCKED, ZONE_HEALTHY],
        [ZONE_MODERATE, ZONE_BLOCKED, ZONE_MODERATE],
        [ZONE_MODERATE, ZONE_MODERATE, ZONE_MODERATE],
    ]
    res = find_nearest_healthy_zone(
        zone_matrix=grid,
        start=(0, 0),
        allow_diagonal=False,
        zone_penalties=UNIFORM_PENALTIES,
    )
    assert res["found"] is True
    assert res["destination"] == (0, 2)
    # Must detour around row 2 since column 1 is blocked in rows 0 and 1
    assert (0, 1) not in res["path"]
    assert (1, 1) not in res["path"]
    assert res["path"] == [(0, 0), (1, 0), (2, 0), (2, 1), (2, 2), (1, 2), (0, 2)]
    assert math.isclose(res["total_cost"], 6.0, rel_tol=1e-5)


def test_dijkstra_unreachable_destination():
    grid = [
        [ZONE_STRESSED, ZONE_BLOCKED, ZONE_HEALTHY],
        [ZONE_BLOCKED, ZONE_BLOCKED, ZONE_MODERATE],
        [ZONE_MODERATE, ZONE_BLOCKED, ZONE_HEALTHY],
    ]
    res = find_nearest_healthy_zone(grid, start=(0, 0), allow_diagonal=True)
    assert res["found"] is False
    assert res["status"] == "UNREACHABLE"
    assert res["path"] == []
    assert res["total_cost"] is None


def test_dijkstra_invalid_and_empty_inputs():
    empty_res = find_nearest_healthy_zone([], start=(0, 0))
    assert empty_res["found"] is False
    assert empty_res["status"] == "EMPTY_GRID"

    grid = [[ZONE_BLOCKED, ZONE_HEALTHY]]
    blocked_start = find_nearest_healthy_zone(grid, start=(0, 0))
    assert blocked_start["found"] is False
    assert blocked_start["status"] == "BLOCKED_START"

    oob_start = find_nearest_healthy_zone(grid, start=(5, 5))
    assert oob_start["found"] is False
    assert oob_start["status"] == "INVALID_START"

    no_healthy = find_nearest_healthy_zone([[ZONE_STRESSED, ZONE_MODERATE]], start=(0, 0))
    assert no_healthy["found"] is False
    assert no_healthy["status"] == "NO_HEALTHY_ZONES"
