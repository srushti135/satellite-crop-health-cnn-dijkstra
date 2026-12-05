"""Field-zone segmentation into Healthy, Moderate, Stressed, and Blocked grid cells."""

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from config import (
    DEFAULT_GRID_COLS,
    DEFAULT_GRID_ROWS,
    DEFAULT_NDVI_LOW_THRESHOLD,
    DEFAULT_NDVI_MODERATE_THRESHOLD,
    RANDOM_SEED,
)

# Canonical zone state constants
ZONE_HEALTHY = "HEALTHY"
ZONE_MODERATE = "MODERATE"
ZONE_STRESSED = "STRESSED"
ZONE_BLOCKED = "BLOCKED"

ZONE_COLORS = {
    ZONE_HEALTHY: "#2E8B57",   # Green
    ZONE_MODERATE: "#F4C430",  # Yellow
    ZONE_STRESSED: "#D9534F",  # Red
    ZONE_BLOCKED: "#7F8C8D",   # Grey
}

ZONE_NUMERIC_CODE = {
    ZONE_BLOCKED: 0,
    ZONE_STRESSED: 1,
    ZONE_MODERATE: 2,
    ZONE_HEALTHY: 3,
}

GridCoord = Tuple[int, int]


def detect_field_zones_from_ndvi(
    ndvi: np.ndarray,
    grid_rows: int = DEFAULT_GRID_ROWS,
    grid_cols: int = DEFAULT_GRID_COLS,
    stressed_threshold: float = DEFAULT_NDVI_LOW_THRESHOLD,
    healthy_threshold: float = DEFAULT_NDVI_MODERATE_THRESHOLD,
    min_valid_ratio: float = 0.25,
    blocked_cells: Optional[Sequence[GridCoord]] = None,
) -> Dict[str, Any]:
    """Divide an NDVI raster into a regular grid and label each cell's vegetation zone.

    Args:
        ndvi: 2D float array of NDVI values (np.nan for no-data/invalid pixels).
        grid_rows: Number of vertical grid divisions.
        grid_cols: Number of horizontal grid divisions.
        stressed_threshold: Cells with mean NDVI below this are labeled STRESSED.
        healthy_threshold: Cells with mean NDVI >= this are labeled HEALTHY.
        min_valid_ratio: Minimum fraction of valid pixels required; otherwise BLOCKED.
        blocked_cells: Optional explicit (row, col) cells forced to BLOCKED.

    Returns:
        Structured dictionary with zone_matrix, ndvi_grid, cell coordinate lists,
        zone counts, and metadata.
    """
    if ndvi is None or ndvi.ndim != 2 or ndvi.size == 0:
        raise ValueError("NDVI array must be a non-empty 2D array.")
    if grid_rows <= 0 or grid_cols <= 0:
        raise ValueError("grid_rows and grid_cols must be positive integers.")
    if stressed_threshold >= healthy_threshold:
        raise ValueError(
            "stressed_threshold must be strictly less than healthy_threshold."
        )

    h, w = ndvi.shape
    effective_rows = min(grid_rows, h)
    effective_cols = min(grid_cols, w)
    forced_blocked = set(tuple(c) for c in (blocked_cells or []))

    row_edges = np.linspace(0, h, effective_rows + 1, dtype=int)
    col_edges = np.linspace(0, w, effective_cols + 1, dtype=int)

    zone_matrix: List[List[str]] = []
    ndvi_grid = np.full((effective_rows, effective_cols), np.nan, dtype=np.float32)

    healthy_cells: List[GridCoord] = []
    moderate_cells: List[GridCoord] = []
    stressed_cells: List[GridCoord] = []
    blocked_cell_list: List[GridCoord] = []

    for r in range(effective_rows):
        row_labels: List[str] = []
        r0, r1 = int(row_edges[r]), int(row_edges[r + 1])
        for c in range(effective_cols):
            c0, c1 = int(col_edges[c]), int(col_edges[c + 1])
            patch = ndvi[r0:r1, c0:c1]

            if (r, c) in forced_blocked or patch.size == 0:
                label = ZONE_BLOCKED
            else:
                valid = np.isfinite(patch)
                valid_ratio = float(np.sum(valid)) / float(patch.size)
                if valid_ratio < min_valid_ratio:
                    label = ZONE_BLOCKED
                else:
                    cell_mean = float(np.mean(patch[valid]))
                    ndvi_grid[r, c] = cell_mean
                    if cell_mean >= healthy_threshold:
                        label = ZONE_HEALTHY
                    elif cell_mean >= stressed_threshold:
                        label = ZONE_MODERATE
                    else:
                        label = ZONE_STRESSED

            row_labels.append(label)
            coord = (r, c)
            if label == ZONE_HEALTHY:
                healthy_cells.append(coord)
            elif label == ZONE_MODERATE:
                moderate_cells.append(coord)
            elif label == ZONE_STRESSED:
                stressed_cells.append(coord)
            else:
                blocked_cell_list.append(coord)

        zone_matrix.append(row_labels)

    return {
        "rows": effective_rows,
        "cols": effective_cols,
        "zone_matrix": zone_matrix,
        "ndvi_grid": ndvi_grid,
        "healthy_cells": healthy_cells,
        "moderate_cells": moderate_cells,
        "stressed_cells": stressed_cells,
        "blocked_cells": blocked_cell_list,
        "counts": {
            ZONE_HEALTHY: len(healthy_cells),
            ZONE_MODERATE: len(moderate_cells),
            ZONE_STRESSED: len(stressed_cells),
            ZONE_BLOCKED: len(blocked_cell_list),
        },
        "stressed_threshold": float(stressed_threshold),
        "healthy_threshold": float(healthy_threshold),
        "is_demonstration": False,
    }


def create_demonstration_zone_grid(
    grid_rows: int = DEFAULT_GRID_ROWS,
    grid_cols: int = DEFAULT_GRID_COLS,
    stressed_threshold: float = DEFAULT_NDVI_LOW_THRESHOLD,
    healthy_threshold: float = DEFAULT_NDVI_MODERATE_THRESHOLD,
    seed: int = RANDOM_SEED,
) -> Dict[str, Any]:
    """Generate a clearly labeled synthetic field grid for demonstration without GeoTIFF data."""
    if grid_rows < 4 or grid_cols < 4:
        raise ValueError("Demonstration grid requires at least 4x4 cells.")

    rng = np.random.default_rng(seed)
    synthetic_ndvi = rng.uniform(0.32, 0.48, size=(grid_rows, grid_cols)).astype(np.float32)

    # Stressed patch in top-left quadrant
    r_stress = max(2, grid_rows // 3)
    c_stress = max(2, grid_cols // 3)
    synthetic_ndvi[:r_stress, :c_stress] = rng.uniform(
        0.05, max(0.08, stressed_threshold - 0.03), size=(r_stress, c_stress)
    )

    # Healthy patches in bottom-right and top-right corners
    r_healthy = max(2, grid_rows // 3)
    c_healthy = max(2, grid_cols // 3)
    synthetic_ndvi[grid_rows - r_healthy :, grid_cols - c_healthy :] = rng.uniform(
        healthy_threshold + 0.08, 0.82, size=(r_healthy, c_healthy)
    )
    synthetic_ndvi[:2, grid_cols - 2 :] = rng.uniform(
        healthy_threshold + 0.05, 0.78, size=(2, 2)
    )

    # Central canal / fence barrier as blocked cells
    mid_col = grid_cols // 2
    blocked_coords = [(r, mid_col) for r in range(1, grid_rows - 2)]
    for br, bc in blocked_coords:
        synthetic_ndvi[br, bc] = np.nan

    result = detect_field_zones_from_ndvi(
        ndvi=synthetic_ndvi,
        grid_rows=grid_rows,
        grid_cols=grid_cols,
        stressed_threshold=stressed_threshold,
        healthy_threshold=healthy_threshold,
        min_valid_ratio=0.5,
        blocked_cells=blocked_coords,
    )
    result["is_demonstration"] = True
    return result
