"""SQLite persistence layer for storing satellite image analysis history and reports."""

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from config import DB_PATH, configure_logging

logger = configure_logging()

# Explicit allow-list of updatable columns to prevent SQL injection via dynamic keys
UPDATABLE_COLUMNS = {
    "image_type",
    "width",
    "height",
    "channels",
    "predicted_class",
    "confidence",
    "mean_ndvi",
    "min_ndvi",
    "max_ndvi",
    "healthy_zones_count",
    "moderate_zones_count",
    "stressed_zones_count",
    "blocked_zones_count",
    "route_cost",
    "cells_traversed",
    "start_cell",
    "end_cell",
    "status",
    "notes",
    "report_path",
}


@contextmanager
def get_connection(db_path: Path = DB_PATH) -> Iterator[sqlite3.Connection]:
    """Yield a SQLite connection configured with Row factory and safe rollback."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except sqlite3.Error as exc:
        conn.rollback()
        logger.error("Database operation failed: %s", exc)
        raise
    finally:
        conn.close()


def init_db(db_path: Path = DB_PATH) -> None:
    """Create the analyses table if it does not already exist."""
    create_table_sql = """
    CREATE TABLE IF NOT EXISTS analyses (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        filename TEXT NOT NULL,
        upload_date TEXT NOT NULL,
        image_type TEXT NOT NULL DEFAULT 'RGB',
        width INTEGER,
        height INTEGER,
        channels INTEGER,
        predicted_class TEXT,
        confidence REAL,
        mean_ndvi REAL,
        min_ndvi REAL,
        max_ndvi REAL,
        healthy_zones_count INTEGER DEFAULT 0,
        moderate_zones_count INTEGER DEFAULT 0,
        stressed_zones_count INTEGER DEFAULT 0,
        blocked_zones_count INTEGER DEFAULT 0,
        route_cost REAL,
        cells_traversed INTEGER,
        start_cell TEXT,
        end_cell TEXT,
        status TEXT NOT NULL DEFAULT 'Uploaded',
        notes TEXT,
        report_path TEXT
    );
    """
    with get_connection(db_path) as conn:
        conn.execute(create_table_sql)
    logger.info("Initialized SQLite database at %s", db_path)


def create_analysis_record(
    filename: str,
    image_type: str = "RGB",
    width: Optional[int] = None,
    height: Optional[int] = None,
    channels: Optional[int] = None,
    predicted_class: Optional[str] = None,
    confidence: Optional[float] = None,
    mean_ndvi: Optional[float] = None,
    min_ndvi: Optional[float] = None,
    max_ndvi: Optional[float] = None,
    healthy_zones_count: int = 0,
    moderate_zones_count: int = 0,
    stressed_zones_count: int = 0,
    blocked_zones_count: int = 0,
    route_cost: Optional[float] = None,
    cells_traversed: Optional[int] = None,
    start_cell: Optional[str] = None,
    end_cell: Optional[str] = None,
    status: str = "Uploaded",
    notes: Optional[str] = None,
    report_path: Optional[str] = None,
    db_path: Path = DB_PATH,
) -> int:
    """Insert a new analysis record and return its generated Analysis ID."""
    init_db(db_path)
    upload_date = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    insert_sql = """
    INSERT INTO analyses (
        filename, upload_date, image_type, width, height, channels,
        predicted_class, confidence, mean_ndvi, min_ndvi, max_ndvi,
        healthy_zones_count, moderate_zones_count, stressed_zones_count,
        blocked_zones_count, route_cost, cells_traversed,
        start_cell, end_cell, status, notes, report_path
    )
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
    """
    params = (
        filename,
        upload_date,
        image_type,
        width,
        height,
        channels,
        predicted_class,
        confidence,
        mean_ndvi,
        min_ndvi,
        max_ndvi,
        healthy_zones_count,
        moderate_zones_count,
        stressed_zones_count,
        blocked_zones_count,
        route_cost,
        cells_traversed,
        start_cell,
        end_cell,
        status,
        notes,
        report_path,
    )
    with get_connection(db_path) as conn:
        cursor = conn.execute(insert_sql, params)
        record_id = int(cursor.lastrowid)
    logger.info("Created analysis record ID=%d for '%s'", record_id, filename)
    return record_id


def update_analysis_record(
    analysis_id: int,
    updates: Dict[str, Any],
    db_path: Path = DB_PATH,
) -> bool:
    """Update selected columns on an existing analysis record safely."""
    if not updates:
        return False

    invalid_keys = set(updates.keys()) - UPDATABLE_COLUMNS
    if invalid_keys:
        raise ValueError(f"Unsupported columns in update: {sorted(invalid_keys)}")

    set_clauses = [f"{col} = ?" for col in updates.keys()]
    values = list(updates.values())
    values.append(analysis_id)

    update_sql = f"UPDATE analyses SET {', '.join(set_clauses)} WHERE id = ?;"
    with get_connection(db_path) as conn:
        cursor = conn.execute(update_sql, values)
        updated = cursor.rowcount > 0

    if updated:
        logger.info("Updated analysis record ID=%d (%s)", analysis_id, list(updates.keys()))
    return updated


def get_analysis_by_id(
    analysis_id: int, db_path: Path = DB_PATH
) -> Optional[Dict[str, Any]]:
    """Retrieve a single analysis record by ID, or None if not found."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM analyses WHERE id = ?;", (analysis_id,)
        ).fetchone()
    return dict(row) if row is not None else None


def get_all_analyses(
    limit: Optional[int] = None, db_path: Path = DB_PATH
) -> List[Dict[str, Any]]:
    """Return all analysis records ordered from newest to oldest."""
    init_db(db_path)
    query = "SELECT * FROM analyses ORDER BY id DESC"
    params: tuple[Any, ...] = ()
    if limit is not None and limit > 0:
        query += " LIMIT ?"
        params = (int(limit),)
    query += ";"

    with get_connection(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
    return [dict(r) for r in rows]


def delete_analysis_record(analysis_id: int, db_path: Path = DB_PATH) -> bool:
    """Delete an analysis record by ID. Returns True if a row was deleted."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        cursor = conn.execute("DELETE FROM analyses WHERE id = ?;", (analysis_id,))
        deleted = cursor.rowcount > 0
    if deleted:
        logger.info("Deleted analysis record ID=%d", analysis_id)
    return deleted


def get_dashboard_summary(db_path: Path = DB_PATH) -> Dict[str, Any]:
    """Compute aggregate KPI metrics for the Home Dashboard."""
    init_db(db_path)
    summary_sql = """
    SELECT
        COUNT(*) AS total_uploaded,
        SUM(CASE WHEN status != 'Uploaded' THEN 1 ELSE 0 END) AS total_analyzed,
        COALESCE(SUM(healthy_zones_count), 0) AS total_healthy_zones,
        COALESCE(SUM(stressed_zones_count), 0) AS total_stressed_zones,
        COALESCE(SUM(moderate_zones_count), 0) AS total_moderate_zones
    FROM analyses;
    """
    with get_connection(db_path) as conn:
        row = conn.execute(summary_sql).fetchone()
    if row is None:
        return {
            "total_uploaded": 0,
            "total_analyzed": 0,
            "total_healthy_zones": 0,
            "total_stressed_zones": 0,
            "total_moderate_zones": 0,
        }
    return {
        "total_uploaded": int(row["total_uploaded"] or 0),
        "total_analyzed": int(row["total_analyzed"] or 0),
        "total_healthy_zones": int(row["total_healthy_zones"] or 0),
        "total_stressed_zones": int(row["total_stressed_zones"] or 0),
        "total_moderate_zones": int(row["total_moderate_zones"] or 0),
    }
