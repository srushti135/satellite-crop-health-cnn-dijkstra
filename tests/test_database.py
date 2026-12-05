"""Unit tests for SQLite database CRUD operations and summary queries."""

from database import (
    create_analysis_record,
    delete_analysis_record,
    get_all_analyses,
    get_analysis_by_id,
    get_dashboard_summary,
    init_db,
    update_analysis_record,
)


def test_database_crud_lifecycle(tmp_path):
    db_file = tmp_path / "test_history.db"
    init_db(db_file)

    aid = create_analysis_record(
        filename="parcel_01.tif",
        image_type="Multispectral GeoTIFF",
        width=120,
        height=120,
        channels=4,
        status="Uploaded",
        db_path=db_file,
    )
    assert isinstance(aid, int) and aid > 0

    record = get_analysis_by_id(aid, db_path=db_file)
    assert record is not None
    assert record["filename"] == "parcel_01.tif"
    assert record["status"] == "Uploaded"

    updated = update_analysis_record(
        aid,
        {
            "predicted_class": "AnnualCrop",
            "confidence": 0.91,
            "mean_ndvi": 0.54,
            "healthy_zones_count": 12,
            "stressed_zones_count": 4,
            "route_cost": 3.4142,
            "status": "Route Planned",
        },
        db_path=db_file,
    )
    assert updated is True

    refreshed = get_analysis_by_id(aid, db_path=db_file)
    assert refreshed["predicted_class"] == "AnnualCrop"
    assert refreshed["healthy_zones_count"] == 12
    assert refreshed["status"] == "Route Planned"

    all_rows = get_all_analyses(db_path=db_file)
    assert len(all_rows) == 1

    summary = get_dashboard_summary(db_path=db_file)
    assert summary["total_uploaded"] == 1
    assert summary["total_analyzed"] == 1
    assert summary["total_healthy_zones"] == 12
    assert summary["total_stressed_zones"] == 4

    deleted = delete_analysis_record(aid, db_path=db_file)
    assert deleted is True
    assert get_analysis_by_id(aid, db_path=db_file) is None
