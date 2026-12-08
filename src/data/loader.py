import duckdb
from pathlib import Path

def open_small_dataset(raw_dir: Path) -> duckdb.DuckDBPyConnection:
    raw_dir = raw_dir.resolve()

    connection = duckdb.connect(":memory:")
    connection.execute("SET enable_progress_bar = true")
    connection.execute("SET progress_bar_time = 2000")

    connection.read_parquet(
        str(raw_dir / "marketplace/events/*.pq")
    ).create_view("marketplace_events")

    connection.read_parquet(
            str(raw_dir / "retail/events/*.pq")
        ).create_view("retail_events")

    connection.read_parquet(
            str(raw_dir / "offers/events/*.pq")
        ).create_view("offers_events")

    connection.read_parquet(
            str(raw_dir / "reviews/*.pq")
        ).create_view("reviews")

    for domain in ("marketplace", "retail", "offers"):
        connection.read_parquet(
            str(raw_dir / domain / "items.pq")
        ).create_view(f"{domain}_items", replace=True)

    connection.read_parquet(
        str(raw_dir / "brands.pq")
    ).create_view("brands_catalog", replace=True)

    connection.read_parquet(
        str(raw_dir / "users.pq")
    ).create_view("users_catalog", replace=True)

    return connection


