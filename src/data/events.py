from omegaconf import DictConfig
from pathlib import Path
from src.data.loader import open_small_dataset

DAY = 86400000000
HOUR = 3600000000

def build_events(cfg: DictConfig):
    project_root = Path(__file__).resolve().parents[2]
    connection = open_small_dataset(project_root / cfg.dataset.raw_dir)

    output_dir = project_root / cfg.output_root / "events"
    output_dir.mkdir(parents=True, exist_ok=True)
    features_dir = project_root / cfg.output_root / "features"
    users_features_file = features_dir / f"users_features.parquet"

    train_start = cfg.split.train.start.day * DAY + cfg.split.train.start.hour * HOUR
    train_end = cfg.split.train.end.day * DAY + cfg.split.train.end.hour * HOUR

    domains = ['marketplace', 'retail', 'offers']
    for domain in domains:
        map_file = output_dir / f"{domain}_items.parquet"
        features_file = features_dir / f"{domain}_features.parquet"

        item_map = connection.sql(f"""
            SELECT
                item_id, 
                ROW_NUMBER() OVER (ORDER BY item_id) + 1 AS item_idx 
            FROM (
                SELECT DISTINCT item_id
                FROM {domain}_events
                WHERE item_id IS NOT NULL
                    AND timestamp >= {train_start}
                    AND timestamp < {train_end}
            )
        """)

        item_map.write_parquet(str(map_file), compression="zstd")
        connection.read_parquet(str(map_file)).create_view(f"{domain}_item_map", replace=True)
        connection.read_parquet(str(features_file)).create_view(f"{domain}_features", replace=True)

    brand_map = connection.sql("""
        WITH train_brands AS (
            SELECT f.brand_id
            FROM marketplace_item_map AS m
            JOIN marketplace_features AS f USING (item_id)
            WHERE f.has_brand

            UNION

            SELECT f.brand_id
            FROM retail_item_map AS m
            JOIN retail_features AS f USING (item_id)
            WHERE f.has_brand

            UNION

            SELECT f.brand_id
            FROM offers_item_map AS m
            JOIN offers_features AS f USING (item_id)
            WHERE f.has_brand
        )
        SELECT
            brand_id,
            row_number() OVER (ORDER BY brand_id) + 1 AS brand_idx
        FROM train_brands
    """)

    brand_map_file = output_dir / "brand_idx_map.parquet"
    brand_map.write_parquet(str(brand_map_file), compression="zstd")
    connection.read_parquet(str(brand_map_file)).create_view("brand_map", replace=True)
    connection.read_parquet(str(users_features_file)).create_view("users_features", replace=True)
    for domain in domains:
        events = connection.sql(f"""
            SELECT 
                e.*,
                COALESCE(i.item_idx, 1) AS item_idx,
                COALESCE(f.features_idx, 0) AS features_idx,
                COALESCE(f.brand_features_idx, 0) AS brand_features_idx,
                COALESCE(u.user_features_idx, 0) AS user_features_idx,
                CASE
                    WHEN COALESCE(f.has_brand, FALSE)
                    THEN COALESCE(b.brand_idx, 1)
                    ELSE 0
                END AS brand_idx
            FROM {domain}_events AS e
            LEFT JOIN {domain}_item_map AS i USING (item_id)
            LEFT JOIN {domain}_features AS f USING (item_id)
            LEFT JOIN brand_map AS b ON f.brand_id = b.brand_id
            LEFT JOIN users_features AS u USING (user_id)
            ORDER BY e.user_id, e.timestamp, e.item_id, e.action_type
        """)

        events_file = output_dir / f"{domain}_events.parquet"
        events.write_parquet(str(events_file), compression="zstd")

    connection.close()