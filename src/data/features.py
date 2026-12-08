import numpy as np
from omegaconf import DictConfig
from pathlib import Path
from src.data.loader import open_small_dataset


def save_items_embeddings(relation, path, n_items, dimension):
    vectors = np.lib.format.open_memmap(
        path,
        mode="w+",
        dtype="float32",
        shape=(n_items + 1, dimension),
    )
    vectors[0] = 0

    for features_idx, embedding in relation.iter_rows():
        if embedding is None:
            vectors[features_idx] = 0
        elif len(embedding) != dimension:
            raise ValueError(f"Неверная размерность у features_idx={features_idx}")
        else:
            vectors[features_idx] = embedding

    vectors.flush()


def build_items_features(connection, domain):
    if domain == "offers":
        optional_columns = """
            0::BIGINT AS category_idx,
            0::BIGINT AS subcategory_idx,
            0.0::DOUBLE AS price,
            FALSE AS has_category,
            FALSE AS has_subcategory,
            FALSE AS has_price
        """
    else:
        optional_columns = """
            CASE WHEN i.category IS NULL THEN 0
                ELSE dense_rank() OVER (ORDER BY i.category NULLS LAST)
            END AS category_idx,
            CASE WHEN i.subcategory IS NULL THEN 0
                ELSE dense_rank() OVER (ORDER BY i.subcategory NULLS LAST)
            END AS subcategory_idx,
            COALESCE(i.price, 0.0) AS price,
            i.category IS NOT NULL AS has_category,
            i.subcategory IS NOT NULL AS has_subcategory,
            i.price IS NOT NULL AS has_price
        """

    items_features = connection.sql(f"""
        WITH brand_presence AS (
            SELECT
                brand_id,
                ROW_NUMBER() OVER (ORDER BY brand_id) AS brand_features_idx,
                bool_or(embedding IS NOT NULL) AS has_brand_embedding
            FROM brands_catalog
            WHERE brand_id IS NOT NULL
            GROUP BY brand_id
        )
        SELECT
            ROW_NUMBER() OVER (ORDER BY i.item_id) AS features_idx, 
            COALESCE(b.brand_features_idx, 0) AS brand_features_idx,
            i.item_id, 
            COALESCE(i.brand_id, 0) AS brand_id,
            i.brand_id IS NOT NULL AS has_brand,
            i.embedding IS NOT NULL AS has_embedding,
            COALESCE(b.has_brand_embedding, FALSE) AS has_brand_embedding,
            {optional_columns}
        FROM {domain}_items AS i
        LEFT JOIN brand_presence as b USING (brand_id)
        WHERE i.item_id IS NOT NULL
        ORDER BY features_idx
    """)

    return items_features


def build_items_embeddings(connection, domain):
    items_embeddings = connection.sql(f"""
        SELECT
            f.features_idx,
            i.embedding
        FROM {domain}_features AS f
        JOIN {domain}_items AS i USING (item_id)
        ORDER BY f.features_idx
    """)

    return items_embeddings


def build_brand_embeddings(connection):
    brand_embeddings = connection.sql("""
        WITH brand_ids AS (
            SELECT DISTINCT brand_id
            FROM brands_catalog
            WHERE brand_id IS NOT NULL
        ),
        coordinates AS (
            SELECT brand_id, position, value
            FROM brands_catalog, UNNEST(embedding) WITH ORDINALITY AS u(value, position)
            WHERE brand_id IS NOT NULL
        ),
        mean_coordinates AS (
            SELECT brand_id, position, avg(value)::FLOAT AS value
            FROM coordinates
            GROUP BY brand_id, position
        ),
        mean_embeddings AS (
            SELECT brand_id, list(value ORDER BY position) AS embedding
            FROM mean_coordinates
            GROUP BY brand_id
        )
        SELECT
            ROW_NUMBER() OVER (ORDER BY b.brand_id) AS brand_features_idx,
            b.brand_id,
            COALESCE(m.embedding, repeat([0.0::FLOAT], 300)) AS embedding,
            m.embedding IS NOT NULL AS has_brand_embedding
        FROM brand_ids AS b
        LEFT JOIN mean_embeddings AS m USING (brand_id)
        ORDER BY brand_features_idx
    """)

    return brand_embeddings


def build_users_features(connection):
    users_features = connection.sql("""
        SELECT
            ROW_NUMBER() OVER (ORDER BY user_id) AS user_features_idx,
            user_id,
            COALESCE(socdem_cluster::INTEGER + 1, 0) AS socdem_cluster_idx,
            COALESCE(region::INTEGER + 1, 0) AS region_idx,
            socdem_cluster IS NOT NULL AS has_socdem_cluster,
            region IS NOT NULL AS has_region
        FROM users_catalog
        ORDER BY user_features_idx
    """)

    return users_features


def build_features(cfg: DictConfig):
    project_root = Path(__file__).resolve().parents[2]
    connection = open_small_dataset(project_root / cfg.dataset.raw_dir)
    
    output_dir = project_root / cfg.output_root / "features"
    output_dir.mkdir(parents=True, exist_ok=True)

    brand_embeddings = build_brand_embeddings(connection)
    brand_embeddings_file = output_dir / f"brand_embeddings.parquet"
    brand_embeddings.write_parquet(str(brand_embeddings_file), compression="zstd")

    users_features = build_users_features(connection)
    users_features_file = output_dir / f"users_features.parquet"
    users_features.write_parquet(str(users_features_file), compression="zstd")

    domains = ['marketplace', 'retail', 'offers']
    for domain in domains:
        features_file = output_dir / f"{domain}_features.parquet"

        items_features = build_items_features(connection, domain)
        items_features.write_parquet(str(features_file), compression="zstd")
        connection.read_parquet(str(features_file)).create_view(f"{domain}_features", replace=True)

        n_items = connection.sql(f"""
            SELECT max(features_idx) 
            FROM {domain}_features
        """).fetchall()[0][0]

        items_embeddings = build_items_embeddings(connection, domain)
        dimension = 312 if domain == 'offers' else 300
        save_items_embeddings(
            items_embeddings,
            output_dir / f"{domain}_embeddings.npy",
            n_items,
            dimension,
        )