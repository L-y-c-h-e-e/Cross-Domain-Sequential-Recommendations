import duckdb
import numpy as np
from pathlib import Path

from omegaconf import OmegaConf


ROOT = Path(__file__).resolve().parents[2]


def check_features(cfg):
    directory = ROOT / cfg.output_root / "features"
    connection = duckdb.connect()

    print("\nFeatures")
    for domain in ('marketplace', 'retail', 'offers'):
        file = directory / f"{domain}_features.parquet"
        items, with_embedding = connection.execute("""
            SELECT count(*), count(*) FILTER (WHERE has_embedding)
            FROM read_parquet(?)
        """, [str(file)]).fetchone()
        vectors = np.load(directory / f"{domain}_embeddings.npy", mmap_mode="r")
        print(f"{domain}: items={items}, with embedding={with_embedding}, "
              f"embedding dimension={vectors.shape[1]}")

    file = directory / "brand_embeddings.parquet"
    brands, with_embedding = connection.execute("""
        SELECT count(*), count(*) FILTER (WHERE has_brand_embedding)
        FROM read_parquet(?)
    """, [str(file)]).fetchone()
    print(f"brands: brands={brands}, with embedding={with_embedding}")

    file = directory / "users_features.parquet"
    users, with_socdem, with_region = connection.execute("""
        SELECT
            count(*),
            count(*) FILTER (WHERE has_socdem_cluster),
            count(*) FILTER (WHERE has_region)
        FROM read_parquet(?)
    """, [str(file)]).fetchone()
    print(f"users: users={users}, with socdem={with_socdem}, with region={with_region}")

    connection.close()


def check_events(cfg):
    directory = ROOT / cfg.output_root / "events"
    connection = duckdb.connect()
    connection.execute("SET enable_progress_bar = true")

    print("\nEvents")
    for domain in ('marketplace', 'retail', 'offers'):
        file = directory / f"{domain}_events.parquet"
        users, events, items, mean, median = connection.execute("""
            WITH lengths AS (
                SELECT user_id, count(*) AS n
                FROM read_parquet(?)
                GROUP BY user_id
            )
            SELECT
                count(*),
                sum(n),
                (SELECT count(DISTINCT item_id) FROM read_parquet(?)),
                round(avg(n), 1),
                median(n)
            FROM lengths
        """, [str(file), str(file)]).fetchone()

        print(f"{domain}: users={users}, events={events}, items={items}, "
              f"history mean={mean}, median={median}")

    connection.close()


def check_targets(cfg, tasks, overlap_tasks):
    task_files = {}
    for name in dict.fromkeys([*tasks, *overlap_tasks]):
        task = OmegaConf.load(ROOT / "configs" / "task" / f"{name}.yaml")
        directory = ROOT / cfg.output_root / "targets" / task.name / f"{cfg.sample}_targets"
        task_files[name] = (directory, task.target_domain)

    connection = duckdb.connect()
    connection.execute("SET enable_progress_bar = true")

    for name in tasks:
        directory, domain = task_files[name]
        print(f"\n{name}, sample={cfg.sample}")

        for split in ('train', 'val', 'test'):
            file = directory / f"{domain}_{split}.parquet"
            users, targets, mean = connection.execute("""
                WITH counts AS (
                    SELECT user_id, count(*) AS n
                    FROM read_parquet(?)
                    GROUP BY user_id
                )
                SELECT count(*), sum(n), round(avg(n), 1)
                FROM counts
            """, [str(file)]).fetchone()
            print(f"{split}: users={users}, targets={targets}, mean targets/user={mean}")

            if split != 'train':
                file = directory / f"{domain}_{split}_window.parquet"
                users, mean = connection.execute("""
                    SELECT count(*), round(avg(len(relevant_items)), 1)
                    FROM read_parquet(?)
                """, [str(file)]).fetchone()
                print(f"{split}_window: users={users}, mean relevant items/user={mean}")

    if len(overlap_tasks) > 1:
        print("\nПересечения пользователей train targets")
        for i, left in enumerate(overlap_tasks):
            for right in overlap_tasks[i + 1:]:
                left_dir, left_domain = task_files[left]
                right_dir, right_domain = task_files[right]
                left_file = left_dir / f"{left_domain}_train.parquet"
                right_file = right_dir / f"{right_domain}_train.parquet"

                users = connection.execute("""
                    SELECT count(*)
                    FROM (SELECT DISTINCT user_id FROM read_parquet(?)) AS a
                    JOIN (SELECT DISTINCT user_id FROM read_parquet(?)) AS b USING (user_id)
                """, [str(left_file), str(right_file)]).fetchone()[0]
                print(f"{left} x {right}: {users}")

    connection.close()


def report_prepare(cfg, built_events=False, built_tasks=None):
    built_tasks = built_tasks or []

    if cfg.stage == 'validate':
        show_events = cfg.validate.events
        tasks = list(cfg.validate.tasks)
        overlap_tasks = tasks
    else:
        show_events = built_events
        tasks = built_tasks
        overlap_tasks = cfg.tasks if cfg.stage == 'build_full' else []

    features_manifest = ROOT / cfg.output_root / "features" / "manifest.json"
    if cfg.stage in ('build_features', 'build_events', 'build_full') or (cfg.stage == 'validate' and features_manifest.is_file()):
        check_features(cfg)
    if show_events:
        check_events(cfg)
    if tasks:
        check_targets(cfg, tasks, overlap_tasks)
