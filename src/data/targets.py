import duckdb
from omegaconf import DictConfig
from pathlib import Path

DAY = 86400000000
HOUR = 3600000000

def sequential_targets(
        connection, 
        domain, 
        actions, 
        limit, 
        seed, 
        start, 
        end, 
        history_gap, 
        targets_dir, 
        split
):
    targets = connection.sql(f"""
        WITH total_users AS (
            SELECT DISTINCT user_id
            FROM events
            WHERE action_type = ANY({actions})
              AND timestamp >= {start}
              AND timestamp < {end}
        ),
        ranked_users AS (
            SELECT
                user_id,
                ROW_NUMBER() OVER(
                    ORDER BY hash(user_id, {seed})
                ) AS user_rank
            FROM total_users
        )
        SELECT 
            e.user_id, 
            e.item_id, 
            e.item_idx,
            e.features_idx, 
            e.timestamp,
            e.timestamp - {history_gap} AS history_end,
            e.action_type,
        FROM events AS e
        JOIN ranked_users AS u USING (user_id)
        WHERE e.action_type = ANY({actions})
          AND e.timestamp >= {start}
          AND e.timestamp < {end}
          AND u.user_rank <= ?
        ORDER BY e.user_id, e.timestamp, e.item_id, e.action_type
    """, params = [limit])

    file = targets_dir / f"{domain}_{split}.parquet"
    targets.write_parquet(str(file), compression="zstd")


def window_targets(
        connection, 
        domain, 
        start, 
        history_gap, 
        targets_dir, 
        split
):
    sequential_file = targets_dir / f"{domain}_{split}.parquet"
    connection.read_parquet(str(sequential_file)).create_view("selected_targets", replace=True,)

    targets = connection.sql(f"""
        SELECT 
            user_id, 
            {start} - {history_gap} AS history_end,
            list(DISTINCT item_id ORDER BY item_id) AS relevant_items
        FROM selected_targets
        GROUP BY user_id
    """)

    file = targets_dir / f"{domain}_{split}_window.parquet"
    targets.write_parquet(str(file), compression="zstd")


def build_targets(cfg: DictConfig):
    project_root = Path(__file__).resolve().parents[2]
    domain = cfg.task.target_domain
    events_file = (project_root / cfg.output_root / "events" / f"{domain}_events.parquet")

    connection = duckdb.connect(":memory:")
    connection.execute("SET enable_progress_bar = true")
    connection.read_parquet(str(events_file)).create_view("events")

    output_dir = project_root / cfg.output_root / "targets"
    output_dir.mkdir(parents=True, exist_ok=True)
    targets_dir = output_dir / cfg.task.name / f"{cfg.sample}_targets"
    targets_dir.mkdir(parents=True, exist_ok=True)

    actions = cfg.task.positive_actions
    history_gap = cfg.split.gap_hours * HOUR
    seed = 42

    train_start = cfg.split.train.start.day * DAY + cfg.split.train.start.hour * HOUR
    train_end = cfg.split.train.end.day * DAY + cfg.split.train.end.hour * HOUR
    val_start = train_end + cfg.split.gap_hours * HOUR
    val_end = val_start + cfg.split.val_days * DAY
    test_start = val_end + cfg.split.gap_hours * HOUR
    test_end = test_start + cfg.split.test_days * DAY

    train_limit = cfg.task.train_user_limits[cfg.sample]
    eval_limit = cfg.task.eval_user_limits[cfg.sample]

    splits = ['train', 'val', 'test']
    for split in splits:
        if split == 'train':
            start, end, limit = train_start, train_end, train_limit
        elif split == 'val':
            start, end, limit = val_start, val_end, eval_limit
        elif split == 'test':
            start, end, limit = test_start, test_end, eval_limit
        sequential_targets(connection, domain, actions, limit, seed, start, end, history_gap, targets_dir, split)
        if split != 'train':
            window_targets(connection, domain, start, history_gap, targets_dir, split)