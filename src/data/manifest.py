import json
from pathlib import Path
from uuid import uuid4
from omegaconf import OmegaConf
from src.data.events import build_events
from src.data.features import build_features
from src.data.targets import build_targets

ROOT = Path(__file__).resolve().parents[2]

def check(directory, files, signature):
    try:
        manifest = json.loads((directory / "manifest.json").read_text())
    except (OSError, json.JSONDecodeError):
        return None

    ready = all((directory / file).is_file() and (directory / file).stat().st_size > 0 for file in files)

    if isinstance(manifest, dict) and manifest.get("signature") == signature and manifest.get("generation") and ready:
        return manifest
    
    return None


def run(cfg, directory, files, signature, build):
    manifest = check(directory, files, signature)
    if manifest and not cfg.force:
        print(f"Уже создано: {directory}")
        return False

    (directory / "manifest.json").unlink(missing_ok=True)
    build(cfg)

    if not all((directory / file).is_file() and (directory / file).stat().st_size > 0 for file in files):
        raise RuntimeError(f"Не все файлы созданы: {directory}")

    manifest = {"signature": signature, "generation": uuid4().hex}
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False))

    return True


def features_info(cfg):
    directory = ROOT / cfg.output_root / "features"
    files = ["brand_embeddings.parquet", "users_features.parquet"]
    for domain in ("marketplace", "retail", "offers"):
        files.extend((f"{domain}_features.parquet", f"{domain}_embeddings.npy"))

    signature = {"dataset": OmegaConf.to_container(cfg.dataset, resolve=True)}

    return directory, files, signature


def ensure_features(cfg):
    directory, files, signature = features_info(cfg)
    return run(cfg, directory, files, signature, build_features)


def events_info(cfg):
    features_dir, features_files, features_signature = features_info(cfg)
    features = check(features_dir, features_files, features_signature)
    if not features:
        raise RuntimeError("Признаки не созданы или устарели: stage=build_features")

    directory = ROOT / cfg.output_root / "events"
    files = [
        f"{domain}_{kind}.parquet"
        for domain in ("marketplace", "retail", "offers")
        for kind in ("events", "items")
    ]
    files.append("brand_idx_map.parquet")
    signature = {
        "dataset": OmegaConf.to_container(cfg.dataset, resolve=True),
        "train": OmegaConf.to_container(cfg.split.train, resolve=True),
        "features_generation": features["generation"],
    }

    return directory, files, signature


def ensure_events(cfg):
    features_dir, features_files, features_signature = features_info(cfg)
    if not check(features_dir, features_files, features_signature):
        ensure_features(cfg)

    directory, files, signature = events_info(cfg)
    return run(cfg, directory, files, signature, build_events)


def ensure_targets(cfg):
    events_dir, events_files, events_signature = events_info(cfg)
    events = check(events_dir, events_files, events_signature)
    if not events:
        raise RuntimeError("Не создан events: stage=build_events")

    domain = cfg.task.target_domain
    directory = ROOT / cfg.output_root / "targets" / cfg.task.name / f"{cfg.sample}_targets"
    files = [f"{domain}_{part}.parquet" for part in ('train', 'val', 'val_window', 'test', 'test_window')]
    task = OmegaConf.to_container(cfg.task, resolve=True)
    for key in ("train_user_limits", "eval_user_limits"):
        task[key] = {name: "inf" if limit == float("inf") else limit for name, limit in task[key].items()}

    signature = {
        "events_generation": events["generation"],
        "task": task,
        "split": OmegaConf.to_container(cfg.split, resolve=True),
        "sample": cfg.sample,
    }

    return run(cfg, directory, files, signature, build_targets)
