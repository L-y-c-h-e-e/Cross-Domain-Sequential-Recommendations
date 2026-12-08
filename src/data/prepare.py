import hydra
from pathlib import Path
from copy import deepcopy
from omegaconf import DictConfig, OmegaConf
from src.data.manifest import ensure_events, ensure_targets, ensure_features
from src.data.validate import report_prepare

@hydra.main(
    version_base="1.3",
    config_path="../../configs",
    config_name="prepare",
)
def main(cfg: DictConfig) -> None:
    project_root = Path(__file__).resolve().parents[2]
    events_created = False
    tasks_created = []

    if cfg.stage == 'build_events':
        events_created = ensure_events(cfg)

    elif cfg.stage == 'build_targets':
        if ensure_targets(cfg):
            tasks_created.append(cfg.task.name)

    elif cfg.stage == 'build_full':
        ensure_features(cfg)
        events_created = ensure_events(cfg)

        for task_name in cfg.tasks:
            task_file = project_root / "configs" / "task" / f"{task_name}.yaml"
            task_cfg = OmegaConf.load(task_file)
            
            run_cfg = deepcopy(cfg)
            OmegaConf.update(run_cfg, "task", task_cfg, merge=False)
            if ensure_targets(run_cfg):
                tasks_created.append(task_name)

    elif cfg.stage == 'build_features':
        ensure_features(cfg)

    elif cfg.stage == 'validate':
        pass

    else:
        raise ValueError(f"Неизвестный stage: {cfg.stage}")

    report_prepare(cfg, events_created, tasks_created)


if __name__ == "__main__":
    main()