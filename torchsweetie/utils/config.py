from pathlib import Path
from shutil import copyfile, rmtree
from typing import Any
from uuid import uuid4

import yaml
from filelock import FileLock
from omegaconf import DictConfig, OmegaConf

_KEYWORD_BASE = "_base_"
_KEYWORD_DELETE = "_delete_"
_NEW_RUN_PREFIX = ".new-run-"


def _handle_delete(base_cfg: DictConfig, cfg: DictConfig) -> None:
    for key, value in cfg.items_ex(resolve=False):
        # 如果base配置中不存在这个key，则跳过
        if key not in base_cfg:
            continue

        # 如果value不是字典类型，则跳过
        if not isinstance(value, DictConfig):
            continue

        # 如果value中含有delete关键字，则删除base配置中对应的key/value
        if value.pop(_KEYWORD_DELETE, False):
            base_cfg.pop(key)
        elif isinstance(base_cfg[key], DictConfig):
            _handle_delete(base_cfg[key], value)


def _load_config_tree(cfg_file: Path) -> DictConfig:
    with open(cfg_file, "r", encoding="utf-8") as fr:
        context: dict = yaml.safe_load(fr)

    cfg = OmegaConf.create(context)

    if _KEYWORD_BASE in cfg:
        base = cfg.pop(_KEYWORD_BASE)
        base_cfg_file = cfg_file.parent / base
        base_cfg = _load_config_tree(base_cfg_file)
        _handle_delete(base_cfg, cfg)
        cfg = OmegaConf.merge(base_cfg, cfg)  # ty: ignore
    return cfg


def load_config(cfg_file: Path) -> DictConfig:
    cfg = _load_config_tree(cfg_file)
    _apply_train_defaults(cfg)
    return cfg


def _apply_train_defaults(cfg: DictConfig) -> None:
    if "train" in cfg and "seed" not in cfg.train.keys():
        cfg.train.seed = 1997


def save_config(cfg: DictConfig, cfg_file: Path) -> None:
    OmegaConf.save(cfg, cfg_file)


def resolved_settings(cfg: DictConfig | dict) -> dict:
    cfg = OmegaConf.create(cfg)
    _apply_train_defaults(cfg)
    settings = OmegaConf.to_container(cfg, resolve=True)
    if not isinstance(settings, dict):
        raise TypeError("Expected a mapping for the experiment configuration")

    return settings


def _changed_settings(saved: dict, current: dict, prefix: str = "") -> list[str]:
    changes = []

    for key in sorted(saved.keys() | current.keys(), key=str):
        path = f"{prefix}.{key}" if prefix else str(key)
        if key not in saved or key not in current:
            changes.append(path)
        elif isinstance(saved[key], dict) and isinstance(current[key], dict):
            changes.extend(_changed_settings(saved[key], current[key], path))
        elif saved[key] != current[key]:
            changes.append(path)

    return changes


def _training_recipe(value: Any, key: str = "") -> Any:
    """Extract the settings that must match when relocating an experiment."""
    if isinstance(value, list):
        return [_training_recipe(item) for item in value]
    if isinstance(value, dict):
        local_keys = ()
        if key.endswith("_dataloader"):
            local_keys = ("num_workers", "pin_memory", "persistent_workers")
        elif key == "train":
            local_keys = ("checkpoint_interval",)
        return {k: _training_recipe(v, str(k)) for k, v in value.items() if k not in local_keys}
    if isinstance(value, str) and (key.lower().endswith("_file") or key == "_weights_"):
        return ""
    return value


def check_config(
    saved: DictConfig | dict, current: DictConfig | dict, context: str, *, resume: bool = False
) -> None:
    saved, current = resolved_settings(saved), resolved_settings(current)
    if resume:
        saved, current = _training_recipe(saved), _training_recipe(current)
    changes = _changed_settings(saved, current)
    if changes:
        raise ValueError(f"{context}. Changed settings: {', '.join(changes)}")


def save_experiment_config(cfg: DictConfig | dict, exp_dir: Path, *, unique: bool = False) -> Path:
    group = exp_dir.parent
    group.mkdir(parents=True, exist_ok=True)
    shared = group / "config.yaml"
    settings = resolved_settings(cfg)

    with FileLock(group / ".config.lock"):
        if unique:
            base = exp_dir
            suffix = 0
            while exp_dir.exists():
                suffix += 1
                exp_dir = base.with_name(f"{base.name}({suffix})")
        elif exp_dir.exists():
            raise FileExistsError(f"Experiment directory already exists: {exp_dir}")

        first = not shared.exists()
        references = group.glob("*/config.yaml") if first else (shared,)
        for path in references:
            if first and path.parent.name.startswith(_NEW_RUN_PREFIX):
                continue
            check_config(
                load_config(path),
                settings,
                f"Configuration differs from {path}, use a new config name for this variant",
            )

        stage = group / f"{_NEW_RUN_PREFIX}{uuid4().hex}"
        stage.mkdir()

        try:
            snapshot = stage / "config.yaml"
            save_config(OmegaConf.create(settings), snapshot)
            if first:
                copyfile(snapshot, stage / "group.yaml")
                (stage / "group.yaml").replace(shared)
            stage.rename(exp_dir)
        finally:
            if stage.exists():
                rmtree(stage)

    return exp_dir


def experiment_config(exp_dir: Path, fallback: str | Path | None = None) -> Path:
    """Select the recorded configuration or an explicitly supplied local copy."""
    shared = exp_dir.parent / "config.yaml"
    snapshot = exp_dir / "config.yaml"

    if shared.is_file() and snapshot.is_file():
        check_config(
            load_config(shared), load_config(snapshot), f"{shared} and {snapshot} disagree"
        )
    saved = shared if shared.is_file() else snapshot

    if fallback is not None:
        local = Path(fallback)
        if saved.is_file() and saved != local:
            check_config(
                load_config(saved), load_config(local), f"{local} differs from {saved}", resume=True
            )
        return local
    if saved.is_file():
        return saved

    raise FileNotFoundError(f"No saved configuration for experiment {exp_dir}")
