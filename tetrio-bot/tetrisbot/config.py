from __future__ import annotations

import tomllib
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path | None = None) -> SimpleNamespace:
    """Reads config.toml; relative paths are taken from the config file's folder."""
    path = Path(path or ROOT / "config.toml").resolve()
    cfg = SimpleNamespace(**{k: SimpleNamespace(**v) for k, v in tomllib.loads(path.read_text()).items()})
    cfg.player.username = cfg.player.username.lower()
    cfg.paths.data = path.parent / cfg.paths.data
    cfg.paths.runs = path.parent / cfg.paths.runs
    return cfg
