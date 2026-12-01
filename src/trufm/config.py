from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: Path, project_root: Path) -> dict[str, Any]:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    for key in ("metadata_csv", "output_dir"):
        value = Path(config[key])
        config[key] = value if value.is_absolute() else project_root / value
    config["waveform_root"] = Path(config["waveform_root"])
    return config
