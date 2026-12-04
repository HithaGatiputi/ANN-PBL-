"""Single place that loads the data config. Set PBL_CONFIG to use another file (testing only)."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = Path(os.environ.get("PBL_CONFIG", ROOT / "configs" / "data_config.json"))
CFG = json.loads(CONFIG_PATH.read_text())
