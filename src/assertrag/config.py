"""Project paths; loads the API keys from .env."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load_dotenv() -> None:
    """Load ROOT/.env into os.environ; variables already set are kept."""
    env = ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        ckey, _, value = line.partition("=")
        ckey, value = ckey.strip(), value.strip().strip('"').strip("'")
        if ckey and ckey not in os.environ:
            os.environ[ckey] = value


_load_dotenv()
DATA_DIR = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"
