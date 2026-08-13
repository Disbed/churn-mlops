import json
import os
import shutil
from pathlib import Path

import joblib
from dotenv import load_dotenv

load_dotenv()

MODELS_DIR = Path(os.getenv("MODELS_DIR", "models"))

def get_next_version() -> str:
    MODELS_DIR.mkdir(exist_ok=True)
    existing = [
        int(p.name[1:]) for p in MODELS_DIR.iterdir()
        if p.is_dir() and p.name.startswith('v') and p.name[1:].isdigit()
    ]
    next_number = max(existing, default=0) + 1
    return f"v{next_number}"

def save_version(pipeline, metrics: dict, metadata: dict, version: str) -> Path:
    version_dir = MODELS_DIR / version
    version_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(pipeline, version_dir / "model.pkl")

    with open(version_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    with open(version_dir / "metrics.json", "w") as f:
            json.dump(metrics, f, indent=2)

    return version_dir

def promote_to_latest(version: str) -> None:
    version_dir = MODELS_DIR / version
    latest_dir = MODELS_DIR / "latest"

    if latest_dir.exists():
        shutil.rmtree(latest_dir)

    shutil.copytree(version_dir, latest_dir)