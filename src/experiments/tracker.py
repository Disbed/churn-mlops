import json
from datetime import datetime
from pathlib import Path

EXPERIMENTS_FILE = Path("experiments/experiments.json")


def _load_experiments() -> list:
    if not EXPERIMENTS_FILE.exists():
        return []
    with open(EXPERIMENTS_FILE) as f:
        return json.load(f)


def _save_experiments(experiments: list) -> None:
    EXPERIMENTS_FILE.parent.mkdir(exist_ok=True)
    with open(EXPERIMENTS_FILE, "w") as f:
        json.dump(experiments, f, indent=2)


def log_experiment(
    algorithm: str,
    hyperparameters: dict,
    metrics: dict,
    training_seconds: float,
    status: str,
    model_version: str | None = None,
) -> dict:
    experiments = _load_experiments()

    entry = {
        "experiment_id": len(experiments) + 1,
        "timestamp": datetime.now().isoformat(),
        "algorithm": algorithm,
        "hyperparameters": hyperparameters,
        "metrics": metrics,
        "training_seconds": round(training_seconds, 2),
        "model_version": model_version,
        "status": status,
    }

    experiments.append(entry)
    _save_experiments(experiments)
    return entry
