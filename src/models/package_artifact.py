import shutil
from pathlib import Path

MODELS_DIR = Path("models")
ARTIFACT_DIR = Path("artifact_build")

SCORE_PY = '''from pathlib import Path

import joblib
import pandas as pd

MODEL_PATH = Path(__file__).parent / "model.pkl"


def load_model():
    return joblib.load(MODEL_PATH)


def predict(data, model=load_model()):
    df = pd.DataFrame(data if isinstance(data, list) else [data])
    predictions = model.predict(df)
    churn_probability = model.predict_proba(df)[:, 1]

    return {
        "predictions": predictions.tolist(),
        "churn_probability": churn_probability.tolist(),
    }
'''

RUNTIME_YAML = '''MODEL_ARTIFACT_VERSION: '3.0'
MODEL_DEPLOYMENT:
  INFERENCE_CONDA_ENV:
    INFERENCE_ENV_SLUG: churn-mlops-env
    INFERENCE_ENV_TYPE: data_science
    INFERENCE_ENV_PATH: oci://<bucket>@<namespace>/conda_environments/churn-mlops-env
    INFERENCE_PYTHON_VERSION: '3.12'
'''

ARTIFACT_REQUIREMENTS = "scikit-learn\npandas\njoblib\n"


def build_artifact(version: str = "latest") -> Path:
    source_dir = MODELS_DIR / version
    if not source_dir.exists():
        raise FileNotFoundError(f"Versão '{version}' não encontrada em {MODELS_DIR}")

    if ARTIFACT_DIR.exists():
        shutil.rmtree(ARTIFACT_DIR)
    ARTIFACT_DIR.mkdir(parents=True)

    shutil.copy(source_dir / "model.pkl", ARTIFACT_DIR / "model.pkl")
    (ARTIFACT_DIR / "score.py").write_text(SCORE_PY)
    (ARTIFACT_DIR / "runtime.yaml").write_text(RUNTIME_YAML)
    (ARTIFACT_DIR / "requirements.txt").write_text(ARTIFACT_REQUIREMENTS)

    zip_path = shutil.make_archive(base_name="model_artifact", format="zip", root_dir=ARTIFACT_DIR)
    return Path(zip_path)


if __name__ == "__main__":
    zip_path = build_artifact()
    print(f"Artifact OCI gerado em: {zip_path}")
