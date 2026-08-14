import os
import time

from dotenv import load_dotenv

from src.data.preprocessing import run
from src.models.train import train
from src.models.evaluate import evaluate
from src.experiments.tracker import log_experiment
from src.models.registry import get_next_version, save_version, promote_to_latest

load_dotenv()

ACCURACY_THRESHOLD = float(os.getenv("ACCURACY_THRESHOLD", "0.72"))
F1_THRESHOLD = float(os.getenv("F1_THRESHOLD", "0.58"))

def run_pipeline():
    algorithm = "random_forest"
    hyperparameters = {"n_estimators":200, "max_depth":10}

    inicio = time.time()

    X_train, X_test, y_train, y_test = run("data/raw/telco_churn.csv")

    pipeline = train(X_train, y_train, algorithm =algorithm, **hyperparameters)
    training_seconds = time.time() - inicio

    metricas = evaluate(pipeline, X_test, y_test)
    aprovado = metricas["accuracy"] >= ACCURACY_THRESHOLD and metricas["f1_score"] >= F1_THRESHOLD
    status = "Aprovado" if aprovado else "Reprovado"

    version = get_next_version() if aprovado else None

    experiment = log_experiment(
        algorithm="random_forest",
        hyperparameters=hyperparameters,
        metrics=metricas,
        training_seconds=training_seconds,
        status=status,
        model_version=version,
        )
    result = {
        "status": status,
        "model_version": None,
        "experiment_id": experiment["experiment_id"],
        "metrics": metricas,
    }

    if aprovado:
        metada ={
            "version": version,
            "algorithm": algorithm,
            "hyperparameters": hyperparameters,
            "experiment_id": experiment["experiment_id"],
            "timestamp": experiment["timestamp"],
        }
        save_version(pipeline,metricas,metada,version)
        promote_to_latest(version)
        result["model_version"] = version
        print(f"Modelo {version} aprovado e promovido para produção")
    else:
        print("Modelo reprovado no Quality Gate - não promovido.")

    print(status,metricas)
    return result

if __name__ == "__main__":
    run_pipeline()
