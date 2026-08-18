from sklearn.pipeline import Pipeline

from src.models.model import build_pipeline


def train(X_train, y_train, algorithm: str = "random_forest", random_state: int = 42, **hyperparams) -> Pipeline:
    pipeline = build_pipeline(algorithm=algorithm, random_state=random_state, **hyperparams)
    pipeline.fit(X_train, y_train)
    return pipeline

if __name__ == "__main__":
    from src.data.preprocessing import run
    from src.models.evaluate import evaluate

    X_train, X_test, y_train, y_test = run("data/raw/telco_churn.csv")

    pipeline = train(X_train, y_train, algorithm="logistic_regression")
    metrics = evaluate(pipeline, X_test, y_test)
    print("logistic_regression", metrics)