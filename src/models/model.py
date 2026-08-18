from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data.preprocessing import CATEGORICAL_COLUMNS, NUMERIC_COLUMNS


def build_pipeline(algorithm: str = "random_forest", random_state: int = 42, **hyperparams) -> Pipeline:
    if algorithm == "random_forest":
        numeric_transformer = "passthrough"
        classifier = RandomForestClassifier(
            n_estimators=hyperparams.get("n_estimators", 200),
            max_depth=hyperparams.get("max_depth", 10),
            class_weight="balanced",
            random_state=random_state,
        )
    elif algorithm == "logistic_regression":
        numeric_transformer = StandardScaler()
        classifier = LogisticRegression(
            max_iter=hyperparams.get("max_iter", 1000),
            class_weight="balanced",
            random_state=random_state,
        )
    else:
        raise ValueError(f"Algoritmo não suportado: {algorithm}")

    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLUMNS),
            ("numeric", numeric_transformer, NUMERIC_COLUMNS),
        ]
    )
    return Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])