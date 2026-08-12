import pandas as pd
from sklearn.model_selection import train_test_split

TARGET_COLUMN = "Churn"
ID_COLUMN = "customerID"

NUMERIC_COLUMNS = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
CATEGORICAL_COLUMNS = [
    "gender", "Partner", "Dependents","PhoneService", "MultipleLines", 
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling",
    "PaymentMethod"
]

def load_raw_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path)

def clean(df:pd.DataFrame) -> pd.DataFrame:
    df = df.drop(columns=[ID_COLUMN])

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0)

    df[TARGET_COLUMN] = df[TARGET_COLUMN].map({"Yes": 1, "No": 0})

    return df

def split(df: pd.DataFrame, test_size:float = 0.2, random_state: int = 42):
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)

def run(raw_path: str):
    df = load_raw_data(raw_path)
    df = clean(df)
    return split(df)

if __name__ == "__main__":
    X_train, X_test, y_train, y_test = run("data/raw/telco_churn.csv")
    print("X_train:", X_train.shape, "X_test", X_test.shape)
    print("Churn rate treino:", y_train.mean().round(3), "| teste:", y_test.mean().round(3))

