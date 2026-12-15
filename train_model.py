"""Train / load the disease prediction model.

Run `python train_model.py` to retrain, evaluate and save disease_model.pkl.
The app also imports load_or_train() so it never crashes on a scikit-learn
version mismatch: if the saved model was built with a different version it is
simply retrained from data/Training.csv (takes about a second).
"""
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier

BASE = Path(__file__).parent
TRAIN_CSV = BASE / "data" / "Training.csv"
TEST_CSV = BASE / "data" / "Testing.csv"
MODEL_PATH = BASE / "disease_model.pkl"


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    # Training.csv has an empty trailing "Unnamed: 133" column - drop it.
    df = df.loc[:, ~df.columns.astype(str).str.startswith("Unnamed")].copy()
    df["prognosis"] = df["prognosis"].astype(str).str.strip()
    return df


def load_data():
    df = _clean(pd.read_csv(TRAIN_CSV))
    return df.drop(columns="prognosis"), df["prognosis"]


def train(X, y):
    return RandomForestClassifier(n_estimators=100, random_state=42).fit(X, y)


def save(model, symptoms):
    joblib.dump({"model": model, "symptoms": list(symptoms),
                 "sklearn": sklearn.__version__}, MODEL_PATH)


def load_or_train():
    X, y = load_data()
    symptoms = list(X.columns)
    if MODEL_PATH.exists():
        try:
            bundle = joblib.load(MODEL_PATH)
            if (isinstance(bundle, dict) and bundle.get("sklearn") == sklearn.__version__
                    and bundle.get("symptoms") == symptoms):
                return bundle["model"], symptoms
        except Exception:
            pass
    model = train(X, y)
    try:
        save(model, symptoms)
    except Exception:
        pass
    return model, symptoms


if __name__ == "__main__":
    from sklearn.metrics import accuracy_score
    from sklearn.model_selection import train_test_split

    X, y = load_data()
    print(f"Data: {X.shape[0]} rows, {X.shape[1]} symptoms, {y.nunique()} diseases")
    model = train(X, y)
    save(model, X.columns)
    print("Saved disease_model.pkl")

    test = _clean(pd.read_csv(TEST_CSV))
    acc = accuracy_score(test["prognosis"], model.predict(test[X.columns]))
    print(f"Accuracy on Testing.csv ({len(test)} rows): {acc:.1%}")

    # Training.csv is heavily duplicated, so also check on de-duplicated rows.
    full = pd.concat([X, y], axis=1).drop_duplicates()
    Xu, yu = full.drop(columns="prognosis"), full["prognosis"]
    Xa, Xb, ya, yb = train_test_split(Xu, yu, test_size=0.2, random_state=42, stratify=yu)
    m2 = train(Xa, ya)
    print(f"Accuracy on de-duplicated 80/20 split ({len(Xu)} unique rows): "
          f"{accuracy_score(yb, m2.predict(Xb)):.1%}")
