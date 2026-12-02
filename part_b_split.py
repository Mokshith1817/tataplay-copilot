import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from features import build_features, NUMERIC, CATEGORICAL, FEATURES

df = build_features(pd.read_csv("data/clean/subscribers.csv"), pd.read_csv("data/clean/recharges.csv"))
y = df["churned"]
print("class balance:", y.sum(), "of", len(y), f"({y.mean()*100:.2f}%)", "[514 of 2400, 21.42%]")

def make_splits(df):
    """Same 60/20/20 split everywhere (seed 42)."""
    X, y = df, df["churned"]
    X_rest, X_test, y_rest, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    X_tr, X_val, y_tr, y_val = train_test_split(X_rest, y_rest, test_size=0.25, stratify=y_rest, random_state=42)
    return X_tr, X_val, X_test, y_tr, y_val, y_test

if __name__ == "__main__":
    X_tr, X_val, X_te, y_tr, y_val, y_te = make_splits(df)
    print("split sizes:", len(X_tr), len(X_val), len(X_te), "[1440 480 480]")
    print("churners:", y_tr.sum(), y_val.sum(), y_te.sum(), "[308 103 103]")

    def run(num, cat):
        pre = ColumnTransformer([
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                              ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat)])
        pipe = Pipeline([("pre", pre), ("rf", RandomForestClassifier(n_estimators=100, random_state=42))])
        pipe.fit(X_tr[num + cat], y_tr)
        p = pipe.predict(X_val[num + cat])
        return accuracy_score(y_val, p), f1_score(y_val, p)

    a, f = run(NUMERIC, CATEGORICAL)
    print(f"WITHOUT leakage cols: accuracy {a:.3f}, F1 {f:.3f}  [~0.82, ~0.51]")
    a, f = run(NUMERIC + ["next_cycle_recharge_inr"], CATEGORICAL + ["closure_request_logged"])
    print(f"WITH leakage cols:    accuracy {a:.3f}, F1 {f:.3f}  [0.983, 0.961]")
