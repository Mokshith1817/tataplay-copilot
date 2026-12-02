import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from features import FEATURES
from part_b_split import df, make_splits
from part_b_preprocess import make_preprocessor

X_tr, X_val, X_te, y_tr, y_val, y_te = make_splits(df)
X_tr, X_val = X_tr[FEATURES], X_val[FEATURES]

def pipe(model):
    """Preprocessor + model, so imputing/scaling is learned on training rows only."""
    return Pipeline([("pre", make_preprocessor()), ("model", model)])

if __name__ == "__main__":
    base = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
    p = base.predict(X_val)
    print(f"majority baseline: acc {accuracy_score(y_val, p):.3f}, F1 {f1_score(y_val, p, zero_division=0):.3f}  [0.785, 0]")

    lr = pipe(LogisticRegression(max_iter=1000)).fit(X_tr, y_tr)
    p = lr.predict(X_val)
    print(f"logistic: acc {accuracy_score(y_val, p):.3f}, prec {precision_score(y_val, p):.3f}, "
          f"rec {recall_score(y_val, p):.3f}, F1 {f1_score(y_val, p):.3f}  [0.833 / 0.646 / 0.495 / 0.560]")

    for name, m in [("decision tree", DecisionTreeClassifier(random_state=42)),
                    ("random forest", RandomForestClassifier(n_estimators=100, random_state=42))]:
        fit = pipe(m).fit(X_tr, y_tr)
        print(f"{name}: train acc {accuracy_score(y_tr, fit.predict(X_tr)):.3f}, "
              f"val F1 {f1_score(y_val, fit.predict(X_val)):.3f}  [train 1.000; val F1 ~0.46 tree, ~0.51 forest]")

    print("\ndepth sweep (decision tree):")
    print("depth  train_acc  val_F1")
    for d in range(1, 11):
        fit = pipe(DecisionTreeClassifier(max_depth=d, random_state=42)).fit(X_tr, y_tr)
        print(f"{d:5d}  {accuracy_score(y_tr, fit.predict(X_tr)):9.3f}  {f1_score(y_val, fit.predict(X_val)):6.3f}")
    print("[train 0.815 at depth 1 rising to 0.957 at depth 10; val F1 best ~0.545 at depth 6, ~0.44 at depth 10]")
