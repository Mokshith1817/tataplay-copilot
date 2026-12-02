import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from part_b_models import pipe, X_tr, y_tr

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

def tune(model, grid):
    """Grid search with F1 scoring on training rows only."""
    gs = GridSearchCV(pipe(model), grid, scoring="f1", cv=cv)
    gs.fit(X_tr, y_tr)
    i = gs.best_index_
    print("  combinations:", len(gs.cv_results_["params"]), "| fits:", len(gs.cv_results_["params"]) * 5)
    print("  best params:", gs.best_params_)
    print(f"  best CV F1: {gs.best_score_:.3f} (std {gs.cv_results_['std_test_score'][i]:.3f})")
    return gs

if __name__ == "__main__":
    print("Logistic regression  [best C=100, F1 0.507, std 0.035]")
    lr_gs = tune(LogisticRegression(max_iter=1000), {"model__C": [0.01, 0.1, 1, 10, 100]})
    print("  mean F1 per C:", dict(zip([0.01, 0.1, 1, 10, 100], lr_gs.cv_results_["mean_test_score"].round(3))))

    print("Random forest  [best depth 8, max_features 5, n_est 100, F1 0.434, std 0.060]")
    rf_gs = tune(RandomForestClassifier(random_state=42),
                 {"model__n_estimators": [50, 100, 150], "model__max_depth": [3, 4, 5, 6, 8],
                  "model__max_features": [3, 4, 5]})

    joblib.dump({"lr": lr_gs.best_estimator_, "rf": rf_gs.best_estimator_}, "outputs/tuned_models.joblib")
    print("saved outputs/tuned_models.joblib")
