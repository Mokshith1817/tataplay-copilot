import joblib
import numpy as np
import pandas as pd
from features import FEATURES
from part_b_split import df, make_splits

X_tr, X_val, X_te, y_tr, y_val, y_te = make_splits(df)
models = joblib.load("outputs/tuned_models.joblib")
chosen = joblib.load("outputs/chosen.joblib")
model, thr = models[chosen["name"]], chosen["threshold"]

# (a) explanations
rf, lr = models["rf"], models["lr"]
names = rf.named_steps["pre"].get_feature_names_out()
imp = pd.Series(rf.named_steps["model"].feature_importances_, index=names).sort_values(ascending=False)
print("Top 5 RF importances  [support_calls_90d ~0.20, recency_days ~0.09, tenure_months ~0.08]")
print(imp.head(5).round(3).to_string())
coef = pd.Series(lr.named_steps["model"].coef_[0], index=lr.named_steps["pre"].get_feature_names_out())
print("\nLR coefficients  [support_calls_90d ~+1.07, tenure_months ~-0.51, n_failed_6m ~+0.21]")
for f in ["num__support_calls_90d", "num__tenure_months", "num__n_failed_6m", "num__recency_days", "num__hours_watched_per_week"]:
    print(f"{f}: {coef[f]:+.3f}")

# (b) persist, reload, compare
joblib.dump(model, "outputs/churn_model.joblib")
reloaded = joblib.load("outputs/churn_model.joblib")
p1 = model.predict_proba(X_te[FEATURES])[:, 1]
p2 = reloaded.predict_proba(X_te[FEATURES])[:, 1]
print("\nreloaded model identical predictions:", np.array_equal(p1, p2), "| labels equal:",
      np.array_equal((p1 >= thr).astype(int), (p2 >= thr).astype(int)))

# (c) test scores
out = pd.DataFrame({"subscriber_id": X_te["subscriber_id"].values, "churn_probability": p1, "churned": y_te.values})
out.to_csv("outputs/test_scores.csv", index=False)
print("test_scores.csv rows:", len(out), "[480]; columns:", list(out.columns))
