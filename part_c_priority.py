import joblib
import pandas as pd

subs = pd.read_csv("data/clean/subscribers.csv")
seg = pd.read_csv("outputs/segments.csv")
scores = pd.read_csv("outputs/test_scores.csv")
ridge = joblib.load("outputs/ridge_spend.joblib")

F = ["monthly_recharge_inr", "tenure_months", "hours_watched_per_week", "hd_hours_per_week",
     "sports_hours_per_week", "channels_watched", "support_calls_90d"]
d = scores.merge(subs[["subscriber_id"] + F], on="subscriber_id").merge(
    seg[["subscriber_id", "segment_name"]], on="subscriber_id")
d["predicted_next_recharge_inr"] = ridge.predict(d[F])
d["revenue_at_risk_inr"] = d["churn_probability"] * d["predicted_next_recharge_inr"]
top = d.sort_values("revenue_at_risk_inr", ascending=False).head(15)
top = top[["subscriber_id", "churn_probability", "predicted_next_recharge_inr",
           "revenue_at_risk_inr", "segment_name", "churned"]]
top.to_csv("outputs/retention_priority.csv", index=False)
print(top.round(3).to_string(index=False))
print("rows:", len(d), "[480]")
print("sum of revenue at risk (top 15):", round(top["revenue_at_risk_inr"].sum(), 2))
print("actually churned:", int(top["churned"].sum()), "of 15  [reference 12; must be at least 9]")
