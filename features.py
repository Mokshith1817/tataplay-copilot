"""Shared feature building for Part B (training) and Part D (copilot)."""
import numpy as np
import pandas as pd

SNAP = pd.Timestamp("2026-03-31")
NUMERIC = ["tenure_months", "age", "add_on_count", "monthly_recharge_inr",
           "hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week",
           "channels_watched", "support_calls_90d",
           "n_success_6m", "n_failed_6m", "recency_days"]
CATEGORICAL = ["city", "plan_id", "payment_mode", "auto_renew"]
FEATURES = NUMERIC + CATEGORICAL


def recharge_features(rech):
    """Return one row per subscriber that has recharges: n_success_6m, n_failed_6m, recency_days (as of 2026-03-31)."""
    rech = rech.copy()
    rech["recharge_date"] = pd.to_datetime(rech["recharge_date"])
    ok = rech[rech["status"] == "success"]
    out = pd.DataFrame({
        "n_success_6m": ok.groupby("subscriber_id").size(),
        "n_failed_6m": rech[rech["status"] == "failed"].groupby("subscriber_id").size(),
        "recency_days": (SNAP - ok.groupby("subscriber_id")["recharge_date"].max()).dt.days,
    })
    return out


def build_features(subs, rech):
    """Join the recharge features onto subscribers. No recharge rows -> counts 0; no success -> recency_days missing."""
    feats = recharge_features(rech)
    df = subs.merge(feats, left_on="subscriber_id", right_index=True, how="left")
    df[["n_success_6m", "n_failed_6m"]] = df[["n_success_6m", "n_failed_6m"]].fillna(0).astype(int)
    return df
