import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from features import NUMERIC, CATEGORICAL, FEATURES
from part_b_split import df, make_splits

def make_preprocessor():
    """The single ColumnTransformer used by every model."""
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUMERIC),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL)])

if __name__ == "__main__":
    X_tr, X_val, X_te, y_tr, y_val, y_te = make_splits(df)
    pre = make_preprocessor().fit(X_tr[FEATURES])
    out = pre.transform(X_tr[FEATURES])
    out = out.toarray() if hasattr(out, "toarray") else out
    print("output columns:", out.shape[1], "[31]")
    num_pipe = pre.named_transformers_["num"]
    age_med = num_pipe.named_steps["imp"].statistics_[NUMERIC.index("age")]
    print("learned median age:", age_med, "[38.0]")
    ten_mean = num_pipe.named_steps["sc"].mean_[NUMERIC.index("tenure_months")]
    print(f"scaler mean tenure: {ten_mean:.2f} vs full-data mean {df['tenure_months'].mean():.2f}  [22.65 vs 22.46]")
    print("missing values after transform:", int(np.isnan(out).sum()), "[0]")
