import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

subs = pd.read_csv("data/clean/subscribers.csv")

# (a) collinearity
V = ["hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week", "channels_watched"]
corr = subs[V].corr()
print("(a) correlation matrix:\n", corr.round(3).to_string())
print("pairs with |r| > 0.9:")
for i in range(len(V)):
    for j in range(i + 1, len(V)):
        if abs(corr.iloc[i, j]) > 0.9:
            print(f"  {V[i]} - {V[j]}: {corr.iloc[i, j]:.3f}")
print("[hours-HD 0.979, hours-sports 0.947, hours-channels 0.938, HD-sports 0.927, HD-channels 0.921]")

# (b) spend model, non-churners only
F = ["monthly_recharge_inr", "tenure_months", "hours_watched_per_week", "hd_hours_per_week",
     "sports_hours_per_week", "channels_watched", "support_calls_90d"]
stay = subs[subs["churned"] == 0]
X_train, X_test, y_train, y_test = train_test_split(
    stay[F], stay["next_cycle_recharge_inr"], test_size=0.2, random_state=42)
print("\n(b) train/test rows:", len(X_train), len(X_test), "[1508, 378]")

ALPHAS = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]


def make(model):
    """StandardScaler then the model."""
    return Pipeline([("sc", StandardScaler()), ("m", model)])


fits = {"linear": make(LinearRegression()).fit(X_train, y_train)}
cvr2, best_alpha = {}, {}
cvr2["linear"] = cross_val_score(make(LinearRegression()), X_train, y_train, cv=5, scoring="r2").mean()
for name, mdl in [("ridge", Ridge()), ("lasso", Lasso(max_iter=10000))]:
    gs = GridSearchCV(make(mdl), {"m__alpha": ALPHAS}, cv=5, scoring="r2").fit(X_train, y_train)
    fits[name], cvr2[name], best_alpha[name] = gs.best_estimator_, gs.best_score_, gs.best_params_["m__alpha"]

print("model   best_alpha  CV_R2   test_R2  MAE    RMSE")
for name, p in fits.items():
    pred = p.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, pred))
    print(f"{name:7s} {str(best_alpha.get(name, '-')):10s}  {cvr2[name]:.4f}  {r2_score(y_test, pred):.4f}  "
          f"{mean_absolute_error(y_test, pred):5.1f}  {rmse:5.1f}")
print("[test R2 ~0.993 all three, MAE ~20, RMSE ~25; Ridge alpha 0.01, Lasso alpha 0.1]")

# (c) Lasso zeros
coef = pd.Series(fits["lasso"].named_steps["m"].coef_, index=F)
print("\n(c) Lasso coefficients:\n", coef.round(3).to_string())
print("exactly zero:", list(coef[coef == 0].index), "[tenure_months, hours_watched_per_week, channels_watched]")

# (d) stability, population std (ddof=0)
lin_c, rid_c = [], []
hi = F.index("hours_watched_per_week")
for k in range(5):
    sub = X_train.sample(frac=0.8, random_state=k)
    ys = y_train.loc[sub.index]
    lin_c.append(make(LinearRegression()).fit(sub, ys).named_steps["m"].coef_[hi])
    rid_c.append(make(Ridge(alpha=30)).fit(sub, ys).named_steps["m"].coef_[hi])
print(f"\n(d) std of hours coefficient over 5 subsamples (ddof=0): linear {np.std(lin_c):.2f}, "
      f"ridge {np.std(rid_c):.2f}  [~1.95 vs ~0.90]")

joblib.dump(fits["ridge"], "outputs/ridge_spend.joblib")