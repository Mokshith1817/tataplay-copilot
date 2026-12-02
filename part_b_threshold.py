import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score
from features import FEATURES
from part_b_split import df, make_splits

X_tr, X_val, X_te, y_tr, y_val, y_te = make_splits(df)
models = joblib.load("outputs/tuned_models.joblib")
THRESHOLDS = np.round(np.arange(0.10, 0.9001, 0.05), 2)

def cost(y, pred):
    """1200 per missed churner + 300 per needless offer."""
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return 1200 * fn + 300 * fp

# ---- Step 1: validation only
best = {}
for name, m in models.items():
    prob = m.predict_proba(X_val[FEATURES])[:, 1]
    costs = {t: cost(y_val, (prob >= t).astype(int)) for t in THRESHOLDS}
    t_best = min(costs, key=costs.get)
    best[name] = (t_best, costs[t_best])
    print(f"{name}: best threshold {t_best:.2f}, validation cost INR {costs[t_best]:,}")
print("[reference: rf 0.30 / 51,900; lr 0.20 / 56,400]")

chosen = min(best, key=lambda k: best[k][1])
print("\nchosen by VALIDATION cost:", chosen)

# ---- Step 2: test set, only now
print("\nTEST SET (used once)")
print(f"no action: INR {1200 * y_te.sum():,}  [123,600]   offer everybody: INR {300 * (len(y_te) - y_te.sum()):,}  [113,100]")
for name, m in models.items():
    t = best[name][0]
    pred = (m.predict_proba(X_te[FEATURES])[:, 1] >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
    print(f"{name} @ {t:.2f}: TN {tn} FP {fp} FN {fn} TP {tp} | prec {precision_score(y_te, pred):.3f} "
          f"rec {recall_score(y_te, pred):.3f} F1 {f1_score(y_te, pred):.3f} | cost INR {cost(y_te, pred):,}"
          + ("  <- chosen" if name == chosen else ""))
print("[rf: 311/66/29/74, 0.529/0.718/0.609, 54,600; lr: 275/102/17/86, 0.457/0.835/0.591, 51,000]")
print("bars for chosen model: cost <= 74,160, recall >= 0.55, F1 >= 0.50")
joblib.dump({"name": chosen, "threshold": best[chosen][0]}, "outputs/chosen.joblib")
