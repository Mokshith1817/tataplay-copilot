import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

subs = pd.read_csv("data/clean/subscribers.csv")
COLS = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
scaler = StandardScaler().fit(subs[COLS])
X = scaler.transform(subs[COLS])

REF = {2: (3728.2, 0.420), 3: (2813.0, 0.346), 4: (2193.9, 0.340), 5: (1781.1, 0.343),
       6: (1502.5, 0.344), 7: (1292.8, 0.364), 8: (1191.4, 0.336)}

if __name__ == "__main__":
    print("K  inertia   silhouette   [reference inertia / silhouette]")
    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
        sil = silhouette_score(X, km.labels_)
        print(f"{k}  {km.inertia_:8.1f}  {sil:.3f}        [{REF[k][0]} / {REF[k][1]}]")
