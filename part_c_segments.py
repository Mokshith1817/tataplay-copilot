import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from part_c_kmeans import subs, scaler, X, COLS

K = 4
km = KMeans(n_clusters=K, n_init=10, random_state=42).fit(X)
subs["cluster"] = km.labels_

prof = subs.groupby("cluster").agg(size=("subscriber_id", "size"),
                                   tenure=("tenure_months", "mean"),
                                   hours=("hours_watched_per_week", "mean"),
                                   recharge=("monthly_recharge_inr", "mean"),
                                   churn=("churned", "mean")).round(2)
print(prof.to_string())
print("[K=4 reference sizes ~593/543/480/784; 784-seg tenure ~6.3, churn ~0.33; 480-seg recharge ~942, churn ~0.11]")

premium = prof["recharge"].idxmax()
atrisk = prof["churn"].idxmax()
print("\nPremium cluster:", premium, "| At-Risk cluster:", atrisk)

# Business names: edit these after reading the profile table above
names = {}
for c in prof.index:
    if c == atrisk:
        names[c] = "At-Risk"
    elif c == premium:
        names[c] = "Premium"
    else:
        names[c] = None
others = [c for c in prof.index if names[c] is None]
# lower-hours of the two remaining = Budget Regulars, higher-hours = Engaged Families
others.sort(key=lambda c: prof.loc[c, "hours"])
names[others[0]] = "Budget Regulars"
names[others[1]] = "Engaged Families"
print("segment names:", names)

# New subscriber, by hand
new = pd.DataFrame([[4, 15, 520]], columns=COLS)
z = scaler.transform(new)[0]
d = np.sqrt(((km.cluster_centers_ - z) ** 2).sum(axis=1))
print("\nnew subscriber scaled:", z.round(3))
print("distance to each centroid:", d.round(3))
nearest = int(d.argmin())
print("nearest (by hand):", nearest, names[nearest], "| kmeans.predict:", int(km.predict(z.reshape(1, -1))[0]),
      "| agree:", nearest == int(km.predict(z.reshape(1, -1))[0]))
print("[K=4: nearest is At-Risk at ~0.15, next nearest ~1.7]")

out = pd.DataFrame({"subscriber_id": subs["subscriber_id"], "segment_id": subs["cluster"],
                    "segment_name": subs["cluster"].map(names)})
out.to_csv("outputs/segments.csv", index=False)
print("\nsegments.csv rows:", len(out), "[2400]")
