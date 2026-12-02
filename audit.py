import pandas as pd

subs = pd.read_csv("data/raw/subscribers.csv")
rech = pd.read_csv("data/raw/recharges.csv")

for name, df in [("SUBSCRIBERS", subs), ("RECHARGES", rech)]:
    print(f"\n===== {name} =====")
    print("shape:", df.shape)
    print("\ndata types:\n", df.dtypes)
    miss = pd.DataFrame({"missing": df.isna().sum(),
                         "missing_pct": (df.isna().mean() * 100).round(2)})
    print("\nmissing values:\n", miss)

print("\n===== SUBSCRIBERS checks (reference in brackets) =====")
print("rows:", len(subs), "[2415]")
print("exact duplicate rows:", subs.duplicated().sum(), "[15]")
print("distinct subscriber_id:", subs["subscriber_id"].nunique(), "[2400]")
print("blank age:", subs["age"].isna().sum(), "[99]")
print("age outside 10-100:", ((subs["age"] < 10) | (subs["age"] > 100)).sum(), "[6]")
print("blank payment_mode:", subs["payment_mode"].isna().sum(), "[116]")
print("distinct raw city spellings:", subs["city"].nunique(), "[22]")
print("distinct raw auto_renew spellings:", subs["auto_renew"].nunique(), "[6]")
print("blank next_cycle_recharge_inr:", subs["next_cycle_recharge_inr"].isna().sum(), "[516]")

print("\n===== RECHARGES checks (reference in brackets) =====")
print("rows:", len(rech), "[13055]")
print("exact duplicate rows:", rech.duplicated().sum(), "[60]")
print("distinct recharge_id:", rech["recharge_id"].nunique(), "[12995]")
num = pd.to_numeric(rech["amount_inr"], errors="coerce")
print("amount_inr not plain numbers:", (num.isna() & rech["amount_inr"].notna()).sum(), "[366]")
print("distinct raw status spellings:", rech["status"].nunique(), "[6]")
print("subscriber_id not in subscribers:", (~rech["subscriber_id"].isin(subs["subscriber_id"])).sum(), "[10]")
