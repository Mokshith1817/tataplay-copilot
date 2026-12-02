import os
import pandas as pd

os.makedirs("data/clean", exist_ok=True)
subs = pd.read_csv("data/raw/subscribers.csv")
log = []

# Rule 1: exact duplicates
before = len(subs)
subs = subs.drop_duplicates().reset_index(drop=True)
log.append(f"duplicate rows removed: {before - len(subs)}")

# Rule 2: city
CITY_MAP = {"bangalore": "Bengaluru", "bombay": "Mumbai", "madras": "Chennai",
            "calcutta": "Kolkata", "new delhi": "Delhi", "hyd": "Hyderabad"}
def fix_city(c):
    key = c.strip().lower()
    return CITY_MAP.get(key, key.title())
new_city = subs["city"].map(fix_city)
log.append(f"city values changed: {(new_city != subs['city']).sum()}")
subs["city"] = new_city

# Rule 3: auto_renew
AR_MAP = {"yes": "Yes", "y": "Yes", "no": "No", "n": "No"}
new_ar = subs["auto_renew"].str.strip().str.lower().map(AR_MAP)
log.append(f"auto_renew values changed: {(new_ar != subs['auto_renew']).sum()}")
subs["auto_renew"] = new_ar

# Rule 4: impossible ages become missing (NOT filled)
bad_age = (subs["age"] < 10) | (subs["age"] > 100)
log.append(f"impossible ages set to missing: {bad_age.sum()}")
subs.loc[bad_age, "age"] = float("nan")

print("\n".join(log))
print("\nrows:", len(subs), "[2400]")
print(subs["city"].value_counts().to_string(), "\n[Mumbai 524, Delhi 436, Chennai 391, Bengaluru 386, Hyderabad 262, Pune 245, Kolkata 156]")
print(subs["auto_renew"].value_counts().to_string(), "\n[No 1355, Yes 1045]")
print("missing age:", subs["age"].isna().sum(), "[104]")
print("missing payment_mode:", subs["payment_mode"].isna().sum(), "[114]")
print("churned:", subs["churned"].sum(), f"({subs['churned'].mean()*100:.2f}%)", "[514, 21.42%]")

subs.to_csv("data/clean/subscribers.csv", index=False)
