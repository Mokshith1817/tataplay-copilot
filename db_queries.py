import sqlite3
import pandas as pd

subs = pd.read_csv("data/clean/subscribers.csv")
rech = pd.read_csv("data/clean/recharges.csv")
plans = pd.read_csv("data/clean/plans.csv")

con = sqlite3.connect("data/tataplay.db")
subs.to_sql("subscribers", con, if_exists="replace", index=False)
rech.to_sql("recharges", con, if_exists="replace", index=False)
plans.to_sql("plans", con, if_exists="replace", index=False)

text = open("sql/queries.sql").read()
parts = text.split("-- Q")[1:]
q = {p[0]: p[1:].strip() for p in parts}

q1 = pd.read_sql_query(q["1"], con)
print("Q1 revenue by plan\n", q1.to_string(index=False))
chk = rech.merge(subs, on="subscriber_id").merge(plans, on="plan_id")
chk = chk[chk["status"] == "success"].groupby("plan_name")["amount_inr"].agg(["sum", "mean"])
print("pandas check, Premium:", chk.loc["Premium"].round(2).tolist(), "\n")

q2 = pd.read_sql_query(q["2"], con)
print("Q2 never recharged:", len(q2), "[76]; tenure 0:", (q2["tenure_months"] == 0).sum(), "[68]\n")

q3 = pd.read_sql_query(q["3"], con)
print("Q3 rank-1 count per city:\n", q3[q3["rnk"] == 1].groupby("city").size().to_string())
print("[Bengaluru 10, Chennai 10, Delhi 5, Hyderabad 5, Kolkata 2, Mumbai 6, Pune 4]")
print("row_num=1 per city:", q3[q3["row_num"] == 1].groupby("city").size().tolist())
print("Kolkata first four:\n", q3[q3["city"] == "Kolkata"].head(4).to_string(index=False), "\n")

q4 = pd.read_sql_query(q["4"], con)
print("Q4 TP00010:\n", q4.to_string(index=False))
print("rows:", len(q4), "[5]; ends at:", q4["running_total"].iloc[-1], "[2490]")
con.close()
