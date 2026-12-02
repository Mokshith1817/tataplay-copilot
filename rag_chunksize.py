import pandas as pd

from rag import build_collection, retrieve
from rag_answer import evaluate, norm

ev = pd.read_csv("data/raw/policy_eval.csv").fillna("")
ans = ev[ev["expected_file"] != ""]

for size, overlap, ref in [(400, 60, "13 chunks, 12/12, 12/12"), (200, 30, "25 chunks, 11/12, 8/12")]:
    col, per_file = build_collection(size, overlap)
    n_chunks = sum(per_file.values())
    in_top3 = 0
    for _, r in ans.iterrows():
        text = norm(" ".join(h["text"] for h in retrieve(col, r["question"], k=3)))
        in_top3 += norm(r["expected_fact"]) in text
    df = evaluate(size, overlap)
    a = df[df["expected_file"] != ""]
    ok = sum(norm(f) in g for f, g in zip(a["expected_fact"], a["grounded_answer"]))
    print(f"size {size}/overlap {overlap}: chunks {n_chunks}, fact in top-3 chunks {in_top3}/12, "
          f"grounded answers with fact {ok}/12   [{ref}]")