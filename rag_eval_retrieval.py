import re

import pandas as pd

import mock_llm
from rag import build_collection, retrieve, load_policies

ev = pd.read_csv("data/raw/policy_eval.csv").fillna("")
col, _ = build_collection()
ans = ev[ev["expected_file"] != ""]
una = ev[ev["expected_file"] == ""]


def words(text):
    """Lower-case words of a text minus the mock's stop words."""
    return set(re.findall(r"[a-z]+", text.lower())) - mock_llm.STOP


def keyword_file(question):
    """Keyword baseline: the policy file sharing most words with the question (ties go to the alphabetically first file)."""
    qw = words(question)
    scores = {f: len(qw & words(t)) for f, t in load_policies().items()}   # files already sorted
    return max(scores, key=lambda f: (scores[f], -sorted(scores).index(f)))


top3 = top1 = kw = 0
for _, r in ans.iterrows():
    hits = retrieve(col, r["question"], k=3)
    top3 += r["expected_file"] in [h["source"] for h in hits]
    top1 += hits[0]["source"] == r["expected_file"]
    kw += keyword_file(r["question"]) == r["expected_file"]

sims_a = [retrieve(col, q, k=1)[0]["similarity"] for q in ans["question"]]
sims_u = [retrieve(col, q, k=1)[0]["similarity"] for q in una["question"]]

print(f"top-3 file hits: {top3}/12  [12]   top-1 file hits: {top1}/12  [12]")
print(f"answerable top-1 similarity: {min(sims_a):.3f} to {max(sims_a):.3f}, mean {sum(sims_a)/12:.3f}  [0.334 to 0.637, mean ~0.51]")
print("unanswerable top-1 similarities:", [round(s, 3) for s in sims_u], " [0.069, -0.047, 0.295, 0.304]")
print(f"keyword baseline top-1: {kw}/12  [9 (+-1)]")
for q, s in zip(una["question"], sims_u):
    print(f"  {s:.3f}  {q}")