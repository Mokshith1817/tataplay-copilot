import pandas as pd

import mock_llm
from llm_client import call_llm
from rag import build_collection, retrieve

THRESHOLD = 0.32
FALLBACK = "I don't have enough information to answer that."
GROUNDED = ("POLICY ASSISTANT. Answer the question using only the context below. "
            "If the context does not contain the answer, say you do not have enough information.")
UNGROUNDED = "POLICY ASSISTANT. Answer the question."


def format_context(hits):
    """Each chunk preceded by [file name] on its own line, chunks separated by blank lines."""
    return "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)


def answer(col, question, threshold=THRESHOLD):
    """Grounded answer: refuse below the threshold without calling the model; otherwise answer from 3 chunks."""
    hits = retrieve(col, question, k=3)
    if hits[0]["similarity"] < threshold:
        return FALLBACK, [], hits
    user = f"CONTEXT:\n{format_context(hits)}\nQUESTION:\n{question}"
    msgs = [{"role": "system", "content": GROUNDED}, {"role": "user", "content": user}]
    return call_llm(msgs), sorted({h["source"] for h in hits}), hits


def ungrounded(question):
    """Ungrounded answer: no retrieval, no threshold."""
    return call_llm([{"role": "system", "content": UNGROUNDED}, {"role": "user", "content": question}])


def norm(s):
    """Collapse whitespace so fragments with stray line breaks still match."""
    return " ".join(str(s).split())


def evaluate(size=400, overlap=60):
    """Run all 16 questions; return the result frame."""
    col, _ = build_collection(size, overlap)
    ev = pd.read_csv("data/raw/policy_eval.csv").fillna("")
    mock_llm.reset()
    rows = []
    for _, r in ev.iterrows():
        g, _, hits = answer(col, r["question"])
        u = ungrounded(r["question"])
        rows.append({"question": r["question"], "expected_file": r["expected_file"],
                     "top1_source": hits[0]["source"], "top1_similarity": round(hits[0]["similarity"], 4),
                     "hit_at_3": r["expected_file"] in [h["source"] for h in hits] if r["expected_file"] else "",
                     "grounded_answer": norm(g), "ungrounded_answer": norm(u),
                     "expected_fact": r["expected_fact"]})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = evaluate()
    a = df[df["expected_file"] != ""]
    u = df[df["expected_file"] == ""]
    hit = sum(norm(f) in g for f, g in zip(a["expected_fact"], a["grounded_answer"]))
    print(f"grounded answers containing expected fact: {hit}/12  [12]")
    print(f"unanswerable getting fallback: {sum(g == FALLBACK for g in u['grounded_answer'])}/4  [4]")
    print("distinct ungrounded answers:", df["ungrounded_answer"].nunique(), "[1]")
    df.drop(columns="expected_fact").to_csv("outputs/rag_eval.csv", index=False)
    print("rag_eval.csv rows:", len(df), "[16]")