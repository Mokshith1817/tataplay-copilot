import glob
import json
import os
import sqlite3
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, ValidationError

import mock_llm
from features import build_features, FEATURES
from llm_client import call_llm
from rag import build_collection, retrieve

POLICY_FILES = {os.path.basename(p) for p in glob.glob("data/policies/*.txt")}
MODEL = joblib.load("outputs/churn_model.joblib")
SEGMENTS = pd.read_csv("outputs/segments.csv").set_index("subscriber_id")["segment_name"]
COL, _ = build_collection()

SYSTEM = ("RETENTION BRIEF. Reply with one JSON object only, with keys subscriber_id, risk_band, "
          "recommended_action, policy_source. Use only the policy context.")


class RetentionBrief(BaseModel):
    """Validated retention brief for one subscriber."""
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


def risk_band(p):
    """High at 0.40 or more, Medium at 0.20 or more, otherwise Low."""
    return "High" if p >= 0.40 else ("Medium" if p >= 0.20 else "Low")


def load_row(con, sid):
    """Read one subscriber and their recharge counts from SQLite with SQL, then build the Part B feature row."""
    subs = pd.read_sql_query("SELECT * FROM subscribers WHERE subscriber_id = ?", con, params=(sid,))
    rech = pd.read_sql_query("SELECT * FROM recharges WHERE subscriber_id = ?", con, params=(sid,))
    row = build_features(subs, rech)
    return row.replace({None: np.nan})


def parse_brief(reply):
    """Parse a JSON reply into a RetentionBrief (raises ValueError or ValidationError on bad replies)."""
    return RetentionBrief(**json.loads(reply))


def build_brief(sid, con, file_prob):
    """Build and validate the retention brief for one subscriber."""
    row = load_row(con, sid)
    tenure = int(row["tenure_months"].iloc[0])
    failed = int(row["n_failed_6m"].iloc[0])
    rescored = float(MODEL.predict_proba(row[FEATURES])[0, 1])
    assert abs(rescored - file_prob) < 5e-5, f"{sid}: re-score {rescored:.4f} != file {file_prob:.4f}"
    band = risk_band(file_prob)
    seg = SEGMENTS[sid]
    q = f"retention offer for a {band} risk subscriber with {tenure} months tenure and {failed} failed recharges"
    hits = retrieve(COL, q, k=3)
    ctx = "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)
    user = (f"FACTS:\nsubscriber_id: {sid}\nrisk_band: {band}\ntenure_months: {tenure}\n"
            f"failed_recharges_6m: {failed}\nsegment: {seg}\n\nPOLICY CONTEXT:\n{ctx}")
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    facts = {"subscriber_id": sid, "risk_band": band, "tenure_months": tenure,
             "failed_recharges_6m": failed, "segment": seg, "churn_probability": file_prob}
    for attempt in range(3):
        reply = call_llm(msgs)
        try:
            brief = parse_brief(reply)
            assert brief.subscriber_id == sid and brief.risk_band == band, "id or band mismatch"
            assert brief.policy_source in POLICY_FILES, "policy_source is not a real file"
            return {"status": "valid", "attempts": attempt + 1, "facts": facts, "brief": brief.model_dump()}
        except (ValueError, ValidationError, AssertionError) as e:
            msgs = msgs + [{"role": "assistant", "content": reply},
                           {"role": "user", "content": f"VALIDATION ERROR: {e}"}]
    return {"status": "manual_review", "attempts": 3, "facts": facts, "brief": None}


if __name__ == "__main__":
    pri = pd.read_csv("outputs/retention_priority.csv")
    con = sqlite3.connect("data/tataplay.db")
    mock_llm.reset()
    out = [build_brief(r.subscriber_id, con, r.churn_probability) for r in pri.itertuples()]
    with open("outputs/retention_briefs.jsonl", "w") as f:
        for o in out:
            f.write(json.dumps(o) + "\n")
    ok = [o for o in out if o["status"] == "valid"]
    print("valid briefs:", len(ok), "of", len(out), "[15 with the reference model]")
    bands = pd.Series([o["facts"]["risk_band"] for o in ok]).value_counts().to_dict()
    print("per risk band:", bands, "[reference 13 High, 2 Medium]")
    print("per action:", pd.Series([o["brief"]["recommended_action"] for o in ok]).value_counts().to_dict())
    print("\nrule check (High: >=3 failed -> setup call; else tenure>=12 -> 15% discount; else free add-on; Medium/Low -> none)")
    for o in ok:
        f, a = o["facts"], o["brief"]["recommended_action"]
        if f["risk_band"] != "High":
            want = "No retention offer applies"
        elif f["failed_recharges_6m"] >= 3:
            want = "auto-renew setup call"
        elif f["tenure_months"] >= 12:
            want = "loyalty discount of 15 percent"
        else:
            want = "free add-on pack"
        print(f"  {f['subscriber_id']} {f['risk_band']:6s} tenure {f['tenure_months']:2d} failed {f['failed_recharges_6m']} "
              f"-> {'OK' if want in a else 'MISMATCH'}: {a}  | source {o['brief']['policy_source']}")