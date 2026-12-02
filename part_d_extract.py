import json
from typing import Literal, Optional

import pandas as pd
from pydantic import BaseModel, Field, ValidationError
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.exceptions import OutputParserException

import mock_llm
import llm_client
from llm_client import call_llm

ROLE = {"system": "system", "human": "user", "ai": "assistant"}


class TicketRecord(BaseModel):
    """Structured record extracted from one support ticket."""
    subscriber_id: Optional[str] = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


parser = PydanticOutputParser(pydantic_object=TicketRecord)

SYSTEM = ("TICKET EXTRACTOR. Extract a record from the support ticket. Reply with one JSON object only.\n"
          "{format_instructions}")
prompt = ChatPromptTemplate.from_messages([("system", SYSTEM), ("human", "{ticket}")]).partial(
    format_instructions=parser.get_format_instructions())


def to_messages(ticket):
    """Build the API messages: system prompt plus the ticket text alone as the human message."""
    return [{"role": ROLE[m.type], "content": m.content} for m in prompt.invoke({"ticket": ticket}).to_messages()]


def extract(ticket):
    """Extract one record with up to 2 retries. Returns (status, attempts, record_or_None, first_failure_kind)."""
    msgs = to_messages(ticket)
    first_failure = None
    for attempt in range(3):
        reply = call_llm(msgs)
        try:
            rec = parser.parse(reply)
            return ("valid" if attempt == 0 else "valid_after_retry"), attempt + 1, rec, first_failure
        except OutputParserException as e:
            if attempt == 0:
                first_failure = "not_json" if "Invalid json" in str(e) else "schema"
            if attempt == 2:
                break
            msgs = msgs + [{"role": "assistant", "content": reply},
                           {"role": "user", "content": f"VALIDATION ERROR: {e}"}]
    return "manual_review", 3, None, first_failure


if __name__ == "__main__":
    print("Pydantic demonstrations")
    print("  '3' ->", TicketRecord(category="billing", urgency="3", wants_refund=False).urgency, "(converted to int)")
    for label, kwargs in [("urgency=9", dict(category="billing", urgency=9, wants_refund=False)),
                          ("category='refund'", dict(category="refund", urgency=3, wants_refund=False))]:
        try:
            TicketRecord(**kwargs)
        except ValidationError as e:
            err = e.errors()[0]
            print(f"  {label} -> ValidationError: field {err['loc'][0]}, type {err['type']}")

    tickets = pd.read_csv("data/raw/tickets.csv")
    mock_llm.reset()
    llm_client.stats["rate_limited"] = 0
    counts, fails, rows, valid_recs = {}, {}, [], []
    for _, t in tickets.iterrows():
        status, attempts, rec, ff = extract(t["text"])
        counts[status] = counts.get(status, 0) + 1
        if ff:
            fails[ff] = fails.get(ff, 0) + 1
        if rec:
            valid_recs.append(rec)
        rows.append({"ticket_id": t["ticket_id"], "status": status, "attempts": attempts,
                     "record": json.loads(rec.model_dump_json()) if rec else None})
    with open("outputs/ticket_extractions.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    print("\noutcomes:", counts, "[valid 118, valid_after_retry 28, manual_review 4]")
    print("first-attempt failures:", sum(fails.values()), fails, "[32 total: 16 not JSON, 16 schema]")
    print("rate limits recovered:", llm_client.stats["rate_limited"], "[23]")
    print("valid records:", len(valid_recs), "| wants_refund true:", sum(r.wants_refund for r in valid_recs),
          "[31] | null subscriber_id:", sum(r.subscriber_id is None for r in valid_recs), "[75]")