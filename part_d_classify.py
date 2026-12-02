import pandas as pd
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
import mock_llm
import llm_client
from llm_client import call_llm

LABELS = ["billing", "signal", "plan_change", "cancellation"]
ROLE = {"system": "system", "human": "user", "ai": "assistant"}

tickets = pd.read_csv("data/raw/tickets.csv")
tickets = tickets[tickets["text"].str.strip() != "..."].reset_index(drop=True)
shots = pd.read_csv("data/raw/few_shot_examples.csv")

WEAK = "TICKET CLASSIFIER. Classify the ticket."
STRONG = ("TICKET CLASSIFIER. You are a support-desk assistant for a TV subscription company. "
          "Classify the customer ticket into exactly one of these labels: billing, signal, plan_change, cancellation. "
          "Respond with only the label. Do not create new labels.")
FEWSHOT = STRONG + "\n\nExamples:\n" + "\n".join(
    f"Ticket: {t}\nLabel: {l}" for t, l in zip(shots["text"], shots["label"]))


def llm_step(prompt_value):
    """Turn the LangChain prompt value into API messages, call the client, return the text."""
    msgs = [{"role": ROLE[m.type], "content": m.content} for m in prompt_value.to_messages()]
    return call_llm(msgs)


def run(system_prompt):
    """Classify all readable tickets with one system prompt; return predictions and recovered rate limits."""
    prompt = ChatPromptTemplate.from_messages([("system", "{system}"), ("human", "{ticket}")])
    chain = prompt | RunnableLambda(llm_step) | StrOutputParser()
    mock_llm.reset()
    llm_client.stats["rate_limited"] = 0
    preds = [chain.invoke({"system": system_prompt, "ticket": t}).strip() for t in tickets["text"]]
    return preds, llm_client.stats["rate_limited"]


if __name__ == "__main__":
    results = {}
    for name, sp, ref in [("weak", WEAK, "0 valid"), ("zero_shot", STRONG, "146 valid, 123 correct"),
                          ("few_shot", FEWSHOT, "146 valid, 142 correct")]:
        preds, rl = run(sp)
        results[name] = preds
        valid = sum(p in LABELS for p in preds)
        correct = sum(p == t for p, t in zip(preds, tickets["true_category"]))
        print(f"{name}: valid {valid}/146, correct {correct} ({correct / 146:.2%}), rate limits recovered {rl}   [{ref}; 18 per run]")

    out = pd.DataFrame({"ticket_id": tickets["ticket_id"], "true_category": tickets["true_category"],
                        "zero_shot": results["zero_shot"], "few_shot": results["few_shot"]})
    out.to_csv("outputs/ticket_classification.csv", index=False)

    wrong = out[out["few_shot"] != out["true_category"]]
    print("\nfew-shot mistakes:", len(wrong), "[4]")
    for _, r in wrong.iterrows():
        text = tickets.loc[tickets["ticket_id"] == r["ticket_id"], "text"].iloc[0]
        print(f"  {r['ticket_id']} true={r['true_category']} predicted={r['few_shot']} | {text}")