import mock_llm
import llm_client
from llm_client import call_llm, LLMError

ask = [{"role": "user", "content": "Hello"}]

print("(a) errors  [401 and 404]")
mock_llm.reset()
try:
    call_llm(ask, api_key="")
except LLMError as e:
    print("  no Authorization header ->", e.status_code, "|", e)
mock_llm.reset()
try:
    call_llm(ask, url="https://example.com/wrong")
except LLMError as e:
    print("  wrong URL ->", e.status_code, "|", e)

print("(b) max_tokens=3  [finish_reason length]")
mock_llm.reset()
text = call_llm(ask, max_tokens=3)
print("  reply:", repr(text), "| finish_reason:", llm_client.last_finish_reason)

print("(c) no memory")
mock_llm.reset()
print("  alone:", call_llm([{"role": "user", "content": "What is my name?"}]), " [I do not know your name.]")
mock_llm.reset()
history = [{"role": "user", "content": "My name is Asha."},
           {"role": "assistant", "content": "Nice to meet you."},
           {"role": "user", "content": "What is my name?"}]
print("  with history:", call_llm(history), " [Your name is Asha.]")

print("(d) 30 calls with retries  [3 rate limits, 33 posts]")
mock_llm.reset()
llm_client.stats["rate_limited"] = 0
for _ in range(30):
    call_llm(ask)
print("  recovered rate limits:", llm_client.stats["rate_limited"],
      "| total calls to post:", mock_llm._state["calls"])