"""Reliable client for a chat-completion API (offline mock by default, real endpoint with LLM_MODE=live)."""
import os
import time

import mock_llm

MODEL = "openai/gpt-4o-mini"
BASE_DELAY = 0.05
MAX_RETRIES = 3
LIVE_URL = "https://openrouter.ai/api/v1/chat/completions"

# Simple counters the demonstrations read.
stats = {"rate_limited": 0, "length": 0}
last_finish_reason = None


class LLMError(Exception):
    """Raised for non-retryable failures (400, 401, 404) or when retries on 429 run out."""

    def __init__(self, status_code, message):
        super().__init__(f"HTTP {status_code}: {message}")
        self.status_code = status_code


def _send(url, headers, payload):
    """Send one request: mock_llm.post by default, requests.post when LLM_MODE=live."""
    if os.environ.get("LLM_MODE") == "live":
        import requests
        return requests.post(LIVE_URL, headers=headers, json=payload, timeout=60)
    return mock_llm.post(url, headers=headers, json=payload)


def _error_text(resp):
    """Pull a readable message out of an error response."""
    try:
        return resp.json()["error"]["message"]
    except Exception:
        return getattr(resp, "text", "unknown error")


def call_llm(messages, temperature=0.0, max_tokens=300, url=None, api_key="mock-key"):
    """Call the chat API and return the reply text.

    Retries only on 429 (max 3 retries, waiting BASE_DELAY * 2**n before retry n).
    Raises LLMError at once for 400/401/404. Records finish_reason in last_finish_reason.
    An empty api_key sends no Authorization header (used to demonstrate the 401).
    """
    global last_finish_reason
    live = os.environ.get("LLM_MODE") == "live"
    if live:
        api_key = os.environ.get("LLM_API_KEY", "")   # the real key comes only from the environment
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {"model": MODEL, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
    url = url or mock_llm.URL

    for n in range(MAX_RETRIES + 1):
        resp = _send(url, headers, payload)
        if resp.status_code == 200:
            choice = resp.json()["choices"][0]
            last_finish_reason = choice["finish_reason"]
            if last_finish_reason == "length":
                stats["length"] += 1
                print("note: reply was cut off (finish_reason = length)")
            return choice["message"]["content"]
        if resp.status_code == 429:
            if n == MAX_RETRIES:
                raise LLMError(429, "still rate limited after 3 retries")
            stats["rate_limited"] += 1
            time.sleep(BASE_DELAY * 2 ** n)
            continue
        raise LLMError(resp.status_code, _error_text(resp))   # 400, 401, 404 and anything else: no retry