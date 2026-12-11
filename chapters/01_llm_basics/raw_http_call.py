"""Call a model with nothing but the standard library, so you can see the actual JSON.

    python raw_http_call.py                  # print the requests without sending them
    python raw_http_call.py ollama qwen3:8b  # send to a local Ollama
    OPENAI_API_KEY=... python raw_http_call.py openai gpt-4o-mini
    ANTHROPIC_API_KEY=... python raw_http_call.py anthropic claude-haiku-5-5
"""

from __future__ import annotations

import json
import os
import sys
import urllib.request

MESSAGES = [
    {"role": "system", "content": "You are a concise teaching assistant."},
    {"role": "user", "content": "In one sentence, what is an AI agent?"},
]


def build(provider: str, model: str) -> tuple[str, dict, dict]:
    if provider == "ollama":
        host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        return f"{host}/api/chat", {}, {"model": model, "messages": MESSAGES, "stream": False, "options": {"temperature": 0}}
    if provider == "openai":
        base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        headers = {"Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY', '')}"}
        return f"{base}/chat/completions", headers, {"model": model, "messages": MESSAGES, "temperature": 0}
    if provider == "anthropic":
        headers = {"x-api-key": os.environ.get("ANTHROPIC_API_KEY", ""), "anthropic-version": "2023-06-01"}
        body = {"model": model, "max_tokens": 200, "system": MESSAGES[0]["content"], "messages": MESSAGES[1:]}
        return "https://api.anthropic.com/v1/messages", headers, body
    raise SystemExit(f"unknown provider {provider}")


def send(url: str, headers: dict, body: dict) -> dict:
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json", **headers})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read())


if __name__ == "__main__":
    if len(sys.argv) < 3:
        for provider, model in (("ollama", "qwen3:8b"), ("openai", "gpt-4o-mini"), ("anthropic", "claude-haiku-5-5")):
            url, headers, body = build(provider, model)
            print(f"--- {provider}: POST {url}")
            print(json.dumps(body, indent=2))
        print("\nAll three send a list of role/content messages. Pass a provider and model to send one.")
    else:
        url, headers, body = build(sys.argv[1], sys.argv[2])
        print(json.dumps(send(url, headers, body), indent=2)[:3000])
