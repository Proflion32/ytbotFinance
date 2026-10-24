"""Thin client for Groq's OpenAI-compatible chat API, returning parsed JSON.

Notes from Groq's docs (Oct 2026):
- max_completion_tokens defaults to 1024, which a reasoning model can exhaust before
  finishing the JSON, so it is set explicitly here.
- Free plan for gpt-oss-120b: 8K tokens/minute, counted as prompt + max_completion_tokens,
  so the budget below keeps one request under that.
- reasoning_format is invalid for gpt-oss; Qwen needs reasoning_format hidden/parsed in JSON mode.
"""
import functools
import json
import re
import time

import requests

from . import config

BASE = "https://api.groq.com/openai/v1"


def _headers():
    return {"Authorization": f"Bearer {config.GROQ_API_KEY}"}


@functools.lru_cache(maxsize=1)
def available_models() -> frozenset:
    try:
        r = requests.get(f"{BASE}/models", headers=_headers(), timeout=30)
        r.raise_for_status()
        return frozenset(m["id"] for m in r.json().get("data", []))
    except Exception as e:
        print(f"[llm] couldn't list models ({e}); trying configured ones blindly")
        return frozenset()


def _model_chain() -> list[str]:
    wanted = [config.GROQ_MODEL, config.GROQ_FALLBACK_MODEL, "openai/gpt-oss-20b"]
    have = available_models()
    chain = [m for m in dict.fromkeys(wanted) if not have or m in have]
    if not chain:
        raise RuntimeError(f"none of {wanted} are available on Groq any more; set GROQ_MODEL")
    if have and config.GROQ_MODEL not in have:
        print(f"[llm] WARNING: {config.GROQ_MODEL} is no longer on Groq; using {chain[0]}")
    return chain


def _extract_json(text: str) -> dict:
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, flags=re.S)
        if not m:
            raise
        return json.loads(m.group(0))


def _body(model: str, system: str, user: str, temperature: float, effort: str) -> dict:
    body = {
        "model": model, "temperature": temperature, "max_completion_tokens": 4000,
        "response_format": {"type": "json_object"},
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
    }
    if model.startswith("openai/gpt-oss"):
        body.update(reasoning_effort=effort, include_reasoning=False)
    elif model.startswith("qwen/"):
        body.update(reasoning_format="hidden")
    return body


def chat_json(system: str, user: str, temperature: float = 0.8, attempts: int = 5,
              effort: str = "medium") -> dict:
    if not config.GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is not set")
    chain = _model_chain()
    last_err, k = None, 0
    for attempt in range(attempts):
        model = chain[min(k, len(chain) - 1)]
        try:
            r = requests.post(f"{BASE}/chat/completions", headers=_headers(), timeout=180,
                              json=_body(model, system, user, temperature, effort))
            if r.status_code == 429:  # rate limit: wait as told, don't burn a model switch
                wait = float(r.headers.get("retry-after", 20))
                print(f"[llm] rate-limited, waiting {wait:.0f}s")
                time.sleep(min(wait + 1, 90))
                continue
            if r.status_code in (400, 404) and "model" in r.text.lower():
                raise RuntimeError(f"model problem: {r.text[:200]}")
            r.raise_for_status()
            choice = r.json()["choices"][0]
            if choice.get("finish_reason") == "length":
                effort = "low"  # spent the budget thinking; think less next time
                raise RuntimeError("output cut off at token limit")
            return _extract_json(choice["message"]["content"])
        except Exception as e:
            last_err = e
            print(f"[llm] attempt {attempt + 1} with {model} failed: {e}")
            if "model problem" in str(e) or attempt >= 1:
                k += 1  # move down the fallback chain
            time.sleep(3)
    raise RuntimeError(f"LLM failed after {attempts} attempts: {last_err}")
