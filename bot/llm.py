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

from . import config, keys

BASE = "https://api.groq.com/openai/v1"


def _headers(key: str | None = None):
    return {"Authorization": f"Bearer {key or keys.current('llm')}"}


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


TPM_LIMIT = 7900   # free-plan tokens per minute, minus a margin


def completion_budget(system: str, user: str) -> int:
    """Reply tokens that keep prompt + reply under the per-minute limit (about 3.5 characters per token,
    estimated on the safe side). A long retry prompt gets a smaller budget instead of being rejected outright."""
    prompt = (len(system) + len(user)) / 3.5
    return int(max(2000, min(4000, TPM_LIMIT - prompt)))


def _body(model: str, system: str, user: str, temperature: float, effort: str) -> dict:
    body = {
        "model": model, "temperature": temperature, "max_completion_tokens": completion_budget(system, user),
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
    if not keys.all_keys():
        raise RuntimeError("GROQ_API_KEY is not set")
    chain = _model_chain()
    last_err, k = None, 0
    for attempt in range(attempts):
        model = chain[min(k, len(chain) - 1)]
        try:
            key = keys.current("llm")
            r = requests.post(f"{BASE}/chat/completions", headers=_headers(key), timeout=180,
                              json=_body(model, system, user, temperature, effort))
            if r.status_code == 429:  # rate limit: wait as told, don't burn a model switch
                wait = float(r.headers.get("retry-after", 20))
                if wait > 90 and keys.give_up("llm", key, f"daily limit, frees up in about {wait / 60:.0f} min"):
                    continue          # the backup key takes over straight away
                print(f"[llm] rate-limited, waiting {wait:.0f}s")
                time.sleep(min(wait + 1, 90))
                continue
            if r.status_code == 401 and keys.give_up("llm", key, "key rejected"):
                continue
            if r.status_code in (400, 404) and "model" in r.text.lower():
                raise RuntimeError(f"model problem: {r.text[:200]}")
            r.raise_for_status()
            choice = r.json()["choices"][0]
            if choice.get("finish_reason") == "length":
                effort = "low"  # spent the budget thinking; think less next time
                raise RuntimeError("output cut off at token limit")
            out = _extract_json(choice["message"]["content"])
            if isinstance(out, list) and len(out) == 1 and isinstance(out[0], dict):
                out = out[0]                  # an answer wrapped in a list
            if not isinstance(out, dict):     # asked for an object; ask again rather than crash the caller
                raise RuntimeError(f"reply was a JSON {type(out).__name__}, not an object")
            return out
        except Exception as e:
            last_err = e
            print(f"[llm] attempt {attempt + 1} with {model} failed: {e}")
            if "model problem" in str(e) or attempt >= 1:
                k += 1  # move down the fallback chain
            time.sleep(3)
    raise RuntimeError(f"LLM failed after {attempts} attempts: {last_err}")
