"""The Groq API keys: GROQ_API_KEY, then the optional GROQ_API_KEY_2 as a backup.

When a key hits its daily limit (or is rejected) for one service, that key is skipped for that service for the rest
of the run and the next key takes over. Limits are per model, so the script writer can stay on the main key while
the voice moves to the backup. Every run starts again from the main key. Keys are never printed, only "key 1"/"key 2".
"""
from . import config

_out: set = set()   # (service, key) pairs that are done for this run


def all_keys() -> list[str]:
    return [k for k in dict.fromkeys([config.GROQ_API_KEY, config.GROQ_API_KEY_2]) if k]


def current(service: str) -> str:
    for k in all_keys():
        if (service, k) not in _out:
            return k
    raise RuntimeError(f"no Groq key left for {service}: every key hit its limit or was rejected")


def give_up(service: str, key: str, why: str) -> bool:
    """Stops using `key` for `service` this run. Returns True if another key is left to try."""
    _out.add((service, key))
    keys = all_keys()
    n = keys.index(key) + 1 if key in keys else "?"
    left = any((service, k) not in _out for k in keys)
    print(f"[groq] key {n} can't be used for {service} ({why})" + ("; switching to the backup key" if left else ""))
    return left


def reset() -> None:
    _out.clear()
