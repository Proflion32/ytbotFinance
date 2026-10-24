"""Decides what to make next and turns the LLM's plan into a validated,
fully computed scene list."""
import difflib
import json
import random
import re

from . import config, data_sources, finance, llm

SCENE_SPEC = """
Every scene also gets "tone": how the narrator should sound, one of %TONES%.
Sound like an energetic, curious human host: the hook is usually "excited", reveals of a big number "excited" or "dramatic",
explanations "cheerful" or "authoritatively", warnings about costly mistakes "serious". Vary it; don't use one tone throughout.

Scene types (pick 5-8 scenes; every scene needs "type", "tone" and "narration"; optional short "title" shown on screen, max 4 words):
- "hook": {"text": "<= 9 words shown big; wrap 1-2 key words in *asterisks* to highlight"}
- "point": {"text": "<= 12 words key takeaway; *asterisks* to highlight"}
- "equation": {"latex": "valid LaTeX math, no $ signs", "legend": [["P", "starting amount"], ...] (0-4 rows, symbols as LaTeX)}
- "growth": {"principal": number, "rate": decimal e.g. 0.07, "years": int 1-60, "monthly": number (0 if none)}
     placeholders: {final} {contributed} {earned} {multiple} (final / contributed, e.g. "3.1 times")
- "compare_growth": {"items": [{"label": "<= 3 words", "principal": n, "rate": d, "years": int, "monthly": n}, ...2-3 items]}
     placeholders: {final_1} {final_2} {final_3} {gap} (best minus worst) {ratio} (best / worst, e.g. "2.2 times")
- "loan": {"principal": number, "rate": decimal, "years": number}
     placeholders: {payment} {total_paid} {interest} {interest_share} (interest as % of everything paid)
- "rule72": {"rate": decimal}   placeholders: {years_to_double} {exact_years}
- "inflation": {"amount": number, "rate": decimal, "years": int}   placeholders: {real_value} {lost_pct}
- "fred_chart": {"series": one of %FRED%}   placeholders: {latest} {start}
- "sec_chart": {"ticker": "US ticker e.g. AAPL", "metric": one of ["revenue","net_income","operating_income","rnd"]}   placeholders: {latest} {first} {latest_year}
- "outro": {"text": "<= 8 words, e.g. 'One money idea a day. Follow.'"}
Calculator scenes also offer their inputs as placeholders: {principal} {monthly} {amount} {rate} {years}.
Placeholders work in narration, in on-screen "text", in the video title and in the description, from any scene.
"""

SYSTEM = """You write scripts for a YouTube Shorts channel that explains one finance or accounting idea in 35-50 seconds,
with clean animated charts and equations (no people, no stock footage).
Rules:
- Educational only. Never tell viewers to buy, sell or hold any specific security, and never predict prices.
- Company and macro data scenes illustrate a concept; describe them neutrally.
- NEVER write a computed result yourself, anywhere: not in narration, on-screen text, title or description.
  That includes words like "double", "triple" or "half" describing a computed result; use {ratio} or {multiple} instead.
  Use the placeholders (e.g. {final}). Inputs you chose (like "$500 a month" or "7%") may be written directly.
- Total narration 95-130 words. Plain spoken English, short sentences, no emojis, no hashtags in narration.
- Scene 1 must be a "hook" that matches the requested hook style; the last scene must be "outro".
- Every claim must be accurate and standard (as taught in a university finance/accounting course).
- Title <= 70 characters, honest (no fake urgency).
Return ONLY a JSON object with keys:
topic, title, description (2 short sentences), tags (5-10 short strings), scenes (list).
""" + SCENE_SPEC.replace("%FRED%", json.dumps(list(data_sources.FRED_SERIES))).replace(
    "%TONES%", json.dumps(config.TONES))

DISCLAIMER = "Educational content, not financial advice."
PLACEHOLDER = re.compile(r"\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}")


# ---------------- choosing what to make ----------------
def _pick(options: list[str], stats: dict, history_counts: dict) -> tuple[str, str]:
    """Explore/exploit: mostly favour what performs, sometimes try the under-tested."""
    if random.random() < config.EXPLORE_RATE or not stats:
        least = min(options, key=lambda o: (history_counts.get(o, 0), random.random()))
        return least, "explore"
    scored = []
    for o in options:
        s = stats.get(o)
        val = s["shrunk_score"] if s else 0.15  # untested options get a mild optimistic prior
        scored.append((o, val))
    weights = [pow(2.718, 2.5 * v) for _, v in scored]
    return random.choices([o for o, _ in scored], weights=weights, k=1)[0], "exploit"


def choose_brief(catalog: dict, history: list, insights: dict) -> dict:
    cat_counts, hook_counts = {}, {}
    for h in history:
        cat_counts[h.get("category")] = cat_counts.get(h.get("category"), 0) + 1
        hook_counts[h.get("hook_style")] = hook_counts.get(h.get("hook_style"), 0) + 1
    category, cmode = _pick(list(catalog["categories"]), insights.get("by_category", {}), cat_counts)
    hook, hmode = _pick(list(catalog["hook_styles"]), insights.get("by_hook_style", {}), hook_counts)
    return {"category": category, "hook_style": hook, "mode": f"category:{cmode}, hook:{hmode}"}


def _performance_notes(insights: dict) -> str:
    if not insights.get("top_videos"):
        return "No performance data yet."
    lines = ["Best performing past videos (learn from their angle and hook):"]
    for v in insights["top_videos"][:5]:
        lines.append(f"- \"{v['title']}\" (views {v['views']}, avg viewed {v.get('avg_view_pct', '?')}%)")
    lines.append("Weakest past videos (avoid their angle):")
    for v in insights.get("bottom_videos", [])[:3]:
        lines.append(f"- \"{v['title']}\" (views {v['views']}, avg viewed {v.get('avg_view_pct', '?')}%)")
    if insights.get("by_format"):
        best_fmt = max(insights["by_format"].items(), key=lambda kv: kv[1]["shrunk_score"])[0]
        lines.append(f"Visual format that retains viewers best so far: {best_fmt}.")
    return "\n".join(lines)


def _problems(plan: dict) -> list[str]:
    """Cheap structural checks so the LLM can fix its own plan before we render anything."""
    scenes = plan.get("scenes")
    if not isinstance(scenes, list) or not scenes:
        return ["'scenes' must be a non-empty list"]
    out = []
    dicts = [s for s in scenes if isinstance(s, dict)]
    if len(dicts) != len(scenes):
        out.append("every scene must be a JSON object")
    if not 4 <= len(dicts) <= 9:
        out.append(f"use 5-8 scenes (you used {len(dicts)})")
    if dicts and dicts[0].get("type") != "hook":
        out.append("scene 1 must be type 'hook'")
    words = sum(len(PLACEHOLDER.sub("x", str(s.get("narration", ""))).split()) for s in dicts)
    if not 80 <= words <= 150:
        out.append(f"total narration must be 95-130 words (you wrote {words})")
    for k in ("title", "topic"):
        if not isinstance(plan.get(k), str) or not plan.get(k).strip():
            out.append(f"'{k}' must be a non-empty string")
    return out


def make_plan(catalog: dict, history: list, insights: dict) -> dict:
    brief = choose_brief(catalog, history, insights)
    recent = [h["topic"] for h in history[-60:] if h.get("topic")]
    user = (
        f"Category: {brief['category']} - {catalog['categories'][brief['category']]}\n"
        f"Hook style: {brief['hook_style']} - {catalog['hook_styles'][brief['hook_style']]}\n\n"
        f"{_performance_notes(insights)}\n\n"
        "Topics already covered (do NOT repeat or closely rephrase):\n"
        + ("\n".join(f"- {t}" for t in recent[-40:]) or "- (none yet)")
        + "\n\nPick a fresh, specific topic in this category and write the full plan."
    )
    plan = {}
    for attempt in range(3):
        plan = llm.chat_json(SYSTEM, user, temperature=0.9)
        issues = _problems(plan)
        topic = str(plan.get("topic", ""))
        if any(difflib.SequenceMatcher(None, topic.lower(), t.lower()).ratio() > 0.8 for t in recent):
            issues.append(f"'{topic}' is too close to a past topic; choose something clearly different")
        if not issues:
            break
        print(f"[plan] attempt {attempt + 1} needs fixes: {issues}")
        user += "\n\nYour previous plan had problems. Fix them and return the full plan again:\n- " + "\n- ".join(issues)
    plan["category"] = brief["category"]
    plan["hook_style"] = brief["hook_style"]
    plan["selection_mode"] = brief["mode"]
    return plan


# ---------------- strict number parsing ----------------
def _number(v, *, percent_ok=False):
    """Parse 1000, '1,000', '$1k', '7%', '0.07'. Raises on anything unclear."""
    if isinstance(v, bool):
        raise ValueError(f"bad number {v!r}")
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip().lower().replace(",", "").replace("$", "").replace(" ", "")
    is_pct = s.endswith("%")
    s = s.rstrip("%")
    mult = 1.0
    if s and s[-1] in "kmb":
        mult = {"k": 1e3, "m": 1e6, "b": 1e9}[s[-1]]
        s = s[:-1]
    x = float(s) * mult  # ValueError if junk
    if is_pct:
        if not percent_ok:
            raise ValueError(f"unexpected percent {v!r}")
        x /= 100
    return x


def _field(s, key, lo, hi, default=None, integer=False):
    if s.get(key) in (None, ""):
        if default is None:
            raise ValueError(f"missing {key}")
        return default
    x = _number(s[key])
    if integer:
        x = round(x)
    if not lo <= x <= hi:  # out of range -> refuse rather than quietly change what the narration says
        raise ValueError(f"{key}={s[key]!r} outside {lo}..{hi}")
    return x


def _rate_field(s, key, lo, hi, default=None):
    if s.get(key) in (None, ""):
        if default is None:
            raise ValueError(f"missing {key}")
        return default
    x = _number(s[key], percent_ok=True)
    if not str(s[key]).strip().endswith("%") and x > 1:
        x /= 100  # "7" meant 7%
    if not lo <= x <= hi:
        raise ValueError(f"{key}={s[key]!r} outside {lo:.0%}..{hi:.0%}")
    return x


def _growth_params(d):
    p = {"principal": _field(d, "principal", 0, 1e9, 0), "rate": _rate_field(d, "rate", -0.2, 0.5),
         "years": _field(d, "years", 1, 60, integer=True), "monthly": _field(d, "monthly", 0, 1e6, 0)}
    if p["principal"] <= 0 and p["monthly"] <= 0:
        raise ValueError("needs a principal or a monthly amount")
    return p


def _as_point(scene: dict, why: str) -> dict:
    print(f"[plan] scene '{scene.get('type')}' -> point ({why})")
    sentences = re.split(r"(?<=[.!?])\s+", str(scene.get("narration", "")))
    narration = " ".join(x for x in sentences if not PLACEHOLDER.search(x))  # drop numbers we no longer have
    text = PLACEHOLDER.sub("", str(scene.get("title") or "")).strip() or " ".join(narration.split()[:8])
    return {"type": "point", "narration": narration, "text": text, "title": "", "tone": scene.get("tone", "")}


def enrich_scene(s: dict) -> dict:
    t = s.get("type")
    s["narration"] = str(s.get("narration") or "")
    try:
        if t == "growth":
            p = _growth_params(s)
            res = finance.growth(p["principal"], p["rate"], p["years"], p["monthly"])
            s.update(params=p, result=res, values=finance.spoken_values("growth", res, p))
        elif t == "compare_growth":
            raw = s.get("items")
            if not isinstance(raw, list) or not 2 <= len(raw) <= 3 or not all(isinstance(i, dict) for i in raw):
                raise ValueError("needs 2-3 item objects")
            items = []
            for it in raw:
                p = _growth_params(it)
                items.append({"label": str(it.get("label", ""))[:20], **p,
                              **finance.growth(p["principal"], p["rate"], p["years"], p["monthly"])})
            finals = [i["final"] for i in items]
            res = {"items": items, "gap": max(finals) - min(finals)}
            s.update(result=res, values=finance.spoken_values("compare_growth", res, {}))
        elif t == "loan":
            p = {"principal": _field(s, "principal", 100, 1e9), "rate": _rate_field(s, "rate", 0, 0.4),
                 "years": _field(s, "years", 0.5, 40)}
            res = finance.loan(p["principal"], p["rate"], p["years"])
            s.update(params=p, result=res, values=finance.spoken_values("loan", res, p))
        elif t == "rule72":
            p = {"rate": _rate_field(s, "rate", 0.005, 0.5)}
            res = finance.rule72(p["rate"])
            s.update(params=p, result=res, values=finance.spoken_values("rule72", res, p))
        elif t == "inflation":
            p = {"amount": _field(s, "amount", 1, 1e9), "rate": _rate_field(s, "rate", 0.001, 0.5),
                 "years": _field(s, "years", 1, 80, integer=True)}
            res = finance.inflation(p["amount"], p["rate"], p["years"])
            s.update(params=p, result=res, values=finance.spoken_values("inflation", res, p))
        elif t == "fred_chart":
            d = data_sources.fred(str(s.get("series", "")).upper())
            if d["unit"] == "%":
                fmt = lambda v: f"{v:.1f} percent"
            elif d["unit"] == "$":
                fmt = lambda v: finance.money(v, True)
            else:
                fmt = lambda v: f"{v:,.0f}"
            s.update(data=d, values={"latest": fmt(d["values"][-1]), "start": fmt(d["values"][0])})
        elif t == "sec_chart":
            d = data_sources.sec(str(s.get("ticker", "")), str(s.get("metric", "revenue")))
            s.update(data=d, values={"latest": finance.money(d["values"][-1], True),
                                     "first": finance.money(d["values"][0], True),
                                     "latest_year": "fiscal 20" + d["labels"][-1][2:]})
        elif t == "equation":
            latex = str(s.get("latex") or "").strip().strip("$")
            if not latex:
                raise ValueError("no latex")
            plain = latex.replace(r"\{", "").replace(r"\}", "")
            depth = 0
            for ch in plain:  # unbalanced braces compile into a silently mangled formula, so refuse them
                depth += {"{": 1, "}": -1}.get(ch, 0)
                if depth < 0:
                    break
            lefts = len(re.findall(r"\\left(?![A-Za-z])", plain))
            rights = len(re.findall(r"\\right(?![A-Za-z])", plain))
            if depth != 0 or lefts != rights:
                raise ValueError("unbalanced LaTeX")
            s["latex"] = latex
            s["legend"] = [[str(a), str(b)] for a, b in
                           (row for row in (s.get("legend") or []) if isinstance(row, list) and len(row) == 2)][:4]
        elif t in ("hook", "point", "outro"):
            s["text"] = str(s.get("text") or s.get("title") or "")[:90]
        else:
            raise ValueError(f"unknown type {t}")
    except Exception as e:
        return _as_point(s, str(e))
    return s


# ---------------- filling placeholders ----------------
def _fill(text: str, local: dict, global_: dict):
    """Returns (filled_text, missing_names)."""
    missing = []

    def sub(m):
        key = m.group(1)
        if key in local:
            return str(local[key])
        if key in global_:
            return str(global_[key])
        missing.append(key)
        return ""

    return PLACEHOLDER.sub(sub, str(text)), missing


def _fill_narration(text, local, global_):
    kept = []
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        filled, missing = _fill(sentence, local, global_)
        if missing:
            print(f"[plan] dropped sentence with unknown placeholder(s) {missing}: {sentence!r}")
            continue
        kept.append(filled)
    return re.sub(r"\s+", " ", " ".join(kept)).replace("{", "").replace("}", "").strip()


def _clean_meta(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).replace("<", "").replace(">", "")).strip()


def finalize(plan: dict) -> dict:
    raw_scenes = plan.get("scenes") if isinstance(plan.get("scenes"), list) else []
    scenes = [enrich_scene(dict(s)) for s in raw_scenes if isinstance(s, dict)]
    # every computed value, so the hook or title can reference a later scene's result
    global_vals = {}
    for s in scenes:
        for k, v in s.get("values", {}).items():
            global_vals.setdefault(k, v)

    for s in scenes:
        local = s.get("values", {})
        s["narration"] = _fill_narration(s["narration"], local, global_vals)
        for key in ("text", "title"):
            if s.get(key):
                s[key], _ = _fill(s[key], local, global_vals)
        tone = str(s.get("tone", "")).strip("[] ").lower()
        if tone not in config.TONES:
            tone = "excited" if s["type"] == "hook" else "cheerful" if s["type"] == "outro" else ""
        s["tone"] = tone
    scenes = [s for s in scenes if s["narration"]]
    if len(scenes) < 3:
        raise RuntimeError("plan has too few usable scenes")

    plan["scenes"] = scenes
    plan["uses_real_data"] = any(s["type"] in ("fred_chart", "sec_chart") for s in scenes)
    plan["scene_types"] = [s["type"] for s in scenes]
    plan["primary_format"] = next((s["type"] for s in scenes if s["type"] not in ("hook", "point", "outro")), "text")

    # title: placeholders allowed; if one can't be filled, fall back to the topic
    title, missing = _fill(plan.get("title") or plan.get("topic") or "", {}, global_vals)
    if missing or not title.strip():
        title = str(plan.get("topic") or "One money idea in 45 seconds")
    title = _clean_meta(re.sub(r"#shorts", "", title, flags=re.I))[:88].rstrip()
    plan["title"] = f"{title} #Shorts"

    desc, _ = _fill(plan.get("description") or "", {}, global_vals)
    desc = _clean_meta(desc)
    sources = sorted({s["data"]["source"] for s in scenes if s.get("data")})
    parts = [desc] + sources + [DISCLAIMER] if DISCLAIMER.lower() not in desc.lower() else [desc] + sources
    plan["description"] = "\n\n".join(p for p in parts if p)[:4800]

    tags, total = [], 0
    for t in plan.get("tags") or []:
        t = _clean_meta(str(t)).lstrip("#")[:30]
        if t and t.lower() not in (x.lower() for x in tags) and total + len(t) + 1 <= 400:
            tags.append(t)
            total += len(t) + 1
    plan["tags"] = tags[:12] or ["finance", "personal finance", "investing"]
    return plan
