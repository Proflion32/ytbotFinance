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
- "hook": {"text": "<= 9 words shown big; wrap 1-2 key words in *asterisks* to colour them"}
- "point": {"text": "<= 12 words key takeaway; *asterisks* to colour words"}
- "equation": {"latex": "valid LaTeX math, no $ signs; write words and multi-letter names with \\text{}, e.g. r_{\\text{real}}, \\text{EPS}", "legend": [["P", "starting amount"], ...] (0-4 rows, symbols as LaTeX)}
- "growth": {"principal": number, "rate": decimal e.g. 0.07, "years": int 1-60, "monthly": number (0 if none)}
     placeholders: {final} {contributed} {earned} {multiple}
- "compare_growth": {"items": [{"label": "<= 3 words", "principal": n, "rate": d, "years": int, "monthly": n}, ...2-3 items]}
     placeholders: {final_1} {final_2} {final_3} {multiple_1} {multiple_2} {multiple_3} {earned_1} {earned_2} {earned_3}
                   {gap} (best final minus worst final) {ratio} (best final / worst final)
- "real_return": {"principal": number, "nominal_rate": decimal, "inflation": decimal, "years": int}
     USE THIS for anything about inflation-adjusted / real returns. Shows the balance next to what it actually buys in
     today's money, and the exact real rate.
     placeholders: {nominal_final} {real_final} {real_rate} {nominal_rate} {inflation} {buying_power_lost}
- "loan": {"principal": number, "rate": decimal, "years": number}
     placeholders: {payment} {total_paid} {interest} {interest_share} (interest as % of everything paid)
- "present_value": {"amount": future amount, "rate": discount rate as decimal, "years": int}
     USE THIS for discounting, present value, "a dollar today vs later", and valuation basics.
     placeholders: {present_value} {amount} {rate} {years} {discount_share} (how much smaller, as %)
- "rule72": {"rate": decimal}   placeholders: {years_to_double} {exact_years}
- "inflation": {"amount": number, "rate": decimal, "years": int}   placeholders: {real_value} {lost_pct}
- "fred_chart": {"series": one of %FRED%}   placeholders: {latest} {start}
- "sec_chart": {"ticker": "US ticker e.g. AAPL", "metric": one of ["revenue","net_income","operating_income","rnd"]}   placeholders: {latest} {first} {latest_year}
- "outro": narration is ONE short sentence that sums up the takeaway. No call to action and no "text": the
     channel's standard sign-off is added automatically.
Calculator scenes also offer their inputs as placeholders: {principal} {monthly} {amount} {rate} {years}.
{multiple}, {ratio} and {multiple_N} already include the word "times" (they become e.g. "1.8 times"), so never write
"times" after them. Money placeholders already include the dollar sign.
Placeholders work in narration, in on-screen "text", in the video title and in the description, from any scene.
"""

SPOKEN_RULES = """How the narration must sound (it is read aloud by a text-to-speech voice, word for word):
- Talk like a friendly human host explaining to one person: say "you", use contractions, mix short and medium
  sentences, and link scenes naturally ("So...", "Here's the catch.", "Now watch what happens.").
- Plain text only. No asterisks, underscores, markdown, emojis, hashtags, brackets or symbols the voice can't say.
  Never end a sentence with a colon.
- Whatever appears on screen must also be said. Say symbols in words: "isn't the same as" for the not-equal sign,
  "about" for approximately, "divided by", "to the power of".
- For an equation scene, READ THE FORMULA OUT LOUD in plain words, then say in one sentence what it means.
  Example: "Your real return is one plus the interest rate, divided by one plus inflation, minus one. In other
  words, inflation shrinks what your gains can buy." Never just say "here's the formula".
- State every assumption out loud, e.g. "say inflation runs at 3 percent".
- Each number must mean exactly what its placeholder says; don't reuse one placeholder to mean something else.
"""

SYSTEM = """You write scripts for a YouTube Shorts channel that explains one money, investing or finance idea in 35-50 seconds,
with clean animated charts and equations (no people, no stock footage).
Rules:
- Educational only. Never tell viewers to buy, sell or hold any specific security, and never predict prices.
- Company and macro data scenes illustrate a concept; describe them neutrally.
- NEVER write a computed result yourself, anywhere: not in narration, on-screen text, title or description.
  That includes words like "double", "triple" or "half" describing a computed result; use {ratio} or {multiple} instead.
  Use the placeholders (e.g. {final}). Inputs you chose (like "$500 a month" or "7%") may be written directly.
- A placeholder only exists if a scene that calculates it is in THIS video. If you want to say a number, include the
  calculator or chart scene that produces it; otherwise make the point without a number.
- Include at least one calculator or real-data chart scene: show the idea with numbers, don't only talk about it.
- Total narration 95-130 words.
- Scene 1 must be a "hook" that matches the requested hook style; the last scene must be "outro".
- Every claim must be accurate and standard (as taught in a university finance course), and the scenes
  must actually demonstrate the claim the video makes.
- Title <= 70 characters, honest (no fake urgency).
""" + SPOKEN_RULES + """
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


DEMO_TYPES = {"growth", "compare_growth", "real_return", "present_value", "loan", "rule72", "inflation",
              "fred_chart", "sec_chart"}


def provided_placeholders(scenes: list) -> set:
    """Placeholder names the scenes in this plan will produce (must match finance.spoken_values)."""
    out = set()
    for s in scenes:
        t = s.get("type")
        if t == "growth":
            out |= {"final", "contributed", "earned", "multiple", "principal", "monthly", "rate", "years"}
        elif t == "compare_growth":
            n = len(s["items"]) if isinstance(s.get("items"), list) else 0
            for i in range(1, n + 1):
                out |= {f"final_{i}", f"earned_{i}", f"multiple_{i}"}
            out |= {"gap", "ratio"}
        elif t == "real_return":
            out |= {"nominal_final", "real_final", "real_rate", "buying_power_lost", "nominal_rate", "inflation",
                    "principal", "years"}
        elif t == "present_value":
            out |= {"present_value", "amount", "rate", "years", "discount_share"}
        elif t == "loan":
            out |= {"payment", "total_paid", "interest", "interest_share", "principal", "rate", "years"}
        elif t == "rule72":
            out |= {"years_to_double", "exact_years", "rate"}
        elif t == "inflation":
            out |= {"real_value", "lost_pct", "amount", "rate", "years"}
        elif t == "fred_chart":
            out |= {"latest", "start"}
        elif t == "sec_chart":
            out |= {"latest", "first", "latest_year"}
    return out


def _placeholder_problems(plan: dict, scenes: list) -> list[str]:
    have = provided_placeholders(scenes)
    out = []
    where = [(f"scene {i}", s.get(k)) for i, s in enumerate(scenes, 1) for k in ("narration", "text", "title")]
    where += [("the title", plan.get("title")), ("the description", plan.get("description"))]
    for place, text in where:
        for name in sorted(set(PLACEHOLDER.findall(str(text or ""))) - have):
            out.append(f"{place} uses {{{name}}}, but no scene in this video calculates it "
                       f"(available: {', '.join(sorted(have)) or 'none'}). Add the calculator scene that produces it, "
                       f"or make the point without that number")
    return out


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
    if dicts and not any(s.get("type") in DEMO_TYPES for s in dicts):
        out.append("include at least one calculator or real-data chart scene that shows the idea with numbers")
    out += _placeholder_problems(plan, dicts)
    out += _narration_problems(dicts)
    return out


TIMES_PLACEHOLDERS = r"\{\s*(?:multiple(?:_\d)?|ratio)\s*\}"


def _narration_problems(scenes: list) -> list[str]:
    """Spoken-quality checks shared by the first draft and the polish pass."""
    out = []
    for i, s in enumerate(scenes, 1):
        n = str(s.get("narration", ""))
        bare = PLACEHOLDER.sub("", n)   # {final_1} is a placeholder, not an underscore the voice will read
        if re.search(r"[*_#`]", bare):
            out.append(f"scene {i}: narration contains * _ # or ` symbols, which the voice reads aloud; use plain words")
        if re.search(r":\s*$", n.strip()) or re.search(r":\s*(?=[A-Z]|$)", n):
            out.append(f"scene {i}: narration has a sentence ending in a colon; finish the sentence instead")
        if re.search(TIMES_PLACEHOLDERS + r"\s+times\b", n, flags=re.I):
            out.append(f"scene {i}: {{multiple}}/{{ratio}} already say 'times'; don't add another 'times' after them")
        if re.search(r"[≠≈→×÷=<>^]", bare):
            out.append(f"scene {i}: say maths symbols in words in the narration")
        if s.get("type") == "equation" and len(PLACEHOLDER.sub("x", n).split()) < 14:
            out.append(f"scene {i}: an equation scene must read the formula out loud in words and say what it means")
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
    base_user = user
    best, best_rank = None, None
    for attempt in range(3):
        try:
            plan = llm.chat_json(SYSTEM, user, temperature=0.9, effort="low")
        except Exception as e:
            if best is None:
                raise
            print(f"[plan] attempt {attempt + 1} failed ({e}); using the best earlier draft")
            break
        issues = _problems(plan)
        topic = str(plan.get("topic", ""))
        if any(difflib.SequenceMatcher(None, topic.lower(), t.lower()).ratio() > 0.8 for t in recent):
            issues.append(f"'{topic}' is too close to a past topic; choose something clearly different")
        # structural problems are serious; wording problems get fixed later by polish() and speakable()
        soft = set(_narration_problems([s for s in plan.get("scenes") or [] if isinstance(s, dict)])) \
            if isinstance(plan.get("scenes"), list) else set()
        hard = [i for i in issues if i not in soft]
        rank = (len(hard), len(issues))
        if best is None or rank < best_rank:
            best, best_rank = plan, rank
        if not issues:
            break
        print(f"[plan] attempt {attempt + 1} needs fixes: {issues}")
        # always ask for fixes to the best draft so far, so a bad retry can't wipe out a good one
        user = base_user + "\n\nHere is your previous plan:\n" + json.dumps(best, ensure_ascii=False) + \
            "\n\nIt has these problems. Fix them and return the FULL corrected plan:\n- " + "\n- ".join(issues)
    plan = best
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
        elif t == "real_return":
            p = {"principal": _field(s, "principal", 1, 1e9), "nominal_rate": _rate_field(s, "nominal_rate", 0, 0.5),
                 "inflation": _rate_field(s, "inflation", 0.001, 0.5), "years": _field(s, "years", 1, 60, integer=True)}
            res = finance.real_return(p["principal"], p["nominal_rate"], p["inflation"], p["years"])
            s.update(params=p, result=res, values=finance.spoken_values("real_return", res, p))
        elif t == "present_value":
            p = {"amount": _field(s, "amount", 1, 1e12), "rate": _rate_field(s, "rate", 0.001, 0.5),
                 "years": _field(s, "years", 1, 100, integer=True)}
            res = finance.present_value(p["amount"], p["rate"], p["years"])
            s.update(params=p, result=res, values=finance.spoken_values("present_value", res, p))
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
    return re.sub(r"\s+", " ", str(text).replace("<", "").replace(">", "").replace("*", "")).strip()


SYMBOL_WORDS = {"≠": " isn't the same as ", "≈": " about ", "→": " to ", "×": " times ", "÷": " divided by ",
                "&": " and ", "≥": " at least ", "≤": " at most ", "π": " pi "}


def speakable(text: str) -> str:
    """Last line of defence before text reaches the voice: nothing it would read out wrongly."""
    t = str(text)
    t = re.sub(r"[*_`#]+", "", t)                       # markdown emphasis
    for sym, word in SYMBOL_WORDS.items():
        t = t.replace(sym, word)
    t = re.sub(r"\s=\s", " equals ", t)
    t = t.replace("—", ", ").replace("–", " to ").replace("…", "...")
    t = re.sub(r"[\[\]{}]", "", t)
    t = re.sub(r"\b(\d+(?:\.\d+)?) times( times)+\b", r"\1 times", t, flags=re.I)   # "1.3 times times"
    t = re.sub(r":\s*$", ".", t.strip())                 # never trail off on a colon
    t = re.sub(r":\s+(?=[A-Z])", ". ", t)
    t = re.sub(r"\s+([,.!?;])", r"\1", re.sub(r"\s+", " ", t)).strip()
    if t and t[-1] not in ".!?":
        t += "."
    return t


# ---------------- second pass: make the script sound like a person ----------------
POLISH_SYSTEM = """You are the script editor for a finance YouTube Shorts channel. You receive the scene list of one
video with its draft narration. Rewrite ONLY the narration so it sounds like a warm, natural human host and
explains the idea clearly to a beginner. Keep the meaning, the order and roughly the same length
(the whole video 95-130 words). Keep every number correct: use the placeholders exactly as given (they're filled
in later with the values shown), never type a computed number yourself, and keep any input numbers the draft
states. Fix anything inaccurate or confusing.
""" + SPOKEN_RULES + """
Return ONLY JSON: {"narration": ["scene 1 narration", "scene 2 narration", ...]} with exactly one string per scene."""


def _numbers(text: str) -> set:
    """Digit numbers in text, normalised: '$1,000' -> '1000', '6%' -> '6', '7.50' -> '7.5'."""
    out = set()
    for m in re.findall(r"\d[\d,]*(?:\.\d+)?", str(text)):
        v = float(m.replace(",", ""))
        out.add(f"{v:g}")
    return out


def _input_numbers(s: dict) -> set:
    """Numbers the scene's own inputs justify saying (rates both as 0.06 and 6)."""
    vals = []
    for d in [s.get("params") or {}] + [it for it in (s.get("result") or {}).get("items", [])]:
        for k, v in d.items():
            if isinstance(v, (int, float)) and k in ("principal", "monthly", "amount", "years", "rate",
                                                     "nominal_rate", "inflation"):
                vals.append(v)
                if k in ("rate", "nominal_rate", "inflation"):
                    vals.append(round(v * 100, 4))
    return {f"{float(v):g}" for v in vals}


def _scene_brief(i: int, s: dict, global_vals: dict) -> dict:
    keys = sorted(set(s.get("values", {})) | set(global_vals))
    b = {"scene": i, "type": s.get("type"), "draft_narration": s.get("narration", ""),
         "placeholders_available": {k: s.get("values", {}).get(k, global_vals.get(k)) for k in keys}}
    for k in ("text", "title", "latex", "legend", "params"):
        if s.get(k):
            b[k] = s[k]
    if s.get("type") == "compare_growth":
        b["items"] = [{k: it[k] for k in ("label", "principal", "rate", "years", "monthly")}
                      for it in s["result"]["items"]]
    if s.get("data"):
        b["chart"] = s["data"]["label"]
    return b


def polish(scenes: list, global_vals: dict) -> None:
    """One extra LLM pass that rewrites narration for natural speech. Keeps the original if anything looks off."""
    briefs = [_scene_brief(i, s, global_vals) for i, s in enumerate(scenes, 1)]
    try:
        out = llm.chat_json(POLISH_SYSTEM, json.dumps(briefs, ensure_ascii=False, indent=1), temperature=0.6,
                            effort="low")
        new = out.get("narration")
        if not isinstance(new, list) or len(new) != len(scenes) or not all(isinstance(x, str) and x.strip()
                                                                           for x in new):
            raise ValueError("wrong shape")
        for s, n in zip(scenes, new):
            used = set(PLACEHOLDER.findall(n))
            allowed = set(s.get("values", {})) | set(global_vals)
            if used - allowed:
                raise ValueError(f"unknown placeholders {used - allowed}")
            extra = _numbers(PLACEHOLDER.sub("", n)) - _numbers(s["narration"]) - _input_numbers(s)
            if extra:
                raise ValueError(f"editor typed numbers the draft didn't have: {sorted(extra)}")
        words = sum(len(PLACEHOLDER.sub("x", n).split()) for n in new)
        draft = sum(len(PLACEHOLDER.sub("x", s["narration"]).split()) for s in scenes)
        if not min(80, int(draft * 0.7)) <= words <= max(155, int(draft * 1.4)):
            raise ValueError(f"{words} words (draft had {draft})")
        issues = _narration_problems([{**s, "narration": n} for s, n in zip(scenes, new)])
        if issues:
            raise ValueError("; ".join(issues))
        for s, n in zip(scenes, new):
            s["narration"] = n
        print("[plan] narration polished")
    except Exception as e:
        print(f"[plan] polish skipped, keeping the draft ({e})")


class PlanError(RuntimeError):
    """The plan can't make a complete, sensible video; main.py asks the AI for a new one."""


CTA_WORDS = re.compile(r"\b(follow|subscribe|like and|comment|the bell|channel)\b", re.I)
TAGLINE = re.compile(r"\b(daily|every day|tips?|ideas? a day|more videos)\b", re.I)


def _outro(scene: dict) -> dict:
    """Same sign-off every video: an optional one-line wrap-up from the script, then the channel's fixed CTA."""
    sentences = [x for x in re.split(r"(?<=[.!?])\s+", scene.get("narration", "")) if x.strip()]
    # keep one real takeaway sentence; drop calls to action and channel slogans ("One accounting tip daily.")
    wrap = next((x for x in sentences if not CTA_WORDS.search(x) and not TAGLINE.search(x)
                 and 5 <= len(x.split()) <= 25), "")
    return {**scene, "type": "outro", "text": config.OUTRO_TEXT, "title": "",
            "narration": f"{wrap} {config.OUTRO_CTA}".strip(), "tone": scene.get("tone") or "warm"}


def finalize(plan: dict, polish_script: bool = False, strict: bool = True) -> dict:
    raw_scenes = plan.get("scenes") if isinstance(plan.get("scenes"), list) else []
    scenes = [enrich_scene(dict(s)) for s in raw_scenes if isinstance(s, dict)]
    if not scenes or scenes[-1].get("type") != "outro":
        scenes.append({"type": "outro", "narration": ""})
    # every computed value, so the hook or title can reference a later scene's result
    global_vals = {}
    for s in scenes:
        for k, v in s.get("values", {}).items():
            global_vals.setdefault(k, v)
    if polish_script:
        polish(scenes, global_vals)

    for s in scenes:
        local = s.get("values", {})
        s["narration"] = speakable(_fill_narration(s["narration"], local, global_vals))
        if s["narration"] == ".":
            s["narration"] = ""
        for key in ("text", "title"):
            if s.get(key):
                s[key], _ = _fill(s[key], local, global_vals)
        tone = str(s.get("tone", "")).strip("[] ").lower()
        if tone not in config.TONES:
            tone = "excited" if s["type"] == "hook" else "warm" if s["type"] == "outro" else ""
        s["tone"] = tone
    scenes = [s for s in scenes[:-1] if s["narration"]] + [_outro(scenes[-1])]

    # never ship a video that lost its opening or most of its script
    words = sum(len(s["narration"].split()) for s in scenes)
    if strict and scenes[0]["type"] != "hook":
        raise PlanError("the video would start without its hook")
    if strict and (len(scenes) < 4 or words < 70):
        raise PlanError(f"only {len(scenes)} scenes / {words} words survived validation")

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
