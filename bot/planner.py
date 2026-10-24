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

Scene types (use the scenes the idea needs, at most 10; every scene needs "type", "tone" and "narration"; optional short "title" shown on screen, max 4 words):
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
- "fred_chart": {"series": one of these ids (with what each one measures): %FRED%}
     placeholders: {latest} {start} {latest_date} (e.g. "September 2026") {start_year}
- "sec_chart": one company over its last 5 fiscal years, from its SEC filings.
     {"ticker": "US ticker e.g. AAPL", "metric": one of %SEC%}
     placeholders: {latest} {first} {latest_year} (e.g. "fiscal 2025") {first_year} {name}
- "company_compare": 2-3 companies side by side, each company's latest fiscal year, from SEC filings.
     {"tickers": ["AAPL", "WMT"], "metric": one of %SEC%}
     USE THIS to compare companies, not several sec_chart scenes. To compare profitability use metric
     "net_margin" so the video actually shows each company's margin.
     placeholders: {name_1} {value_1} {year_1}, {name_2} {value_2} {year_2}, {name_3} {value_3} {year_3}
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

SYSTEM = """You write scripts for a YouTube Shorts channel that explains one money, investing or finance idea clearly,
with clean animated charts and equations (no people, no stock footage).
Rules:
- Educational only. Never tell viewers to buy, sell or hold any specific security, and never predict prices.
- Company and macro data scenes illustrate a concept; describe them neutrally.
- NEVER state real-world facts or figures from memory: no company results, prices, index levels, interest or
  inflation rates, or dates of events. They go out of date and are often wrong. Real figures come ONLY from the
  fred_chart, sec_chart and company_compare placeholders, which are pulled live from official sources.
- Whenever you mention a real figure, say what year or date it is from, using its year placeholder.
- You can't see the real data values yet, so don't build the story on a guess about them (like "Apple's margin is
  thin"). Set data scenes up neutrally ("let's look at the real numbers") and let the reveal make the point.
  A fact-checker rewrites claims to match the real numbers before the video is made.
- NEVER write a computed result yourself, anywhere: not in narration, on-screen text, title or description.
  That includes words like "double", "triple" or "half" describing a computed result; use {ratio} or {multiple} instead.
  Use the placeholders (e.g. {final}). The only numbers you may type are the inputs of a calculator scene in this
  video (like "$500 a month" or "7%"), small counts, and ages.
- A placeholder only exists if a scene that calculates it is in THIS video. If you want to say a number, include the
  calculator or chart scene that produces it; otherwise make the point without a number.
- Include at least one calculator or real-data chart scene: show the idea with numbers, don't only talk about it.
- Each scene is one picture, so keep its narration to 1-3 short sentences. Spread a longer explanation over
  several scenes (e.g. a point scene to set up, then the calculator scene for the reveal).
- Don't exaggerate: "eats into" is not "wipes out". Words must match the size of the numbers.
- There's no target length. Make the video as long as the idea needs to be genuinely clear and useful, and no
  longer: every scene and sentence must earn its place. Never pad, never repeat a point or a number, and don't
  cut a step the viewer needs to follow the reasoning.
- Scene 1 must be a "hook" that matches the requested hook style; the last scene must be "outro".
- Every claim must be accurate and standard (as taught in a university finance course), and the scenes
  must actually demonstrate the claim the video makes.
- Title <= 70 characters, honest (no fake urgency).
""" + SPOKEN_RULES + """
Return ONLY a JSON object with keys:
topic, title, description (2 short sentences), tags (5-10 short strings), scenes (list).
""" + SCENE_SPEC.replace("%FRED%", json.dumps({k: v["about"] for k, v in data_sources.FRED_SERIES.items()})).replace(
    "%SEC%", json.dumps(data_sources.ALL_SEC_METRICS)).replace("%TONES%", json.dumps(config.TONES))

DISCLAIMER = "Educational content, not financial advice."
# No target length: a video is as long as its idea needs. These only catch broken or runaway scripts
# (YouTube Shorts can be up to 3 minutes; ~230 spoken words is about 95 seconds).
MIN_WORDS, MAX_WORDS = 50, 230
MAX_SCENES = 10
MAX_SCENE_WORDS = 45   # ~18 seconds; longer and the picture sits still while the voice keeps going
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
              "fred_chart", "sec_chart", "company_compare"}
DATA_TYPES = {"fred_chart", "sec_chart", "company_compare"}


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
            out |= {"latest", "start", "latest_date", "start_year"}
        elif t == "sec_chart":
            out |= {"latest", "first", "latest_year", "first_year", "name"}
        elif t == "company_compare":
            companies = s.get("tickers") or s.get("companies")
            n = len(companies) if isinstance(companies, list) else 0
            for i in range(1, n + 1):
                out |= {f"name_{i}", f"value_{i}", f"year_{i}"}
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


INPUT_KEYS = ("principal", "monthly", "amount", "years", "rate", "nominal_rate", "inflation")
RATE_KEYS = ("rate", "nominal_rate", "inflation")
NUMBER_NAMES = re.compile(r"S&P\s?500|Fortune\s?500|Russell\s?2000|401\s?\(?k\)?|403\s?\(?b\)?|529\s+plans?|"
                          r"50/30/20|24/7|rule of 72|\b(?:age|aged)\s+\d+|\b\d+\s*-?\s*years?\s*-?\s*old\b|"
                          r"\b(?:your|their|his|her|my)\s+\d0s\b", re.I)
MULT = {"thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12, "k": 1e3, "m": 1e6, "b": 1e9, "bn": 1e9}


def _allowed_numbers(scenes: list) -> list:
    """Numbers a script may type with $, % or decimals: calculator inputs in this video, '$1' / '0%' / '100%'
    (for 'every $1 of sales'), and 72 for the rule of 72. Plain whole numbers like '25' or '30' are always fine
    (see _unjustified), but '7%' or '$5' must come from an input, never from memory."""
    vals = [0.0, 1.0, 100.0]
    if any(s.get("type") == "rule72" for s in scenes):
        vals.append(72.0)
    for s in scenes:
        if not isinstance(s, dict):
            continue
        items = (s.get("result") or {}).get("items") or s.get("items") or []
        for d in [s.get("params") or s] + [i for i in items if isinstance(i, dict)]:
            for k in INPUT_KEYS:
                if k not in d:
                    continue
                try:
                    x = _number(d[k], percent_ok=True)
                except (ValueError, TypeError):
                    continue
                vals.append(x)
                if k in RATE_KEYS:
                    r = x if str(d[k]).strip().endswith("%") or x <= 1 else x / 100
                    vals += [r, r * 100]
    return vals


def _typed_numbers(text: str) -> list:
    """(as written, value) for every number typed in text, ignoring placeholders and names like S&P 500."""
    t = NUMBER_NAMES.sub(" ", PLACEHOLDER.sub(" ", str(text or "")))
    out = []
    for m in re.finditer(r"\$?((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(thousand|million|billion|trillion|bn\b|k\b|m\b|b\b)?%?",
                         t, re.I):
        try:
            v = float(m.group(1).replace(",", "")) * MULT.get((m.group(2) or "").lower(), 1)
        except ValueError:
            continue
        out.append((m.group(0).strip(), v))
    return out


_ONES = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen "
                                    "fourteen fifteen sixteen seventeen eighteen nineteen".split())}
_TENS = {w: 10 * i for i, w in enumerate("_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()) if i > 1}
_SCALES = {"hundred": 100, "thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12}
_NUMBER_WORD = "|".join(list(_ONES) + list(_TENS) + list(_SCALES) + ["point"])
_SPELLED = re.compile(rf"\b(?:{_NUMBER_WORD})(?:(?:[\s\-\u2010-\u2014]+|\s+and\s+)(?:{_NUMBER_WORD}))*\b", re.I)
_UNIT_AFTER = re.compile(r"^\s*(percent|per\s+cent|%|dollars?|cents?|bucks)\b", re.I)


def _words_to_number(phrase: str) -> float | None:
    total, current, decimals = 0.0, 0.0, None
    for w in re.split(r"[\s\-\u2010-\u2014]+", phrase.lower()):
        if w in ("", "and"):
            continue
        if w == "point":
            decimals = ""
        elif decimals is not None:
            if w not in _ONES or _ONES[w] > 9:
                return None
            decimals += str(_ONES[w])
        elif w in _ONES:
            current += _ONES[w]
        elif w in _TENS:
            current += _TENS[w]
        elif w == "hundred":
            current = (current or 1) * 100
        elif w in _SCALES:
            total += (current or 1) * _SCALES[w]
            current = 0.0
    value = total + current
    if decimals:
        value += float("0." + decimals)
    return value


def _spelled_numbers(text: str) -> list:
    """Numbers written out in words: ('five thousand five hundred thirty-seven dollars', 5537, True).
    The flag says whether it carries a unit (percent, dollars, thousand/million/billion) or a decimal."""
    t = PLACEHOLDER.sub(" ", str(text or ""))
    out = []
    for m in _SPELLED.finditer(t):
        phrase = m.group(0)
        if not any(w in _ONES or w in _TENS for w in re.split(r"[\s\-\u2010-\u2014]+", phrase.lower())):
            continue   # a lone "billion" after digits ("383 billion") is part of a typed number, not its own
        value = _words_to_number(phrase)
        if value is None:
            continue
        unit = _UNIT_AFTER.match(t[m.end():])
        has_unit = bool(unit) or bool(re.search(r"thousand|million|billion|trillion|point", phrase, re.I))
        out.append(((phrase + (" " + unit.group(1) if unit else "")).strip(), value, has_unit))
    return out


def _result_numbers(scenes: list) -> list:
    """The computed and real-data values in this video (known once the data is in), e.g. '$5,537' -> 5537."""
    vals = []
    for s in scenes:
        for v in (s.get("values") or {}).values():
            for raw, x in _typed_numbers(str(v)):
                vals.append(x)
    return vals


def _unjustified(text: str, allowed: list) -> list:
    """Typed numbers that no calculator input explains. Plain whole numbers up to 100 with no $, %, decimals or
    'billion' are let through: they're ages, durations and counts ('start at 25', '30 years'), not facts."""
    def ok(v):
        return any(abs(v - a) <= max(abs(v) * 0.005, 1e-9) for a in allowed)

    digits = [raw for raw, v in _typed_numbers(text) if (not re.fullmatch(r"\d{1,3}", raw) or v > 100) and not ok(v)]
    words = [raw for raw, v, has_unit in _spelled_numbers(text) if (has_unit or v > 100) and not ok(v)]
    return digits + words


def _typed_number_problems(plan: dict, scenes: list) -> list[str]:
    allowed = _allowed_numbers(scenes)
    out = []
    where = [(f"scene {i}", s.get(k)) for i, s in enumerate(scenes, 1) for k in ("narration", "text", "title")]
    where += [("the title", plan.get("title")), ("the description", plan.get("description"))]
    for place, text in where:
        bad = _unjustified(text, allowed)
        if bad:
            out.append(f"{place} types {', '.join(sorted(set(bad)))} itself. Real figures must come from data "
                       f"placeholders and results from calculator placeholders; only type inputs of a calculator "
                       f"scene in this video")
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
    if not 3 <= len(dicts) <= MAX_SCENES:
        out.append(f"use at most {MAX_SCENES} scenes, and at least a hook, a demonstration and an outro "
                   f"(you used {len(dicts)})")
    if dicts and dicts[0].get("type") != "hook":
        out.append("scene 1 must be type 'hook'")
    words = sum(len(PLACEHOLDER.sub("x", str(s.get("narration", ""))).split()) for s in dicts)
    if words < MIN_WORDS:
        out.append(f"the narration is too thin to explain anything ({words} words)")
    elif words > MAX_WORDS:
        out.append(f"the script runs too long ({words} words); cut what doesn't help the viewer")
    for k in ("title", "topic"):
        if not isinstance(plan.get(k), str) or not plan.get(k).strip():
            out.append(f"'{k}' must be a non-empty string")
    for i, s in enumerate(dicts, 1):
        n_words = len(PLACEHOLDER.sub("x", str(s.get("narration", ""))).split())
        if n_words > MAX_SCENE_WORDS:
            out.append(f"scene {i} has {n_words} words of narration over one picture; keep each scene to 1-3 short "
                       f"sentences (under {MAX_SCENE_WORDS} words) and split a long explanation across scenes")
    if dicts and not any(s.get("type") in DEMO_TYPES for s in dicts):
        out.append("include at least one calculator or real-data chart scene that shows the idea with numbers")
    out += _placeholder_problems(plan, dicts)
    out += _typed_number_problems(plan, dicts)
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
        used = set(PLACEHOLDER.findall(n))
        if s.get("type") in DATA_TYPES and used & {"latest", "first", "start", "value_1", "value_2", "value_3"} \
                and not used & {"latest_year", "first_year", "latest_date", "start_year", "year_1", "year_2", "year_3"}:
            out.append(f"scene {i}: say which year the data is from, using its year placeholder")
        if s.get("type") == "equation" and len(PLACEHOLDER.sub("x", n).split()) < 14:
            out.append(f"scene {i}: an equation scene must read the formula out loud in words and say what it means")
    return out


def make_plan(catalog: dict, history: list, insights: dict, feedback: str = "", brief: dict | None = None) -> dict:
    brief = brief or choose_brief(catalog, history, insights)
    recent = [h["topic"] for h in history[-60:] if h.get("topic")]
    user = (
        f"Category: {brief['category']} - {catalog['categories'][brief['category']]}\n"
        f"Hook style: {brief['hook_style']} - {catalog['hook_styles'][brief['hook_style']]}\n\n"
        f"{_performance_notes(insights)}\n\n"
        "Topics already covered (do NOT repeat or closely rephrase):\n"
        + ("\n".join(f"- {t}" for t in recent[-40:]) or "- (none yet)")
        + "\n\nPick a fresh, specific topic in this category and write the full plan."
    )
    if feedback:
        user += (f"\n\nA previous plan for this video was rejected: {feedback}\nWrite a different plan whose story "
                 "holds up whatever the real numbers turn out to be.")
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
        # structural problems are serious; wording problems get fixed later by review() and speakable()
        soft = set(_narration_problems([s for s in plan.get("scenes") or [] if isinstance(s, dict)])) \
            if isinstance(plan.get("scenes"), list) else set()
        hard = [i for i in issues if i not in soft]
        rank = (len(hard), len(issues))
        if best is None or rank < best_rank:
            best, best_rank = plan, rank
        if not hard:     # wording problems get fixed by the fact-check pass and speakable(); don't burn a retry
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


MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]


def _month_year(date: str, freq: str = "m") -> str:
    return date[:4] if freq == "a" else f"{MONTHS[int(date[5:7]) - 1]} {date[:4]}"


def _sec_fmt(unit: str):
    return (lambda v: finance.pct(v / 100, 1)) if unit == "%" else (lambda v: finance.money(v, True))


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
            s.update(data=d, values={"latest": fmt(d["values"][-1]), "start": fmt(d["values"][0]),
                                     "latest_date": _month_year(d["dates"][-1], d.get("freq", "m")),
                                     "start_year": d["dates"][0][:4]})
        elif t == "sec_chart":
            company = s.get("ticker") or s.get("company") or s.get("symbol") or ""
            d = data_sources.sec(str(company), str(s.get("metric", "revenue")))
            fmt = _sec_fmt(d["unit"])
            s.update(data=d, values={"latest": fmt(d["values"][-1]), "first": fmt(d["values"][0]),
                                     "latest_year": f"fiscal {d['years'][-1]}",
                                     "first_year": f"fiscal {d['years'][0]}", "name": d["name"]})
        elif t == "company_compare":
            companies = s.get("tickers") or s.get("companies") or []
            if not isinstance(companies, list) or not 2 <= len(companies) <= 3:
                raise ValueError("needs 2-3 tickers")
            d = data_sources.sec_compare([str(c) for c in companies], str(s.get("metric", "revenue")))
            fmt, vals = _sec_fmt(d["unit"]), {}
            for i, (n, v, y) in enumerate(zip(d["names"], d["values"], d["years"]), 1):
                vals.update({f"name_{i}": n, f"value_{i}": fmt(v), f"year_{i}": f"fiscal {y}"})
            s.update(data=d, values=vals)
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


def _say_money(t: str) -> str:
    """'$13 billion' -> '13 billion dollars' (voices read the first as '13 dollar billion'),
    '$1,819' -> '1,819 dollars', '$55.37' -> '55 dollars and 37 cents', '6%' -> '6 percent'."""
    words = {"k": "thousand", "m": "million", "b": "billion", "bn": "billion", "t": "trillion"}

    def big(m):
        unit = m.group(3).lower()
        return f"{'minus ' if m.group(1) else ''}{m.group(2)} {words.get(unit, unit)} dollars"

    def cents(m):
        d, c = m.group(2), int(m.group(3))
        dollars = f"{d} dollar{'' if d == '1' else 's'}"
        return f"{'minus ' if m.group(1) else ''}{dollars}" + (f" and {c} cent{'' if c == 1 else 's'}" if c else "")

    def plain(m):
        return f"{'minus ' if m.group(1) else ''}{m.group(2)} dollar{'' if m.group(2) == '1' else 's'}"

    t = re.sub(r"(-)?\$\s?((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(thousand|million|billion|trillion)\b", big, t, flags=re.I)
    t = re.sub(r"(-)?\$((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s?(bn|[kmbt])\b", big, t, flags=re.I)
    t = re.sub(r"(-)?\$((?:\d{1,3}(?:,\d{3})+|\d+))\.(\d\d)\b", cents, t)
    t = re.sub(r"(-)?\$((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)", plain, t)
    return re.sub(r"(\d)\s?%", r"\1 percent", t)


def speakable(text: str) -> str:
    """Last line of defence before text reaches the voice: nothing it would read out wrongly."""
    t = _say_money(str(text))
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


# ---------------- second pass: fact-check the story against the real numbers, then polish ----------------
REVIEW_SYSTEM = """You are the script editor and fact-checker for a finance YouTube Shorts channel. The draft script
was written BEFORE the real numbers were known. You now get every scene with what's on screen, the real numbers it
shows, and the draft narration: with {placeholders}, and as "as_heard" with the real values filled in.

1. Check the story against the REAL numbers. Every claim must match them: bigger or smaller, thin or huge, rose or
   fell, most or least, surprising or expected. The hook's question or myth must be answered by what the video
   actually shows, the takeaway must follow from the numbers, and nothing may contradict anything else.
2. Rewrite the narration so it is true, clear to a beginner, flows naturally from scene to scene, and sounds like a
   warm human host. Keep the scene order. Cut filler, repetition and anything that doesn't help the viewer
   understand, but keep every step the explanation needs: a tighter script beats a longer one. If the hook or
   point on-screen text, or the video title, is false or doesn't match the story, rewrite it too (on-screen text
   at most 9 words).
3. Give a verdict: "ok" if nothing was false or illogical (you only polished the wording), "fixed" if something was
   wrong and your rewrite fixes it, or "broken" if the video is built on a premise the real numbers contradict and
   rewording can't save it.

Number rules: use the placeholders exactly as given, never type a computed result or a real-world figure yourself,
and only type numbers that are inputs of a calculator scene (they're listed in each scene's inputs).
""" + SPOKEN_RULES + """
Return ONLY JSON:
{"verdict": "ok" | "fixed" | "broken", "problems": ["what was wrong, in a few words", ...],
 "narration": ["scene 1 narration", ...one per scene],
 "texts": ["new on-screen text for that scene, or null to keep it", ...one per scene],
 "title": "new video title, or null to keep it"}"""


def _chart_summary(s: dict) -> dict | None:
    """What a data scene's chart shows, in words the fact-checker can reason about."""
    d = s.get("data")
    if not d:
        return None
    if d["kind"] == "series":
        fmt = (lambda v: f"{v:.1f}%") if d["unit"] == "%" else (lambda v: f"{v:,.0f}")
        vals, dates = d["values"], d["dates"]
        hi, lo = max(range(len(vals)), key=vals.__getitem__), min(range(len(vals)), key=vals.__getitem__)
        meta = data_sources.FRED_SERIES.get(s.get("series", "").upper(), {})
        return {"chart": d["label"], "measures": meta.get("about", ""), "published_by": d["source"],
                "first": f"{dates[0][:7]}: {fmt(vals[0])}", "latest": f"{dates[-1][:7]}: {fmt(vals[-1])}",
                "highest": f"{dates[hi][:7]}: {fmt(vals[hi])}", "lowest": f"{dates[lo][:7]}: {fmt(vals[lo])}"}
    fmt = (lambda v: f"{v:.1f}%") if d.get("unit") == "%" else finance.money_short
    if d["kind"] == "bars":
        return {"chart": d["label"], "bars": [f"{lab}: {fmt(v)}" for lab, v in zip(d["labels"], d["values"])]}
    return {"chart": f"{d['label']}, each company's latest fiscal year",
            "bars": [f"{n} (FY{str(y)[2:]}): {fmt(v)}" for n, y, v in zip(d["names"], d["years"], d["values"])]}


def _scene_brief(i: int, s: dict, global_vals: dict) -> dict:
    local = s.get("values", {})
    b = {"scene": i, "type": s.get("type"), "draft_narration": s.get("narration", ""),
         "as_heard": _fill(s.get("narration", ""), local, global_vals)[0],
         "placeholders_available": {k: local.get(k, global_vals.get(k)) for k in sorted(set(local) | set(global_vals))}}
    for k in ("text", "title"):
        if s.get(k):
            b["on_screen_" + k] = _fill(s[k], local, global_vals)[0]
    for k in ("latex", "legend"):
        if s.get(k):
            b[k] = s[k]
    if s.get("params"):
        b["inputs"] = s["params"]
    if s.get("type") == "compare_growth":
        b["inputs"] = [{k: it[k] for k in ("label", "principal", "rate", "years", "monthly")}
                       for it in s["result"]["items"]]
    chart = _chart_summary(s)
    if chart:
        b["chart_shows"] = chart
    return b


def _review_errors(out: dict, scenes: list, global_vals: dict, allowed: list) -> list[str]:
    """Rule checks on the fact-checker's rewrite (the same rules the first draft must follow)."""
    new, texts, title = out.get("narration"), out.get("texts"), out.get("title")
    if not isinstance(new, list) or len(new) != len(scenes) or not all(isinstance(x, str) and x.strip() for x in new):
        return [f"'narration' must be a list of {len(scenes)} non-empty strings"]
    errors = []
    for i, (s, n) in enumerate(zip(scenes, new), 1):
        unknown = set(PLACEHOLDER.findall(n)) - set(s.get("values", {})) - set(global_vals)
        if unknown:
            errors.append(f"scene {i} uses unknown placeholders {sorted(unknown)}")
        bad = _unjustified(n, allowed)
        if bad:
            errors.append(f"scene {i} types {bad} itself; use placeholders")
    words = sum(len(PLACEHOLDER.sub("x", n).split()) for n in new)
    if not MIN_WORDS <= words <= MAX_WORDS:
        errors.append(f"the script is {words} words; keep it between {MIN_WORDS} and {MAX_WORDS}")
    for i, n in enumerate(new, 1):
        if len(PLACEHOLDER.sub("x", n).split()) > MAX_SCENE_WORDS:
            errors.append(f"scene {i} narration is over {MAX_SCENE_WORDS} words; tighten it (the picture can't change)")
    # markdown, colons, "times times" and missing years are fixed automatically later; reading formulas isn't
    errors += [p for p in _narration_problems([{**s, "narration": n} for s, n in zip(scenes, new)])
               if "read the formula" in p]
    if texts is not None:
        if not isinstance(texts, list) or len(texts) != len(scenes):
            errors.append(f"'texts' must be a list of {len(scenes)} entries (null to keep)")
        else:
            for i, (s, t) in enumerate(zip(scenes, texts), 1):
                if isinstance(t, str) and t.strip() and s.get("type") in ("hook", "point"):
                    if len(t) > 90 or set(PLACEHOLDER.findall(t)) - set(s.get("values", {})) - set(global_vals) \
                            or _unjustified(t, allowed):
                        errors.append(f"scene {i} on-screen text must be short, use valid placeholders and no typed numbers")
    if isinstance(title, str) and title.strip():
        if len(title) > 90 or set(PLACEHOLDER.findall(title)) - set(global_vals) or _unjustified(title, allowed):
            errors.append("the title must be under 90 characters, use valid placeholders and no typed numbers")
    return errors


def review(scenes: list, global_vals: dict, plan: dict) -> dict:
    """Fact-checks the draft against the real numbers and rewrites it. Raises PlanError if the story can't be saved."""
    payload = {"video_title": plan.get("title"), "topic": plan.get("topic"),
               "scenes": [_scene_brief(i, s, global_vals) for i, s in enumerate(scenes, 1)]}
    user, verdict, problems = json.dumps(payload, ensure_ascii=False, indent=1), "", []
    allowed = _allowed_numbers(scenes) + _result_numbers(scenes)
    for attempt in range(2):
        try:
            out = llm.chat_json(REVIEW_SYSTEM, user, temperature=0.4, effort="medium")
        except Exception as e:
            print(f"[plan] story check unavailable ({e}); keeping the draft")
            return {"verdict": "skipped", "problems": [str(e)[:200]]}
        verdict = str(out.get("verdict", "")).strip().lower()
        problems = [str(p) for p in (out.get("problems") or [])][:8]
        if verdict == "broken":
            raise PlanError("the fact-check found the real numbers contradict the video's premise: "
                            + ("; ".join(problems) or "no details given"))
        errors = _review_errors(out, scenes, global_vals, allowed)
        if not errors:
            for s, n in zip(scenes, out["narration"]):
                s["narration"] = n
            for s, t in zip(scenes, out.get("texts") or [None] * len(scenes)):
                if isinstance(t, str) and t.strip() and s.get("type") in ("hook", "point"):
                    s["text"] = t
            if isinstance(out.get("title"), str) and out["title"].strip():
                plan["title"] = out["title"]
            print(f"[plan] story check: {verdict or 'ok'}" + (f" - {'; '.join(problems)}" if problems else ""))
            return {"verdict": verdict or "ok", "problems": problems}
        print(f"[plan] story check rewrite broke rules ({'; '.join(errors)})")
        user += "\n\nYour previous answer broke these rules. Return the full corrected JSON:\n- " + "\n- ".join(errors)
    if verdict == "fixed":   # the draft is known to be wrong and no valid fix came back: don't ship it
        raise PlanError("the fact-check found problems it couldn't fix within the rules: " + "; ".join(problems))
    print("[plan] story check passed the draft but its rewrite broke rules; keeping the draft wording")
    return {"verdict": "ok-draft-kept", "problems": problems}


def _drop_unjustified(text: str, allowed: list) -> str:
    kept = []
    for sentence in re.split(r"(?<=[.!?])\s+", str(text or "")):
        bad = _unjustified(sentence, allowed)
        if bad:
            print(f"[plan] dropped sentence with typed-in number(s) {bad}: {sentence!r}")
            continue
        kept.append(sentence)
    return " ".join(kept).strip()


def _add_year(s: dict, narration: str, said: set | None = None) -> str:
    """If a real figure is spoken without its year, add a short sentence saying when it's from.
    `said` remembers which company/series already had its year spoken, so "Walmart's revenue in fiscal 2026...
    its profit that year..." doesn't get a repeat, but a different company with the same year still gets one."""
    said = set() if said is None else said
    v, d = s.get("values") or {}, s.get("data")
    if s.get("type") not in DATA_TYPES or not d or not narration:
        return narration
    t = s["type"]
    if t == "fred_chart":
        values, years = [v["latest"], v["start"]], [v["latest_date"], v["start_year"], v["latest_date"][-4:]]
    elif t == "sec_chart":
        values, years = [v["latest"], v["first"]], [v["latest_year"], v["first_year"]] + [str(y) for y in d["years"]]
    else:
        n = len(d["names"])
        values = [v[f"value_{i}"] for i in range(1, n + 1)]
        years = [v[f"year_{i}"] for i in range(1, n + 1)] + [str(y) for y in d["years"]]
    entity = (t, d.get("name") or tuple(d.get("names") or ()) or d.get("label"),
              v.get("latest_year") or v.get("latest_date") or tuple(d.get("years") or ()))
    if not any(x in narration for x in values):
        return narration
    if any(y in narration for y in years):
        said.add(entity)
        return narration
    if entity in said and not (t == "sec_chart" and v["first"] in narration):
        return narration
    said.add(entity)
    if t == "fred_chart":
        add = f"That's from {v['start_year']} to {v['latest_date']}." if v["start"] in narration \
            else f"That's as of {v['latest_date']}."
    elif t == "sec_chart":
        add = f"That covers {v['first_year']} to {v['latest_year']}." if v["first"] in narration \
            else f"That's for {v['latest_year']}."
    else:
        ys = [v[f"year_{i}"] for i in range(1, len(d["names"]) + 1)]
        add = f"Those are {ys[0]} figures." if len(set(ys)) == 1 else \
            "Those are each company's latest full year, " + \
            " and ".join(f"{y} for {name}" for y, name in zip(ys, d["names"])) + "."
    return f"{narration.rstrip()} {add}"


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


def _visual_key(s: dict):
    """Identifies what a calculator/chart scene draws, so a repeat of the same one can be spotted."""
    if s.get("type") not in DEMO_TYPES:
        return None
    inputs = {k: s.get(k) for k in ("params", "series", "ticker", "company", "tickers", "companies", "metric")}
    if s.get("type") == "compare_growth":
        inputs["items"] = [[it[k] for k in ("principal", "rate", "years", "monthly")] for it in s["result"]["items"]]
    return s["type"], json.dumps(inputs, sort_keys=True, default=str)


def finalize(plan: dict, polish_script: bool = False, strict: bool = True) -> dict:
    raw_scenes = plan.get("scenes") if isinstance(plan.get("scenes"), list) else []
    scenes = [enrich_scene(dict(s)) for s in raw_scenes if isinstance(s, dict)]
    for prev, s in zip(scenes, scenes[1:]):   # narration split over two scenes of the same chart: don't replay it
        if _visual_key(s) is not None and _visual_key(s) == _visual_key(prev):
            s["continues"] = True
    if not scenes or scenes[-1].get("type") != "outro":
        scenes.append({"type": "outro", "narration": ""})
    # every computed value, so the hook or title can reference a later scene's result
    global_vals = {}
    for s in scenes:
        for k, v in s.get("values", {}).items():
            global_vals.setdefault(k, v)
    if polish_script:
        plan["review"] = review(scenes, global_vals, plan)

    allowed = _allowed_numbers(scenes) + _result_numbers(scenes)
    said_years = set()
    for s in scenes:
        local = s.get("values", {})
        narration = _drop_unjustified(s["narration"], allowed)          # facts typed from memory never air
        narration = _add_year(s, _fill_narration(narration, local, global_vals), said_years)
        s["narration"] = speakable(narration)
        if s["narration"] == ".":
            s["narration"] = ""
        for key in ("text", "title"):
            if s.get(key):
                if _unjustified(s[key], allowed):
                    print(f"[plan] replaced on-screen {key} with typed-in numbers: {s[key]!r}")
                    s[key] = "" if key == "title" else " ".join(PLACEHOLDER.sub("", s.get("title") or "").split()) \
                        or " ".join(re.sub(r"\S*\d\S*", "", s["narration"]).split()[:7])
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
    if strict and (len(scenes) < 3 or words < MIN_WORDS):
        raise PlanError(f"only {len(scenes)} scenes / {words} words survived validation")

    plan["scenes"] = scenes
    plan["uses_real_data"] = any(s["type"] in DATA_TYPES for s in scenes)
    plan["scene_types"] = [s["type"] for s in scenes]
    plan["primary_format"] = next((s["type"] for s in scenes if s["type"] not in ("hook", "point", "outro")), "text")

    # title: placeholders allowed; if one can't be filled or it types numbers itself, fall back to the topic
    title, missing = _fill(plan.get("title") or plan.get("topic") or "", {}, global_vals)
    if missing or not title.strip() or _unjustified(plan.get("title") or "", allowed):
        title = str(plan.get("topic") or "One money idea in 45 seconds")
    title = _clean_meta(re.sub(r"#shorts", "", title, flags=re.I))[:88].rstrip()
    plan["title"] = f"{title} #Shorts"

    desc, _ = _fill(_drop_unjustified(plan.get("description") or "", allowed), {}, global_vals)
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
