"""Offline tests for the logic that decides what goes on screen. Run: python -m pytest -q"""
import datetime as dt
import json
import math
import re
import sys
import types

import pytest

from bot import analytics, config, data_sources, finance, keys, llm, planner


@pytest.fixture(autouse=True)
def _fresh_keys():
    """Which Groq keys are used up is remembered for one run; every test starts like a fresh run."""
    keys.reset()
    yield
    keys.reset()


# ---------------- finance ----------------
def test_formatting():
    assert finance.pct(0.5, 0) == "50%" and finance.pct(0.10, 0) == "10%" and finance.pct(1, 0) == "100%"
    assert finance.pct(0.07) == "7%" and finance.pct(0.0675, 2) == "6.75%"
    assert finance.money(1896.2) == "$1,896" and finance.money(55.37) == "$55.37" and finance.money(0) == "$0"
    assert finance.money(3.83e11, True) == "$383 billion" and finance.money(-2.5e9) == "-$2.5B"
    assert finance.times(2.149) == "2.1 times" and finance.times(2.0) == "2 times"


def test_calculators_match_textbook():
    assert abs(finance.loan(300000, 0.065, 30)["payment"] - 1896.20) < 0.01
    assert abs(finance.loan(1200, 0, 1)["payment"] - 100) < 1e-9
    i = 0.07 / 12
    assert abs(finance.growth(0, 0.07, 40, 300)["final"] - 300 * ((1 + i) ** 480 - 1) / i) < 1e-6
    assert abs(finance.rule72(0.08)["exact"] - math.log(2) / math.log(1.08)) < 1e-12
    assert abs(finance.inflation(100, 0.03, 20)["real_value"] - 55.3676) < 1e-3


# ---------------- planner: hostile / sloppy LLM output ----------------
def _fin(plan, **kw):
    """Unit tests use tiny plans; the 'is this a complete video' guard is tested separately."""
    return planner.finalize(plan, strict=False, **kw)


def _plan(scenes, **kw):
    return {"topic": "t", "title": kw.get("title", "A title"), "description": kw.get("description", "Desc."),
            "tags": kw.get("tags", ["a"]), "scenes": scenes}


def test_numbers_parse_strictly():
    p = _fin(_plan([
        {"type": "growth", "principal": "$50,000", "rate": "7%", "years": "30", "monthly": 0, "narration": "a {final}."},
        {"type": "growth", "principal": "50k", "rate": 7, "years": 30, "narration": "b {final}."},
        {"type": "growth", "principal": 1000, "rate": 0.07, "years": 80, "narration": "Out of range. {final}."},
        {"type": "loan", "principal": "lots", "rate": 0.05, "years": 30, "narration": "Junk input."},
    ]))
    s = p["scenes"]
    assert s[0]["params"] == {"principal": 50000, "rate": 0.07, "years": 30, "monthly": 0}
    assert s[1]["params"]["principal"] == 50000 and s[1]["params"]["rate"] == 0.07
    assert s[2]["type"] == "point" and "{" not in s[2]["narration"]   # 80 years refused, not clamped
    assert s[3]["type"] == "point"


def test_placeholders_never_crash_or_leak():
    p = _fin(_plan([
        {"type": "hook", "text": "Ends with *{ratio}* the money", "narration": "Stray } brace and {0} and {final:.2f} here. Fine."},
        {"type": "compare_growth", "items": [{"label": "A", "rate": 0.07, "years": 40, "monthly": 300},
                                             {"label": "B", "rate": 0.07, "years": 30, "monthly": 300}],
         "narration": "Gap is {gap}. Unknown {nope} goes. Ratio {ratio}."},
        {"type": "outro", "text": "Bye", "narration": "Follow."},
    ], title="Earn {ratio} more", description="Up to {gap} more <script>"))
    for s in p["scenes"]:
        assert "{" not in s["narration"] and "}" not in s["narration"]
    assert p["scenes"][0]["text"] == "Ends with *2.2 times* the money"   # hook can use a later scene's result
    assert "Unknown" not in p["scenes"][1]["narration"] and "2.2 times" in p["scenes"][1]["narration"]
    assert p["title"] == "Earn 2.2 times more #Shorts"
    assert "<" not in p["description"] and "$421,453" in p["description"]
    assert config.__name__ and planner.DISCLAIMER in p["description"]


def test_title_falls_back_when_placeholder_unknown():
    p = _fin(_plan([{"type": "hook", "text": "x", "narration": "One."},
                                {"type": "point", "text": "y", "narration": "Two."},
                                {"type": "outro", "text": "z", "narration": "Three."}],
                               title="You'd have {final}"))
    assert p["title"] == "t #Shorts"


def test_garbage_scenes_and_tags():
    p = _fin(_plan(["not a scene", {"narration": "no type."}, {"type": "hook", "text": "h", "narration": "Hi."},
                                {"type": "point", "text": "p", "narration": "Point."}],
                               tags=["#Finance", "finance", "<b>x</b>", "y" * 200] + [f"t{i}" for i in range(40)]))
    assert [s["type"] for s in p["scenes"]] == ["point", "hook", "point", "outro"]
    assert p["tags"][0] == "Finance" and len(p["tags"]) <= 12 and sum(len(t) + 1 for t in p["tags"]) <= 400
    assert all("<" not in t for t in p["tags"])


def test_problems_flags_bad_structure():
    assert planner._problems({"scenes": "x"}) == ["'scenes' must be a non-empty list"]
    issues = planner._problems({"title": "t", "topic": "t", "scenes": [{"type": "point", "narration": "too short"}]})
    assert any("hook" in i for i in issues) and any("too thin" in i for i in issues) \
        and any("at most 10 scenes" in i for i in issues)
    # length itself is not a target: anything between the safety limits passes
    for n_words in (60, 120, 200):
        plan = {"title": "t", "topic": "t", "scenes": [{"type": "hook", "text": "h", "narration": "w " * (n_words - 20)},
                                                       {"type": "rule72", "rate": 0.07, "narration": "w " * 20}]}
        assert not any("too thin" in i or "runs too long" in i for i in planner._problems(plan))
    too_long = {"title": "t", "topic": "t", "scenes": [{"type": "hook", "text": "h", "narration": "w " * 280},
                                                       {"type": "rule72", "rate": 0.07, "narration": "w"}]}
    assert any("runs too long" in i for i in planner._problems(too_long))


def test_fallback_point_drops_numbers_it_no_longer_has(monkeypatch):
    monkeypatch.setattr(data_sources, "fred", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("offline")))
    p = _fin(_plan([{"type": "hook", "text": "h", "narration": "Hi."},
                                {"type": "fred_chart", "series": "CPIAUCSL", "title": "Real data",
                                 "narration": "Inflation matters. It was {latest} last month."},
                                {"type": "outro", "text": "o", "narration": "Bye."}]))
    assert p["scenes"][1] == {"type": "point", "narration": "Inflation matters.", "text": "Real data", "title": "",
                              "tone": "", "fallback_from": "fred_chart", "fallback_reason": "offline"}


def test_latex_sanity_check():
    good = planner.enrich_scene({"type": "equation", "latex": r"$A = P\left(1+\frac{r}{n}\right)^{nt}$",
                                 "narration": "x", "legend": [["P", "p"], "junk"]})
    assert good["type"] == "equation" and good["latex"].startswith("A =") and good["legend"] == [["P", "p"]]
    assert planner.enrich_scene({"type": "equation", "latex": r"x \leftarrow y", "narration": "x"})["type"] == "equation"
    for bad in [r"A = \frac{P}{", r"\left( x", r"a } b {"]:
        assert planner.enrich_scene({"type": "equation", "latex": bad, "narration": "x"})["type"] == "point"


def test_money_short_labels():
    assert [finance.money_short(v) for v in (394.3e9, 39.43e9, 2.1e9, 5e8, -8e8, 950)] == \
           ["$394B", "$39.4B", "$2.1B", "$500M", "-$800M", "$950"]


def test_make_plan_sends_problems_back(monkeypatch):
    cat = json.load(open(config.CATALOG_FILE))
    good_scenes = [{"type": "hook", "text": "h", "narration": "word " * 20}] + \
                  [{"type": "point", "text": "p", "narration": "word " * 20} for _ in range(3)] + \
                  [{"type": "rule72", "rate": 0.07, "narration": "word " * 20}] + \
                  [{"type": "outro", "text": "o", "narration": "word " * 10}]
    replies = iter([
        {"topic": "Compound interest basics", "title": "x", "scenes": [{"type": "point", "narration": "short"}]},
        {"topic": "Compound interest basics!", "title": "x", "scenes": good_scenes},   # too close to history
        {"topic": "Why credit card minimums trap you", "title": "x", "scenes": good_scenes},
    ])
    prompts = []
    monkeypatch.setattr(llm, "chat_json", lambda system, user, temperature=0.8, **k: prompts.append(user) or next(replies))
    plan = planner.make_plan(cat, [{"topic": "Compound interest basics", "category": "x"}], {})
    assert plan["topic"] == "Why credit card minimums trap you" and len(prompts) == 3
    assert "scene 1 must be type 'hook'" in prompts[1] and "too close to a past topic" in prompts[2]


# ---------------- data sources ----------------
def test_sec_annual_uses_fiscal_years_and_latest_filing():
    rows = [  # Apple-style Sept year-ends, comparatives repeated in later filings, quarterlies mixed in
        {"form": "10-K", "start": "2021-09-26", "end": "2022-09-24", "val": 394, "filed": "2022-10-28"},
        {"form": "10-K", "start": "2021-09-26", "end": "2022-09-24", "val": 394.3, "filed": "2023-11-03"},
        {"form": "10-K", "start": "2022-09-25", "end": "2023-09-30", "val": 383, "filed": "2023-11-03"},
        {"form": "10-Q", "start": "2023-10-01", "end": "2023-12-30", "val": 119, "filed": "2024-02-02"},
        {"form": "10-K", "start": "2023-07-02", "end": "2023-09-30", "val": 89, "filed": "2023-11-03"},  # a quarter
    ]
    assert data_sources._annual_by_fiscal_year(rows) == {2022: 394.3, 2023: 383}


def test_sp500_excluded_and_annual_series_supported():
    assert "SP500" not in data_sources.FRED_SERIES
    assert data_sources.FRED_SERIES["MEHOINUSA672N"]["freq"] == "a"


# ---------------- llm client ----------------
class _Resp:
    def __init__(self, status=200, body=None, headers=None):
        self.status_code, self._body, self.headers = status, body or {}, headers or {}
        self.text = json.dumps(self._body)
        self.ok = status < 400

    def json(self):
        return self._body

    def raise_for_status(self):
        if not self.ok:
            raise RuntimeError(f"HTTP {self.status_code}")


def test_llm_handles_rate_limit_truncation_and_dead_model(monkeypatch):
    monkeypatch.setattr(config, "GROQ_API_KEY", "x")
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    llm.available_models.cache_clear()
    monkeypatch.setattr(llm.requests, "get", lambda *a, **k: _Resp(body={"data": [{"id": "openai/gpt-oss-120b"}]}))
    sent = []
    replies = iter([
        _Resp(429, headers={"retry-after": "5"}),
        _Resp(body={"choices": [{"finish_reason": "length", "message": {"content": "{\"a\""}}]}),
        _Resp(body={"choices": [{"finish_reason": "stop", "message": {"content": "<think>x</think>{\"ok\": 1}"}}]}),
    ])

    def post(url, json=None, **k):
        sent.append(json)
        return next(replies)

    monkeypatch.setattr(llm.requests, "post", post)
    assert llm.chat_json("sys", "user") == {"ok": 1}
    assert all(b["model"] == "openai/gpt-oss-120b" for b in sent)        # qwen not listed -> never tried
    assert sent[0]["max_completion_tokens"] >= 3000 and "reasoning_format" not in sent[0]
    assert sent[1]["reasoning_effort"] == "medium" and sent[2]["reasoning_effort"] == "low"


# ---------------- voice ----------------
def test_tts_chunks_fit_orpheus_limit():
    from bot import tts
    text = ("Put three hundred dollars a month away at seven percent from age twenty five, and by sixty five you "
            "would have a remarkably large amount of money, far more than you contributed, thanks to compounding "
            "over four decades. Short one.")
    prefix = "[authoritatively] "
    chunks = tts._chunks(text, 200 - len(prefix))
    assert all(len(prefix + c) <= 200 for c in chunks)
    assert " ".join(chunks).split() == text.split()            # nothing dropped or duplicated
    assert tts._chunks("x" * 450, 100) == ["x" * 100] * 4 + ["x" * 50]   # no infinite loop on one huge word


def test_orpheus_requests_respect_limit(monkeypatch, tmp_path):
    from bot import tts
    monkeypatch.setattr(config, "GROQ_API_KEY", "x")
    monkeypatch.setattr(config, "ORPHEUS_MIN_GAP_S", 0)
    sent = []

    def post(url, json=None, **k):
        sent.append(json["input"])
        raise RuntimeError("stop after capturing the first request")

    monkeypatch.setattr(tts.requests, "post", post)
    with pytest.raises(RuntimeError):
        tts._orpheus("word " * 60, "authoritatively", tmp_path / "v.wav")
    assert len(sent[0]) <= 200 and sent[0].startswith("[authoritatively] ")


def test_voice_failure_stops_the_run_instead_of_switching_voice(monkeypatch, tmp_path):
    """The channel always sounds the same: no fallback voice, ever."""
    import main
    calls = []

    def fake(text, path, tone):
        calls.append(text)
        if len(calls) == 3:
            raise RuntimeError("Orpheus daily limit reached")
        return 1.0, [], "orpheus"

    monkeypatch.setattr(main.tts, "synthesize", fake)
    with pytest.raises(RuntimeError, match="daily limit"):
        main.voice_all([{"narration": "a"}] * 4, tmp_path)
    assert len(calls) == 3                                   # stopped at the failure, no second voice tried
    calls.clear()
    monkeypatch.setattr(main.tts, "synthesize", lambda text, path, tone: (1.0, [], "orpheus"))
    assert main.voice_all([{"narration": "a"}] * 2, tmp_path)[1] == "orpheus"


def test_missing_key_is_an_error_not_a_different_voice(monkeypatch, tmp_path):
    from bot import tts
    monkeypatch.setattr(config, "GROQ_API_KEY", "")
    monkeypatch.setattr(config, "TTS_ENGINE", "orpheus")
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        tts.synthesize("hi", tmp_path / "x.wav", "")
    assert not hasattr(tts, "_kokoro") and not hasattr(tts, "_edge")


def test_orpheus_daily_limit_fails_fast(monkeypatch, tmp_path):
    from bot import tts
    monkeypatch.setattr(config, "GROQ_API_KEY", "x")
    monkeypatch.setattr(config, "ORPHEUS_MIN_GAP_S", 0)
    slept = []
    monkeypatch.setattr(tts.time, "sleep", lambda s: slept.append(s))
    monkeypatch.setattr(tts.requests, "post", lambda *a, **k: _Resp(429, headers={"retry-after": "3600"}))
    with pytest.raises(RuntimeError, match="daily limit"):
        tts._orpheus("Hello there.", "excited", tmp_path / "v.wav")
    assert sum(slept) < 10


# ---------------- analytics ----------------
def test_analytics_windows_lag_and_privacy(monkeypatch):
    today = dt.date.today()
    hist = [{"video_id": f"v{i}", "title": f"T{i}", "category": "c1" if i % 2 else "c2", "hook_style": "q",
             "primary_format": "growth", "uses_real_data": False, "length_bucket": "mid"} for i in range(7)]
    pub = {f"v{i}": (today - dt.timedelta(days=d)).isoformat() + "T10:00:00Z"
           for i, d in enumerate([30, 20, 12, 8, 7, 3, 10])}
    privacy = {f"v{i}": "public" for i in range(7)} | {"v6": "private"}
    calls = []
    fake = types.SimpleNamespace(
        video_details=lambda ids: {v: {"privacy": privacy[v], "published_at": pub[v], "views": 0, "likes": 0,
                                       "comments": 0} for v in ids},
        window_metrics=lambda vid, s, e: calls.append((vid, s, e)) or {
            "views": 1000 * (1 + int(vid[1:]) % 2), "avg_view_pct": 70.0, "likes": 10, "comments": 1, "shares": 0,
            "subs": 0})
    import sys
    monkeypatch.setitem(sys.modules, "bot.youtube", fake)
    ins = analytics.update(hist)
    measured = {c[0] for c in calls}
    assert measured == {"v0", "v1", "v2", "v3", "v4"}        # v5 too new, v6 private
    for vid, s, e in calls:                                    # every window is exactly 4 days from publish
        assert (dt.date.fromisoformat(e) - dt.date.fromisoformat(s)).days == 3
    assert ins["n_scored"] == 5 and ins["by_category"]["c1"]["mean_score"] > ins["by_category"]["c2"]["mean_score"]
    calls.clear()
    analytics.update(hist)
    assert calls == []                                         # cached in history, never re-queried


def test_explore_exploit_prefers_winning_hooks_but_keeps_exploring():
    cat = json.load(open(config.CATALOG_FILE))
    ins = {"by_hook_style": {"question": {"shrunk_score": 0.6}, "myth_bust": {"shrunk_score": -0.4}}}
    picks = [planner.choose_brief(cat, [], ins)["hook_style"] for _ in range(2000)]
    assert picks.count("question") > picks.count("what_if") > picks.count("myth_bust") > 0


def test_curriculum_runs_in_order_with_parts_back_to_back():
    cat = json.load(open(config.CATALOG_FILE))
    ids = [l["id"] for l in cat["lessons"]]
    assert len(ids) == len(set(ids)) and all(l["area"] in cat["areas"] for l in cat["lessons"])
    assert all(l["after"] in ids for l in cat["lessons"] if l.get("after"))
    history = []
    for _ in range(len(ids)):
        lesson, n = planner.next_lesson(cat, history)
        history.append({"lesson": lesson["id"], "category": lesson["area"], "topic": lesson["title"]})
    order = [h["lesson"] for h in history]
    assert sorted(order) == sorted(ids)                          # every lesson once, before any repeats
    assert order[0] == "tvm-fv" and order[1] == "econ-inflation"  # areas take turns, in curriculum order
    for l in cat["lessons"]:
        if l.get("after"):                                       # part 2 straight after part 1
            assert order.index(l["id"]) == order.index(l["after"]) + 1
    lesson, n = planner.next_lesson(cat, history)
    assert n == 1 and not lesson.get("after")                    # then round two, with fresh examples


# ---------------- spoken-script quality ----------------
def test_captions_join_symbols_to_the_right_word():
    from bot.assemble import normalize_words
    raw = [{"word": "like", "start": 0, "end": .2}, {"word": "$", "start": None, "end": None},
           {"word": "10", "start": .3, "end": .5}, {"word": "at", "start": .6, "end": .7},
           {"word": "6", "start": .8, "end": .9}, {"word": "%", "start": None, "end": None},
           {"word": "*nominal*", "start": 1, "end": 1.4}, {"word": ".", "start": None, "end": None},
           {"word": "(", "start": None, "end": None}, {"word": "real", "start": 1.5, "end": 1.8},
           {"word": ")", "start": None, "end": None}]
    assert [w["word"] for w in normalize_words(raw)] == ["like", "$10", "at", "6%", "nominal.", "(real)"]
    # Whisper-style words (all timed) pass through untouched apart from markdown
    assert [w["word"] for w in normalize_words([{"word": " $1,819.", "start": 0, "end": 1}])] == ["$1,819."]


def test_speakable_cleans_what_the_voice_would_misread():
    s = planner.speakable
    assert s("The rate you see is *nominal*. It grows") == "The rate you see is nominal. It grows."
    assert s("about 1.3 times times in real terms") == "about 1.3 times in real terms."
    assert s("The formula is:") == "The formula is."
    assert s("Nominal ≠ real") == "Nominal isn't the same as real."
    assert s("A = B") == "A equals B."
    assert s("Profit — not revenue — matters") == "Profit, not revenue, matters."
    # short #11: a spaced en dash is a pause, not "to" ("8,116 dollars to a gap of...")
    assert s("the index at $8,116 – a gap of $27,833") == "the index at 8,116 dollars, a gap of 27,833 dollars."
    assert s("for 5–10 years, or $5–$10") == "for 5 to 10 years, or 5 dollars to 10 dollars."


def test_narration_problems_catch_the_first_video_mistakes():
    scenes = [
        {"type": "point", "narration": "The rate you see is *nominal*."},
        {"type": "equation", "narration": "The real return adjusts for inflation. The formula is:"},
        {"type": "compare_growth", "narration": "That's a {ratio} times gap."},
    ]
    issues = " | ".join(planner._narration_problems(scenes))
    assert "scene 1" in issues and "symbols" in issues
    assert "scene 2" in issues and "colon" in issues and "read the formula" in issues
    assert "scene 3" in issues and "already say 'times'" in issues


def test_real_return_uses_exact_fisher():
    r = finance.real_return(1000, 0.06, 0.03, 10)
    assert abs(r["nominal_final"] - 1000 * 1.06 ** 10) < 1e-9
    assert abs(r["real_rate"] - (1.06 / 1.03 - 1)) < 1e-12           # 2.91%, not the 3% shortcut
    assert abs(r["real_final"] - 1000 * (1.06 / 1.03) ** 10) < 1e-9
    p = _fin(_plan([
        {"type": "hook", "text": "h", "narration": "Hi."},
        {"type": "real_return", "principal": 1000, "nominal_rate": "6%", "inflation": 0.03, "years": 10,
         "narration": "Say inflation runs at {inflation}. Your {nominal_final} only buys what {real_final} buys today, "
                      "a real return of {real_rate}."},
        {"type": "outro", "text": "o", "narration": "Follow."}]))
    n = p["scenes"][1]["narration"]
    assert "3 percent" in n and "1,791 dollars" in n and "1,333 dollars" in n and "2.91 percent" in n


def _polish_scenes():
    p = {"type": "growth", "narration": "Put in $1,000 at 6% and you'd have {final}.",
         "params": {"principal": 1000.0, "rate": 0.06, "years": 10, "monthly": 0.0},
         "values": {"final": "$1,819", "principal": "$1,000"}}
    return [{"type": "hook", "text": "h", "narration": "Most people get inflation wrong. Let's fix that today."},
            p, {"type": "outro", "text": "Follow", "narration": "Follow for one money idea every day."}]


GOOD_REWRITE = ["Here's a money myth almost everyone believes, and it's quietly costing them.",
                "Say you put $1,000 in at 6 percent for ten years. You'd end up with {final}, and that's before "
                "anything sneaky happens to its value, so remember that number.",
                "Follow and I'll explain one money idea like this every single day, quick and simple."]


def _fake_review(monkeypatch, *answers):
    calls = []
    it = iter(answers)
    monkeypatch.setattr(llm, "chat_json", lambda system, user, **k: calls.append(user) or next(it))
    return calls


def test_review_accepts_good_rewrite_and_sees_real_values(monkeypatch):
    scenes, plan = _polish_scenes(), {"title": "Inflation basics", "topic": "t"}
    calls = _fake_review(monkeypatch, {"verdict": "ok", "problems": [], "narration": GOOD_REWRITE,
                                       "texts": ["null", None, None], "title": "null"})
    result = planner.review(scenes, {"final": "$1,819"}, plan)
    assert result["verdict"] == "ok" and scenes[1]["narration"] == GOOD_REWRITE[1]
    # regression for run #10: the fact-checker only fixes narration; on-screen text and title are never touched
    assert scenes[0]["text"] == "h" and plan["title"] == "Inflation basics"
    assert "you'd have $1,819" in calls[0]                       # the checker reads the script with real numbers


@pytest.mark.parametrize("bad", [
    ["one", "two"],                                                                    # wrong count
    ["Fine words here today.", "You'd have {total_paid}.", "Follow."],                 # placeholder that doesn't exist
    ["Fine words here today.", "You'd end up with $1,819 after ten years.", "Follow."],  # typed a computed number
])
def test_review_rewrite_that_breaks_rules_is_not_used(monkeypatch, bad):
    scenes = _polish_scenes()
    before = [s["narration"] for s in scenes]
    answer = {"verdict": "ok", "problems": [], "narration": bad}
    calls = _fake_review(monkeypatch, answer, answer)
    assert planner.review(scenes, {"final": "$1,819"}, {"title": "t"})["verdict"] == "ok-draft-kept"
    assert [s["narration"] for s in scenes] == before
    assert len(calls) == 2 and "broke these rules" in calls[1]     # it gets one chance to correct itself


def test_review_fixes_a_story_that_contradicts_the_numbers(monkeypatch):
    scenes, plan = _polish_scenes(), {"title": "Tech giants have thin margins", "topic": "t"}
    _fake_review(monkeypatch, {"verdict": "fixed", "problems": ["hook claimed thin margins; data shows 25%"],
                               "narration": GOOD_REWRITE})
    result = planner.review(scenes, {"final": "$1,819"}, plan)
    assert result == {"verdict": "fixed", "problems": ["hook claimed thin margins; data shows 25%"]}
    assert scenes[1]["narration"] == GOOD_REWRITE[1]


def test_review_rejects_broken_premise_or_unfixable_draft(monkeypatch):
    _fake_review(monkeypatch, {"verdict": "broken", "problems": ["the chart shows the opposite"]})
    with pytest.raises(planner.PlanError, match="opposite"):
        planner.review(_polish_scenes(), {"final": "$1,819"}, {"title": "t"})
    bad = {"verdict": "fixed", "problems": ["claim was false"], "narration": ["too", "short"]}
    _fake_review(monkeypatch, bad, bad)
    with pytest.raises(planner.PlanError, match="couldn't fix"):
        planner.review(_polish_scenes(), {"final": "$1,819"}, {"title": "t"})


def test_review_unavailable_keeps_draft(monkeypatch):
    def down(*a, **k):
        raise RuntimeError("rate limited")
    monkeypatch.setattr(llm, "chat_json", down)
    scenes = _polish_scenes()
    assert planner.review(scenes, {"final": "$1,819"}, {"title": "t"})["verdict"] == "skipped"


def test_rejected_plan_feedback_reaches_the_next_draft(monkeypatch):
    cat = json.load(open(config.CATALOG_FILE))
    prompts = []

    def chat(system, user, **k):
        prompts.append(user)
        return {"topic": "x", "title": "x", "scenes": []}

    monkeypatch.setattr(llm, "chat_json", chat)
    brief = {"category": "fsa", "lesson": "fsa-net-margin", "hook_style": "myth_bust", "mode": "retry"}
    plan = planner.make_plan(cat, [], {}, feedback="the numbers contradict the premise", brief=brief)
    assert "rejected: the numbers contradict the premise" in prompts[0]
    assert "Lesson: Net profit margin" in prompts[0]
    assert plan["category"] == "fsa" and plan["hook_style"] == "myth_bust" and plan["lesson"] == "fsa-net-margin"


def test_fact_checker_sees_what_charts_show(monkeypatch):
    monkeypatch.setattr(data_sources, "sec_compare", _fake_sec_compare)
    s = planner.enrich_scene({"type": "company_compare", "tickers": ["AAPL", "WMT"], "metric": "net_margin",
                              "narration": "{name_1} keeps {value_1}."})
    brief = planner._scene_brief(2, s, {})
    assert brief["chart_shows"]["bars"] == ["Apple (FY25): 26.9%", "Walmart (FY26): 2.9%"]
    assert brief["as_heard"] == "Apple keeps 26.9%."


def test_placeholders_with_underscores_are_not_flagged():
    scenes = [{"type": "compare_growth", "narration": "You'd finish with {final_1} versus {final_2}, or {multiple_1}."},
              {"type": "real_return", "narration": "That only buys what {real_final} buys today."}]
    assert planner._narration_problems(scenes) == []
    assert planner._narration_problems([{"type": "point", "narration": "r_nom is the rate."}])  # real underscore


def test_bad_retry_never_replaces_a_better_draft(monkeypatch):
    """Regression for run #2: attempt 3 came back with no narration and was used anyway."""
    cat = json.load(open(config.CATALOG_FILE))
    good = [{"type": "hook", "text": "h", "narration": "word " * 20}] + \
           [{"type": "point", "text": "p", "narration": "word " * 20} for _ in range(3)] + \
           [{"type": "rule72", "rate": 0.07, "narration": "word " * 20}] + \
           [{"type": "outro", "text": "Follow", "narration": "Follow " + "word " * 9}]
    almost = {"topic": "A", "title": "x", "scenes": [dict(s) for s in good]}
    almost["scenes"][2]["narration"] = "This one says Apple made $383 billion " + "word " * 14   # a serious problem
    empty = {"topic": "A", "title": "x", "scenes": [{"type": s["type"], "text": "t"} for s in good]}
    replies = iter([almost, almost, empty])
    prompts = []
    monkeypatch.setattr(llm, "chat_json", lambda system, user, temperature=0.8, **k: prompts.append(user) or next(replies))
    plan = planner.make_plan(cat, [], {})
    assert plan["scenes"][0]["narration"].startswith("word")          # kept the draft with narration
    assert '"narration"' in prompts[2]                                 # retries see the best draft, not a blank slate


# ---------------- run #3 regressions: lost hook, changing sign-off, number slots with no calculator ----------------
RUN3_DRAFT = {"topic": "Cash vs Profit", "title": "Big cash doesn't mean big profit", "description": "d",
              "scenes": [
                  {"type": "hook", "text": "Cash ≠ profit",
                   "narration": "Did you know a company can generate {multiple} of cash compared to its net profit?"},
                  {"type": "point", "text": "Real money moving", "narration": "Cash flow is the real money " + "w " * 15},
                  {"type": "point", "text": "Scenario",
                   "narration": "Picture a retailer that collects {multiple} of that profit as cash."},
                  {"type": "equation", "latex": "x", "narration": "Operating cash flow equals " + "w " * 20},
                  {"type": "outro", "text": "One accounting tip daily. Follow.",
                   "narration": "One accounting tip daily. Follow."}]}


def test_number_slot_without_calculator_is_sent_back():
    issues = planner._problems(RUN3_DRAFT)
    assert any("scene 1 uses {multiple}, but no scene in this video calculates it" in i for i in issues)
    assert any("scene 3 uses {multiple}" in i for i in issues)
    assert any("calculator or real-data chart" in i for i in issues)
    # and these count as serious, so a draft with them is never preferred over a clean one
    soft = set(planner._narration_problems(RUN3_DRAFT["scenes"]))
    assert all(i not in soft for i in issues if "{multiple}" in i)


def test_video_that_loses_its_hook_is_rejected_not_rendered():
    with pytest.raises(planner.PlanError, match="hook"):
        planner.finalize(json.loads(json.dumps(RUN3_DRAFT)))


def test_sign_off_is_the_same_every_video():
    for outro in ["One accounting tip daily. Follow.", "Know real returns. Subscribe.", "",
                  "So inflation shrinks your gains, it doesn't erase them. Follow for more finance facts."]:
        p = _fin(_plan([{"type": "hook", "text": "h", "narration": "Hi there."},
                        {"type": "outro", "text": "anything", "narration": outro}]))
        o = p["scenes"][-1]
        assert o["type"] == "outro" and o["text"] == config.OUTRO_TEXT
        assert o["narration"].endswith(config.OUTRO_CTA)
        assert o["narration"].lower().count("follow") == 1 and "accounting" not in o["narration"]
    assert o["narration"].startswith("So inflation shrinks your gains")   # a real wrap-up line is kept
    # a plan with no outro at all still gets the sign-off
    p = _fin(_plan([{"type": "hook", "text": "h", "narration": "Hi."}, {"type": "point", "text": "p", "narration": "P."}]))
    assert p["scenes"][-1]["narration"] == config.OUTRO_CTA


def test_placeholder_list_matches_what_calculators_produce():
    """provided_placeholders() drives validation; it must never drift from finance.spoken_values()."""
    samples = [
        {"type": "growth", "principal": 1000, "rate": 0.07, "years": 10, "monthly": 100, "narration": "x"},
        {"type": "compare_growth", "narration": "x", "items": [{"label": "a", "principal": 100, "rate": 0.05, "years": 5},
                                                               {"label": "b", "principal": 100, "rate": 0.07, "years": 5}]},
        {"type": "real_return", "principal": 1000, "nominal_rate": 0.06, "inflation": 0.03, "years": 10, "narration": "x"},
        {"type": "present_value", "amount": 10000, "rate": 0.08, "years": 10, "narration": "x"},
        {"type": "loan", "principal": 300000, "rate": 0.065, "years": 30, "narration": "x"},
        {"type": "rule72", "rate": 0.08, "narration": "x"},
        {"type": "inflation", "amount": 100, "rate": 0.03, "years": 20, "narration": "x"},
    ]
    for s in samples:
        produced = set(planner.enrich_scene(dict(s))["values"])
        assert produced == planner.provided_placeholders([s]), s["type"]


def test_present_value():
    r = finance.present_value(10000, 0.08, 10)
    assert abs(r["present_value"] - 10000 / 1.08 ** 10) < 1e-9
    p = _fin(_plan([{"type": "hook", "text": "h", "narration": "Hi."},
                    {"type": "present_value", "amount": 10000, "rate": "8%", "years": 10,
                     "narration": "{amount} in {years} years is worth {present_value} today, {discount_share} less."}]))
    assert p["scenes"][1]["narration"] == "10,000 dollars in 10 years is worth 4,632 dollars today, 54 percent less."


def test_every_lesson_names_scene_types_that_exist():
    cat = json.load(open(config.CATALOG_FILE))
    for l in cat["lessons"]:
        assert any(t in l["teach"] for t in planner.DEMO_TYPES), l["id"]   # each lesson can show numbers


# ---------------- run #4 regressions: figures from memory, no year, "13 dollar billion" ----------------
def test_money_is_said_the_way_people_say_it():
    s = planner.speakable
    assert s("Walmart's net income was $13 billion") == "Walmart's net income was 13 billion dollars."
    assert s("a loss of -$2.5 billion") == "a loss of minus 2.5 billion dollars."
    assert s("It costs $13B") == "It costs 13 billion dollars."
    assert s("You'd have $1,819 and pay $1 fee") == "You'd have 1,819 dollars and pay 1 dollar fee."
    assert s("It falls to $55.37, from $100.00") == "It falls to 55 dollars and 37 cents, from 100 dollars."
    assert s("a real return of 2.91% at 6 %") == "a real return of 2.91 percent at 6 percent."


RUN4_DRAFT = {"topic": "Revenue vs profit", "title": "Apple made $383B but kept less than you think", "description": "d",
              "scenes": [
                  {"type": "hook", "text": "*Tech* profit myth", "narration": "You might think tech giants keep it all."},
                  {"type": "sec_chart", "ticker": "AAPL", "metric": "revenue",
                   "narration": "Apple reported revenue of $383 billion in its latest filing."},
                  {"type": "point", "text": "Walmart", "narration": "Walmart's net income was $13 billion."},
                  {"type": "growth", "principal": 1000, "rate": "7%", "years": 30,
                   "narration": "Put $1,000 in at 7% for 30 years, starting at age 25, in an S&P 500 fund."},
              ]}


def test_figures_typed_from_memory_are_sent_back():
    issues = " | ".join(planner._problems(RUN4_DRAFT))
    assert "scene 2 types $383 billion itself" in issues
    assert "scene 3 types $13 billion itself" in issues
    assert "the title types $383B itself" in issues
    assert "scene 4 types" not in issues          # calculator inputs, ages and 'S&P 500' are fine


def test_typed_figures_never_reach_the_video(monkeypatch):
    monkeypatch.setattr(data_sources, "sec", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("offline")))
    draft = json.loads(json.dumps(RUN4_DRAFT))
    draft["scenes"][0]["text"] = "Apple kept *$94 billion*"
    p = _fin(draft)
    spoken = " ".join(s["narration"] for s in p["scenes"])
    assert "383" not in spoken and "13 billion" not in spoken and "1,000 dollars" in spoken
    assert "94" not in p["scenes"][0]["text"] and "383" not in p["title"]


def _fake_sec_compare(companies, metric):
    return {"kind": "compare", "label": "Net profit margin", "unit": "%", "names": ["Apple", "Walmart"],
            "years": [2025, 2026], "values": [26.9, 2.9], "source": data_sources.SEC_SOURCE}


def _fake_sec(company, metric, years=5):
    return {"kind": "bars", "label": "Apple revenue", "unit": "$", "name": "Apple", "labels": ["FY21", "FY25"],
            "years": [2021, 2025], "values": [365.8e9, 416.2e9], "source": data_sources.SEC_SOURCE}


def _fake_fred(series, years=10):
    return {"kind": "series", "label": "US unemployment rate", "unit": "%", "freq": "m",
            "dates": ["2016-01-01", "2026-09-01"], "values": [4.9, 4.3], "source": "Source: BLS via FRED"}


def test_year_is_always_said_for_real_data(monkeypatch):
    monkeypatch.setattr(data_sources, "sec", _fake_sec)
    monkeypatch.setattr(data_sources, "sec_compare", _fake_sec_compare)
    monkeypatch.setattr(data_sources, "fred", _fake_fred)
    p = _fin(_plan([
        {"type": "hook", "text": "h", "narration": "Hi."},
        {"type": "sec_chart", "ticker": "Apple", "metric": "revenue", "narration": "{name} brought in {latest}."},
        {"type": "company_compare", "tickers": ["AAPL", "WMT"], "metric": "net_margin",
         "narration": "{name_1} keeps {value_1} of sales as profit, {name_2} keeps {value_2}."},
        {"type": "fred_chart", "series": "UNRATE", "narration": "Unemployment went from {start} to {latest}."},
        {"type": "sec_chart", "ticker": "AAPL", "metric": "revenue",
         "narration": "In {latest_year}, revenue hit {latest}."}]))
    n = [s["narration"] for s in p["scenes"]]
    assert n[1] == "Apple brought in 416.2 billion dollars. That's for fiscal 2025."
    assert n[2] == ("Apple keeps 26.9 percent of sales as profit, Walmart keeps 2.9 percent. Those are each company's "
                    "latest full year, fiscal 2025 for Apple and fiscal 2026 for Walmart.")
    assert n[3] == "Unemployment went from 4.9 percent to 4.3 percent. That's from 2016 to September 2026."
    assert n[4] == "In fiscal 2025, revenue hit 416.2 billion dollars."         # already said: nothing added
    issues = planner._narration_problems([{"type": "sec_chart", "narration": "Revenue hit {latest}."}])
    assert issues and "which year" in issues[0]


def test_placeholders_for_data_scenes_match(monkeypatch):
    monkeypatch.setattr(data_sources, "sec", _fake_sec)
    monkeypatch.setattr(data_sources, "sec_compare", _fake_sec_compare)
    monkeypatch.setattr(data_sources, "fred", _fake_fred)
    for s in [{"type": "sec_chart", "ticker": "AAPL", "metric": "revenue", "narration": "x"},
              {"type": "company_compare", "tickers": ["AAPL", "WMT"], "metric": "net_margin", "narration": "x"},
              {"type": "fred_chart", "series": "UNRATE", "narration": "x"}]:
        assert set(planner.enrich_scene(dict(s))["values"]) == planner.provided_placeholders([s]), s["type"]


def test_company_lookup_by_name_and_margins(monkeypatch):
    monkeypatch.setattr(data_sources, "_sec_tickers", lambda: {
        "AAPL": (320193, "Apple Inc."), "APLE": (1418121, "Apple Hospitality REIT, Inc."),
        "WMT": (104169, "Walmart Inc."), "BRK-B": (1067983, "BERKSHIRE HATHAWAY INC")})
    assert data_sources.resolve_ticker("Apple")[0] == "AAPL"
    assert data_sources.resolve_ticker("walmart")[0] == "WMT"
    assert data_sources.resolve_ticker("brk.b")[0] == "BRK-B"
    with pytest.raises(ValueError):
        data_sources.resolve_ticker("")
    y = dt.date.today().year

    def facts(cik):
        def rows(vals):
            return {"units": {"USD": [{"form": "10-K", "start": f"{yr - 1}-10-01", "end": f"{yr}-09-30", "val": v,
                                       "filed": f"{yr}-11-01"} for yr, v in vals.items()]}}
        return {"RevenueFromContractWithCustomerExcludingAssessedTax": rows({y - 2: 400.0, y - 1: 500.0}),
                "NetIncomeLoss": rows({y - 3: 50.0, y - 2: 100.0, y - 1: 125.0})}

    monkeypatch.setattr(data_sources, "_company_facts", facts)
    c = data_sources.company_series("AAPL", "net_margin")
    assert c["unit"] == "%" and c["series"] == {y - 2: 25.0, y - 1: 25.0}   # only years with both figures
    cmp = data_sources.sec_compare(["AAPL", "WMT"], "revenue")
    assert cmp["names"] == ["Apple", "Walmart"] and cmp["years"] == [y - 1, y - 1]


def test_year_sentence_not_repeated_across_scenes(monkeypatch):
    monkeypatch.setattr(data_sources, "sec_compare", _fake_sec_compare)
    p = _fin(_plan([
        {"type": "hook", "text": "h", "narration": "Hi."},
        {"type": "company_compare", "tickers": ["AAPL", "WMT"], "metric": "revenue",
         "narration": "{name_2} sold more: {value_2}."},
        {"type": "company_compare", "tickers": ["AAPL", "WMT"], "metric": "net_margin",
         "narration": "But {name_1} keeps {value_1}."}]))
    said = " ".join(s["narration"] for s in p["scenes"])
    assert said.count("latest full year") == 1


def test_ages_and_counts_are_not_mistaken_for_facts():
    allowed = planner._allowed_numbers([])
    assert planner._unjustified("Start at 25 vs 35, retire by 65, over 40 years, top 3 tips", allowed) == []
    assert planner._unjustified("Inflation hit 9.1% in 2022 and Apple made $94B", allowed) == ["9.1%", "2022", "$94B"]


def test_auto_fixable_wording_does_not_block_a_fact_check_fix(monkeypatch):
    scenes, plan = _polish_scenes(), {"title": "t"}
    fixed = list(GOOD_REWRITE)
    fixed[0] = "Here's a *money myth* almost everyone believes, and it's quietly costing them:"
    _fake_review(monkeypatch, {"verdict": "fixed", "problems": ["x"], "narration": fixed})
    assert planner.review(scenes, {"final": "$1,819"}, plan)["verdict"] == "fixed"
    assert planner.speakable(scenes[0]["narration"]).endswith("quietly costing them.")
    assert "*" not in planner.speakable(scenes[0]["narration"])


def test_wording_issues_alone_dont_trigger_redrafts(monkeypatch):
    cat = json.load(open(config.CATALOG_FILE))
    draft = {"topic": "A fresh topic", "title": "x", "scenes":
             [{"type": "hook", "text": "h", "narration": "word " * 20}] +
             [{"type": "point", "text": "Returns earn returns", "narration": "Here it is: " + "word " * 18} for _ in range(3)] +
             [{"type": "rule72", "rate": 0.07, "narration": "word " * 20}, {"type": "outro", "narration": "word " * 10}]}
    calls = _fake_review(monkeypatch, draft, draft, draft)
    planner.make_plan(cat, [], {})
    assert len(calls) == 1


def test_money_before_a_comma_and_voice_chunks():
    assert planner.speakable("It's $10,000, then $5,537, so") == "It's 10,000 dollars, then 5,537 dollars, so."
    from bot import tts
    chunks = tts._chunks("One. Two three. Four five six.", 190)
    assert chunks == ["One. Two three. Four five six."]          # one request, natural flow


def test_year_not_repeated_for_same_company_year(monkeypatch):
    monkeypatch.setattr(data_sources, "sec", _fake_sec)
    p = _fin(_plan([{"type": "hook", "text": "h", "narration": "Hi."},
                    {"type": "sec_chart", "ticker": "AAPL", "metric": "revenue", "narration": "Revenue was {latest} in {latest_year}."},
                    {"type": "sec_chart", "ticker": "AAPL", "metric": "net_income", "narration": "Profit that year was {latest}."}]))
    assert "That's for" not in p["scenes"][2]["narration"]


def test_rates_and_prices_from_memory_are_caught_even_when_small():
    allowed = planner._allowed_numbers([{"type": "growth", "principal": 1000, "rate": 0.06, "years": 10}])
    assert planner._unjustified("Mortgage rates are near 7% and a coffee costs $5.", allowed) == ["7%", "$5"]
    assert planner._unjustified("Grow $1,000 at 6% for 10 years; every $1 counts, not 0% or 100%.", allowed) == []


def test_year_is_said_per_company(monkeypatch):
    def sec(company, metric, years=5):
        name = "Apple" if company == "AAPL" else "Xyz"
        return {**_fake_sec(company, metric), "name": name, "label": f"{name} {metric}"}
    monkeypatch.setattr(data_sources, "sec", sec)
    p = _fin(_plan([{"type": "hook", "text": "h", "narration": "Hi."},
                    {"type": "sec_chart", "ticker": "AAPL", "metric": "revenue", "narration": "Revenue was {latest} in {latest_year}."},
                    {"type": "sec_chart", "ticker": "XYZ", "metric": "net_income", "narration": "Xyz made {latest}."},
                    {"type": "sec_chart", "ticker": "XYZ", "metric": "revenue", "narration": "Its sales hit {latest}."}]))
    n = [s["narration"] for s in p["scenes"]]
    assert n[2].endswith("That's for fiscal 2025.")      # different company: its year is said
    assert "That's for" not in n[3]                       # same company again: not repeated


def test_one_scene_cannot_carry_a_long_monologue():
    plan = {"title": "t", "topic": "t", "scenes": [
        {"type": "hook", "text": "h", "narration": "w " * 20},
        {"type": "real_return", "principal": 10000, "nominal_rate": 0.07, "inflation": 0.03, "years": 20,
         "narration": "w " * 60}]}
    assert any("scene 2 has 60 words" in i for i in planner._problems(plan))


def test_untimed_words_survive_the_whole_caption_path(tmp_path):
    """Regression for run #8: untimed tokens (punctuation with no timing) crashed main.py when shifted."""
    import main
    from bot import assemble
    words = [{"word": "Invest", "start": 0.1, "end": 0.5}, {"word": "$", "start": None, "end": None},
                    {"word": "1,000", "start": 0.6, "end": 1.0}, {"word": ".", "start": None, "end": None}]
    shifted = main.shift_words(words, 10.0)
    assert shifted[0] == {"word": "Invest", "start": 10.1, "end": 10.5} and shifted[1]["start"] is None
    captions = tmp_path / "c.ass"
    assemble.write_captions(shifted, captions)
    text = captions.read_text()
    assert "$1,000." in text and "0:00:10.60" in text


def test_captions_always_fit_on_one_line(tmp_path):
    """Short #11: 'YOUR CONTRIBUTIONS ALONE.' wrapped to two lines and the top line sat on the chart's axis."""
    from bot import assemble
    text = "That's a 3.4 times growth from your contributions alone, compared with diversification."
    words = [{"word": w, "start": i * 0.4, "end": i * 0.4 + 0.35} for i, w in enumerate(text.split())]
    path = tmp_path / "c.ass"
    assemble.write_captions(words, path)
    shown = {re.sub(r"\{[^}]*\}", "", line.split(",,0,0,0,,", 1)[1])
             for line in path.read_text().splitlines() if line.startswith("Dialogue:")}
    assert "YOUR CONTRIBUTIONS" in shown and "ALONE," in shown
    assert all(len(c) <= 18 or " " not in c for c in shown)
    assert " ".join(sorted(shown, key=lambda c: text.upper().index(c))) == text.upper()


def test_edge_silence_is_trimmed_and_timings_follow(tmp_path):
    """Regression for run #9: ~0.4 s of silence at each end of a clip gave ~1.3 s of dead air between scenes."""
    import wave
    import numpy as np
    from bot import tts
    rate = 44100
    speech = (np.sin(np.linspace(0, 800 * np.pi, rate)) * 12000).astype("<i2")      # 1 s of 'speech'
    silence = np.zeros(int(0.5 * rate), dtype="<i2")
    mono = np.concatenate([silence, speech, silence])
    path = tmp_path / "v.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2), w.setsampwidth(2), w.setframerate(rate)
        w.writeframes(np.repeat(mono[:, None], 2, axis=1).tobytes())
    length, words = tts._trim_edges(path, [{"word": "hi", "start": 0.6, "end": 1.0},
                                           {"word": "$", "start": None, "end": None}])
    assert abs(length - (1.0 + tts.LEAD_KEEP_S + tts.TAIL_KEEP_S)) < 0.01
    assert abs(words[0]["start"] - (0.6 - 0.5 + tts.LEAD_KEEP_S)) < 0.01 and words[1]["start"] is None
    assert abs(tts.duration(path) - length) < 0.01


# ---------------- run #9 regressions ----------------
def test_numbers_written_in_words_are_checked_too():
    allowed = planner._allowed_numbers([{"type": "inflation", "amount": 10000, "rate": 0.03, "years": 20}])
    text = "Start with ten thousand dollars at three percent for twenty years. Rates are near seven percent."
    assert planner._unjustified(text, allowed) == ["seven percent"]
    from_memory = "Apple made ninety-four billion dollars."
    assert planner._unjustified(from_memory, allowed) == ["ninety-four billion dollars"]


def test_spelled_out_results_must_match_the_real_values(monkeypatch):
    base = [{"type": "hook", "text": "h", "narration": "Hi."},
            {"type": "inflation", "amount": 10000, "rate": 0.03, "years": 20, "narration": "Let's see."}]
    right = "Your money buys only five thousand five hundred thirty-seven dollars of today's goods."
    wrong = "Your money buys only six thousand two hundred dollars of today's goods."
    p = _fin(_plan(base + [{"type": "point", "text": "p", "narration": right}]))
    assert "five thousand five hundred thirty-seven dollars" in p["scenes"][2]["narration"]
    p = _fin(_plan(base + [{"type": "point", "text": "p", "narration": wrong + " Inflation adds up."}]))
    assert "six thousand" not in p["scenes"][2]["narration"]


def test_same_calculator_twice_in_a_row_continues_instead_of_replaying():
    calc = {"type": "inflation", "amount": 10000, "rate": 0.03, "years": 20}
    p = _fin(_plan([{"type": "hook", "text": "h", "narration": "Hi."},
                    {**calc, "narration": "Let's assume ten thousand dollars."},
                    {**calc, "narration": "It ends up worth {real_value}."},
                    {**calc, "rate": 0.05, "narration": "At five percent it's {real_value}."}]))
    assert [s.get("continues", False) for s in p["scenes"][:4]] == [False, False, True, False]


def test_calculator_with_unusable_inputs_is_sent_back():
    """Regression for run #10: 'inflation': '{latest}/100' turned the calculator into a text card."""
    plan = {"title": "t", "topic": "t", "scenes": [
        {"type": "hook", "text": "h", "narration": "w " * 30},
        {"type": "real_return", "principal": 1000, "nominal_rate": 0.05, "inflation": "{latest}/100", "years": 10,
         "narration": "w " * 30}]}
    issues = planner._problems(plan)
    assert any("scene 2 (real_return) has unusable inputs" in i for i in issues)
    plan["scenes"][1]["inflation"] = 0.03
    assert not any("unusable inputs" in i for i in planner._problems(plan))


# ---------------- exam-level calculators ----------------
def test_exam_calculators_match_textbook_answers():
    b = finance.bond(1000, 0.05, 0.06, 10)
    assert round(b["price"], 2) == 926.40 and b["status"] == "a discount"
    assert round(finance.bond(1000, 0.06, 0.08, 5, 2)["price"], 2) == 918.89          # semiannual
    assert round(finance.bond(1000, 0.10, 0.10, 3)["mac_duration"], 4) == 2.7355      # par bond, Macaulay
    assert finance.bond(1000, 0.08, 0.06, 5)["status"] == "a premium"
    n = finance.npv(0.10, [-1000, 300, 400, 500])
    assert round(n["npv"], 2) == -21.04 and abs(finance.npv(n["irr"], [-1000, 300, 400, 500])["npv"]) < 1e-6
    assert finance.npv(0.1, [-100, -10, -5])["irr"] is None
    assert abs(finance.capm(0.03, 1.2, 0.08)["expected_return"] - 0.09) < 1e-12
    assert abs(finance.wacc(600, 400, 0.12, 0.06, 0.25)["wacc"] - 0.09) < 1e-12
    assert round(finance.ddm(2, 0.10, 0.04)["value"], 2) == 34.67
    assert round(finance.ear(0.12, 12)["ear"], 6) == 0.126825
    p = finance.portfolio(0.08, 0.12, 0.2, 0.3, 0.0, 0.5)
    assert round(p["port_risk"], 5) == 0.18028 and abs(p["port_return"] - 0.10) < 1e-12
    assert finance.portfolio(0.08, 0.12, 0.2, 0.3, 1.0, 0.5)["risk_saved"] < 1e-12     # no benefit at correlation 1
    assert finance.option("call", "long", 100, 5, 120) == {"breakeven": 105, "max_loss": 5, "max_gain": None,
                                                           "profit_at": 15}
    assert finance.option("put", "short", 100, 5) == {"breakeven": 95, "max_loss": 95, "max_gain": 5}


EXAM_SCENES = [
    {"type": "ear", "stated_rate": 0.12, "periods": 12},
    {"type": "npv", "rate": 0.1, "cashflows": [-1000, 300, 400, 500]},
    {"type": "bond", "face": 1000, "coupon_rate": 0.05, "ytm": 0.06, "years": 10},
    {"type": "capm", "rf": 0.03, "beta": 1.2, "market_return": 0.08},
    {"type": "portfolio", "label_1": "Stocks", "return_1": 0.08, "risk_1": 0.2, "label_2": "Bonds", "return_2": 0.04,
     "risk_2": 0.08, "correlation": 0.2, "weight_1": 0.6},
    {"type": "wacc", "equity_value": 600, "debt_value": 400, "cost_equity": 0.12, "cost_debt": 0.06, "tax_rate": 0.25},
    {"type": "ddm", "dividend": 2, "required_return": 0.1, "growth_rate": 0.04},
    {"type": "option", "kind": "call", "position": "long", "strike": 100, "premium": 5, "price_at": 120},
]


def test_exam_calculators_offer_exactly_the_placeholders_the_prompt_promises():
    for spec in EXAM_SCENES:
        s = planner.enrich_scene({**spec, "narration": "x"})
        assert s["type"] == spec["type"]
        assert set(s["values"]) <= planner.CALC_PLACEHOLDERS[spec["type"]], spec["type"]
        assert set(s["values"]) | {"value_low", "value_high", "irr", "price_at", "profit_at"} >= \
            planner.CALC_PLACEHOLDERS[spec["type"]], spec["type"]


def test_exam_calculator_inputs_may_be_typed_but_results_may_not():
    allowed = planner._allowed_numbers(EXAM_SCENES)
    ok = "Say the coupon is 5 percent, the yield 6 percent, beta 1.2, a 60 percent weight so 40 percent in bonds."
    assert planner._unjustified(ok, allowed) == []
    assert planner._unjustified("so the bond is worth $926.40", allowed) == ["$926.40"]


def test_bad_exam_inputs_are_sent_back():
    bad = [{"type": "ddm", "dividend": 2, "required_return": 0.04, "growth_rate": 0.05},   # g above r
           {"type": "npv", "rate": 0.1, "cashflows": [1000, 300]},                         # no outlay
           {"type": "option", "kind": "swap", "strike": 100, "premium": 5},
           {"type": "bond", "coupon_rate": 0.05, "ytm": "{latest}", "years": 10}]
    issues = planner._input_problems(bad)
    assert len(issues) == 4 and all("unusable inputs" in i for i in issues)


# ---------------- run log regressions (Oct 26): text-only video, stuck lessons, one video a day ----------------
def test_a_video_whose_charts_all_failed_is_rewritten_not_published(monkeypatch):
    def down(company, metric):
        raise RuntimeError("SEC returned 403")
    monkeypatch.setattr(data_sources, "sec_compare", down)
    plan = _plan([{"type": "hook", "text": "h", "narration": "word " * 20},
                  {"type": "company_compare", "tickers": ["AAPL", "WMT"], "metric": "net_margin",
                   "narration": "word " * 20},
                  {"type": "point", "text": "p", "narration": "word " * 20},
                  {"type": "outro", "narration": "word " * 10}])
    with pytest.raises(planner.PlanError, match="text only: company_compare failed .*403"):
        planner.finalize(plan)


def test_a_lesson_that_keeps_failing_gives_the_next_one_a_turn():
    cat = json.load(open(config.CATALOG_FILE))
    first, _ = planner.next_lesson(cat, [])
    other, _ = planner.next_lesson(cat, [], skip={first["id"]})
    assert first["id"] == "tvm-fv" and other["id"] != first["id"]
    hist = [{"lesson": "cb-npv", "category": "corporate"}]       # part 1 done: part 2 is due
    assert planner.next_lesson(cat, hist)[0]["id"] == "cb-irr"
    assert planner.next_lesson(cat, hist, skip={"cb-irr"})[0]["id"] != "cb-irr"


def test_old_history_without_lessons_still_works():
    cat = json.load(open(config.CATALOG_FILE))
    old = [{"date": "2026-10-25", "video_id": "a", "title": "How Much Interest a $300k Mortgage Really Costs #Shorts",
            "topic": "mortgages", "category": "debt_and_loans", "hook_style": "surprising_number"}]
    assert planner.next_lesson(cat, old)[0]["id"] == "tvm-fv"
    assert planner.choose_brief(cat, old, {})["lesson"] == "tvm-fv"


def test_scheduled_retry_does_nothing_once_todays_video_is_up(monkeypatch, tmp_path, capsys):
    import main
    hist = tmp_path / "history.json"
    hist.write_text(json.dumps([{"date": main.today(), "video_id": "x", "title": "t"}]))
    monkeypatch.setattr(config, "HISTORY_FILE", hist)
    monkeypatch.setattr(config, "OUT_DIR", tmp_path / "out")
    monkeypatch.setattr(main.planner, "make_plan", lambda *a, **k: pytest.fail("should not plan"))
    monkeypatch.setattr(sys, "argv", ["main.py", "--once-a-day"])
    main.main()
    assert "already up" in capsys.readouterr().out


# ---------------- backup Groq key ----------------
def _two_keys(monkeypatch):
    monkeypatch.setattr(config, "GROQ_API_KEY", "k1")
    monkeypatch.setattr(config, "GROQ_API_KEY_2", "k2")
    monkeypatch.setattr(config, "ORPHEUS_MIN_GAP_S", 0)


def test_voice_moves_to_the_backup_key_and_stays_on_it(monkeypatch):
    from bot import tts
    _two_keys(monkeypatch)
    used = []

    def post(url, headers, json, timeout):
        used.append(headers["Authorization"][-2:])
        return _Resp(429, headers={"retry-after": "3600"}) if used[-1] == "k1" else \
            types.SimpleNamespace(ok=True, status_code=200, content=b"RIFF", text="")

    monkeypatch.setattr(tts.requests, "post", post)
    assert tts._speak("[excited] Hello.") == b"RIFF" and tts._speak("Again.") == b"RIFF"
    assert used == ["k1", "k2", "k2"]                 # same model and voice, so the channel sounds the same


def test_both_keys_used_up_stops_the_run(monkeypatch):
    from bot import tts
    _two_keys(monkeypatch)
    monkeypatch.setattr(tts.time, "sleep", lambda s: None)
    monkeypatch.setattr(tts.requests, "post", lambda *a, **k: _Resp(429, headers={"retry-after": "3600"}))
    with pytest.raises(RuntimeError, match="daily limit"):
        tts._speak("Hello.")


def test_backup_key_without_orpheus_terms_is_skipped(monkeypatch):
    from bot import tts
    _two_keys(monkeypatch)
    calls = []

    def post(url, headers, json, timeout):
        calls.append(headers["Authorization"][-2:])
        if calls[-1] == "k1":
            return _Resp(429, headers={"retry-after": "3600"})
        return _Resp(400, {"error": "The model requires terms acceptance"})

    monkeypatch.setattr(tts.requests, "post", post)
    with pytest.raises(RuntimeError, match="terms acceptance"):    # the log says exactly what to fix
        tts._speak("Hello.")
    assert calls == ["k1", "k2"]


def test_script_writer_and_captions_use_the_backup_key_too(monkeypatch, tmp_path):
    from bot import tts
    _two_keys(monkeypatch)
    monkeypatch.setattr(llm, "_model_chain", lambda: ["openai/gpt-oss-120b"])
    seen = []

    def post(url, headers=None, json=None, timeout=None, files=None, data=None):
        seen.append((url.rsplit("/", 1)[-1], headers["Authorization"][-2:]))
        if headers["Authorization"].endswith("k1"):
            return _Resp(429, headers={"retry-after": "7200"})
        if url.endswith("transcriptions"):
            return _Resp(200, {"words": [{"word": "hi", "start": 0.1, "end": 0.4}]})
        return _Resp(200, {"choices": [{"finish_reason": "stop", "message": {"content": '{"ok": 1}'}}]})

    monkeypatch.setattr(llm.requests, "post", post)
    monkeypatch.setattr(tts.requests, "post", post)
    assert llm.chat_json("s", "u") == {"ok": 1}
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"x")
    assert tts._whisper_words(audio) == [{"word": "hi", "start": 0.1, "end": 0.4}]
    assert seen == [("completions", "k1"), ("completions", "k2"), ("transcriptions", "k1"), ("transcriptions", "k2")]


def test_one_key_still_works_on_its_own(monkeypatch):
    monkeypatch.setattr(config, "GROQ_API_KEY", "k1")
    monkeypatch.setattr(config, "GROQ_API_KEY_2", "")
    assert keys.all_keys() == ["k1"] and keys.current("orpheus") == "k1"
    assert keys.give_up("orpheus", "k1", "test") is False
    monkeypatch.setattr(config, "GROQ_API_KEY_2", "k1")             # same key twice counts once
    assert keys.all_keys() == ["k1"]


# ---------------- short #17 regressions ----------------
def test_only_the_starred_letter_is_gold():
    from bot import scenes
    m = scenes.highlight_markup("The exponent *n* drives growth exponentially.", 16)
    assert m.count("<span") == 1 and ">n</span>" in m and "exponent" in m.replace("\n", " ")
    assert scenes.highlight_markup("Profit & *cash* <differ>", 30).startswith("Profit &amp; <span")


def test_lump_sum_growth_matches_the_fv_formula():
    assert round(finance.growth(1000, 0.06, 20)["final"], 2) == round(1000 * 1.06 ** 20, 2) == 3207.14
    i = 0.07 / 12
    assert abs(finance.growth(0, 0.07, 40, 300)["final"] - 300 * ((1 + i) ** 480 - 1) / i) < 1e-6   # monthly stays monthly


def test_data_reveal_hook_only_for_lessons_with_data():
    cat = json.load(open(config.CATALOG_FILE))
    hooks = {planner.choose_brief(cat, [], {})["hook_style"] for _ in range(300)}       # first lesson: future value
    assert "real_data_reveal" not in hooks
    hist = [{"lesson": "tvm-fv", "category": "quant"}]                                 # next: inflation, uses FRED
    assert "real_data_reveal" in {planner.choose_brief(cat, hist, {})["hook_style"] for _ in range(300)}


def test_a_lesson_with_new_calculators_goes_through_the_whole_script_pipeline(monkeypatch):
    """Draft -> checks -> fact-check (with the real computed numbers) -> finished plan, for an exam-level lesson."""
    cat = json.load(open(config.CATALOG_FILE))
    draft = {"topic": "Bond pricing", "title": "Bond pricing, part 1: why this bond costs {price}",
             "description": "Price is the present value of the cash flows.", "tags": ["bonds", "fixed income"],
             "scenes": [
                 {"type": "hook", "tone": "excited", "text": "What is this *bond* worth?",
                  "narration": "A bond pays you coupons and then its face value. So what should you pay for it today?"},
                 {"type": "equation", "tone": "authoritatively", "latex": r"P = \sum \frac{C}{(1+y)^t} + \frac{F}{(1+y)^n}",
                  "legend": [["C", "coupon"], ["y", "yield"], ["F", "face value"]],
                  "narration": "The price is the sum of each coupon divided by one plus the yield to the power of t, "
                               "plus the face value discounted the same way."},
                 {"type": "bond", "tone": "dramatic", "face": 1000, "coupon_rate": 0.05, "ytm": 0.06, "years": 10,
                  "narration": "Take a 10 year bond with a 5 percent coupon priced at a 6 percent yield. "
                               "It's worth {price}, so it trades at {status}."},
                 {"type": "npv", "tone": "cheerful", "rate": 0.06, "cashflows": [-900, 50, 50, 1050],
                  "narration": "Same idea as a project: discount every cash flow at 6 percent and the NPV is {npv}."},
                 {"type": "point", "tone": "serious", "text": "Coupon rate is not the yield",
                  "narration": "The exam trap is mixing up the coupon rate with the yield to maturity."},
                 {"type": "outro", "tone": "cheerful", "narration": "Price is the present value of every cash flow. Part 2 covers premiums and discounts."}]}

    def chat(system, user, **k):
        if system.startswith("You are the script editor and fact-checker"):
            heard = json.loads(user)["scenes"]
            return {"verdict": "ok", "problems": [], "narration": [s["draft_narration"] for s in heard]}
        return draft

    monkeypatch.setattr(llm, "chat_json", chat)
    raw = planner.make_plan(cat, [], {}, brief={"category": "fixed_income", "lesson": "fi-pricing",
                                                 "hook_style": "question", "mode": "test"})
    plan = planner.finalize(raw, polish_script=True)
    said = " ".join(s["narration"] for s in plan["scenes"])
    assert "926 dollars and 40 cents" in said and "a discount" in said and "73 dollars and 27 cents" in said
    assert plan["scenes"][-1]["narration"] == ("Price is the present value of every cash flow. Part 2 covers premiums "
                                               "and discounts. " + config.OUTRO_CTA)          # series line kept
    assert plan["title"].startswith("Bond pricing, part 1: why this bond costs $926.40")
    assert [s["tone"] for s in plan["scenes"]][4] == "professionally"                         # 'serious' mapped
    assert plan["review"]["verdict"] == "ok" and plan["lesson"] == "fi-pricing"


# ---------------- short #18 regressions ----------------
def test_highlighted_words_are_never_split_mid_word():
    from bot import scenes
    m = scenes.highlight_markup("Many think *simple interest* equals the whole picture", 13)
    assert "si\n" not in m and ">simple interest</span>" in m            # stays whole, and gold
    long = scenes.highlight_markup("Watch *the time value of money in action* today", 13)
    assert long.count("<span") == 1 and "action</span>" in long                # a long phrase wraps between words
    assert "exponentially." in scenes.highlight_markup("It grows exponentially.", 8)   # long word kept whole


def test_long_card_text_is_sent_back_and_never_cut_mid_word():
    plan = {"title": "t", "topic": "t", "scenes": [
        {"type": "hook", "text": "Many people think that simple interest is the whole picture of how money grows",
         "narration": "w " * 20},
        {"type": "point", "text": "The result is more than 1,000 dollars times 1.3 because each year's interest earns interest",
         "narration": "w " * 20},
        {"type": "growth", "principal": 1000, "rate": 0.06, "years": 5, "narration": "So it grows {multiple}."},
        {"type": "point", "text": "p", "narration": ""}]}
    issues = " | ".join(planner._problems(plan))
    assert "scene 1 on-screen text has 14 words" in issues and "scene 2 on-screen text has 15 words" in issues
    assert "scene 4 (point) has no narration" in issues
    s = planner.enrich_scene({"type": "point", "narration": "x", "text": "The result is more than $1,000 times 1.3 "
                              "because each year's interest earns interest, again and again"})
    assert s["text"].endswith("...") and "interes..." not in s["text"] and len(s["text"]) <= 93


def test_times_before_multiple_is_sent_back():
    plan = {"title": "t", "topic": "t", "scenes": [
        {"type": "hook", "text": "h", "narration": "w " * 20},
        {"type": "growth", "principal": 1000, "rate": 0.06, "years": 5,
         "narration": "That's more than {principal} times {multiple} because interest earns interest."}]}
    assert any("don't write 'times' before {multiple}" in i for i in planner._problems(plan))


def test_growth_compares_compounding_with_simple_interest():
    g = finance.growth(1000, 0.06, 5)
    assert round(g["simple_final"], 2) == 1300.0 and round(g["compound_extra"], 2) == 38.23
    assert finance.times(g["multiple"]) == "1.34 times"          # not '1.3 times', which is simple interest
    s = planner.enrich_scene({"type": "growth", "principal": 1000, "rate": 0.06, "years": 30, "narration": "x"})
    assert s["values"]["simple_final"] == "$2,800" and s["values"]["compound_extra"] == "$2,943"
    m = finance.growth(0, 0.12, 1, 100)                           # monthly: each deposit earns simple interest
    assert abs(m["simple_final"] - sum(100 * (1 + 0.12 * (1 - k / 12)) for k in range(1, 13))) < 1e-9


# ---------------- short #19 regressions ----------------
def test_every_lesson_comes_with_its_exam_trap_and_the_checker_sees_it(monkeypatch):
    cat = json.load(open(config.CATALOG_FILE))
    assert all("Exam trap:" in l["teach"] for l in cat["lessons"])
    seen = {}

    def chat(system, user, **k):
        if system.startswith("You are the script editor and fact-checker"):
            seen.update(json.loads(user))
            return {"verdict": "ok", "problems": [], "narration": [x["draft_narration"] for x in seen["scenes"]]}
        return {"topic": "FV", "title": "Future value", "scenes": [
            {"type": "hook", "text": "What will *$5,000* become?", "narration": "word " * 20},
            {"type": "growth", "principal": 5000, "rate": 0.06, "years": 25, "narration": "word " * 20},
            {"type": "point", "text": "Don't use simple interest", "narration": "word " * 20},
            {"type": "outro", "narration": "Compounding beats simple interest over long horizons."}]}

    monkeypatch.setattr(llm, "chat_json", chat)
    raw = planner.make_plan(cat, [], {}, brief={"category": "quant", "lesson": "tvm-fv", "hook_style": "question",
                                                 "mode": "t"})
    planner.finalize(raw, polish_script=True)
    assert "Exam trap: using simple interest" in seen["lesson"]
    assert "use that one; don't invent another" in planner.SYSTEM and "IS raising it to the power n" in planner.REVIEW_SYSTEM


def test_formulas_on_text_cards_are_sent_back():
    plan = {"title": "t", "topic": "t", "scenes": [
        {"type": "hook", "text": "h", "narration": "w " * 20},
        {"type": "point", "text": "*Future value* = PV x (1+r)^n", "narration": "w " * 20},
        {"type": "growth", "principal": 1000, "rate": 0.06, "years": 25, "narration": "It grows to {final}."}]}
    assert any("scene 2 puts a formula on a text card" in i for i in planner._problems(plan))


# ---------------- short #20 regressions ----------------
def test_label_cards_are_sent_back_but_short_takeaways_are_fine():
    def issues(text):
        plan = {"title": "t", "topic": "t", "scenes": [
            {"type": "hook", "text": "h", "narration": "w " * 20},
            {"type": "point", "text": text, "narration": "w " * 20},
            {"type": "growth", "principal": 5000, "rate": 0.06, "years": 25, "narration": "It grows to {final}."}]}
        return " | ".join(planner._problems(plan))
    assert "reads like a label" in issues("Exam trap") and "reads like a label" in issues("Simple result")
    assert "reads like a label" not in issues("Simple interest: only {simple_final}")
    assert "reads like a label" not in issues("Returns earn returns")
    assert "repeat that same scene with the same" in planner.SYSTEM


# ---------------- short #21 regressions ----------------
def test_the_ai_is_told_exactly_what_comes_next(monkeypatch):
    cat = json.load(open(config.CATALOG_FILE))
    prompts = []
    monkeypatch.setattr(llm, "chat_json", lambda system, user, **k: prompts.append(user) or {"topic": "x", "title": "x",
                                                                                              "scenes": []})
    for lesson in ("tvm-fv", "cb-npv", "cb-irr"):
        planner.make_plan(cat, [], {}, brief={"category": "x", "lesson": lesson, "hook_style": "question", "mode": "t"})
    fv, npv, irr = (next(p for p in prompts if f"Lesson: {t}" in p) for t in
                    ("Future value", "Capital budgeting, part 1", "Capital budgeting, part 2"))
    assert "not part of a series: don't mention a next part" in fv
    assert 'next part, "Capital budgeting, part 2 of 2: IRR and when it misleads"' in npv
    assert "last part of its series" in irr


def test_slow_hooks_long_legends_and_card_formulas_are_sent_back():
    plan = {"title": "t", "topic": "t", "scenes": [
        {"type": "hook", "text": "h", "narration": "w " * 40},
        {"type": "equation", "latex": "FV = PV(1+r)^n", "legend": [["PV", "present value (the starting amount today)"]],
         "narration": "Future value equals present value times one plus r to the power of n, in plain words here."},
        {"type": "point", "text": "Remember FV = PV(1+r)^n", "narration": "w " * 20},
        {"type": "growth", "principal": 5000, "rate": 0.07, "years": 25, "narration": "It grows to {final}."}]}
    issues = " | ".join(planner._problems(plan))
    assert "hook narration is 40 words" in issues and "legend meaning" in issues
    assert "scene 3 puts a formula on a text card" in issues


# ---------------- short #26 regression ----------------
def test_a_formula_on_a_card_is_never_split_across_lines():
    from bot import scenes
    m = scenes.highlight_markup("Wrong: PV × (1 + r × n)", 16)
    assert m.split("\n")[-1].replace("\u00a0", " ") == "PV × (1 + r × n)"        # the whole formula on one line
    assert scenes.highlight_markup("A 10-year bond - priced at par", 16).count("\n") >= 1   # ordinary text still wraps


# ---------------- short #26: slow ending ----------------
def test_slow_clips_are_brought_up_to_an_even_pace(tmp_path):
    import wave
    import numpy as np
    from bot import tts
    rate = 44100
    tone = (np.sin(np.linspace(0, 2000 * np.pi, rate * 10)) * 12000).astype("<i2")      # 10 s of 'speech'
    path = tmp_path / "v.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(rate)
        w.writeframes(tone.tobytes())
    words = [{"word": "x", "start": 5.0, "end": 5.5}]
    length, out = tts._even_pace(path, 10.0, words, "word " * 20)                        # 2 words/s: too slow
    assert abs(length - 10.0 / tts.MAX_SPEEDUP) < 0.05 and abs(out[0]["start"] - 5.0 / tts.MAX_SPEEDUP) < 0.01
    same, _ = tts._even_pace(path, length, out, "word " * 40)                            # already brisk: untouched
    assert same == length


# ---------------- new lessons once the curriculum is used up ----------------
GOOD_LESSON = {"title": "Holding period return", "teach": "HPR = (P1 - P0 + D) / P0 measures the total return over one "
               "holding period, income included. Equation scene, then a growth calculator. Exam trap: leaving out the "
               "dividend, which understates the return."}


def _all_taught(cat):
    return [{"lesson": l["id"], "category": l["area"], "title": l["title"]} for l in cat["lessons"]]


def test_when_every_lesson_is_taught_the_bot_writes_a_checked_new_one(monkeypatch):
    cat = json.load(open(config.CATALOG_FILE))
    history = _all_taught(cat)
    brief = planner.choose_brief(cat, history, {})
    assert brief["times_taught"] == 1                                   # the curriculum is used up
    replies = iter([GOOD_LESSON, {"verdict": "ok"}])
    monkeypatch.setattr(llm, "chat_json", lambda system, user, **k: next(replies))
    new = planner.invent_lesson(cat, brief["category"])
    assert new["id"] == "bot-holding-period-return" and new["made_by"] == "bot" and new["area"] == brief["category"]
    cat["lessons"].append(new)
    again = planner.choose_brief(cat, history, {})
    assert again["lesson"] == new["id"] and again["times_taught"] == 0  # and it's taught next


def test_doubtful_new_lessons_are_dropped_or_corrected(monkeypatch):
    cat = json.load(open(config.CATALOG_FILE))
    def run(*replies):
        it = iter(replies)
        monkeypatch.setattr(llm, "chat_json", lambda system, user, **k: next(it))
        return planner.invent_lesson(cat, "quant")
    assert run(GOOD_LESSON, {"verdict": "reject", "problem": "wrong formula"}) is None
    fixed = GOOD_LESSON["teach"].replace("understates", "understates (it ignores income)")
    assert run(GOOD_LESSON, {"verdict": "fixed", "teach": fixed})["teach"] == fixed
    assert run({"title": "Future value and compounding", "teach": GOOD_LESSON["teach"]}, {"verdict": "ok"}) is None
    assert run({"title": "No trap", "teach": "A lesson with a growth calculator but no trap at all, " * 3}) is None


# ---------------- run of Oct 27 evening: inflation inputs, strict fact-check, made-up scene type ----------------
def test_calculators_accept_principal_or_amount():
    s = planner.enrich_scene({"type": "inflation", "principal": 1000, "rate": 0.04, "years": 10, "narration": "x"})
    assert s["type"] == "inflation" and s["values"]["real_value"] == "$676"
    g = planner.enrich_scene({"type": "growth", "amount": 1000, "rate": 0.06, "years": 20, "narration": "x"})
    assert g["type"] == "growth"


def test_made_up_scene_types_are_sent_back():
    plan = {"title": "t", "topic": "t", "scenes": [{"type": "hook", "text": "h", "narration": "w " * 20},
                                                   {"type": "exam_trap", "text": "x", "narration": "w " * 20},
                                                   {"type": "rule72", "rate": 0.07, "narration": "w " * 20}]}
    assert any("'exam_trap', which doesn't exist" in i for i in planner._problems(plan))


def test_a_fix_that_breaks_one_rule_is_kept_scene_by_scene(monkeypatch):
    scenes = [planner.enrich_scene(x) for x in [
        {"type": "hook", "text": "h", "narration": "What does inflation do to your money over ten years?"},
        {"type": "inflation", "amount": 1000, "rate": 0.04, "years": 10,
         "narration": "Say inflation runs at 4 percent for 10 years. Your 1,000 dollars buys what {real_value} buys today."},
        {"type": "point", "text": "Prices rise slowly", "narration": "Falling inflation means falling prices, so relax."},
        {"type": "outro", "narration": "Inflation quietly erodes the buying power of cash that just sits still, year after year."}]]
    fixed = {"verdict": "fixed", "problems": ["scene 3 confused disinflation with deflation"], "narration": [
        "What does inflation do to your money over ten years?",
        "At 4 percent a year for 10 years, 1,000 dollars buys only what {real_value} buys today, roughly $700.",
        "Falling inflation only means prices rise more slowly; falling prices would be deflation.",
        "Inflation quietly erodes the buying power of cash that just sits still, year after year."]}
    monkeypatch.setattr(llm, "chat_json", lambda *a, **k: fixed)          # same broken rewrite both times
    out = planner.review(scenes, {}, {"title": "t"})
    assert out["verdict"] == "fixed-merged"
    assert scenes[2]["narration"].startswith("Falling inflation only means")      # the factual fix is kept
    assert "$700" not in scenes[1]["narration"] and "{real_value}" in scenes[1]["narration"]   # typed number dropped


# ---------------- short #30 (inflation lesson) ----------------
def test_on_screen_percent_is_never_doubled():
    from tests.test_render import FAKE
    p = _plan([{"type": "hook", "text": "CPI rose *{latest}%* - what about $1,000?", "narration": "word " * 20},
               {"type": "fred_chart", "series": "CPIAUCSL", "narration": "It was {latest} in {latest_date}. " + "w " * 15},
               {"type": "point", "text": "Prices keep rising", "narration": "w " * 20}])
    import bot.data_sources as ds
    old = ds.fred
    ds.fred = FAKE["fred"]
    try:
        out = _fin(p)
    finally:
        ds.fred = old
    assert "percent" not in out["scenes"][0]["text"] and "%%" not in out["scenes"][0]["text"]


def test_a_calculator_can_use_the_real_inflation_figure(monkeypatch):
    from tests.test_render import FAKE
    monkeypatch.setattr(data_sources, "fred", FAKE["fred"])
    scenes = [{"type": "hook", "text": "h", "narration": "w " * 20},
              {"type": "fred_chart", "series": "CPIAUCSL", "narration": "It was {latest} in {latest_date}. " + "w " * 12},
              {"type": "inflation", "amount": 1000, "rate": "{latest}", "years": 5,
               "narration": "At {rate} a year, {amount} buys only {real_value} in five years."}]
    assert not planner._input_problems(scenes)                         # accepted at planning time
    out = _fin(_plan(scenes))
    calc = out["scenes"][2]
    latest = FAKE["fred"]("CPIAUCSL")["values"][-1] / 100
    assert calc["type"] == "inflation" and abs(calc["params"]["rate"] - latest) < 1e-9


def test_review_survives_a_list_reply(monkeypatch):
    """Run of 12 Nov: the fact-check AI answered with a JSON list and the run crashed."""
    from bot import planner
    monkeypatch.setattr(planner.llm, "chat_json", lambda *a, **k: [{"x": 1}, {"y": 2}])
    out = planner.review([{"type": "point", "narration": "Hello there.", "text": "Hello"}], {}, {"title": "t"})
    assert out["verdict"] == "skipped"


def test_ddm_accepts_other_names_for_its_inputs():
    from bot import planner
    s = {"type": "ddm", "d0": 2, "discount_rate": 0.08, "g": 0.05, "narration": "x"}
    planner._prepare(s)
    assert round(s["result"]["value"], 2) == 70.0
