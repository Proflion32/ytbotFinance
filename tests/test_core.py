"""Offline tests for the logic that decides what goes on screen. Run: python -m pytest -q"""
import datetime as dt
import json
import math
import types

import pytest

from bot import analytics, config, data_sources, finance, llm, planner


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
    assert any("hook" in i for i in issues) and any("words" in i for i in issues) and any("5-8" in i for i in issues)


def test_fallback_point_drops_numbers_it_no_longer_has(monkeypatch):
    monkeypatch.setattr(data_sources, "fred", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("offline")))
    p = _fin(_plan([{"type": "hook", "text": "h", "narration": "Hi."},
                                {"type": "fred_chart", "series": "CPIAUCSL", "title": "Real data",
                                 "narration": "Inflation matters. It was {latest} last month."},
                                {"type": "outro", "text": "o", "narration": "Bye."}]))
    assert p["scenes"][1] == {"type": "point", "narration": "Inflation matters.", "text": "Real data", "title": "",
                              "tone": ""}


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


def test_video_never_mixes_voices(monkeypatch, tmp_path):
    import main
    calls = []

    def fake(text, path, tone, engine):
        calls.append(engine)
        used = engine or ("orpheus" if len(calls) < 3 else "edge")   # Orpheus dies on scene 3
        return 1.0, [], used

    monkeypatch.setattr(main.tts, "synthesize", fake)
    voiced, voice = main.voice_all([{"narration": "a"}] * 4, tmp_path)
    assert voice == "kokoro" and calls == [None] * 4 + ["kokoro"] * 4


def test_kokoro_timings_offsets_and_punctuation(monkeypatch, tmp_path):
    """Fake Kokoro pipeline shaped like kokoro 0.9.4's KPipeline results (two text chunks)."""
    import numpy as np
    from bot import tts

    def tok(text, s, e):
        return types.SimpleNamespace(text=text, start_ts=s, end_ts=e)

    chunks = [
        types.SimpleNamespace(audio=np.zeros(24000 * 2, dtype="float32"),
                              tokens=[tok("Invest", 0.1, 0.5), tok("$", None, None), tok("1,000", 0.6, 1.0),
                                      tok(".", None, None)]),
        types.SimpleNamespace(audio=None, tokens=[]),
        types.SimpleNamespace(audio=np.zeros(24000, dtype="float32"),
                              tokens=[tok("Fast", 0.2, 0.6), tok("!", 0.6, 0.7)]),
    ]
    seen = {}

    def pipe(text, voice, speed):
        seen.update(voice=voice, speed=speed)
        return iter(chunks)

    tts._kokoro_pipeline.cache_clear()
    monkeypatch.setattr(tts, "_kokoro_pipeline", lambda: pipe)
    secs, words, engine = tts.synthesize("Invest $1,000. Fast!", tmp_path / "k.wav", "excited", "kokoro")
    assert engine == "kokoro" and abs(secs - 3.0) < 0.05
    from bot.assemble import normalize_words
    assert normalize_words(words) == [{"word": "Invest", "start": 0.1, "end": 0.5},
                                      {"word": "$1,000.", "start": 0.6, "end": 1.0},
                                      {"word": "Fast!", "start": 2.2, "end": 2.6}]
    assert seen == {"voice": config.KOKORO_VOICE, "speed": config.KOKORO_SPEED}


def test_orpheus_failure_falls_back_to_kokoro(monkeypatch, tmp_path):
    from bot import tts
    monkeypatch.setattr(config, "GROQ_API_KEY", "")
    monkeypatch.setattr(tts, "_kokoro", lambda text, out: (_ := out.write_bytes(b"")) and [] or
                        [{"word": "hi", "start": 0, "end": 0.2}])
    monkeypatch.setattr(tts, "duration", lambda p: 1.5)
    assert tts.synthesize("hi", tmp_path / "x.wav", "", "orpheus")[2] == "kokoro"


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


def test_explore_exploit_prefers_winners_but_keeps_exploring():
    cat = json.load(open(config.CATALOG_FILE))
    ins = {"by_category": {"debt_and_loans": {"shrunk_score": 0.6}, "inflation_and_rates": {"shrunk_score": -0.4}}}
    picks = [planner.choose_brief(cat, [], ins)["category"] for _ in range(2000)]
    assert picks.count("debt_and_loans") > picks.count("investing_basics") > picks.count("inflation_and_rates") > 0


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
    assert "3%" in n and "$1,791" in n and "$1,333" in n and "2.91%" in n


def _polish_scenes():
    p = {"type": "growth", "narration": "Put in $1,000 at 6% and you'd have {final}.",
         "params": {"principal": 1000.0, "rate": 0.06, "years": 10, "monthly": 0.0},
         "values": {"final": "$1,819", "principal": "$1,000"}}
    return [{"type": "hook", "text": "h", "narration": "Most people get inflation wrong. Let's fix that today."},
            p, {"type": "outro", "text": "Follow", "narration": "Follow for one money idea every day."}]


def test_polish_accepts_good_rewrite(monkeypatch):
    scenes = _polish_scenes()
    good = ["Here's a money myth almost everyone believes, and it's quietly costing them.",
            "Say you put $1,000 in at 6 percent for ten years. You'd end up with {final}, and that's before "
            "anything sneaky happens to its value, so remember that number.",
            "Follow and I'll explain one money idea like this every single day, quick and simple."]
    monkeypatch.setattr(llm, "chat_json", lambda *a, **k: {"narration": good})
    planner.polish(scenes, {"final": "$1,819"})
    assert scenes[1]["narration"] == good[1]


@pytest.mark.parametrize("bad", [
    ["one", "two"],                                                                    # wrong count
    ["Fine words here today.", "You'd have {total_paid}.", "Follow."],                 # placeholder that doesn't exist
    ["Fine words here today.", "You'd end up with $1,819 after ten years.", "Follow."],  # typed a computed number
    ["Fine *words* here.", "You'd have {final}.", "Follow."],                          # markdown again
])
def test_polish_rejects_bad_rewrite(monkeypatch, bad):
    scenes = _polish_scenes()
    before = [s["narration"] for s in scenes]
    monkeypatch.setattr(llm, "chat_json", lambda *a, **k: {"narration": bad})
    planner.polish(scenes, {"final": "$1,819"})
    assert [s["narration"] for s in scenes] == before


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
    almost["scenes"][2]["narration"] = "This one has *stars* in it " + "word " * 14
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
    assert p["scenes"][1]["narration"] == "$10,000 in 10 years is worth $4,632 today, 54% less."


def test_catalog_is_finance_only():
    cat = json.load(open(config.CATALOG_FILE))
    assert "accounting_concepts" not in cat["categories"]
