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
def _plan(scenes, **kw):
    return {"topic": "t", "title": kw.get("title", "A title"), "description": kw.get("description", "Desc."),
            "tags": kw.get("tags", ["a"]), "scenes": scenes}


def test_numbers_parse_strictly():
    p = planner.finalize(_plan([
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
    p = planner.finalize(_plan([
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
    p = planner.finalize(_plan([{"type": "hook", "text": "x", "narration": "One."},
                                {"type": "point", "text": "y", "narration": "Two."},
                                {"type": "outro", "text": "z", "narration": "Three."}],
                               title="You'd have {final}"))
    assert p["title"] == "t #Shorts"


def test_garbage_scenes_and_tags():
    p = planner.finalize(_plan(["not a scene", {"narration": "no type."}, {"type": "hook", "text": "h", "narration": "Hi."},
                                {"type": "point", "text": "p", "narration": "Point."}],
                               tags=["#Finance", "finance", "<b>x</b>", "y" * 200] + [f"t{i}" for i in range(40)]))
    assert [s["type"] for s in p["scenes"]] == ["point", "hook", "point"]
    assert p["tags"][0] == "Finance" and len(p["tags"]) <= 12 and sum(len(t) + 1 for t in p["tags"]) <= 400
    assert all("<" not in t for t in p["tags"])


def test_problems_flags_bad_structure():
    assert planner._problems({"scenes": "x"}) == ["'scenes' must be a non-empty list"]
    issues = planner._problems({"title": "t", "topic": "t", "scenes": [{"type": "point", "narration": "too short"}]})
    assert any("hook" in i for i in issues) and any("words" in i for i in issues) and any("5-8" in i for i in issues)


def test_fallback_point_drops_numbers_it_no_longer_has(monkeypatch):
    monkeypatch.setattr(data_sources, "fred", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("offline")))
    p = planner.finalize(_plan([{"type": "hook", "text": "h", "narration": "Hi."},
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
                  [{"type": "point", "text": "p", "narration": "word " * 20} for _ in range(4)] + \
                  [{"type": "outro", "text": "o", "narration": "word " * 10}]
    replies = iter([
        {"topic": "Compound interest basics", "title": "x", "scenes": [{"type": "point", "narration": "short"}]},
        {"topic": "Compound interest basics!", "title": "x", "scenes": good_scenes},   # too close to history
        {"topic": "Why credit card minimums trap you", "title": "x", "scenes": good_scenes},
    ])
    prompts = []
    monkeypatch.setattr(llm, "chat_json", lambda system, user, temperature=0.8: prompts.append(user) or next(replies))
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
                              tokens=[tok("Money", 0.1, 0.5), tok("grows", 0.6, 1.0), tok(".", None, None)]),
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
    secs, words, engine = tts.synthesize("Money grows. Fast!", tmp_path / "k.wav", "excited", "kokoro")
    assert engine == "kokoro" and abs(secs - 3.0) < 0.05
    assert words == [{"word": "Money", "start": 0.1, "end": 0.5}, {"word": "grows.", "start": 0.6, "end": 1.0},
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
