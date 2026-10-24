"""Learning loop: measure each public Short over the same fixed window after it goes
public, score it, and summarise what works so the planner can lean into it."""
import datetime as dt
import math
import statistics

from . import config

FEATURES = {"by_category": "category", "by_hook_style": "hook_style", "by_format": "primary_format",
            "by_real_data": "uses_real_data", "by_length": "length_bucket"}


def _z(values):
    if len(values) < 2:
        return [0.0] * len(values)
    mu, sd = statistics.mean(values), statistics.pstdev(values) or 1.0
    return [(v - mu) / sd for v in values]


def score_videos(rows: list[dict]) -> None:
    """Adds 'score': reach (views), retention (avg % viewed) and engagement rate, each relative to the channel."""
    reach = _z([math.log1p(r["views"]) for r in rows])
    keep = _z([r.get("avg_view_pct") or 0 for r in rows])
    eng = _z([(r.get("likes", 0) + r.get("comments", 0) + 2 * r.get("shares", 0) + 5 * r.get("subs", 0))
              / max(r["views"], 1) for r in rows])
    for r, a, b, c in zip(rows, reach, keep, eng):
        r["score"] = round(0.45 * a + 0.35 * b + 0.20 * c, 3)


def build_insights(rows: list[dict]) -> dict:
    ins = {"updated": dt.date.today().isoformat(), "n_scored": len(rows),
           "window_days": config.METRICS_WINDOW_DAYS}
    if len(rows) < config.MIN_VIDEOS_FOR_INSIGHTS:
        ins["note"] = (f"Need {config.MIN_VIDEOS_FOR_INSIGHTS}+ public videos with a completed "
                       f"{config.METRICS_WINDOW_DAYS}-day window before steering; exploring evenly until then.")
        return ins
    score_videos(rows)
    for key, field in FEATURES.items():
        groups = {}
        for r in rows:
            groups.setdefault(str(r.get(field)), []).append(r["score"])
        # shrink small groups toward the channel average (0) so one lucky video doesn't dominate
        ins[key] = {k: {"n": len(v), "mean_score": round(statistics.mean(v), 3),
                        "shrunk_score": round(sum(v) / (len(v) + 2), 3)} for k, v in groups.items()}
    ranked = sorted(rows, key=lambda r: r["score"], reverse=True)
    slim = lambda r: {k: r.get(k) for k in ("title", "topic", "views", "avg_view_pct", "score", "category",
                                            "hook_style")}
    ins["top_videos"] = [slim(r) for r in ranked[:5]]
    ins["bottom_videos"] = [slim(r) for r in ranked[-3:]]
    return ins


def update(history: list[dict]) -> dict:
    from . import youtube
    ids = [h["video_id"] for h in history if h.get("video_id")]
    if not ids:
        return build_insights([])
    details = youtube.video_details(ids)
    today = dt.date.today()
    rows = []
    for h in history:
        d = details.get(h.get("video_id"))
        if not d:
            continue
        h["privacy"] = d["privacy"]  # picks up that you published it after review
        if d["privacy"] != "public" or not d.get("published_at"):
            continue
        pub = dt.date.fromisoformat(d["published_at"][:10])
        end = pub + dt.timedelta(days=config.METRICS_WINDOW_DAYS - 1)
        # Analytics data lags ~2-3 days; measure each video once, after its window is complete
        if "metrics" not in h and today >= end + dt.timedelta(days=config.ANALYTICS_LAG_DAYS):
            try:
                h["metrics"] = youtube.window_metrics(h["video_id"], pub.isoformat(), end.isoformat())
                h["metrics"]["window"] = f"{pub.isoformat()}..{end.isoformat()}"
            except Exception as e:
                print(f"[analytics] window metrics failed for {h['video_id']}: {e}")
        if "metrics" in h:
            rows.append({**h, **h["metrics"]})
    return build_insights(rows)
