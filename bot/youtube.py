"""YouTube Data API (upload, video status) and YouTube Analytics API (retention)."""
import functools
import time
from pathlib import Path

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from googleapiclient.http import MediaFileUpload

from . import config


@functools.lru_cache(maxsize=1)
def _creds() -> Credentials:
    if not (config.YT_CLIENT_ID and config.YT_CLIENT_SECRET and config.YT_REFRESH_TOKEN):
        raise RuntimeError("YouTube credentials missing (YT_CLIENT_ID / YT_CLIENT_SECRET / YT_REFRESH_TOKEN)")
    c = Credentials(None, refresh_token=config.YT_REFRESH_TOKEN, token_uri="https://oauth2.googleapis.com/token",
                    client_id=config.YT_CLIENT_ID, client_secret=config.YT_CLIENT_SECRET, scopes=config.YT_SCOPES)
    try:
        c.refresh(Request())
    except Exception as e:
        raise RuntimeError("YouTube refresh token rejected. If your OAuth consent screen is still in "
                           "'Testing', tokens expire after 7 days: publish the app, then rerun "
                           f"scripts/get_refresh_token.py ({e})") from e
    return c


def data_api():
    return build("youtube", "v3", credentials=_creds(), cache_discovery=False)


def analytics_api():
    return build("youtubeAnalytics", "v2", credentials=_creds(), cache_discovery=False)


def upload(video: Path, title: str, description: str, tags: list[str]) -> str:
    yt = data_api()
    status = {"privacyStatus": config.UPLOAD_PRIVACY, "selfDeclaredMadeForKids": False}
    if config.DISCLOSE_SYNTHETIC:
        status["containsSyntheticMedia"] = True
    body = {"snippet": {"title": title[:100], "description": description[:4900], "tags": tags,
                        "categoryId": "27"},  # 27 = Education
            "status": status}
    req = yt.videos().insert(part="snippet,status", body=body,
                             media_body=MediaFileUpload(str(video), mimetype="video/mp4", resumable=True,
                                                        chunksize=8 * 1024 * 1024))
    resp, errors = None, 0
    while resp is None:
        try:
            _, resp = req.next_chunk()
        except HttpError as e:
            if e.resp.status in (500, 502, 503, 504) and errors < 5:
                errors += 1
                time.sleep(2 ** errors)
                continue
            raise
    return resp["id"]


def video_details(ids: list[str]) -> dict:
    yt = data_api()
    out = {}
    for i in range(0, len(ids), 50):
        r = yt.videos().list(part="status,statistics,snippet", id=",".join(ids[i:i + 50])).execute()
        for v in r.get("items", []):
            st = v.get("statistics", {})
            out[v["id"]] = {
                "privacy": v["status"]["privacyStatus"],
                "published_at": v["snippet"].get("publishedAt"),
                "views": int(st.get("viewCount", 0)),
                "likes": int(st.get("likeCount", 0)),
                "comments": int(st.get("commentCount", 0)),
            }
    return out


METRICS = "views,averageViewDuration,averageViewPercentage,likes,comments,shares,subscribersGained"


def window_metrics(video_id: str, start_date: str, end_date: str) -> dict:
    """Totals for one video over a fixed window, so old and new videos are compared fairly."""
    r = analytics_api().reports().query(ids="channel==MINE", startDate=start_date, endDate=end_date,
                                        metrics=METRICS, filters=f"video=={video_id}").execute()
    cols = [h["name"] for h in r.get("columnHeaders", [])]
    row = (r.get("rows") or [[0] * len(cols)])[0]
    rec = dict(zip(cols, row))
    return {"views": int(rec.get("views", 0)), "avg_view_pct": round(float(rec.get("averageViewPercentage", 0)), 1),
            "avg_view_s": round(float(rec.get("averageViewDuration", 0)), 1), "likes": int(rec.get("likes", 0)),
            "comments": int(rec.get("comments", 0)), "shares": int(rec.get("shares", 0)),
            "subs": int(rec.get("subscribersGained", 0))}
