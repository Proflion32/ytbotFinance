"""Central settings. Everything can be overridden with environment variables
(set them as GitHub Actions secrets/variables or in a local .env)."""
import os
from pathlib import Path


def _env(name: str, default: str = "") -> str:
    """Like os.getenv, but GitHub Actions passes unset secrets/variables as "" - treat that as unset."""
    value = os.environ.get(name, "").strip()
    return value if value else default


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "out"
ASSETS_DIR = ROOT / "assets"

HISTORY_FILE = DATA_DIR / "history.json"
INSIGHTS_FILE = DATA_DIR / "insights.json"
CATALOG_FILE = DATA_DIR / "catalog.json"
ADDED_LESSONS_FILE = DATA_DIR / "added_lessons.json"   # lessons the bot wrote itself (its own record, like history)

# --- LLM (Groq, OpenAI-compatible API) ---
GROQ_API_KEY = _env("GROQ_API_KEY", "")
GROQ_API_KEY_2 = _env("GROQ_API_KEY_2", "")   # optional backup, used only when the main key hits a daily limit
GROQ_MODEL = _env("GROQ_MODEL", "openai/gpt-oss-120b")
GROQ_FALLBACK_MODEL = _env("GROQ_FALLBACK_MODEL", "qwen/qwen3.8-27b")  # preview model; auto-skipped if gone

# --- Data sources ---
FRED_API_KEY = _env("FRED_API_KEY", "")
# SEC asks every client to identify itself with a name and contact email.
SEC_USER_AGENT = _env("SEC_USER_AGENT", "shorts-bot research contact@example.com")

# --- Voice ---
# Every uploaded video uses Groq's Orpheus voice; there is deliberately no fallback voice, so the channel always
# sounds the same. If Orpheus is unavailable the run stops without uploading (the afternoon retry tries again).
# "espeak" is a robotic offline voice for local testing only; main.py refuses to upload anything voiced with it.
TTS_ENGINE = _env("TTS_ENGINE", "orpheus")
ORPHEUS_MODEL = _env("ORPHEUS_MODEL", "canopylabs/orpheus-v1-english")
ORPHEUS_VOICE = _env("ORPHEUS_VOICE", "troy")   # try: troy, austin, daniel, hannah, diana, autumn
ORPHEUS_MIN_GAP_S = float(_env("ORPHEUS_MIN_GAP_S", "6.5"))  # free plan: 10 requests/minute
# Orpheus vocal directions from Groq's docs (it ignores unfamiliar ones, but an unknown tag could be read out)
TONES = ["excited", "cheerful", "dramatic", "authoritatively", "professionally", "confidently", "warm", "friendly"]
TONE_ALIASES = {"serious": "professionally", "curious": "friendly", "calm": "warm", "enthusiastic": "excited"}

# --- Schedule ---
TIMEZONE = _env("TIMEZONE", "Asia/Singapore")   # what "today" means for the one-video-a-day check

# --- Channel sign-off (identical at the end of every video) ---
OUTRO_TEXT = _env("OUTRO_TEXT", "One finance lesson a day. Follow.")
OUTRO_CTA = _env("OUTRO_CTA", "Follow for one finance lesson a day.")

# --- Video ---
WIDTH, HEIGHT, FPS = 1080, 1920, 30
SCENE_PAD_S = 0.3             # breathing room after each scene's narration
CURRENCY = _env("CURRENCY_SYMBOL", "$")
FONT = _env("VIDEO_FONT", "Inter")
MUSIC_VOLUME = float(_env("MUSIC_VOLUME", "0.07"))

# --- YouTube ---
YT_CLIENT_ID = _env("YT_CLIENT_ID", "")
YT_CLIENT_SECRET = _env("YT_CLIENT_SECRET", "")
YT_REFRESH_TOKEN = _env("YT_REFRESH_TOKEN", "")
UPLOAD_PRIVACY = _env("UPLOAD_PRIVACY", "private")  # private | unlisted | public
YT_SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.readonly",
    "https://www.googleapis.com/auth/yt-analytics.readonly",
]

# Only needed for realistic-looking synthetic people/events; animated charts with a narrator don't need it.
DISCLOSE_SYNTHETIC = _env("DISCLOSE_SYNTHETIC", "false").lower() == "true"

# --- Learning loop ---
METRICS_WINDOW_DAYS = int(_env("METRICS_WINDOW_DAYS", "4"))   # every video judged on its first N days public
ANALYTICS_LAG_DAYS = int(_env("ANALYTICS_LAG_DAYS", "3"))     # YouTube Analytics data arrives ~2-3 days late
MIN_VIDEOS_FOR_INSIGHTS = int(_env("MIN_VIDEOS_FOR_INSIGHTS", "4"))
EXPLORE_RATE = float(_env("EXPLORE_RATE", "0.25"))

# --- Palette (dark, high contrast for phones) ---
BG = "#0E1116"
FG = "#F4F6FA"
MUTED = "#8B95A7"
ACCENT = "#3DDC97"   # growth / positive
GOLD = "#FFC857"     # key numbers
RED = "#FF6B6B"      # cost / negative
BLUE = "#5AA9FF"     # secondary series
