"""Voiceover per scene, with word timings for captions.

Groq Orpheus (expressive, free plan) speaks; Groq Whisper recovers word timings for the captions.
There is no fallback voice: if Orpheus fails, the error stops the run so the channel never changes voice.
espeak (TTS_ENGINE=espeak) is a robotic offline voice for local testing only.
"""
import json
import re
import subprocess
import time
import wave
from pathlib import Path

import requests

from . import config, keys

GROQ = "https://api.groq.com/openai/v1"
MAX_CHARS = 190            # Orpheus accepts up to 200 characters per request
_last_call = [0.0]         # simple throttle for the free plan's 10 requests/minute


def duration(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)],
        capture_output=True, text=True, check=True).stdout
    return float(json.loads(out)["format"]["duration"])


def _estimate_words(text: str, total: float) -> list[dict]:
    tokens = text.split()
    weights = [len(t) + 2 for t in tokens]
    unit = total * 0.95 / max(sum(weights), 1)
    t, words = 0.02, []
    for tok, w in zip(tokens, weights):
        words.append({"word": tok, "start": t, "end": t + w * unit * 0.9})
        t += w * unit
    return words


# ---------------- Orpheus on Groq ----------------
def _chunks(text: str, limit: int = MAX_CHARS) -> list[str]:
    """As few pieces as possible (whole sentences joined up to `limit` characters, long ones split at commas), so
    the voice keeps its natural flow instead of restarting every sentence."""
    pieces = _split(text, limit)
    out = []
    for p in pieces:
        if out and len(out[-1]) + 1 + len(p) <= limit:
            out[-1] += " " + p
        else:
            out.append(p)
    return out


def _split(text: str, limit: int) -> list[str]:
    out = []
    for sent in re.split(r"(?<=[.!?])\s+", text.strip()):
        while len(sent) > limit:
            comma = sent.rfind(", ", 0, limit)
            cut = comma + 1 if comma > limit // 2 else sent.rfind(" ", 0, limit)
            if cut <= 0:
                cut = limit  # one enormous "word": hard cut rather than loop forever
            out.append(sent[:cut].strip())
            sent = sent[cut:].strip()
        if sent:
            out.append(sent)
    return out


def _throttle():
    wait = config.ORPHEUS_MIN_GAP_S - (time.time() - _last_call[0])
    if wait > 0:
        time.sleep(wait)
    _last_call[0] = time.time()


def _speak(spoken: str) -> bytes:
    """One Orpheus request. Moves to the backup key if the current one is out of voice allowance or rejected;
    the model and voice are identical on every key, so the channel sounds the same either way."""
    attempt = 0
    while attempt < 4:
        key = keys.current("orpheus")   # raises once every key is used up
        _throttle()
        r = requests.post(f"{GROQ}/audio/speech", timeout=60, headers={"Authorization": f"Bearer {key}"},
                          json={"model": config.ORPHEUS_MODEL, "voice": config.ORPHEUS_VOICE,
                                "input": spoken[:200], "response_format": "wav"})
        if r.ok:
            return r.content
        if r.status_code == 429:
            wait = float(r.headers.get("retry-after", 15 * (attempt + 1)))
            if wait > 90:  # this key's daily allowance is used up: next key, or stop rather than stall for hours
                if keys.give_up("orpheus", key, f"daily limit, frees up in about {wait / 60:.0f} min"):
                    continue
                raise RuntimeError(f"Orpheus daily limit reached (it frees up in about {wait / 60:.0f} min)")
            time.sleep(wait + 1)
            attempt += 1
            continue
        # rejected key, or the Orpheus terms not accepted on that account: try the other key before giving up
        if r.status_code in (401, 403) or "terms" in r.text.lower():
            if keys.give_up("orpheus", key, f"{r.status_code}: {r.text[:120]}"):
                continue
        raise RuntimeError(f"Orpheus {r.status_code}: {r.text[:300]}")
    raise RuntimeError("Orpheus rate-limited")


def _orpheus(text: str, tone: str, out: Path) -> None:
    parts = []
    prefix = f"[{tone}] " if tone else ""
    for k, chunk in enumerate(_chunks(text, 200 - len(prefix))):
        audio = _speak(prefix + chunk)
        raw = out.with_name(f"{out.stem}_part{k:02d}_raw.wav")
        raw.write_bytes(audio)
        # trim the silence each separate request adds, then leave a natural short pause between sentences
        p = out.with_name(f"{out.stem}_part{k:02d}.wav")
        trim = ("silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.04,areverse,"
                "silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.04,areverse,"
                "apad=pad_dur=0.07")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-af", trim,
                        "-ar", "44100", "-ac", "2", str(p)], check=True)
        parts.append(p)
    lst = out.with_suffix(".parts.txt")
    lst.write_text("".join(f"file '{p.resolve()}'\n" for p in parts))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
                    "-ar", "44100", "-ac", "2", str(out)], check=True)


def _whisper_words(audio: Path) -> list[dict]:
    while True:
        key = keys.current("whisper")
        with open(audio, "rb") as f:
            r = requests.post(f"{GROQ}/audio/transcriptions", timeout=120, headers={"Authorization": f"Bearer {key}"},
                              files={"file": (audio.name, f, "audio/wav")},
                              data={"model": "whisper-large-v3-turbo", "response_format": "verbose_json",
                                    "timestamp_granularities[]": "word", "language": "en"})
        if r.status_code in (401, 429) and keys.give_up("whisper", key, f"{r.status_code}"):
            continue
        break
    r.raise_for_status()
    words = r.json().get("words") or []
    return [{"word": w["word"].strip(), "start": float(w["start"]), "end": float(w["end"])}
            for w in words if w.get("word", "").strip()]


# ---------------- espeak (offline testing only) ----------------
def _espeak(text: str, out: Path) -> list[dict]:
    wav = out.with_name(out.stem + "_espeak.wav")
    subprocess.run(["espeak-ng", "-s", "165", "-w", str(wav), text], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav), "-ar", "44100", "-ac", "2", str(out)],
                   check=True)
    return _estimate_words(text, duration(out))


# ---------------- entry point ----------------
LEAD_KEEP_S, TAIL_KEEP_S = 0.04, 0.08   # breath of silence kept around each scene's speech


def _trim_edges(path: Path, words: list[dict]) -> tuple[float, list[dict]]:
    """Cuts the silence a voice leaves before and after a clip (it adds up to dead air between scenes) and moves
    the word timings to match. Returns (new length, words)."""
    import numpy as np
    try:
        with wave.open(str(path), "rb") as w:
            params = w.getparams()
            if params.sampwidth != 2:
                return duration(path), words
            audio = np.frombuffer(w.readframes(params.nframes), dtype="<i2").reshape(-1, params.nchannels)
    except (wave.Error, EOFError, ValueError) as e:   # never lose a voiced scene over a trim
        print(f"[tts] couldn't trim silence ({e}); keeping the clip as is")
        return duration(path), words
    loud = np.flatnonzero(np.abs(audio).max(axis=1) > 32768 * 10 ** (-45 / 20))
    if loud.size == 0:
        return duration(path), words
    rate = params.framerate
    start = max(int(loud[0] - LEAD_KEEP_S * rate), 0)
    end = min(int(loud[-1] + TAIL_KEEP_S * rate), len(audio))
    with wave.open(str(path), "wb") as w:
        w.setparams(params)
        w.writeframes(audio[start:end].tobytes())
    shift = start / rate

    def moved(t):
        return None if t is None else max(t - shift, 0.0)

    return (end - start) / rate, [{**x, "start": moved(x.get("start")), "end": moved(x.get("end"))} for x in words]


MIN_WORDS_PER_S = 2.6   # Orpheus drags in slow tones ("dramatic", "confidently"); below this pace, speed the clip up
MAX_SPEEDUP = 1.18      # ...but never so much that it sounds rushed


def _even_pace(path: Path, length: float, words: list[dict], text: str) -> tuple[float, list[dict]]:
    """Speeds up a slow clip (pitch unchanged) so the whole video keeps one natural pace; captions follow."""
    n = len(text.split())
    if not n or length <= 0 or n / length >= MIN_WORDS_PER_S:
        return length, words
    f = min(MIN_WORDS_PER_S / (n / length), MAX_SPEEDUP)
    tmp = path.with_name(path.stem + "_paced.wav")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(path), "-filter:a", f"atempo={f:.3f}", str(tmp)],
                   check=True)
    tmp.replace(path)
    scale = lambda t: None if t is None else t / f
    return duration(path), [{**w, "start": scale(w.get("start")), "end": scale(w.get("end"))} for w in words]


def synthesize(text: str, out: Path, tone: str = "") -> tuple[float, list[dict], str]:
    """Writes `out` (.wav) and returns (seconds, word timings, voice used), with edge silence trimmed and an
    even speaking pace."""
    length, words, used = _synthesize(text, out, tone)
    length, words = _trim_edges(out, words)
    if used == "orpheus":
        length, words = _even_pace(out, length, words, text)
    return length, words, used


def _synthesize(text: str, out: Path, tone: str = "") -> tuple[float, list[dict], str]:
    text = re.sub(r"\[[^\]]*\]", "", text).strip()   # never speak stray tags
    if config.TTS_ENGINE == "espeak":   # offline testing only; main.py never uploads this voice
        words = _espeak(text, out)
        return duration(out), words, "espeak"
    if not keys.all_keys():
        raise RuntimeError("GROQ_API_KEY not set")
    _orpheus(text, tone, out)
    try:
        words = _whisper_words(out)
    except Exception as e:
        print(f"[tts] Whisper timings failed ({e}); estimating")
        words = []
    return duration(out), words or _estimate_words(text, duration(out)), "orpheus"
