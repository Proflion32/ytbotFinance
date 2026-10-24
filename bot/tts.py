"""Voiceover per scene, with word timings for captions.

Default:  Groq Orpheus (expressive, free plan) + Groq Whisper for word timings.
Fallback: Kokoro, an open-source voice model that runs on the GitHub runner itself,
          so it needs no outside service (Apache-2.0, fine for monetised channels).
Optional: edge-tts (TTS_ENGINE=edge), espeak (offline testing).
"""
import asyncio
import functools
import json
import re
import subprocess
import time
import wave
from pathlib import Path

import requests

from . import config

GROQ = "https://api.groq.com/openai/v1"
MAX_CHARS = 190            # Orpheus accepts up to 200 characters per request
_last_call = [0.0]         # simple throttle for the free plan's 10 requests/minute
KOKORO_RATE = 24000        # Kokoro outputs 24 kHz mono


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


def _orpheus(text: str, tone: str, out: Path) -> None:
    parts = []
    prefix = f"[{tone}] " if tone else ""
    for k, chunk in enumerate(_chunks(text, 200 - len(prefix))):
        spoken = prefix + chunk
        for attempt in range(4):
            _throttle()
            r = requests.post(f"{GROQ}/audio/speech", timeout=60,
                              headers={"Authorization": f"Bearer {config.GROQ_API_KEY}"},
                              json={"model": config.ORPHEUS_MODEL, "voice": config.ORPHEUS_VOICE,
                                    "input": spoken[:200], "response_format": "wav"})
            if r.status_code == 429:
                wait = float(r.headers.get("retry-after", 15 * (attempt + 1)))
                if wait > 90:  # daily allowance used up: don't stall the run, let the fallback take over
                    raise RuntimeError(f"Orpheus daily limit reached (retry in {wait / 60:.0f} min)")
                time.sleep(wait + 1)
                continue
            if not r.ok:
                raise RuntimeError(f"Orpheus {r.status_code}: {r.text[:300]}")
            break
        else:
            raise RuntimeError("Orpheus rate-limited")
        raw = out.with_name(f"{out.stem}_part{k:02d}_raw.wav")
        raw.write_bytes(r.content)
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
    with open(audio, "rb") as f:
        r = requests.post(f"{GROQ}/audio/transcriptions", timeout=120,
                          headers={"Authorization": f"Bearer {config.GROQ_API_KEY}"},
                          files={"file": (audio.name, f, "audio/wav")},
                          data={"model": "whisper-large-v3-turbo", "response_format": "verbose_json",
                                "timestamp_granularities[]": "word", "language": "en"})
    r.raise_for_status()
    words = r.json().get("words") or []
    return [{"word": w["word"].strip(), "start": float(w["start"]), "end": float(w["end"])}
            for w in words if w.get("word", "").strip()]


# ---------------- Kokoro (local) ----------------
@functools.lru_cache(maxsize=1)
def _kokoro_pipeline():
    from kokoro import KPipeline  # heavy import (PyTorch); only loaded when actually needed
    code = "b" if config.KOKORO_VOICE.startswith("b") else "a"   # bf_/bm_ voices are British
    return KPipeline(lang_code=code, repo_id="hexgrad/Kokoro-82M", device="cpu")


def _write_wav(samples, path: Path) -> None:
    import numpy as np
    pcm = (np.clip(np.asarray(samples, dtype="float32"), -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(KOKORO_RATE)
        w.writeframes(pcm.tobytes())


def _kokoro(text: str, out: Path) -> list[dict]:
    """Returns word timings straight from the model, so captions stay in sync without Whisper."""
    import numpy as np
    pipe = _kokoro_pipeline()
    audio, words, offset = [], [], 0.0
    for result in pipe(text, voice=config.KOKORO_VOICE, speed=config.KOKORO_SPEED):
        if result.audio is None:
            continue
        chunk = result.audio.detach().cpu().numpy() if hasattr(result.audio, "detach") else np.asarray(result.audio)
        for t in result.tokens or []:
            word = t.text.strip()
            if not word:
                continue
            # keep every token, timed or not: '$', '.', '%' get joined to the right word in assemble.normalize_words
            timed = t.start_ts is not None and t.end_ts is not None and re.search(r"\w", word)
            words.append({"word": word, "start": offset + t.start_ts if timed else None,
                          "end": offset + t.end_ts if timed else None})
        audio.append(chunk)
        offset += len(chunk) / KOKORO_RATE
    if not audio:
        raise RuntimeError("Kokoro produced no audio")
    raw = out.with_name(out.stem + "_kokoro.wav")
    _write_wav(np.concatenate(audio), raw)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-ar", "44100", "-ac", "2", str(out)],
                   check=True)
    if not any(w["start"] is not None for w in words):
        return _estimate_words(text, duration(out))
    return words


# ---------------- edge-tts ----------------
async def _edge(text: str, out: Path) -> list[dict]:
    import edge_tts
    words = []
    com = edge_tts.Communicate(text, config.TTS_VOICE, rate=config.TTS_RATE, boundary="WordBoundary")
    with open(out, "wb") as f:
        async for chunk in com.stream():
            if chunk["type"] == "audio":
                f.write(chunk["data"])
            elif chunk["type"] == "WordBoundary":
                start = chunk["offset"] / 1e7
                words.append({"word": chunk["text"], "start": start, "end": start + chunk["duration"] / 1e7})
    return words


def _espeak(text: str, out: Path) -> list[dict]:
    wav = out.with_name(out.stem + "_espeak.wav")
    subprocess.run(["espeak-ng", "-s", "165", "-w", str(wav), text], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav), "-ar", "44100", "-ac", "2", str(out)],
                   check=True)
    return _estimate_words(text, duration(out))


# ---------------- entry point ----------------
LEAD_KEEP_S, TAIL_KEEP_S = 0.04, 0.08   # breath of silence kept around each scene's speech


def _trim_edges(path: Path, words: list[dict]) -> tuple[float, list[dict]]:
    """Cuts the silence voices put before and after a clip (Kokoro adds ~0.4 s each side, which made ~1.3 s of
    dead air between scenes) and moves the word timings to match. Returns (new length, words)."""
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


def synthesize(text: str, out: Path, tone: str = "", engine: str | None = None) -> tuple[float, list[dict], str]:
    """Writes `out` (.wav) and returns (seconds, word timings, engine actually used), with edge silence trimmed."""
    length, words, used = _synthesize(text, out, tone, engine)
    length, words = _trim_edges(out, words)
    return length, words, used


def _synthesize(text: str, out: Path, tone: str = "", engine: str | None = None) -> tuple[float, list[dict], str]:
    text = re.sub(r"\[[^\]]*\]", "", text).strip()   # never speak stray tags
    engine = engine or config.TTS_ENGINE
    if engine == "orpheus":
        try:
            if not config.GROQ_API_KEY:
                raise RuntimeError("GROQ_API_KEY not set")
            _orpheus(text, tone, out)
            try:
                words = _whisper_words(out)
            except Exception as e:
                print(f"[tts] Whisper timings failed ({e}); estimating")
                words = []
            return duration(out), words or _estimate_words(text, duration(out)), "orpheus"
        except Exception as e:
            print(f"[tts] Orpheus failed ({e}); falling back to Kokoro")
            engine = "kokoro"
    if engine == "kokoro":
        try:
            words = _kokoro(text, out)
            return duration(out), words, "kokoro"
        except Exception as e:
            raise RuntimeError(f"Kokoro fallback failed too: {e}") from e
    if engine == "edge":
        mp3 = out.with_suffix(".mp3")
        for attempt in range(3):
            try:
                words = asyncio.run(_edge(text, mp3))
                subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp3), "-ar", "44100", "-ac", "2",
                                str(out)], check=True)
                return duration(out), words, "edge"
            except Exception as e:
                print(f"[tts] edge-tts attempt {attempt + 1} failed: {e}")
                time.sleep(3)
        raise RuntimeError("all voice engines failed")
    words = _espeak(text, out)
    return duration(out), words, "espeak"
