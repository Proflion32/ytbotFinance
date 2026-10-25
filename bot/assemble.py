"""Captions (ASS) and final FFmpeg assembly."""
import random
import re
import subprocess
from pathlib import Path

from . import config

C = config


def _ts(t: float) -> str:
    t = max(t, 0)
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    return f"{int(h)}:{int(m):02d}:{s:05.2f}"


def _hex_to_ass(hex_color: str) -> str:
    r, g, b = hex_color[1:3], hex_color[3:5], hex_color[5:7]
    return f"&H00{b}{g}{r}".upper()


LEADING = set("$€£¥(“\"'‘[")
TRAILING = set(".,!?;:%)”\"'’]…")


def normalize_words(words: list[dict]) -> list[dict]:
    """Turns raw speech-engine tokens into caption words.
    '$' + '1,000' -> '$1,000', 'invest' + '.' -> 'invest.', '6' + '%' -> '6%'. Tokens without timings
    (punctuation, mostly) borrow their neighbour's. Markdown leftovers are dropped."""
    out, prefix = [], ""
    for w in words:
        tok = re.sub(r"[*_`{}\\]", "", str(w.get("word", ""))).strip()
        if not tok:
            continue
        if all(ch in LEADING for ch in tok):
            prefix += tok
            continue
        if all(ch in TRAILING for ch in tok):
            if out:
                out[-1]["word"] += tok
            continue
        start, end = w.get("start"), w.get("end")
        if start is None or end is None:
            if out:
                out[-1]["word"] += " " + prefix + tok
                prefix = ""
            else:
                prefix += tok + " "
            continue
        out.append({"word": prefix + tok, "start": float(start), "end": float(end)})
        prefix = ""
    return out


def write_captions(words: list[dict], path: Path, per_line: int = 3, max_chars: int = 18) -> None:
    """Words grouped 1-3 per line, short enough to always fit on one line (a wrapped caption grows upwards
    into the chart); the word being spoken is highlighted."""
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {C.WIDTH}
PlayResY: {C.HEIGHT}
WrapStyle: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,{C.FONT},76,&H00FFFFFF,&H00FFFFFF,&H00000000,&H64000000,-1,0,0,0,100,100,0,0,1,6,2,2,90,90,330,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    hl = _hex_to_ass(C.GOLD)
    groups, cur = [], []
    for w in normalize_words(words):
        if cur and len(" ".join(x["word"] for x in cur + [w])) > max_chars:
            groups.append(cur)
            cur = []
        cur.append(w)
        if len(cur) == per_line or re.search(r"[.,!?;:]$", w["word"]):
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)
    lines = []
    for gi, g in enumerate(groups):
        next_start = groups[gi + 1][0]["start"] if gi + 1 < len(groups) else g[-1]["end"] + 0.4
        for wi, w in enumerate(g):
            start = w["start"]
            end = g[wi + 1]["start"] if wi + 1 < len(g) else min(next_start, w["end"] + 0.6)
            text = " ".join(
                ("{\\c" + hl + "&}" + x["word"].upper() + "{\\c&H00FFFFFF&}") if x is w else x["word"].upper()
                for x in g)
            lines.append(f"Dialogue: 0,{_ts(start)},{_ts(end)},Cap,,0,0,0,,{text}")
    path.write_text(header + "\n".join(lines) + "\n", encoding="utf-8")


def _run(cmd):
    subprocess.run(cmd, check=True)


def normalize_clip(src: Path, dur: float, dst: Path) -> None:
    """Force an exact length so audio and video stay in sync across scenes."""
    _run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src),
          "-vf", f"tpad=stop_mode=clone:stop_duration=2,fps={C.FPS},format=yuv420p",
          "-t", f"{dur:.3f}", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", str(dst)])


def pad_audio(src: Path, dur: float, dst: Path) -> None:
    _run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-af", "apad", "-t", f"{dur:.3f}",
          "-ar", "44100", "-ac", "2", str(dst)])


def concat_list(paths: list[Path], list_file: Path) -> None:
    list_file.write_text("".join(f"file '{p.resolve()}'\n" for p in paths))


def final_render(video_list: Path, audio_list: Path, captions: Path, out: Path, total: float) -> None:
    music = sorted((C.ASSETS_DIR / "music").glob("*.mp3")) if (C.ASSETS_DIR / "music").exists() else []
    cmd = ["ffmpeg", "-y", "-loglevel", "error",
           "-f", "concat", "-safe", "0", "-i", str(video_list),
           "-f", "concat", "-safe", "0", "-i", str(audio_list)]
    subs = f"subtitles={captions.as_posix()}"
    # voice levelled to YouTube's ~-14 LUFS so Orpheus and edge-tts fallback days sound the same
    voice = "[1:a]loudnorm=I=-14:TP=-1.5:LRA=11,aresample=44100"
    if music:
        cmd += ["-stream_loop", "-1", "-i", str(random.choice(music))]
        fc = (f"[0:v]{subs}[v];{voice}[vo];"
              f"[2:a]volume={C.MUSIC_VOLUME},afade=t=out:st={max(total - 1.5, 0):.2f}:d=1.5[m];"
              f"[vo][m]amix=inputs=2:duration=first:normalize=0[a]")
    else:
        fc = f"[0:v]{subs}[v];{voice}[a]"
    cmd += ["-filter_complex", fc, "-map", "[v]", "-map", "[a]",
            "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-t", f"{total:.3f}", "-movflags", "+faststart", str(out)]
    _run(cmd)
