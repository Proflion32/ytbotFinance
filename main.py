"""Daily run: learn from past videos -> plan -> voice -> animate -> assemble -> upload -> log.

  python main.py                     # full run (needs all secrets)
  python main.py --dry-run           # everything except upload / history update
  python main.py --plan sample_plan.json --dry-run   # skip the LLM, render a saved plan
  python main.py --once-a-day        # what the schedule runs: does nothing if today's video is already up
"""
import argparse
import datetime as dt
import json
import math
import shutil
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

from bot import analytics, assemble, config, planner, scenes, tts


def load_json(path, default):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def shift_words(words, offset):
    """Moves one scene's word timings to its place in the whole video. Tokens without timings (None) stay None
    and get attached to a neighbouring word by the caption code."""
    return [{**w, "start": None if w.get("start") is None else w["start"] + offset,
             "end": None if w.get("end") is None else w["end"] + offset} for w in words]


def voice_all(scene_list, out):
    """Voices every scene with the one channel voice. Any failure stops the run: no video beats a video in a
    different voice."""
    voiced, used = [], set()
    for i, s in enumerate(scene_list):
        path = out / f"voice_{i:02d}.wav"
        length, words, voice = tts.synthesize(s["narration"], path, s.get("tone", ""))
        voiced.append((path, length, words))
        used.add(voice)
    if len(used) != 1:
        raise RuntimeError(f"scenes came back in different voices: {used}")
    return voiced, used.pop()


def today():
    return dt.datetime.now(ZoneInfo(config.TIMEZONE)).date().isoformat()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="render only; no upload, no history write")
    ap.add_argument("--plan", help="use a saved plan JSON instead of calling the LLM")
    ap.add_argument("--skip-analytics", action="store_true")
    ap.add_argument("--once-a-day", action="store_true",
                    help="exit quietly if a video was already uploaded today (used by the scheduled runs)")
    args = ap.parse_args()

    out = config.OUT_DIR
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)

    history = load_json(config.HISTORY_FILE, [])
    insights = load_json(config.INSIGHTS_FILE, {})
    catalog = load_json(config.CATALOG_FILE, {})
    added = load_json(config.ADDED_LESSONS_FILE, [])     # kept apart so a catalog update never overwrites them
    catalog["lessons"] = catalog.get("lessons", []) + [l for l in added if l["id"] not in
                                                       {x["id"] for x in catalog.get("lessons", [])}]
    if args.once_a_day and not args.dry_run and any(h.get("date") == today() for h in history):
        print(f"[skip] today's video ({today()}) is already up; nothing to do")
        return

    # 1. learn from what's already out there
    if not args.skip_analytics and not args.dry_run and history:
        try:
            insights = analytics.update(history)
            config.INSIGHTS_FILE.write_text(json.dumps(insights, indent=2))
            print(f"[analytics] scored {insights.get('n_scored', 0)} videos")
        except Exception as e:
            print(f"[analytics] skipped: {e}")

    # 2. plan (a plan that can't make a complete video is thrown away and written again, once)
    if args.plan:
        raw = load_json(Path(args.plan), None)
        if raw is None:
            sys.exit(f"could not read plan {args.plan}")
        plan = planner.finalize(raw)
    else:
        # a rejected plan is rewritten once for the same lesson; if that fails too, the next lesson gets a turn
        # (a lesson whose data source is down mustn't block the whole curriculum)
        brief, new_lesson = planner.choose_brief(catalog, history, insights), None
        if brief["times_taught"] >= 1:   # every lesson has been taught: write a new one rather than repeat
            new_lesson = planner.invent_lesson(catalog, brief["category"])
            if new_lesson:
                catalog["lessons"].append(new_lesson)
                brief = planner.choose_brief(catalog, history, insights)
        feedback, failed = "", set()
        for attempt in range(3):
            raw = planner.make_plan(catalog, history, insights, feedback=feedback, brief=brief)
            try:
                plan = planner.finalize(raw, polish_script=True)  # fact-check + polish against the real numbers
                break
            except Exception as e:   # a rejected plan, or anything unexpected: never lose the day's video to it
                kind = "rejected" if isinstance(e, planner.PlanError) else f"failed unexpectedly: {type(e).__name__}"
                print(f"[plan] {kind} ({e}); writing a new plan")
                if attempt == 2:
                    raise
                if attempt == 0:
                    feedback, brief = str(e), raw["brief"]   # same lesson and hook, new script
                else:
                    failed.add(raw["lesson"])
                    print(f"[plan] lesson '{raw['lesson']}' failed twice; moving on to the next lesson today")
                    feedback, brief = "", planner.choose_brief(catalog, history, insights, skip=failed)
    print(f"[plan] {plan['title']}  ({plan.get('category')}, {plan.get('hook_style')}, {plan.get('selection_mode', 'manual')})")

    # 3. voice for every scene first
    try:
        voiced, plan["voice"] = voice_all(plan["scenes"], out)
    except Exception as e:
        sys.exit(f"[tts] the voice is unavailable ({e}). No video this run rather than a different voice; "
                 "the afternoon retry will try again.")

    # 4. visuals, timed to each scene's narration
    all_words, clips, audios, t0 = [], [], [], 0.0
    for i, (s, (voice, length, words)) in enumerate(zip(plan["scenes"], voiced)):
        dur = math.ceil(max(length + config.SCENE_PAD_S, scenes.min_duration(s)) * config.FPS) / config.FPS
        s["duration"] = dur
        all_words += shift_words(words, t0)
        raw_clip = scenes.render(s, dur, out, i)
        clip = out / f"clip_{i:02d}.mp4"
        assemble.normalize_clip(raw_clip, dur, clip)
        wav = out / f"voice_{i:02d}_padded.wav"
        assemble.pad_audio(voice, dur, wav)
        clips.append(clip)
        audios.append(wav)
        t0 += dur
        print(f"[render] scene {i + 1}/{len(plan['scenes'])} {s['type']:<15} {dur:5.2f}s")

    # 5. assemble
    assemble.concat_list(clips, out / "video.txt")
    assemble.concat_list(audios, out / "audio.txt")
    assemble.write_captions(all_words, out / "captions.ass")
    final = out / "final.mp4"
    if t0 > 175:
        sys.exit(f"video is {t0:.0f}s; Shorts must be under 3 minutes")
    assemble.final_render(out / "video.txt", out / "audio.txt", out / "captions.ass", final, t0)
    (out / "plan.json").write_text(json.dumps(plan, indent=2, default=str))
    print(f"[done] {final} ({t0:.1f}s, voice: {plan['voice']})")

    if args.dry_run:
        return
    if plan["voice"] != "orpheus":
        sys.exit(f"[upload] refusing to upload a video voiced with '{plan['voice']}' (test voice); "
                 "unset the TTS_ENGINE variable")

    # 6. upload + log
    from bot import youtube
    vid = youtube.upload(final, plan["title"], plan.get("description", ""), plan.get("tags", []))
    print(f"[upload] https://youtube.com/shorts/{vid} ({config.UPLOAD_PRIVACY})")
    history.append({
        "date": today(), "video_id": vid, "title": plan["title"], "topic": plan.get("topic"),
        "lesson": plan.get("lesson"), "category": plan.get("category"), "hook_style": plan.get("hook_style"),
        "primary_format": plan.get("primary_format"), "scene_types": plan.get("scene_types"),
        "uses_real_data": plan.get("uses_real_data"), "duration_s": round(t0, 1),
        "length_bucket": "under_40s" if t0 < 40 else "40_60s" if t0 < 60 else "over_60s",   # analytics learns what works
        "selection_mode": plan.get("selection_mode"), "privacy": config.UPLOAD_PRIVACY, "voice": plan["voice"],
    })
    config.HISTORY_FILE.write_text(json.dumps(history, indent=2))
    if not args.plan and new_lesson and plan.get("lesson") == new_lesson["id"]:   # keep a new lesson once it's aired
        config.ADDED_LESSONS_FILE.write_text(json.dumps(added + [new_lesson], indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
