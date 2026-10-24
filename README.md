# shorts-bot

Makes and uploads one finance-explainer YouTube Short a day, then learns from how past Shorts performed.

Each run (GitHub Actions, daily at 9:17am Singapore time):

1. **Learn**: for every public Short, measures its first 4 days (views, average % viewed, likes, comments, shares, subs gained) once that window is complete, scores it against the rest of the channel, and writes `data/insights.json` (which categories, hook styles and visual formats work). Using the same window for every video stops older videos looking better just because they've been up longer.
2. **Choose**: picks a category and hook style. About 75% of the time it leans toward what performs; about 25% it tries something under-tested so it keeps learning. Until 4 videos have been measured it simply rotates evenly.
3. **Plan**: Groq (`openai/gpt-oss-120b`) writes the topic, title, narration, per-scene voice tone and a scene list. It is shown the best and worst past videos and the topics already covered, and its plan is checked (hook first, at least one calculator or data chart, no figures typed from memory, no symbols the voice would read out, formulas read aloud in words) and sent back for fixes if needed. There's no target length: the script is told to be as long as the idea needs, never padded, with only a sanity ceiling of about 230 words. After the real numbers are fetched, a fact-check pass reads the script with those numbers filled in. It checks every claim against them (bigger or smaller, rose or fell, whether the hook's question is actually answered), rewrites the narration so it's true and sounds like a natural human host, and can fix the hook text and title. If the data contradicts the video's whole premise, the plan is thrown away and rewritten with the reason attached. The verdict is saved in `plan.json` under `review`.
4. **Compute**: every number on screen, in the voiceover, in the title and in the description is calculated in code (`bot/finance.py`) or pulled live from FRED / SEC EDGAR (`bot/data_sources.py`), and the year it's from is always said. Figures the AI types from memory (company results, rates, past events) are sent back for fixing and, if any slip through, cut before rendering. Company scenes can show one company over five years or compare two or three companies (revenue, profit, R&D, profit margins). The LLM only chooses inputs and writes placeholders like `{final}` or `{ratio}`. Inputs that don't parse or are out of range make that scene fall back to a plain text card rather than silently showing different numbers from the narration.
5. **Voice**: Groq's Orpheus voice model reads each scene in its tone (`[excited]`, `[dramatic]`, `[cheerful]`...), sentence by sentence, then Groq's Whisper recovers word timings for captions. Both are on Groq's free plan with the same key; requests are spaced to respect the 10-per-minute limit. If Orpheus fails, the whole video is re-voiced with Kokoro, an open-source voice model that runs on the GitHub runner itself (no outside service, Apache-2.0 licence), so a video never switches voice half-way. Kokoro sounds natural but steadier, without Orpheus's tones.
6. **Animate**: Manim draws each scene (equations, growth curves, comparisons, loan breakdowns, inflation, real data charts) timed to its narration.
7. **Assemble**: FFmpeg joins scenes, burns in word-by-word captions, levels the voice to YouTube loudness, optional background music.
8. **Upload**: as **private** by default so you can review in YouTube Studio first. History is committed back to the repo. The video is also attached to the GitHub run for 14 days.

Only data that's free to republish is used: US government series (public domain), Freddie Mac's mortgage rate (credited on screen and in the description) and SEC filings. The S&P 500 index on FRED is deliberately excluded because S&P prohibits reproducing it without permission.

## One-time setup

### 1. Keys (all free)
| Secret | Where to get it |
|---|---|
| `GROQ_API_KEY` | console.groq.com → API Keys |
| `FRED_API_KEY` | fred.stlouisfed.org → My Account → API Keys |
| `SEC_USER_AGENT` | Just text: `yourname youremail@gmail.com` (SEC requires a contact) |
| `YT_CLIENT_ID`, `YT_CLIENT_SECRET`, `YT_REFRESH_TOKEN` | Steps below |

### 2. YouTube API access (personal Google account that owns the channel)
1. Create the channel on YouTube first.
2. console.cloud.google.com → new project → **APIs & Services → Library** → enable **YouTube Data API v3** and **YouTube Analytics API**.
3. **OAuth consent screen** → External → app name + your email → add yourself as a test user → then **Publish app** so the status is **In production**. In "Testing", Google expires refresh tokens after 7 days and uploads stop.
4. **Credentials → Create credentials → OAuth client ID → Desktop app** → download the JSON.
5. On your computer: `pip install google-auth-oauthlib`, then `python scripts/get_refresh_token.py client_secret.json`. Sign in, pick the channel, accept the "unverified app" warning (it's your own app). Put the three printed values into GitHub secrets.

Uploads use YouTube's separate upload quota (100 per day), so one a day is nowhere near it.

### 3. GitHub
1. Push this folder to your repo.
2. **Settings → Secrets and variables → Actions → Secrets**: add the six secrets.
3. Optional **Variables**: `UPLOAD_PRIVACY` (`private` / `unlisted` / `public`), `ORPHEUS_VOICE` (`troy`, `austin`, `daniel`, `hannah`, `diana`, `autumn`), `GROQ_MODEL`.
4. **Actions → daily-short → Run workflow**, tick *dry run* the first time. Download the video from the run's artifacts and check it.

## Run locally (Linux, macOS or WSL; Python 3.12)
```bash
sudo apt install ffmpeg libpango1.0-dev texlive-latex-extra dvisvgm fonts-inter espeak-ng   # macOS: brew install ffmpeg pango mactex espeak-ng
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
TTS_ENGINE=kokoro python main.py --plan sample_plan.json --dry-run   # no keys needed; hear the fallback voice
TTS_ENGINE=espeak python main.py --plan sample_plan.json --dry-run   # fastest test (robotic voice)
GROQ_API_KEY=... FRED_API_KEY=... python main.py --plan sample_plan.json --dry-run   # real voice + real data
```

Tests (`pip install pytest`, then `python -m pytest -q`) cover the maths, number parsing, placeholder handling, the LLM retry logic, voice chunking and fallback, SEC data parsing and the analytics loop. The workflow runs them before every daily run.

## Tuning
- If the first run reports an error about terms for the Orpheus model, open that model's page in the Groq console and accept its terms.
- `bot/config.py`: voice, colours, explore rate, metrics window.
- `data/catalog.json`: the topic categories and hook styles the bot rotates through. Delete a line to stop a topic,
  or add your own (a name plus a one-line description). Until there are performance numbers, the bot works through
  the categories evenly; after that it favours the ones that perform.
- Sign-off: every video ends with the same card and line, set by the `OUTRO_TEXT` and `OUTRO_CTA` variables
  (defaults: "One money idea a day. Follow." and "Follow for one money idea a day.").
- `bot/planner.py`: the script-writing prompt and scene types.
- Groq retires models now and then. The bot checks which models exist on each run and falls back automatically, but if you see a warning in the logs, set `GROQ_MODEL` to a current one.
