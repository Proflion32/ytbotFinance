# shorts-bot

Makes and uploads one exam-level finance lesson a day as a YouTube Short, following an ordered curriculum, then learns from how past Shorts performed.

Each run (GitHub Actions, daily at 9am Singapore time, with a 3pm retry that only makes a video if the morning run didn't):

1. **Learn**: for every public Short, measures its first 4 days (views, average % viewed, likes, comments, shares, subs gained) once that window is complete, scores it against the rest of the channel, and writes `data/insights.json` (which hook styles, topic areas and visual formats work). The lesson order is fixed by the curriculum, so what it learns steers the hook style; the rest is there for you to read. Using the same window for every video stops older videos looking better just because they've been up longer.
2. **Choose**: takes the next lesson from the curriculum in `data/catalog.json` (time value of money, economics, capital budgeting, financial statements, equity and bond valuation, derivatives, alternatives, portfolio theory). The topic areas take turns, each working through its lessons in order, and part 2 of a series always goes out straight after part 1. When every lesson is done it starts again with fresh examples. The hook style is chosen by performance: about 75% of the time it leans toward what works, about 25% it tries something under-tested.
3. **Plan**: Groq (`openai/gpt-oss-120b`) writes the lesson as a tutor would (hook, concept with the correct term, the formula read aloud, a worked example on a calculator, what it means, a common exam trap, a one-line summary): the topic, title, narration, per-scene voice tone and a scene list. It is shown the best and worst past videos and the topics already covered, and its plan is checked (hook first, at least one calculator or data chart, no figures typed from memory, no symbols the voice would read out, formulas read aloud in words) and sent back for fixes if needed. There's no target length: the script is told to be as long as the idea needs, never padded, with only a sanity ceiling of about 260 words. After the real numbers are fetched, a fact-check pass reads the script with those numbers filled in. It checks every claim against them (bigger or smaller, rose or fell, whether the hook's question is actually answered), rewrites the narration so it's true and sounds like a natural human host. If the data contradicts the video's whole premise, the plan is thrown away and rewritten with the reason attached. The verdict is saved in `plan.json` under `review`.
4. **Compute**: every number on screen, in the voiceover, in the title and in the description is calculated in code (`bot/finance.py`) or pulled live from FRED / SEC EDGAR (`bot/data_sources.py`), and the year it's from is always said. Figures the AI types from memory (company results, rates, past events) are sent back for fixing and, if any slip through, cut before rendering. Company scenes can show one company over five years or compare two or three companies (revenue, profit, R&D, profit margins). The LLM only chooses inputs and writes placeholders like `{final}` or `{ratio}`. Inputs that don't parse or are out of range make that scene fall back to a plain text card rather than silently showing different numbers from the narration.
5. **Voice**: Groq's Orpheus voice model reads each scene in its tone (`[excited]`, `[dramatic]`, `[cheerful]`...), a few sentences per request, then Groq's Whisper recovers word timings for captions. Both are on Groq's free plan with the same key; requests are spaced to respect the 10-per-minute limit. There is deliberately no fallback voice, so the channel always sounds the same: if Orpheus is unavailable (usually its small free daily allowance, roughly two videos' worth, used up by test runs), the run stops without uploading and the 3pm retry tries again. Keep it to about one test run a day.
6. **Animate**: Manim draws each scene (equations, growth curves, loan breakdowns, NPV/IRR cash flows, bond price-yield curves with duration, the security market line, two-asset portfolio curves, WACC, dividend discount model sensitivity, option profit diagrams, effective annual rate, real data charts) timed to its narration.
7. **Assemble**: FFmpeg joins scenes, burns in word-by-word captions, levels the voice to YouTube loudness, optional background music.
8. **Upload**: as **private** by default so you can review in YouTube Studio first. History is committed back to the repo, which is how the bot knows its place in the curriculum. A video whose charts and calculators all failed to load is never uploaded as text cards: the script is rewritten, and if a lesson fails twice the next lesson gets the day. The video is also attached to the GitHub run for 14 days.

Only data that's free to republish is used: US government series (public domain), Freddie Mac's mortgage rate (credited on screen and in the description) and SEC filings. The S&P 500 index on FRED is deliberately excluded because S&P prohibits reproducing it without permission.

## One-time setup

### 1. Keys (all free)
| Secret | Where to get it |
|---|---|
| `GROQ_API_KEY` | console.groq.com → API Keys |
| `GROQ_API_KEY_2` (optional) | A backup key, used only when the main key hits a daily limit. Accept the Orpheus model's terms on that account too. |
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
2. **Settings → Secrets and variables → Actions → Secrets**: add the six secrets (seven with the optional backup key).
3. Optional **Variables**: `UPLOAD_PRIVACY` (`private` / `unlisted` / `public`), `ORPHEUS_VOICE` (`troy`, `austin`, `daniel`, `hannah`, `diana`, `autumn`), `GROQ_MODEL`.
4. **Actions → daily-short → Run workflow**, tick *dry run* the first time. Download the video from the run's artifacts and check it. To check scripts and visuals without spending the day's Orpheus allowance, tick *test voice* instead: it's a dry run with a robotic voice.

`apt-packages/` holds the Ubuntu packages the workflow installs (about 190 MB). They're in the repo because GitHub's
Ubuntu download server can be extremely slow, which made runs time out before the bot started; the workflow
installs from these files instead. Keep the folder when you upload updates.

## Run locally (Linux, macOS or WSL; Python 3.12)
```bash
sudo apt install ffmpeg libpango1.0-dev texlive-latex-extra dvisvgm fonts-inter espeak-ng   # macOS: brew install ffmpeg pango mactex espeak-ng
pip install -r requirements.txt
TTS_ENGINE=espeak python main.py --plan sample_plan.json --dry-run   # no keys needed (robotic test voice, never uploaded)
GROQ_API_KEY=... FRED_API_KEY=... python main.py --plan sample_plan.json --dry-run   # real voice + real data
```

Tests (`pip install pytest`, then `python -m pytest -q`) cover the maths, number parsing, placeholder handling, the LLM retry logic, voice chunking and the no-fallback rule, the curriculum order, every calculator against textbook answers, SEC data parsing and the analytics loop. The workflow runs them before every daily run.

## Tuning
- If the first run reports an error about terms for the Orpheus model, open that model's page in the Groq console and accept its terms.
- `bot/config.py`: voice, colours, explore rate, metrics window.
- `data/catalog.json`: the curriculum (`lessons`, in teaching order, each with what to teach and which calculator to use)
  and the hook styles. Edit a lesson's `teach` line to change what it covers, delete a lesson to drop it, or add your
  own. A lesson with `"after": "<id>"` is the next part of a series and always airs right after that lesson.
  When every lesson has been taught, the bot writes a new lesson itself (marked `"made_by": "bot"`), has a second
  AI pass check its formula and exam trap, and saves it in `data/added_lessons.json` once it has aired. If a new lesson fails the check,
  it re-teaches an old one with a fresh example instead.
- Sign-off: every video ends with the same card and line, set by the `OUTRO_TEXT` and `OUTRO_CTA` variables
  (defaults: "One finance lesson a day. Follow." and "Follow for one finance lesson a day.").
- `bot/planner.py`: the script-writing prompt and scene types.
- Groq retires models now and then. The bot checks which models exist on each run and falls back automatically, but if you see a warning in the logs, set `GROQ_MODEL` to a current one.
