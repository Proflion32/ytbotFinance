The Ubuntu 24.04 packages the daily workflow installs (FFmpeg, LaTeX, Pango, fonts, espeak-ng): 183 files, ~190 MB.
They ship with the repo because GitHub's Ubuntu download server can be very slow (runs #22 and #23 crawled at
~100 kB/s and timed out before the bot even started). The workflow copies them into apt's cache, so it installs
straight from here. If Ubuntu later updates one of these packages, the run downloads just that one.
