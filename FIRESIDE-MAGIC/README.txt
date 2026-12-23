Fireside Magic
heidi.ascii · instagram.com/heidi.ascii · 2026

------------------------------------------------------------
WHAT'S INSIDE
------------------------------------------------------------
  fireside_magic.py   the whole artwork in one file. Run it and it plays in a window.
  requirements.txt    the Python libraries it needs (numpy, pillow, pygame-ce)
  HOW_IT_WORKS.txt    how the artwork is made, step by step
  LICENSE.txt         terms of use
  images/             stills and a short preview

------------------------------------------------------------
HOW TO RUN
------------------------------------------------------------
1. Install Python 3.12 (https://www.python.org).
   Tip: a fresh virtual environment avoids clashes with an old 'pygame' install:
     python -m venv venv   then   venv\Scripts\activate   (macOS/Linux: source venv/bin/activate)
2. Open a terminal in this folder and install the libraries:

     pip install -r requirements.txt

3. Run the artwork:

     python fireside_magic.py

Controls
  Space   pause / play
  R       start again from the beginning
  S       save a full-size screenshot (PNG) next to the file
  Esc     quit

When it starts, a "lighting the fire..." bar fills while your computer draws the frames
(it uses all but one of your processor cores). Playback begins as soon as enough is ready
for the rest to keep up, so it never stutters. On a 12-thread PC that takes about 25 seconds;
on a smaller laptop it can take a minute or two. After the first run it loops from memory
(about 300 MB) at 30 fps.
On small or scaled screens the window shrinks to fit.

------------------------------------------------------------
TESTED ON
------------------------------------------------------------
  Tested:       Windows 11 + Python 3.12 (fresh virtual environment)
  Expected to work, not tested yet:
                Python 3.10, 3.11, 3.13, macOS, Linux

The fonts are the ones that come with Windows (Consolas, Segoe Script). On macOS or Linux
a similar font is used instead, so the letters may look slightly different.

------------------------------------------------------------
RULES
------------------------------------------------------------
You may run and read this code for your own personal, non-commercial enjoyment.

Please:
  - credit "by heidi.ascii" with a link to https://www.instagram.com/heidi.ascii
    whenever you show, share or build on it

Please don't:
  - sell it, or use it commercially, without written permission
  - re-upload it, or post the artwork, as your own
  - feed it to any AI: no training, and no pasting it into AI tools
    to copy, rewrite or imitate it

Full terms: LICENSE.txt

Questions: Instagram @heidi.ascii
