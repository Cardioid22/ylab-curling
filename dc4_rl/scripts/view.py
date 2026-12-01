"""Open game logs in the viewer: python scripts/view.py runs/x/game.json [more.json ...]

Writes a self-contained HTML (viewer + embedded logs) next to the first log and opens it.
The viewer can also be opened directly (viewer/index.html) and logs dragged onto it.
"""
import json, os, sys, webbrowser

here = os.path.dirname(os.path.abspath(__file__))
paths = [a for a in sys.argv[1:] if not a.startswith("--")]
if not paths:
    sys.exit(__doc__)
games = [json.load(open(p, encoding="utf-8")) for p in paths]
html = open(os.path.join(here, "..", "viewer", "index.html"), encoding="utf-8").read()
payload = json.dumps(games, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
html = html.replace('<script>\n"use strict";', f'<script>window.DC4_GAMES = {payload};</script>\n<script>\n"use strict";', 1)
out = os.path.splitext(os.path.abspath(paths[0]))[0] + "_view.html"
open(out, "w", encoding="utf-8").write(html)
print(out)
if "--no-open" not in sys.argv:
    webbrowser.open("file:///" + out.replace(os.sep, "/"))
