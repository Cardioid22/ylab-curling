"""Open game logs in the viewer: python scripts/view.py <log.json | folder> [more ...] [--no-open]

A folder means every game log in it (files whose "format" is dc4_rl.game/1; result summaries
are skipped). Writes a self-contained HTML (viewer + embedded logs) and opens it in the browser.
The viewer can also be opened directly (viewer/index.html) and logs dragged onto it.
Windows: double-click view.bat (all logs in runs/eval) or drop log files onto it.
"""
import glob
import json
import os
import sys
import webbrowser

here = os.path.dirname(os.path.abspath(__file__))
FORMAT = "dc4_rl.game/1"


def collect(args):
    """(path, game) pairs for every log named directly or found in a named folder."""
    out = []
    for a in args:
        if os.path.isdir(a):
            for p in sorted(glob.glob(os.path.join(a, "*.json"))):
                try:
                    g = json.load(open(p, encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                if isinstance(g, dict) and g.get("format") == FORMAT:
                    out.append((p, g))
        else:
            out.append((a, json.load(open(a, encoding="utf-8"))))
    return out


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args:
        sys.exit(__doc__)
    found = collect(args)
    if not found:
        sys.exit(f"no game logs ({FORMAT}) in: {' '.join(args)}")
    for p, _ in found:
        print("  " + os.path.basename(p))
    games = [g for _, g in found]
    html = open(os.path.join(here, "..", "viewer", "index.html"), encoding="utf-8").read()
    payload = json.dumps(games, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = html.replace('<script>\n"use strict";', f'<script>window.DC4_GAMES = {payload};</script>\n<script>\n"use strict";', 1)
    if len(found) == 1:
        out = os.path.splitext(os.path.abspath(found[0][0]))[0] + "_view.html"
    else:
        first = args[0] if os.path.isdir(args[0]) else os.path.dirname(os.path.abspath(args[0]))
        out = os.path.join(os.path.abspath(first), "_all_games_view.html")
    open(out, "w", encoding="utf-8").write(html)
    print(f"{len(games)} game log(s) -> {out}")
    if "--no-open" not in sys.argv:
        webbrowser.open("file:///" + out.replace(os.sep, "/"))


if __name__ == "__main__":
    main()
