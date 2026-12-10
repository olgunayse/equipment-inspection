"""Make why.html and about.html from index.html.

All three pages share the same markup, app.js and styles.css; only the
<body data-page> and the <title> differ, and styles.css shows each page's
own sections. Edit index.html, then run from the project folder:
    python tools/make_pages.py
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = (ROOT / "index.html").read_text(encoding="utf-8")
TITLE = "<title>Predictive Equipment Failure Detection · Project 02</title>"
BODY = '<body data-page="check">'
assert SRC.count(TITLE) == 1 and SRC.count(BODY) == 1, "index.html changed shape"

PAGES = {
    "why.html": ("why", "Why this estimate · Predictive Equipment Failure Detection"),
    "about.html": ("about", "About · Predictive Equipment Failure Detection"),
}
for name, (page, title) in PAGES.items():
    html = SRC.replace(TITLE, f"<title>{title}</title>").replace(BODY, f'<body data-page="{page}">')
    html = html.replace("<!doctype html>", f"<!doctype html>\n<!-- Generated from index.html by tools/make_pages.py. Edit index.html, not this file. -->", 1)
    (ROOT / name).write_text(html, encoding="utf-8")
    print("wrote", name)
