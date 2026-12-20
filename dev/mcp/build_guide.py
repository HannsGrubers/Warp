"""Render the offline workflow guide from the same Markdown used on GitHub."""

from __future__ import annotations

import argparse
import json
import re
from html import escape
from pathlib import Path

from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parents[2]
LAYOUT = Path(__file__).with_name("layout.html").read_text("utf8")


def render(source, check):
    src = ROOT / source
    guide = source == "docs/MCP.md"
    text = src.read_text("utf8")
    examples = [json.loads(piece) for piece in re.findall(r"```json\n(.*?)\n```", text, re.S)]
    if guide:
        # Developer file links in the implementation map belong in the source
        # reader. The installed package deliberately excludes build scripts.
        text = text.split("## Implementation map")[0]
    body = MarkdownIt("commonmark", {"html": False}).enable("table").render(text)
    toc = []

    def add(match):
        title = match[1]
        slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
        toc.append(f'<a href="#{slug}">{title}</a>')
        return f'<h2 id="{slug}">{title}</h2>'

    body = re.sub(r"<h2>(.*?)</h2>", add, body)
    body = body.replace("<table>", '<div class="table"><table>').replace(
        "</table>", "</table></div>"
    )
    rendered = (
        LAYOUT.replace("%NAV%", "".join(toc))
        .replace("%NAME%", src.name)
        .replace("%TITLE%", escape(text.splitlines()[0].removeprefix("# ")))
        .replace("%SUB%", "Local workflows")
        .replace("%CONTENT%", body)
    )
    dest = src.with_suffix(".html")
    if check:
        if not dest.exists() or dest.read_text("utf8") != rendered:
            raise ValueError("Rebuild " + str(dest))
    else:
        dest.write_text(rendered, encoding="utf8")
    print(src.name, len(examples), "JSON examples,", len(toc), "sections")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    render("docs/MCP.md", args.check)
