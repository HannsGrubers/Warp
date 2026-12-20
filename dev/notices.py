"""Create the offline license index from the dependency lock and the preserved license texts."""

from __future__ import annotations

import argparse
import json
import re
from html import escape
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
NOTICES = ROOT / "notices"


def normalize(label):
    return re.sub("[-_.]+", "-", label).lower()


def links(folder):
    texts = []
    for file in sorted(folder.rglob("*")):
        if file.is_file():
            path = quote(file.relative_to(NOTICES).as_posix())
            texts.append(f'<a href="{path}">{escape(file.relative_to(folder).as_posix())}</a>')
    if not texts:
        raise ValueError(f"Missing notice for {folder.name}")
    return "<br>".join(texts)


def table(rows):
    body = "".join(
        f'<tr><td><a href="{escape(source)}">{escape(name)}</a></td><td>{escape(version)}</td><td>{links(folder)}</td></tr>'
        for name, version, source, folder in rows
    )
    return (
        "<table><thead><tr><th>Component</th><th>Version</th><th>Local notices</th></tr></thead>"
        "<tbody>" + body + "</tbody></table>"
    )


def render():
    rows = json.loads((ROOT / "dev/runtime.lock.json").read_text("utf8"))
    licenses = {normalize(folder.name): folder for folder in (NOTICES / "licenses").iterdir()}
    python = rows[0]["version"]
    bundled = [
        (
            "CPython",
            python,
            "https://www.python.org/downloads/release/python-" + python.replace(".", "") + "/",
            licenses[normalize("CPython-" + python)],
        ),
        (
            "PP-HumanSeg",
            "2023mar",
            "https://huggingface.co/opencv/human_segmentation_pphumanseg/tree/e876e63603f6c65c1a22576bfd5fc7c07ecf9eb9",
            licenses["pp-humanseg"],
        ),
    ]
    packages = []
    for item in rows[1:]:
        name = item["name"]
        version = item["version"]
        if item["group"] == "tool":
            name = {"colmap": "COLMAP", "brush_app": "Brush"}[name]
            source = item["url"].split("/download/")[0] + "/tag/" + version
            folder = NOTICES / "upstream" / (name + "-" + version.lstrip("v"))
        else:
            source = f"https://pypi.org/project/{name}/{version}/"
            folder = licenses[normalize(name + "-" + version)]
        packages.append((name, version, source, folder))
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Warp · Third-party notices</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
body {{ background:#191b1e;color:#e7e9ec;max-width:980px;margin:3em auto;padding:0 5%;font:16px/1.55 "Segoe UI",sans-serif }}
h1 {{font-size:2.2em}} h2 {{margin-top:2em}} a {{color:#92c9ff}} table {{width:100%;border-collapse:collapse;font-size:.94em}}
th,td {{text-align:left;padding:.65em;vertical-align:top;border-bottom:1px solid #444;overflow-wrap:anywhere}} th {{color:#ffbd7f}}
</style></head><body><h1>Third-party notices</h1>
<p>Warp’s original code is available under the <a href="../LICENSE">MIT License</a>. Third-party components retain their own terms. Project names link to upstream pages. The notice files are local.</p>
<h2>Included with Warp</h2>
<p>The application includes the Windows embeddable Python distribution and the unmodified PaddlePaddle human segmentation model from OpenCV Zoo.</p>
{table(bundled)}
<h2>Installed from the publishers</h2>
<p>Setup obtains these files separately. The <a href="https://github.com/HannsGrubers/Warp/blob/main/dev/runtime.lock.json">package list</a> records archive URLs, sizes and SHA-256 checksums. The installed application also keeps a local copy at <code>runtime.lock.json</code>.</p>
{table(packages)}
<h2>Additional license references</h2>
<p>Some packages include their own numerical, media, graphics or runtime libraries. The publisher’s terms apply to those components. Review them before redistributing any installed runtime.</p>
<p>{links(NOTICES / "upstream" / "GNU")}<br>{links(NOTICES / "upstream" / "FFmpeg-9.0.2")}</p>
</body></html>
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    target = NOTICES / "index.html"
    if parser.parse_args().check:
        if target.read_text(encoding="utf8") != render():
            raise SystemExit("Rebuild the notices with python dev/notices.py")
    else:
        target.write_text(render(), encoding="utf8", newline="\n")
