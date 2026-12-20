"""Build the offline source guide from Warp's current files, comments and Markdown.

This is a development tool. Neither Markdown parsing nor syntax highlighting
runs in Warp.exe. Everything needed to read the finished HTML is embedded.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import html
import json
import posixpath
import re
import subprocess
from pathlib import Path
from urllib.parse import unquote

from markdown_it import MarkdownIt
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import get_lexer_by_name
from tours import TOURS

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEFAULT_OUTPUT = ROOT / "Read Warp.html"
LANGUAGES = {
    ".py": ("Python", "python"),
    ".cu": ("CUDA", "cuda"),
    ".cs": ("C#", "csharp"),
    ".ps1": ("PowerShell", "powershell"),
    ".vert": ("GLSL", "glsl"),
    ".frag": ("GLSL", "glsl"),
    ".comp": ("GLSL", "glsl"),
    ".qss": ("Qt Style Sheets", "css"),
}
FORMAT = HtmlFormatter(nowrap=True)
MARKDOWN = MarkdownIt("commonmark", {"html": False}).enable("table")


def code_files():
    """Read only first-party code. Never index a cache, an extracted build or a scan."""
    files = [
        *sorted((ROOT / "app").rglob("*")),
        *sorted((ROOT / "assets").glob("*")),
        *sorted((ROOT / "dev").glob("*")),
        *sorted((ROOT / "qa").glob("*.py")),
        ROOT / "dev/mcp/run_capture.py",
        ROOT / "pack.py",
    ]
    return [file for file in files if file.is_file() and file.suffix in LANGUAGES]


def python_symbols(source):
    """Resolve ranges by AST position so moving code cannot invalidate a tour."""
    symbols = []

    def index(node, prefix=""):
        for child in node.body:
            if not isinstance(child, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            start = child.decorator_list[0].lineno if child.decorator_list else child.lineno
            name = prefix + child.name
            description = ast.get_docstring(child) or ""
            symbols.append([name, start, child.end_lineno, description.split("\n")[0]])
            index(child, name + ".")

    tree = ast.parse(source)
    index(tree)
    introduction = ast.get_docstring(tree) or ""
    return symbols, introduction.split("\n")[0]


def native_symbols(source, suffix):
    """Index regular kernel and worker declarations through their matching closing brace."""
    if suffix == ".cs":
        prefix = r"(?:(?:internal|static|public|private|unsafe|sealed|protected)\s+)+(?:\w+(?:\[\])?\s+)?"
    elif suffix in {".cu", ".vert", ".comp", ".frag"}:
        prefix = r'(?:(?:extern "C"|__global__|DEVICE_INLINE|__device__|inline|static)\s+)*\w+\s+'
    else:
        return [], ""

    # Use tokens when counting braces so C# literals and comments are harmless.
    lexer = get_lexer_by_name(LANGUAGES[suffix][1], stripnl=False, ensurenl=False)
    brace_map = {}
    stack = []
    for offset, token, text in lexer.get_tokens_unprocessed(source):
        category = str(token)
        if "String" in category or "Comment" in category:
            continue
        for match in re.finditer(r"[{}]", text):
            at = offset + match.start()
            if match[0] == "{":
                stack.append(at)
            elif stack:
                brace_map[stack.pop()] = at
    pattern = re.compile(r"^[ \t]*" + prefix + r"(\w+)\s*\([^;{}]*\)\s*\{", re.MULTILINE)
    symbols = []
    for match in pattern.finditer(source):
        opening = match.end() - 1
        if opening not in brace_map or match[1] in ("if", "for", "while", "switch"):
            continue
        first = 1 + source.count("\n", 0, match.start())
        last = 1 + source.count("\n", 0, brace_map[opening])
        symbols.append([match[1], first, last, ""])
    return symbols, source.splitlines()[0].removeprefix("// ").strip()


def describe(file: Path):
    """Preserve indentation and every original line in the syntax-colored version."""
    source = file.read_text(encoding="utf-8-sig")
    if file.suffix == ".py":
        symbols, intro = python_symbols(source)
    else:
        symbols, intro = native_symbols(source, file.suffix)
    language, lexer = LANGUAGES[file.suffix]
    markup = highlight(source, get_lexer_by_name(lexer, stripnl=False), FORMAT)
    lines = markup.removesuffix("\n").split("\n")
    plain = [html.unescape(re.sub("<[^>]+>", "", line)) for line in lines]
    if plain != source.splitlines():
        raise ValueError(f"Highlighting changed the original source of {file}")
    return {
        "language": language,
        "intro": intro,
        "lines": lines,
        "symbols": symbols,
        "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
    }


def articles(files):
    """Resolve the documentation links into offline guide, code or local file destinations."""
    pages = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
    pages += sorted((ROOT / "app/solver").rglob("*.md"))
    names = {page.relative_to(ROOT).as_posix(): page for page in pages}
    documents = {}

    for name, path in names.items():
        text = path.read_text(encoding="utf-8")
        rendered = MARKDOWN.render(text)

        def resolve_link(match):
            reference = unquote(html.unescape(match[1]))
            if reference.startswith("https://"):
                return 'href="' + html.escape(reference, quote=True) + '" rel="noreferrer"'
            if "://" in reference or reference.startswith("/"):
                raise ValueError("Use relative links in the offline guide")
            # Markdown section anchors are not part of a Windows file name.
            target, _, section = reference.partition("#")
            local = (
                posixpath.normpath(posixpath.join(posixpath.dirname(name), target))
                if target
                else name
            )
            if not (ROOT / local).is_file():
                raise FileNotFoundError(f"{name} points to {local}")
            if local in names:
                url = "#guide/" + local
                if section:
                    article = MARKDOWN.render(names[local].read_text(encoding="utf-8"))
                    headings = re.findall(r"<h[23]>(.*?)</h[23]>", article)
                    slugs = [
                        re.sub(
                            r"[^a-z0-9]+", "-", html.unescape(re.sub("<[^>]+>", "", s)).lower()
                        ).strip("-")
                        for s in headings
                    ]
                    if section not in slugs:
                        raise ValueError(f"Missing section {section} in {local}")
                    url += "@" + section
            elif local in files:
                url = "#file/" + local
            else:
                url = local
            return 'href="' + html.escape(url, quote=True) + '"'

        documents[name] = {
            "title": text.splitlines()[0].removeprefix("# "),
            "html": re.sub(r'href="([^"]+)"', resolve_link, rendered),
        }
    return documents


def build(check_navigation=False):
    files = {file.relative_to(ROOT).as_posix(): describe(file) for file in code_files()}
    documents = articles(files)
    tours = []
    for tour in TOURS:
        if tour.guide not in documents:
            raise ValueError(tour.guide)
        for stop in tour.stops:
            matches = [row for row in files[stop.file]["symbols"] if row[0] == stop.symbol]
            if len(matches) != 1:
                raise ValueError(f"Expected one definition for {stop.file} / {stop.symbol}")
        tours.append(
            dict(title=tour.title, guide=tour.guide, stops=[s._asdict() for s in tour.stops])
        )

    config = (ROOT / "app/studio_config.py").read_text(encoding="utf-8")
    version = re.search(r'^VERSION = "([^"]+)"', config, re.MULTILINE)[1]
    data = {"version": version, "files": files, "guides": documents, "tours": tours}
    if check_navigation:
        # Test the pure lookup and routing functions with the source-derived index.
        # No browser, HTTP server or access to local scan folders is needed.
        index = {
            "files": {
                k: {"symbols": f["symbols"], "count": len(f["lines"])} for k, f in files.items()
            },
            "guides": {k: {"title": d["title"]} for k, d in documents.items()},
            "tours": tours,
        }
        subprocess.run(
            ["node", str(HERE / "test_routes.js")],
            input=json.dumps(index).encode("utf-8"),
            check=True,
        )
        subprocess.run(["node", "--check", str(HERE / "reader.js")], check=True)
    # Escape angle brackets in JSON to keep literal code inside its data element.
    encoded = json.dumps(data, separators=(",", ":"), ensure_ascii=False).replace("<", r"\u003c")
    values = {
        "STYLE": (HERE / "style.css").read_text(encoding="utf-8"),
        "SCRIPT": "\n".join(
            (HERE / name).read_text(encoding="utf-8") for name in ("routes.js", "reader.js")
        ),
        "LOGO": (ROOT / "assets/mark.svg").read_text(encoding="utf-8"),
        "VERSION": version,
        "DATA": encoded,
    }
    template = (HERE / "index.html").read_text(encoding="utf-8")
    result = re.sub(r"\{\{(\w+)\}\}", lambda match: values[match[1]], template)
    print(f"{len(files)} files, {sum(len(f['symbols']) for f in files.values())} symbols")
    print(f"{len(documents)} guides and {sum(len(t.stops) for t in TOURS)} reading stops")
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true", help="Fail if the saved guide is out of date")
    cli.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = cli.parse_args()
    rendered = build(check_navigation=args.check)
    if args.check:
        if args.output.read_text(encoding="utf-8") != rendered:
            raise SystemExit("Regenerate the offline source guide")
    else:
        args.output.write_text(rendered, encoding="utf-8", newline="\n")
    print(args.output)


if __name__ == "__main__":
    main()
