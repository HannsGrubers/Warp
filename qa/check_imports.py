"""Check first-party Python imports without starting the app or importing GPU libraries.

Ruff checks a name in the importing module. This extra check also follows
module.member references across Warp's three packaged Python search roots.
It intentionally leaves dynamic callbacks and third-party packages alone.
"""

from __future__ import annotations

import ast
from pathlib import Path

APP = Path(__file__).resolve().parents[1] / "app"
ROOTS = (APP, APP / "solver")


def resolve_module(name: str, parent: Path, level: int = 0):
    """Resolve absolute imports like python312._pth and relative imports like a package."""
    bases = (parent.parents[level - 1],) if level else ROOTS
    for base in bases:
        path = base.joinpath(*name.split("."))
        for candidate in (path / "__init__.py", path.with_suffix(".py")):
            if candidate.is_file():
                return candidate
    return None


def definitions(tree):
    """Include re-exported names and constants in a module's statically declared API."""
    names = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)):
            names.add(node.name)
        elif isinstance(node, (ast.AnnAssign, ast.Assign)):
            targets = [node.target] if isinstance(node, ast.AnnAssign) else node.targets
            names.update(
                name.id
                for target in targets
                for name in ast.walk(target)
                if isinstance(name, ast.Name)
            )
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update(alias.asname or alias.name.split(".")[0] for alias in node.names)
    return names


def check():
    modules = {file: ast.parse(file.read_text(encoding="utf-8-sig")) for file in APP.rglob("*.py")}
    symbols = {file: definitions(tree) for file, tree in modules.items()}
    failures = []
    checked = 0
    for file, tree in modules.items():
        imports = {}

        def require(target, name, line):
            nonlocal checked
            checked += 1
            if name not in symbols[target]:
                failures.append(f"{file.relative_to(APP)}:{line} uses missing {target.stem}.{name}")

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    target = resolve_module(alias.name, file)
                    if target in modules:
                        imports[alias.asname or alias.name] = target
            elif isinstance(node, ast.ImportFrom):
                parent = resolve_module(node.module or "", file, node.level)
                if parent not in modules:
                    continue
                for alias in node.names:
                    if alias.name == "*":
                        failures.append(f"Wildcard import in {file.relative_to(APP)}:{node.lineno}")
                        continue
                    member = parent.parent / (alias.name + ".py")
                    if parent.name == "__init__.py" and member in modules:
                        imports[alias.asname or alias.name] = member
                    else:
                        require(parent, alias.name, node.lineno)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Attribute) or not isinstance(node.value, ast.Name):
                continue
            target = imports.get(node.value.id)
            if target:
                require(target, node.attr, node.lineno)
    if failures:
        raise SystemExit("\n".join(failures))
    print(
        f"Checked {checked} statically resolvable references in {len(modules)} application modules."
    )


if __name__ == "__main__":
    check()
