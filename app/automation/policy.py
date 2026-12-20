"""Trusted, local profile configuration and root-relative filesystem policy.

Profiles are provisioned by a person, never by an MCP tool. Requests name
aliases, never executables, environment variables, raw jobs or absolute paths.
Existing files remain read-only. New outputs always occupy fresh directories.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath

from studio_config import BASE

ALIAS = re.compile(r"[A-Za-z][a-zA-Z0-9_-]{0,47}\Z")
FORBIDDEN = re.compile(r'[\x00-\x1f<>:"|?*]')
PERMISSIONS = frozenset(("generate", "convert", "export", "control", "dataset_zip", "brush"))
LIMITS = {
    "max_jobs": (8, 1, 100),
    "max_files": (10000, 12, 200000),
    "max_input_gib": (40, 1, 2048),
    "max_run_minutes": (180, 1, 10080),
    "max_steps": (60000, 1, 2147483647),
    "max_splats": (2000000, 50000, 5500000),
    "max_output_gib": (80, 1, 8192),
    "reserve_gib": (5, 1, 1024),
    "plan_ttl_seconds": (1800, 60, 86400),
    "idle_seconds": (180, 10, 86400),
}


class Problem(Exception):
    """An error suitable for disclosure to an authorized workflow."""

    def __init__(self, code, message, *, retryable=False):
        super().__init__(message)
        self.code = code
        self.retryable = retryable

    def payload(self):
        return dict(code=self.code, message=str(self), retryable=self.retryable)


def canonical(value):
    return json.dumps(
        value, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False
    )


def digest(value):
    return "sha256:" + hashlib.sha256(canonical(value).encode()).hexdigest()


def denied():
    raise Problem(
        "ACCESS_DENIED", "Choose a permitted local file or folder under a configured root."
    )


def relative_name(text):
    """Check raw parts before Windows has a chance to normalize them."""
    if not isinstance(text, str) or not text or len(text) > 2048 or PureWindowsPath(text).anchor:
        denied()
    if text == ".":
        return Path(".")
    parts = text.replace("\\", "/").split("/")
    if any(
        not item
        or item in (".", "..")
        or item.endswith((" ", "."))
        or FORBIDDEN.search(item)
        or PureWindowsPath(item).is_reserved()
        for item in parts
    ):
        denied()
    return Path(*parts)


def check_entry(path):
    info = path.lstat()
    if (
        stat.S_ISLNK(info.st_mode)
        or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    ):
        denied()
    if not (stat.S_ISREG(info.st_mode) or stat.S_ISDIR(info.st_mode)):
        denied()
    return info


def trusted_directory(path, create=False):
    path = Path(path)
    if not path.is_absolute():
        path = BASE / path
    path = path.absolute()
    if path.drive.startswith("\\\\") or ".." in path.parts:
        denied()
    if os.name == "nt":
        import ctypes

        if ctypes.windll.kernel32.GetDriveTypeW(str(path.anchor)) != 3:
            denied()
    # Reject junctions before creating any child of the configured path.
    for parent in (*reversed(path.parents), path):
        if not parent.exists() and create:
            parent.mkdir()
        info = check_entry(parent)
        if not stat.S_ISDIR(info.st_mode):
            denied()
    return path.resolve(strict=True)


def member(root, name, *, directory=None):
    """Walk each component. A link whose final target happens to be local is still rejected."""
    rel = relative_name(str(name))
    check_entry(root)
    path = root
    for part in rel.parts:
        path = path / part
        check_entry(path)
    resolved = path.resolve(strict=True)
    if not resolved.is_relative_to(root):
        denied()
    if directory is not None and resolved.is_dir() != directory:
        raise Problem(
            "INVALID_INPUT", "Expected a directory." if directory else "Expected a regular file."
        )
    return resolved


def profile_file(name):
    if not ALIAS.fullmatch(name) or PureWindowsPath(name).is_reserved():
        denied()
    return BASE / "Automation" / "Profiles" / (name + ".json")


def registration(name="local"):
    """Portable installations can move. Resolve the current executable at copy time."""
    profile_file(name)
    return {
        "mcpServers": {
            "warp": {"command": str(BASE / "Warp.exe"), "args": ["--mcp", "--profile", name]}
        }
    }


def provision(name):
    """Create a closed-by-default drop folder. Never grant access to existing scans."""
    path = profile_file(name)
    trusted_directory(path.parent, True)
    if path.exists():
        raise Problem(
            "PROFILE_EXISTS", "The profile already exists. Its settings have been preserved."
        )
    home = BASE / "Automation" / name
    for leaf in ("Inbox", "Results", "State"):
        trusted_directory(home / leaf, True)

    def relative(leaf):
        return (home / leaf).relative_to(BASE).as_posix()

    record = dict(
        schema=1,
        inputs={"captures": relative("Inbox")},
        outputs={"results": relative("Results")},
        state=relative("State"),
        permissions=["generate", "convert", "export", "control"],
        limits={key: spec[0] for key, spec in LIMITS.items()},
    )
    with path.open("x", encoding="utf8") as f:
        json.dump(record, f, indent=2)
    clients = trusted_directory(BASE / "Automation" / "Clients", True)
    example = clients / (name + ".json")
    if not example.exists():
        with example.open("x", encoding="utf8") as f:
            json.dump(registration(name), f, indent=2)
    return path


@dataclass(frozen=True)
class Profile:
    name: str
    inputs: dict
    outputs: dict
    state: Path
    permissions: frozenset
    limits: dict
    signature: str

    def require(self, permission):
        if permission not in self.permissions:
            raise Problem(
                "ACCESS_DENIED", f"The local profile does not grant {permission} permission."
            )

    def input(self, alias, relative):
        if alias not in self.inputs:
            denied()
        return member(self.inputs[alias], relative)

    def output(self, alias):
        if alias not in self.outputs:
            denied()
        return trusted_directory(self.outputs[alias])

    def check_current(self):
        if read_profile(self.name).signature != self.signature:
            raise Problem(
                "PROFILE_CHANGED", "Restart the job host and client to apply the changed profile."
            )


def read_profile(name):
    path = profile_file(name)
    if not path.is_file():
        raise Problem(
            "PROFILE_REQUIRED", "Provision an automation profile with --mcp-init before connecting."
        )
    trusted_directory(path.parent)
    if check_entry(path).st_size > 65536:
        denied()
    data = json.loads(path.read_text("utf-8-sig"))
    valid = ("schema", "inputs", "outputs", "permissions", "state", "limits")
    if not isinstance(data, dict) or set(data) != set(valid) or data.get("schema") != 1:
        denied()

    def roots(which):
        items = data[which]
        if not isinstance(items, dict) or not 1 <= len(items) <= 32:
            denied()
        if any(not ALIAS.fullmatch(alias) for alias in items):
            denied()
        return {k: trusted_directory(v) for k, v in items.items()}

    inputs = roots("inputs")
    outputs = roots("outputs")
    state = trusted_directory(data["state"])
    directories = [*inputs.values(), *outputs.values(), state, path.parent.resolve()]
    for i, a in enumerate(directories):
        for b in directories[i + 1 :]:
            if a.is_relative_to(b) or b.is_relative_to(a):
                raise Problem(
                    "PROFILE_INVALID",
                    "Use separate, non-overlapping input, output, state and profile directories.",
                )
    if not isinstance(data["permissions"], list) or not set(data["permissions"]) <= PERMISSIONS:
        denied()
    limits = {}
    if not isinstance(data["limits"], dict) or set(data["limits"]) - LIMITS.keys():
        denied()
    for k, (default, lo, hi) in LIMITS.items():
        value = data["limits"].get(k, default)
        if type(value) is not int or not lo <= value <= hi:
            raise Problem("PROFILE_INVALID", "Invalid profile limit " + k + ".")
        limits[k] = value
    return Profile(
        name,
        inputs,
        outputs,
        state,
        frozenset(data["permissions"]),
        limits,
        digest([name, str(path.resolve()), data]),
    )
