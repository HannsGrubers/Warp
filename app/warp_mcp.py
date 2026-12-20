"""Windowless Warp entry point. This module is never imported by Studio."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def bootstrap():
    """The adapter has a separate dependency directory, even in source builds."""
    root = HERE.parent
    packages = root / "runtime" / "mcp"
    if not packages.is_dir():
        raise RuntimeError("Missing Warp automation libraries.")
    sys.path[:0] = [str(HERE), str(packages), str(packages / "win32"), str(packages / "win32/lib")]
    return os.add_dll_directory(str(packages / "pywin32_system32"))


def main():
    parser = argparse.ArgumentParser(description="Warp local automation", allow_abbrev=False)
    modes = parser.add_mutually_exclusive_group(required=True)
    for which in ("mcp", "job-host", "stop-job-host", "mcp-init", "mcp-status"):
        modes.add_argument("--" + which, action="store_true")
    parser.add_argument("--profile", default="local")
    parser.add_argument("--idle", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", newline="\n")
    _dll = bootstrap()
    from automation.policy import Problem, provision, read_profile

    try:
        if args.mcp:
            import anyio
            from automation.adapter import run

            anyio.run(run, args.profile)
            return 0
        if args.mcp_init:
            print(json.dumps({"profile": str(provision(args.profile))}))
            return 0
        from automation.channel import request, serve

        profile = read_profile(args.profile)
        if args.job_host:
            serve(profile, stay=not args.idle)
        else:
            action = "_stop" if args.stop_job_host else "warp_capabilities"
            print(json.dumps(request(profile, action, {}, auto=False)))
        return 0
    except Problem as exc:
        print(json.dumps(exc.payload()), file=sys.stderr)
        return 2
    except Exception as exc:
        print(
            "Warp automation could not start. Check the local profile and runtime. "
            + type(exc).__name__,
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
