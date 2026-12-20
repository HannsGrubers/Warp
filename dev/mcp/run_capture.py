"""Minimal local MCP client for Warp. Plans by default. See docs/MCP.md.

Example usage with the official Python SDK 2.3 and Python 3.12

    python run_capture.py --exe C:/Tools/Warp/Warp.exe capture.mp4
    python run_capture.py --exe C:/Tools/Warp/Warp.exe capture.mp4 --execute --key inventory-17
    python run_capture.py --exe C:/Tools/Warp/Warp.exe --job j_...

The key belongs to the workflow. Persist it before submitting a job. This
program never cancels an accepted run just because a wait timed out.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

# The private package directory is itself named mcp. Install its import
# paths before attempting any SDK import in the isolated Python runtime.
if (Path(sys.executable).parent / "mcp" / "mcp" / "__init__.py").is_file():
    import warp_mcp

    _dll = warp_mcp.bootstrap()

import anyio
from mcp import Client, StdioServerParameters


async def invoke(client, name, **arguments):
    result = await client.call_tool("warp_" + name, arguments)
    if result.is_error:
        raise RuntimeError(result.content[0].text)
    return result.structured_content


async def run(args):
    params = StdioServerParameters(
        command=str(args.exe.resolve(strict=True)), args=["--mcp", "--profile", args.profile]
    )
    async with Client(params, read_timeout_seconds=120) as client:
        caps = await invoke(client, "capabilities")
        if not caps["host_ready"]:
            raise RuntimeError(caps["host_error"]["message"])
        job_id = args.job
        if not job_id:
            plan = await invoke(
                client,
                "plan",
                source=dict(kind="video", root=args.root, path=args.input),
                training=dict(engine="warpspeed", profile=args.quality),
                delivery=dict(
                    name=args.name, root=args.results, formats=["project", "ply", "splat", "png"]
                ),
            )
            print(json.dumps(plan, indent=2), flush=True)
            if not args.execute:
                return 0
            if plan["state"] != "ready":
                raise RuntimeError("Resolve input choices before submitting.")
            job = await invoke(
                client,
                "submit",
                plan_id=plan["plan_id"],
                expected_digest=plan["digest"],
                idempotency_key=args.key,
            )
            job_id = job["job_id"]
        print("Warp job", job_id, flush=True)
        cursor = 0
        end = time.monotonic() + args.timeout
        while time.monotonic() < end:
            report = await invoke(client, "status", job_id=job_id, cursor=cursor, wait_ms=5000)
            cursor = report["next_cursor"]
            if report["state"] in ("succeeded", "partial", "failed", "interrupted", "cancelled"):
                files = await invoke(client, "artifacts", job_id=job_id)
                print(
                    json.dumps(
                        dict(
                            state=report["state"],
                            job_id=job_id,
                            files=files["artifacts"],
                            error=report.get("error"),
                            output_errors=report.get("output_errors"),
                        ),
                        indent=2,
                    )
                )
                available = {item["format"] for item in files["artifacts"] if item["available"]}
                return (
                    0
                    if report["state"] == "succeeded" and set(report["formats"]) <= available
                    else 1
                )
            print(report["state"], report["stage"], report.get("progress"), flush=True)
            if not report.get("more_events"):
                await anyio.sleep(min(2.0, report["poll_after_ms"] / 1000))
        print("Wait expired. Reconnect with --job", job_id)
        return 2


def main():
    cli = argparse.ArgumentParser(description="Plan, generate or reattach to a Warp job.")
    cli.add_argument(
        "--exe", type=Path, default=Path(__file__).resolve().parents[2] / "Release/Warp.exe"
    )
    cli.add_argument("--profile", default="local")
    cli.add_argument("--root", default="captures")
    cli.add_argument("--results", default="results")
    cli.add_argument("--name", default="Capture")
    cli.add_argument(
        "--quality", choices=["Preview", "Fast", "Balanced", "Auto Train"], default="Balanced"
    )
    cli.add_argument("--timeout", type=int, default=1800)
    cli.add_argument("--job")
    cli.add_argument("--execute", action="store_true")
    cli.add_argument("--key")
    cli.add_argument("input", nargs="?", help="Relative video name within the approved input root.")
    args = cli.parse_args()
    if bool(args.input) == bool(args.job):
        cli.error("Supply a capture or --job.")
    if args.execute and (not args.key or args.job):
        cli.error("Use --execute only with a new request and a stable --key.")
    if args.timeout <= 0:
        cli.error("Use a positive timeout in seconds.")
    return anyio.run(run, args)


if __name__ == "__main__":
    raise SystemExit(main())
