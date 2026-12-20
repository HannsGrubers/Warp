"""Local job service. Transport requests are short. Reconstruction runs separately."""

from __future__ import annotations

import platform
import threading
import time
from contextlib import nullcontext
from pathlib import Path

from job_runner import WorkerRun, gpu_slot, identity, previous_worker_exited
from pydantic import ValidationError

from automation.artifacts import (
    NAMES,
    artifact,
    derive,
    file_hash,
    recover_checkpoint,
    validate_primary,
)
from automation.inputs import inventory, pin_files, project_members, recheck
from automation.ledger import TERMINAL, Ledger
from automation.models import SCHEMAS, Filters
from automation.planning import SPLATS, check_budget, gpu_info, invalid, make_plan
from automation.policy import Problem, digest, member
from studio_config import BRUSH, ROOT, VERSION, create_job, json_write, project_info


def runtime_id():
    ready = ROOT / "ready.txt"
    return ready.read_text("ascii").strip()[:12] if ready.is_file() else "development"


def safe_failure(exc, stage):
    """Never send a traceback, local absolute path or untrusted worker text over MCP."""
    if isinstance(exc, Problem):
        return exc
    if isinstance(exc, ValidationError):
        # Error locations for unknown properties can themselves be arbitrary
        # client input. Reflect only the known container name.
        loc = exc.errors(include_url=False, include_input=False)[0]["loc"]
        field = loc[0] if loc and loc[0] in ("source", "delivery", "training", "filters") else ""
        return Problem(
            "INVALID_INPUT", "Check the request schema" + (" at " + field if field else "") + "."
        )
    if isinstance(exc, FileNotFoundError):
        return Problem(
            "MISSING_INPUT", "Check the configured alias, relative file and any companion files."
        )
    if isinstance(exc, PermissionError):
        return Problem("ACCESS_DENIED", "The operating system refused file access.")
    if isinstance(exc, MemoryError):
        return Problem("OUT_OF_MEMORY", "Reduce image size or the number of splats.")
    if isinstance(exc, OSError) and exc.errno == 28:
        return Problem("INSUFFICIENT_DISK", "Free space in the results directory.")
    code, tip = {
        "plan": (
            "INVALID_INPUT",
            "Check the capture type, camera settings, view count, dimensions and training limits.",
        ),
        "prepare": (
            "STAGING_FAILED",
            "Check the video, image order, calibration files and common dimensions.",
        ),
        "cameras": (
            "REGISTRATION_FAILED",
            "Inspect overlap and lens settings. Try a continuous interval with real parallax.",
        ),
        "seed": ("SEED_FAILED", "Check camera support and parallax."),
        "verify": ("VERIFY_FAILED", "The recovered dataset did not pass verification."),
        "fit": (
            "TRAINER_FAILED",
            "Check GPU availability, model budget and the local trainer log.",
        ),
        "publishing": (
            "EXPORT_FAILED",
            "Check format support, available artifacts, filters and output space.",
        ),
        "starting": ("RUNTIME_UNAVAILABLE", "Check the installed runtime and free disk space."),
    }.get(stage, ("JOB_FAILED", "Inspect the local job logs for details."))
    return Problem(code, tip)


def available(profile, connected=True):
    engines = ["warpspeed"]
    if "brush" in profile.permissions and BRUSH.is_file():
        engines.append("brush")
    return dict(
        version=VERSION,
        schema=1,
        runtime=runtime_id(),
        host_ready=connected,
        platform=platform.system(),
        profile=profile.name,
        inputs=sorted(profile.inputs),
        outputs=sorted(profile.outputs),
        permissions=sorted(profile.permissions),
        limits=profile.limits,
        engines=engines,
        source_kinds=["video", "photos", "colmap", "reuse", "model", "project", "edit"],
        projections=["perspective", "equirectangular"],
        gpu=gpu_info(),
        gpu_concurrency=1,
        formats=[
            "project",
            *[k for k in NAMES if k != "dataset_zip" or "dataset_zip" in profile.permissions],
        ],
        preview="Offscreen OpenGL 4.3 required for PNG",
        warpspeed=dict(
            long_edge_px=1920,
            views=600,
            panorama_positions=500,
            registered_views=3000,
            degree=3,
            profiles=["Preview", "Fast", "Balanced", "Auto Train", "Custom"],
        ),
    )


class Service:
    def __init__(self, profile):
        self.profile = profile
        self.ledger = Ledger(profile)
        self.stopping = threading.Event()
        self.active = None
        self.runner = None
        self.limit_error = None
        self.worker_thread = threading.Thread(target=self._scheduler, name="warp-queue")
        self.ledger.recover(self._recover)

    def _recover(self, summary):
        if not previous_worker_exited(summary):
            raise Problem(
                "HOST_BUSY",
                "A previous worker may still be exiting. Retry in a few seconds.",
                retryable=True,
            )
        return self._reconcile(summary)

    def _reconcile(self, summary):
        """A restarted host never controls old processes by PID alone."""
        try:
            return dict(artifacts=recover_checkpoint(self.profile, summary))
        except Exception:
            return dict(artifacts=summary.get("artifacts", []))

    def start(self):
        self.worker_thread.start()

    def shutdown(self):
        self.stopping.set()
        with self.ledger.wake:
            self.ledger.wake.notify_all()
        if self.worker_thread.is_alive():
            self.worker_thread.join()
        self.ledger.close()

    def idle(self):
        with self.ledger.wake:
            return self.active is None and self.ledger.next_job() is None

    def call(self, name, arguments):
        self.profile.check_current()
        if name not in SCHEMAS:
            invalid("Unknown operation.")
        args = SCHEMAS[name].model_validate(arguments)
        db = self.ledger
        if name == "warp_capabilities":
            return available(self.profile)
        if name == "warp_plan":
            try:
                body = make_plan(self.profile, args, self.lookup)
            except Exception as exc:
                raise safe_failure(exc, "plan") from None
            if body.get("state") == "needs_input":
                return body
            return db.plan(body)
        if name == "warp_submit":
            signature = digest(["submit", args.expected_digest])
            previous = db.previous(args.idempotency_key, signature)
            if previous:
                return previous
            body = db.get_plan(args.plan_id, args.expected_digest)
            self.profile.require(body["details"]["operation"])
            self._unchanged(body)
            return db.submit(body, args.idempotency_key, signature)
        if name == "warp_list_jobs":
            return db.listing(args)
        if name == "warp_status":
            return db.status(args.job_id, args.cursor, args.wait_ms)
        if name == "warp_artifacts":
            data = db.get(args.job_id)
            for item in data["artifacts"]:
                try:
                    self.lookup(args.job_id, item["artifact_id"])
                except (OSError, Problem, ValueError):
                    item["available"] = False
            return dict(job_id=args.job_id, state=data["state"], artifacts=data["artifacts"])
        if name == "warp_export":
            return self._export(args)
        self.profile.require("control")
        return self._control(args.job_id, name == "warp_finish")

    def lookup(self, jid, aid):
        summary = self.ledger.get(jid)
        rows = summary["artifacts"]
        for item in rows:
            if item["artifact_id"] == aid:
                root = self.profile.output(item["root"])
                source = member(root, item["path"], directory=False)
                if file_hash(source) != (item["bytes"], item["sha256"]):
                    raise Problem(
                        "ARTIFACT_CHANGED", "The requested artifact no longer matches its manifest."
                    )
                return root, source
        raise Problem("NOT_FOUND", "No published artifact with this ID in the requested job.")

    def _export(self, args):
        profile = self.profile
        profile.require("export")
        signature = digest(["export", args.model_dump(exclude_none=True)])
        previous = self.ledger.previous(args.idempotency_key, signature)
        if previous:
            return previous
        fmt = args.format
        if fmt == "project":
            invalid("Retrieve the native project from warp_artifacts.")
        if fmt == "dataset_zip":
            profile.require("dataset_zip")
        if args.filters and fmt not in SPLATS:
            invalid("Filters require a geometry output.")
        if args.filters and (args.filters.selected_only or args.filters.active_layer_only):
            invalid("Use a Warp edit as a conversion input for layer-aware filters.")
        if args.artifact_id not in ("project", "ply", "splat"):
            invalid("Export from a project, PLY or SPLAT artifact.")
        if fmt not in SPLATS | {"png"} and args.artifact_id != "project":
            invalid("Request camera data from a project artifact.")
        root, path = self.lookup(args.job_id, args.artifact_id)
        parent = self.ledger.get(args.job_id)
        files = [path]
        if args.artifact_id == "project":
            files = project_members(path, project_info(path), fmt == "dataset_zip")
            # Use the exact model bound to this project's published manifest.
            _, model = self.lookup(args.job_id, "ply")
            if model != files[1]:
                raise Problem("ARTIFACT_CHANGED", "Project model changed.")
        listing = inventory(profile, root, files)
        size = max(16 * 1024**2, listing["bytes"] * (8 if path.suffix.lower() == ".splat" else 2))
        check_budget(profile, root, size)
        body = dict(
            request=args.model_dump(exclude_none=True),
            model=str(path),
            native=None,
            details=dict(
                operation="export",
                formats=[fmt],
                output_root=parent["output_root"],
                estimated_disk_bytes=size,
            ),
            inventory=listing,
            digest=signature,
        )
        return self.ledger.submit(body, args.idempotency_key, signature)

    def _unchanged(self, body):
        try:
            listing = body["inventory"]
            roots = (*self.profile.inputs.values(), *self.profile.outputs.values())
            if Path(listing["root"]) not in roots:
                raise Problem("ACCESS_DENIED", "The original source root is no longer approved.")
            recheck(listing)
        except (OSError, ValueError):
            raise Problem(
                "INPUT_CHANGED", "Inspect the source again. An input is missing or has moved."
            ) from None

    def _control(self, jid, finish):
        db = self.ledger
        with db.wake:
            state = db.get(jid)
            if state["state"] in TERMINAL:
                return state
            run = self.runner if self.active == jid else None
            if finish:
                if state.get("finish_requested"):
                    return state
                if not run or not state["can_finish"]:
                    raise Problem(
                        "FINISH_UNAVAILABLE",
                        "Wait for an eligible training checkpoint or progress event.",
                    )
                run.finish_early()
                return db.change(jid, finish_requested=True, can_finish=False)
            if state["state"] == "queued":
                return db.change(jid, state="cancelled", stage="cancelled")
            if state["state"] == "cancelling":
                return state
            if run:
                run.cancel()
                timer = threading.Timer(3.0, run.force_stop)
                timer.daemon = True
                timer.start()
            return db.change(jid, state="cancelling", can_finish=False)

    def _scheduler(self):
        db = self.ledger
        while not self.stopping.is_set():
            with db.wake:
                jid = db.next_job()
                if not jid:
                    db.wake.wait(1.0)
                    continue
            try:
                body = db.body(jid)
                gpu_work = body["native"] is not None or "png" in body["details"]["formats"]
                # A pure file conversion in an otherwise idle queue can run
                # while the desktop is training without claiming its GPU.
                with gpu_slot() if gpu_work else nullcontext(True) as acquired:
                    if not acquired:
                        self.stopping.wait(0.5)
                        continue
                    with db.wake:
                        if not db.claim(jid):
                            continue
                        self.active = jid
                        self.limit_error = None
                    try:
                        self._execute(jid, body)
                    finally:
                        with db.wake:
                            self.active = self.runner = None
            except Exception as exc:
                current = db.get(jid)
                problem = self.limit_error or safe_failure(exc, current["stage"])
                state = (
                    "cancelled"
                    if current["state"] == "cancelling" and not self.limit_error
                    else "failed"
                )
                db.change(jid, state=state, error=problem.payload(), **self._reconcile(current))

    def _event(self, jid, record):
        db = self.ledger
        kind = record.get("event")
        stage = record.get("stage")
        if kind in ("log", "detail", "started", "complete", "error", "cancelled") or stage in (
            "failed",
            "cancelled",
            "complete",
        ):
            return
        event = dict(kind=kind, stage=stage)
        changes = {}
        if kind == "stage":
            changes.update(stage=stage, progress=None, can_finish=False)
        if kind == "progress":
            value, total = record["value"], record["total"]
            progress = dict(value=value, total=total, unit="steps" if stage == "fit" else "items")
            changes["progress"] = event["progress"] = progress
            if stage == "fit" and record.get("trainer") == "warpspeed":
                changes["can_finish"] = 0 < value < total and not record.get("finalizing", False)
        if kind == "verified":
            event.update(views=record["views"], points=record["points"])
            changes.update(views=record["views"], points=record["points"])
        if kind == "checkpoint":
            event["step"] = record["value"]
            changes["last_saved_step"] = record["value"]
            changes["last_saved_bytes"] = record.get("bytes")
            changes["can_finish"] = record["value"] < record["total"] and not record.get(
                "finalizing"
            )
        if kind == "warning":
            note = "Worker reported a " + str(stage) + " warning. See the local run log."
            changes["warnings"] = (db.get(jid)["warnings"] + [note])[-24:]
        db.change(jid, event=event, **changes)

    def _check_cancel(self, jid):
        if self.limit_error:
            raise self.limit_error
        if self.ledger.get(jid)["state"] == "cancelling":
            raise Problem("CANCELLED", "Job cancelled. Completed outputs are preserved.")

    def _watch_budget(self, jid, root, done):
        deadline = time.monotonic() + self.profile.limits["max_run_minutes"] * 60
        while not done.wait(2):
            try:
                if time.monotonic() > deadline:
                    raise Problem("TIME_LIMIT", "This job reached its configured wall time.")
                check_budget(self.profile, root, 0)
            except (Problem, OSError) as exc:
                self.limit_error = safe_failure(exc, "publishing")
                self._control(jid, False)
                return

    def _execute(self, jid, body):
        profile = self.profile
        db = self.ledger
        profile.check_current()
        if body.get("profile_signature") != profile.signature:
            raise Problem("PROFILE_CHANGED", "The profile changed. Make a new plan.")
        plan = body["details"]
        root = profile.output(plan["output_root"])
        check_budget(profile, root, plan["estimated_disk_bytes"])
        self._unchanged(body)
        self._check_cancel(jid)
        native = body["native"]
        if native and native["trainer"] == "warpspeed":
            gpu = gpu_info()
            if gpu and plan["resolved"]["gpu_estimate_mib"] > gpu["total_mib"]:
                raise Problem(
                    "GPU_LIMIT",
                    "Estimated GPU memory exceeds capacity. Use fewer views or a smaller long edge.",
                )
        done = threading.Event()
        guard = threading.Thread(target=self._watch_budget, args=(jid, root, done), daemon=True)
        guard.start()
        try:
            with pin_files(body["inventory"]):
                if native:
                    folder = create_job(root, native)
                else:
                    folder = root / ("Export " + jid)
                    folder.mkdir()
                json_write(
                    folder / "automation.json",
                    dict(job_id=jid, schema=1, runtime=runtime_id(), request_digest=body["digest"]),
                )
                db.change(jid, directory=folder.name)
                self._run(jid, body, root, folder)
        finally:
            done.set()
            guard.join()

    def _run(self, jid, body, root, folder):
        db = self.ledger
        info = body["details"]
        alias = info["output_root"]
        source_job = body["request"].get("job_id")
        primary = []
        result = {}
        if body["native"]:
            run = WorkerRun(
                folder,
                lambda event: self._event(jid, event),
                lambda proc: db.change(jid, **identity(proc)),
            )
            with db.wake:
                self._check_cancel(jid)
                self.runner = run
            run.run()
            with db.wake:
                self.runner = None
            if self.limit_error:
                raise self.limit_error
            if run.return_code != 0 or not run.terminal or run.terminal.get("event") != "complete":
                self._check_cancel(jid)
                problem = safe_failure(RuntimeError(), db.get(jid)["stage"])
                raise problem
            source = folder / "project.warp"
            db.change(
                jid,
                state="publishing",
                stage="publishing",
                can_finish=False,
                worker_exit=run.return_code,
            )
            primary, result = validate_primary(root, alias, folder, run.terminal)
            db.change(jid, artifacts=primary, **result)
        else:
            source = Path(body["model"])
            db.change(jid, state="publishing", stage="publishing")
        filters = body["request"].get("filters")
        filters = Filters.model_validate(filters) if filters else None
        errors = []
        for fmt in info["formats"]:
            if any(a["format"] == fmt for a in primary):
                continue
            self._check_cancel(jid)
            try:
                dest = folder / NAMES[fmt]
                count = derive(source, fmt, dest, filters)
                primary.append(
                    artifact(root, alias, fmt, dest, result.get("step"), count, source_job)
                )
                db.change(jid, artifacts=primary)
            except Exception as exc:
                errors.append(dict(format=fmt, **safe_failure(exc, "publishing").payload()))
        self._check_cancel(jid)
        state = ("partial" if primary else "failed") if errors else "succeeded"
        json_write(
            folder / "artifacts.json",
            dict(job_id=jid, state=state, artifacts=primary, errors=errors),
        )
        db.change(
            jid,
            state=state,
            stage="complete" if not errors else "publishing",
            artifacts=primary,
            output_errors=errors,
            error=errors[0] if errors else None,
        )
