"""Own one scan from job.json through the last complete project.warp checkpoint.

The GUI consumes JSON lines on stdout. Child output belongs in the per-stage
logs. See Reconstruction.run, solve and train for the dispatch decisions.
"""

from __future__ import annotations

import ctypes
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
from ctypes import wintypes as wt
from pathlib import Path

from auto_train import REASONS, Monitor, progress_text, verify_stop
from fit_options import (
    BRUSH_ENGINE,
    WARPSPEED,
    auto_splat,
    auto_train,
    check_settings,
    engine_key,
    protect_surfaces,
    surface_recovery,
)
from studio_config import (
    BRUSH,
    COLMAP,
    MAGIC,
    PYTHON,
    SOLVER,
    VERSION,
    json_read,
    json_write,
)

BOOT = time.perf_counter()


def containment():
    """Assign this process to a kill-on-close Windows Job so its descendants share its lifetime."""
    if os.name != "nt":
        return None

    class Limits(ctypes.Structure):
        _fields_ = [
            ("ProcessTime", ctypes.c_int64),
            ("JobTime", ctypes.c_int64),
            ("LimitFlags", wt.DWORD),
            ("MinWS", ctypes.c_size_t),
            ("MaxWS", ctypes.c_size_t),
            ("ActiveProcessLimit", wt.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("Priority", wt.DWORD),
            ("Scheduling", wt.DWORD),
        ]

    class Extended(ctypes.Structure):
        _fields_ = [("Basic", Limits), ("IO", ctypes.c_uint64 * 6), ("Memory", ctypes.c_size_t * 4)]

    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateJobObjectW.argtypes = [ctypes.c_void_p, wt.LPCWSTR]
    k.CreateJobObjectW.restype = wt.HANDLE
    k.SetInformationJobObject.argtypes = [wt.HANDLE, ctypes.c_int, ctypes.c_void_p, wt.DWORD]
    k.GetCurrentProcess.restype = wt.HANDLE
    k.AssignProcessToJobObject.argtypes = [wt.HANDLE, wt.HANDLE]
    handle = k.CreateJobObjectW(None, None)
    info = Extended()
    info.Basic.LimitFlags = 0x2000
    if not (
        handle
        and k.SetInformationJobObject(handle, 9, ctypes.byref(info), ctypes.sizeof(info))
        and k.AssignProcessToJobObject(handle, k.GetCurrentProcess())
    ):
        raise ctypes.WinError(ctypes.get_last_error())
    return handle  # Owned by this process. No inheritable handles.


class Stopped(Exception):
    """Cooperative cancellation or loss of the host connection."""

    pass


def clip_number(x, low, high, label, cast=int):
    """Cast a submitted value and reject it if it falls outside the requested interval."""
    x = cast(x)
    if not low <= x <= high:
        raise ValueError(f"{label} must be between {low} and {high}.")
    return x


def read_log(path):
    """Read only the log tail, tolerating partial UTF-8 during an active write."""
    if not path.is_file():
        return ""
    with path.open("rb") as f:
        f.seek(max(0, path.stat().st_size - 6000))
        return f.read().decode("utf-8", errors="replace").strip()


class Reconstruction:
    """Single owner of the project record, cancellation state and child process logs."""

    def __init__(self, folder):
        """Read a freshly created job and initialize the project record before starting any child."""
        self.root = Path(folder).resolve()
        self.job = job = json_read(self.root / "job.json")
        self.dataset = self.root / "scene"
        self.fit = self.root / "models"
        self.logs = self.root / "logs"
        self.logs.mkdir(exist_ok=False)
        self.project = self.root / "project.warp"
        self.events = self.logs / "events.jsonl"
        self.scene = dict(
            format=MAGIC,
            version=VERSION,
            schema=1,
            name=job["name"],
            created=job["created"],
            status="starting",
            model=None,
            step=0,
            requested=job["steps"],
            source_type=job["kind"],
            mode=job["mode"],
            timings={},
            trainer=engine_key(job),
            final_only=bool(job.get("final_only", False)),
        )
        self.active = ""
        self.active_start = BOOT
        self.last_progress = -1
        self.logs_seen = set()
        self.video_detector = None
        self.trainer_error = ""
        self.pending_trainer = None
        self.prepare_during_verification = False

    def emit(self, kind, text="", **data):
        """Append the durable event before forwarding it to the GUI."""
        event = dict(
            event=kind,
            stage=self.active,
            text=text,
            elapsed=round(time.perf_counter() - BOOT, 3),
            **data,
        )
        line = json.dumps(event, ensure_ascii=True, allow_nan=False)
        with self.events.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
        try:
            print(line, flush=True)
        except (BrokenPipeError, OSError):
            raise Stopped()

    def persist(self):
        """Atomically publish the latest project record with elapsed wall time."""
        self.scene["seconds"] = round(time.perf_counter() - BOOT, 3)
        json_write(self.project, self.scene)

    def stage(self, key, title):
        """Close the preceding stage timer and announce the next stage."""
        now = time.perf_counter()
        if self.active:
            self.scene["timings"][self.active] = round(now - self.active_start, 3)
        self.active = key
        self.active_start = now
        self.scene["status"] = key
        self.persist()
        self.emit("stage", title)

    def check(self):
        """Raise at a safe cancellation boundary between writes or child polls."""
        if (self.root / "cancel.request").exists():
            raise Stopped()

    def intake_progress(self, n, total, message):
        """Forward image staging progress and check for cancellation."""
        self.check()
        n, total = int(n), int(total)
        p = int(n * 100 / max(total, 1))
        if p != self.last_progress or n == 0 or n == total:
            self.emit("progress", message, value=n, total=total)
            self.last_progress = p

    def _launch(self, label, command, *, gated=False):
        """Return an isolated child and the log read by the supervisor.

        A gated child waits on a one-way pipe before it may read training data.
        Only this supervisor holds the writing end.
        """
        self.check()
        # The Windows OpenCV build uses ANSI filenames. Keep every path it opens
        # relative to the worker's project directory, even for Unicode scene names.
        argv = [
            str(x.relative_to(self.root))
            if label != "brush" and isinstance(x, Path) and x.is_relative_to(self.root)
            else str(x)
            for x in command
        ]
        log = self.logs / (label + ".log")
        env = dict(
            os.environ,
            OPENBLAS_NUM_THREADS="2",
            OMP_NUM_THREADS="1",
            PYTHONDONTWRITEBYTECODE="1",
            PYTHONIOENCODING="utf-8",
            PYTHONUNBUFFERED="1",
            NO_COLOR="1",
        )
        for variable in (
            "PYTHONHOME",
            "PYTHONPATH",
            "QT_PLUGIN_PATH",
            "QT_QPA_PLATFORM_PLUGIN_PATH",
            "QT_QPA_PLATFORM",
            "QT_API",
            "QML2_IMPORT_PATH",
            "QT_STYLE_OVERRIDE",
        ):
            env.pop(variable, None)
        json_write(self.logs / (label + ".json"), argv)
        with log.open("wb") as log_stream:
            child = subprocess.Popen(
                argv,
                stdout=log_stream,
                stderr=subprocess.STDOUT,
                stdin=subprocess.PIPE if gated else subprocess.DEVNULL,
                cwd=self.root,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                env=env,
            )
        try:
            self.emit("started", label, pid=child.pid)
        except Exception:
            self._stop_child(child)
            raise
        return child, log

    @staticmethod
    def _stop_child(child):
        """Do not leave a compiler or trainer running after a failed camera solve."""
        if child.poll() is None:
            child.terminate()
            child.wait(timeout=15)
        if child.stdin and not child.stdin.closed:
            try:
                child.stdin.close()
            except BrokenPipeError:
                pass

    def _prepare_trainer(self):
        """Overlap code loading with data preparation, entirely inside Generate."""
        if engine_key(self.job) == WARPSPEED and self.pending_trainer is None:
            command = [
                PYTHON,
                "-B",
                "-u",
                Path(__file__).with_name("train_warpspeed.py"),
                self.dataset,
                self.fit,
                "--await-verification",
            ]
            self.pending_trainer = self._launch(WARPSPEED, command, gated=True)

    def process(self, label, command, watch=None):
        """Poll a fresh tool or hand off a verified job to the waiting trainer."""
        self.check()
        pending = label == WARPSPEED and self.pending_trainer is not None
        handoff = label == "solve" and self.video_detector is not None
        if pending:
            child, log = self.pending_trainer
            self.pending_trainer = None
        else:
            child, log = self._launch(label, command, gated=handoff)
        stopped = False
        try:
            if handoff or pending:
                # These are distinct barriers. Only the trainer receives
                # "verified", after independent checks of the finished scene.
                if handoff:
                    self.emit("detail", "Finishing measurements for the staged video")
                    signal = self.video_detector.drain(child)
                else:
                    signal = b"verified\n"
                try:
                    child.stdin.write(signal)
                    child.stdin.close()
                except BrokenPipeError:
                    pass
            while child.poll() is None:
                self.check()
                if watch and watch(log):
                    stopped = True
                    break
                try:
                    child.wait(timeout=0.20)
                except subprocess.TimeoutExpired:
                    continue
        finally:
            self._stop_child(child)
        self.check()
        if stopped:
            return True
        if label == WARPSPEED and watch:
            watch(log)
        if child.returncode != 0:
            self._raise_process_error(label, log, child.returncode)
        return False

    def _raise_process_error(self, label, log, return_code):
        """Preserve solver diagnostics and the last line of the failed process log."""
        if label == WARPSPEED:
            reason = (
                self.trainer_error
                or read_log(log).splitlines()[-1:]
                or ["The training process closed unexpectedly."]
            )
            if isinstance(reason, list):
                reason = reason[0]
            if self.scene.get("panorama"):
                raise RuntimeError(
                    f"Warpspeed stopped. {reason}\nSee logs/warpspeed.log. Keep the saved cameras to retry."
                )
            raise RuntimeError(
                f"Warpspeed stopped. {reason}\nYou can use saved cameras to retry with Brush. See logs/warpspeed.log."
            )
        tail = read_log(log)
        message = ""
        timing = self.root / "scene/timing.json"
        if timing.is_file() and label == "solve":
            record = json_read(timing)
            if self.job["mode"] == "auto" and record.get("error"):
                summary = record["error"]
                lens = record.get("lens", {})
                if lens.get("focal"):
                    self.scene["lens"] = dict(
                        fx=record.get("fx", lens["focal"]),
                        fy=record.get("fy", lens["focal"]),
                        pp=record.get("pp"),
                        origin="Automatic" if self.job.get("fx") is None else "Manual",
                    )
                    summary += f"\nFocal length {self.scene['lens']['fx']:.1f} px."
                summary += "\nSee logs/solve.log and scene/timing.json."
                raise RuntimeError(summary)
            if record.get("placed", 0) and record.get("placed") != record.get("n"):
                message = f"Only {record['placed']} of {record['n']} views registered. "
            elif record.get("consistent") is False:
                message = "The camera solution failed its consistency checks. "
        if label in ("solve", "seed"):
            message += (
                "Reconstruction stopped before training. Check the focal length, overlap and motion. "
                "Use an uninterrupted sequence with lateral movement and a fixed lens."
            )
        elif label == "panorama":
            message = (
                "Could not complete the 360° camera path. Check the stitch and continuous motion."
            )
        elif label == "brush":
            message = "Brush stopped. Check available GPU memory and free disk space, then try a lower resolution."
        elif label == "verify":
            message = "The camera or seed export did not pass verification. Training was skipped."
        if tail:
            message += "\n" + tail.splitlines()[-1][:420]
        raise RuntimeError(
            f"{message}\n{label} exited with code {return_code}. See logs/{label}.log."
        )

    def watch_solver(self, path):
        """Translate the solver stage tokens into user-facing messages, at most once per token."""
        text = read_log(path)
        labels = [
            ("video_and_checks", "Completing feature extraction"),
            ("staging_and_checks", "Measuring image features"),
            ("features", "Checking feature coverage"),
            ("schedule", "Matching overlapping views"),
            ("matching", "Building feature tracks"),
            ("components", "Grouping camera observations"),
            ("lens", "Solving calibrated camera groups"),
            ("angular_groups", "Checking camera coverage"),
            ("support_graph", "Checking shared landmarks"),
            ("anchor_fit", "Recovering weak cameras against stable views"),
            ("missing_camera_check", "Checking the repaired path"),
            ("sample", "Optimizing camera directions"),
            ("angular_fit", "Selecting spatial constraints"),
            ("spatial_sample", "Fitting camera positions"),
            ("pixel_fit", "Checking pose consistency"),
            ("wide_lens_begin", "Checking wide-angle distortion on separate feature tracks"),
            (
                "wide_lens_rejected",
                "Wide-angle check inconclusive. Trying the standard camera solve",
            ),
            ("video_lens_begin", "Checking per-frame calibration against separate feature tracks"),
            ("video_lens_accepted", "Aligning images to a common pinhole camera"),
            ("rectification", "Verifying corrected training views"),
            ("training_check", "Triangulating the selected training views"),
            ("pose_export", "Triangulating seed points"),
            ("triangulate", "Writing the sparse reconstruction"),
        ]
        for token, title in labels:
            if token not in self.logs_seen and re.search("^" + token + r" [0-9.]+", text, re.M):
                self.logs_seen.add(token)
                # All GPU feature work has ended by this point. Load code while
                # the CPU fits the cameras, but keep the dataset barrier closed.
                # Exposure balancing can select a different dataset later.
                if (
                    token == "matching"
                    and self.job["mode"] == "auto"
                    and not self.job.get("balance")
                ):
                    self._prepare_trainer()
                self.emit("detail", title)
        for token, pattern in (
            ("lens_result", r"^calibration ([0-9.]+) ([0-9.]+) (\w+)"),
            ("anchors_result", r"^connected (\d+) (\d+)"),
            ("recovery_result", r"^recovered (\d+) (\d+) (\d+)"),
        ):
            match = re.search(pattern, text, re.M)
            if not match or token in self.logs_seen:
                continue
            self.logs_seen.add(token)
            if token == "lens_result":
                fx, fy, kind = match.groups()
                note = {
                    "matched": "Estimated from image matches",
                    "fixed": "Fixed calibration",
                    "fallback": "Weak lens evidence, using fallback",
                }.get(kind, "Lens")
                self.emit(
                    "warning" if kind == "fallback" else "detail", f"{note}   ·   {fx} × {fy} px"
                )
            elif token == "anchors_result":
                self.emit("detail", f"{match[1]} of {match[2]} cameras agree before recovery")
            else:
                self.emit(
                    "detail", f"Recovered {match[1]} cameras   ·   {match[2]} of {match[3]} placed"
                )

    def solve(self):
        """Create or import a dataset. Every route must pass the same binary verifier."""
        job = self.job
        os.environ.setdefault("WARP_VIDEO_CUDA", "1")
        files = [Path(s).resolve(strict=True) for s in job["sources"]]
        executable = [PYTHON, "-B", "-u"]
        engine = SOLVER
        solver_args = ["--colmap", COLMAP, "--out", self.dataset]
        previous = None
        if job["kind"] not in ("photos", "video", "reuse", "colmap") or not files:
            raise ValueError("Choose an image sequence or a video.")
        desired = None
        if job["mode"] == "reuse" and job["kind"] == "reuse" and len(files) == 1:
            from solved import reuse

            self.stage("prepare", "Reusing saved cameras and images")
            meta, previous = reuse(files[0], self.dataset, self.intake_progress, self.check)
            self.scene.update(meta)
            self.persist()
        elif job["mode"] == "panorama" and job["kind"] == "video" and len(files) == 1:
            self._solve_panorama(files[0], executable)
        elif job["mode"] == "colmap" and job["kind"] == "colmap":
            desired = self._import_colmap(files)
        elif job["mode"] == "auto":
            source = self._stage_input(files)
            origin = self._run_solver(source, executable, engine, solver_args)
            desired = self._record_coverage(source, origin)
        else:
            raise ValueError("Unknown camera mode.")

        if job.get("balance") and job["mode"] == "auto" and job["kind"] == "video":
            self._balance_exposure(executable)
        self._verify_dataset(desired, previous)

    def _solve_panorama(self, video, executable):
        """One physical pose per panorama, six supervised directions per pose."""
        self.stage("prepare", "Preparing stitched 360° video")
        n = clip_number(self.job["frames"], 12, 500, "Panorama positions")
        check_settings(self.job, count=n * 6)
        json_write(
            self.root / "source.json",
            dict(kind="video", projection="equirectangular", file=str(video)),
        )
        position = 0

        def report(log):
            nonlocal position
            with log.open("rb") as f:
                f.seek(position)
                for line in f:
                    if not line.endswith(b"\n"):
                        break
                    position += len(line)
                    if line.startswith(b"PANORAMA "):
                        i, total, label = json.loads(line[len(b"PANORAMA ") :])
                        self.intake_progress(i, total, label)
            return False

        self.process("panorama", executable + [SOLVER.parent / "solve_panorama.py"], report)
        info = json_read(self.dataset / "panorama.json")
        if info["positions"] != n or len(info["timestamps"]) != n:
            raise ValueError("The panorama path is incomplete.")
        summary = {
            k: info[k]
            for k in ("positions", "side", "groups", "revisits", "empty_faces", "operator")
        }
        self.scene.update(
            panorama=summary,
            input_views=6 * n,
            coverage_file="scene/coverage.csv",
            panorama_path="scene/panorama.npz",
            previews="scene/panorama-previews",
        )
        self.emit(
            "detail",
            f"{n:,} positions · {6 * n:,} training views · {info['revisits']:,} revisit links",
        )
        if info["operator"]["enabled"]:
            self.emit(
                "detail",
                f"{info['operator']['masked_pixels_fraction']:.1%} of training pixels excluded",
            )
        if info["empty_faces"]:
            self.emit(
                "detail",
                f"{info['empty_faces']:,} directions lack sparse points. Their poses come from the shared camera.",
            )
        self.persist()

    def _import_colmap(self, files):
        """Keep the external registration. Never fall through to the native camera solver."""
        from colmap_import.pipeline import Options, prepare
        from fit_options import MAX_COLMAP_VIEWS

        if len(files) != 2 or not files[0].is_file() or not files[1].is_dir():
            raise ValueError("Select a COLMAP model and its matching photographs.")
        job = self.job
        options = Options(
            views=clip_number(job["frames"], 12, MAX_COLMAP_VIEWS, "Registered views"),
            long_edge=clip_number(job["side"], 320, 4096, "Maximum image size"),
            max_points=clip_number(
                job["seed_limit"], 32, min(int(job["cap"]), 2_000_000), "Seed limit"
            ),
            rebuild=bool(job["rebuild_seed"]),
            signature=job["colmap_signature"],
        )
        check_settings(job, count=options.views)
        self.stage("prepare", "Importing fixed COLMAP cameras")
        json_write(
            self.root / "source.json",
            {
                "kind": "colmap",
                "model": str(files[0]),
                "photos": str(files[1]),
                "signature": options.signature,
            },
        )
        summary, names = prepare(
            files[0],
            files[1],
            self.dataset,
            options,
            feature_tool=COLMAP,
            progress=self.intake_progress,
            check=self.check,
        )
        self.scene.update(
            colmap=summary,
            input_views=summary["registered"],
            coverage_file="scene/coverage.csv",
            reused_cameras=True,
        )
        if summary["untracked_points"]:
            self.emit(
                "detail",
                f"{summary['untracked_points']:,} points without tracks initialize geometry and color only.",
            )
        without_links = summary["views_without_links"]
        if 0 < without_links < len(names):
            self.emit(
                "warning",
                f"{without_links:,} imported cameras have no retained feature links. "
                "They remain in training. See View coverage.",
            )
        if summary["rejected_points"]:
            self.emit(
                "detail",
                f"{summary['rejected_points']:,} points lacked support in the selected views.",
            )
        if summary["sampled_out"]:
            self.emit("detail", f"Seed budget omitted {summary['sampled_out']:,} points.")
        if any(summary["world_offset"]):
            self.emit(
                "detail",
                "Large coordinates shifted to a local origin. Offset saved with camera exports.",
            )
        self.persist()
        return names

    def _stage_input(self, files):
        """Stage images once and save their exact order, dimensions and hashes."""
        job = self.job
        self.stage(
            "prepare", "Preparing the images" if job["kind"] == "photos" else "Sampling the video"
        )
        from intake import stage_photos
        from video_sampling import stage_sequence

        staged = self.root / "staged"
        side = clip_number(job["side"], 320, 4096, "Maximum image size")
        if job["kind"] == "photos":
            source = stage_photos(
                files,
                staged,
                clip_number(job["frames"], 0, 3000, "Photo limit"),
                side,
                self.intake_progress,
                ordered=bool(job.get("ordered_photos", False)),
            )
        else:
            if len(files) != 1:
                raise ValueError("Choose one continuous video per project.")
            from solver.warp_align.detection import VideoDetector

            self.video_detector = VideoDetector(
                self.root, COLMAP, self._launch, self.check, self._stop_child
            )
            source = stage_sequence(
                files[0],
                staged,
                clip_number(job["frames"], 12, 2000, "Views"),
                job["start"],
                job["end"],
                side,
                self.intake_progress,
                adaptive=job.get("adaptive", True),
                on_commit=self.video_detector.committed,
            )
            if not self.video_detector.seal(source):
                self.video_detector = None
        json_write(self.root / "source.json", source)
        return source

    def _run_solver(self, source, executable, engine, solver_args):
        """Translate job options to the general solver command, preserving explicit intrinsics."""
        job = self.job
        staged = self.root / "staged"
        height, width = source["shape"]
        for warning in source.get("warnings", ()):
            self.emit("warning", warning)
        if job.get("fx"):
            fx = clip_number(job["fx"], 1, 1e6, "Focal length", float)
            fy = clip_number(job.get("fy") or fx, 1, 1e6, "Vertical focal length", float)
            origin = "Manual"
        else:
            fx = fy = source.get("focal_px") or max(width, height) * 1.2
            origin = "EXIF estimate" if source.get("focal_px") else "Approximation"
        principal = job.get("pp") or [width / 2, height / 2]
        if not (len(principal) == 2 and 0 <= principal[0] <= width and 0 <= principal[1] <= height):
            raise ValueError(f"Set the principal point inside the staged {width} × {height} frame.")
        self.scene["lens"] = dict(fx=fx, fy=fy, pp=principal, origin=origin)
        training_count = source.get("training_count", len(source["names"]))
        support_count = source.get("support_count", 0)
        self.emit(
            "detail",
            f"{training_count} training views and {support_count} pose-only frames   ·   {width} × {height}",
        )
        options = []
        if self.video_detector is not None:
            options.append("--receive-video-features")
        if not job.get("fx"):
            options.append("--estimate-lens")
            self.emit("detail", "Estimating the lens from feature matches")
        if job.get("pp") is not None:
            options.append("--locked-center")
        if job.get("strict", False):
            options.append("--strict")
        self.stage("cameras", "Solving the camera path and seed")
        self.process(
            "solve",
            executable
            + [
                engine / "general.py",
                "--images",
                staged,
                "--frame-list",
                self.root / "source.json",
                "--fx",
                fx,
                "--fy",
                fy,
                "--pp",
                *principal,
                "--workers",
                12,
            ]
            + options
            + solver_args,
            self.watch_solver,
        )
        return origin

    def _record_coverage(self, source, origin):
        """Record omissions and lens recovery. Return the expected trainer image order."""
        training_count = source.get("training_count", len(source["names"]))
        info = json_read(self.dataset / "timing.json")
        if info.get("lens_recovery", {}).get("accepted"):
            origin = "Rectified video"
            self.scene["lens_recovery"] = dict(
                info["lens_recovery"], report="scene/poses/video_lens.json"
            )
            lens_report = info["lens_recovery"]
            projection = f"{info['fx']:.1f} × {info['fy']:.1f} px"
            method = (
                "Wide-angle correction"
                if lens_report.get("model") == "division"
                else "Lens recovery"
            )
            self.emit(
                "detail",
                f"{method} passed. Common projection {projection}, median image area retained {lens_report['area_median']:.1%}.",
            )
        elif info["lens"]["accepted"]:
            origin = "Feature matches"
        self.scene["lens"] = dict(fx=info["fx"], fy=info["fy"], pp=info["pp"], origin=origin)
        self.scene.update(
            input_views=training_count,
            support_views=info["support_requested"],
            support_placed=info["support_placed"],
            recovered=info["recovered_training"],
            excluded=info["missing"],
            coverage_file="scene/coverage.csv",
        )
        if info["missing"]:
            self.emit(
                "warning",
                f"Using {info['placed']} of {info['n']} views. See scene/coverage.csv for exclusions.",
            )
        self.persist()

        # Exclusions are numbered in the training list, before any removals.
        missing = set(info["missing"])
        return [
            name
            for i, name in enumerate(source.get("training_names", source["names"]))
            if i not in missing
        ]

    def _balance_exposure(self, executable):
        """Switch to a corrected image copy only after its own acceptance checks pass."""
        self.stage("balance", "Balancing exposure across matched training images")
        target = self.root / "balanced"
        self.process("balance", executable + [SOLVER.parent / "balance.py", self.dataset, target])
        correction = json_read(target / "exposure.json")
        self.scene["exposure_report"] = "balanced/exposure.json"
        if correction["applied"]:
            self.dataset = target
            self.scene["exposure_balanced"] = True
            self.emit(
                "detail",
                f"Balanced {correction['n_images']} images. Original camera and track geometry preserved.",
            )
        else:
            self.emit("warning", "Exposure correction skipped. " + correction["reason"])

    def _verify_dataset(self, expected_names, prior_verification):
        """Verify the binary seed and camera links, then publish the dataset paths."""
        job = self.job
        self.stage("verify", "Verifying cameras and seed observations")
        if self.prepare_during_verification:
            self._prepare_trainer()
        # The independent binary verifier can use the supervisor's NumPy and
        # rotation imports. Keep its completion gate and log even on failure.
        from verify_export import audit

        self.check()
        log = self.logs / "verify.log"
        json_write(
            self.logs / "verify.json", dict(verifier="verify_export.audit", process="worker")
        )
        try:
            result = audit(self.dataset, check=self.check, verbose=False)
        except Stopped:
            raise
        except Exception as exc:
            log.write_text(traceback.format_exc(), encoding="utf-8")
            raise RuntimeError(
                "The camera or seed export did not pass verification. Training was skipped. "
                "See logs/verify.log."
            ) from exc
        log.write_text(
            f"Model verified {result['images']} {result['points']} {result['links']}\n",
            encoding="utf-8",
        )
        self.check()
        verify = json_read(self.dataset / "verified.json")
        image_data = json_read(self.dataset / "images.json")
        if expected_names is not None:
            if image_data["names"] != expected_names or verify["images"] != len(expected_names):
                raise RuntimeError(
                    "The training image list did not match the verified camera list."
                )
        if self.scene.get("panorama"):
            if verify["images"] != 6 * self.scene["panorama"]["positions"]:
                raise ValueError("Expected six calibrated faces for each panorama.")
            if self.scene["panorama"]["operator"]["enabled"] != bool(verify.get("exclusions")):
                raise ValueError("The 360° exclusion record disagrees with the verified images.")
            if engine_key(job) != WARPSPEED:
                raise ValueError("Use Warpspeed to preserve panorama masks.")
        if prior_verification is not None and any(
            verify.get(k) != prior_verification.get(k)
            for k in ("images", "links", "points", "hashes", "exclusions")
        ):
            raise RuntimeError(
                "The copied camera or seed data no longer matches the saved verification."
            )
        self.scene.update(
            views=verify["images"],
            points=verify["points"],
            links=verify["links"],
            shape=image_data["shape"],
            cameras="scene/cameras.npz",
            camera_csv="scene/cameras.csv",
            images=self.dataset.name + "/input/images",
            dataset=self.dataset.name + "/input",
        )
        self.persist()
        self.emit(
            "verified",
            f"{verify['images']:,} cameras   /   {verify['points']:,} seed points",
            views=verify["images"],
            points=verify["points"],
        )

    def train(self):
        """Dispatch only after scene verification succeeds."""
        if engine_key(self.job) == WARPSPEED:
            return self.train_warpspeed()
        return self.train_brush()

    def _trim_checkpoints(self, checkpoints):
        """Retain two complete files so an in-flight preview can finish reading."""
        if self.job.get("keep_all"):
            return
        for old in checkpoints[:-2]:
            try:
                old.unlink(missing_ok=True)
                checkpoints.remove(old)
            except PermissionError:
                # Windows can keep a mapped PLY open. Retry on the next save.
                continue

    def train_warpspeed(self):
        """Consume structured CUDA trainer events and publish only complete, counted models."""
        from splat_io import is_complete_ply

        job = self.job
        check_settings(job, self.scene["shape"], self.scene["views"], self.scene["points"])
        steps = int(job["steps"])
        monitor = Monitor(self.scene["views"], steps) if auto_train(job) else None
        self.fit.mkdir()
        self.scene.update(
            degree=3,
            cap=int(job["cap"]),
            resolution=max(self.scene["shape"]),
            training_profile="regular+gradient+tone",
            training_mode=job.get("profile", "Custom"),
            automatic=monitor is not None,
            auto_splat=auto_splat(job),
            surface_recovery=surface_recovery(job),
            protect_surfaces=protect_surfaces(job),
            interval=steps if job.get("final_only") else min(int(job["interval"]), steps),
        )
        self.stage("fit", "Warpspeed   ·   Preparing the trainer")
        self.scene["setup_seconds"] = round(time.perf_counter() - BOOT, 3)
        saved = []
        position = 0
        terminal = None

        def check_progress(item):
            """Replay the child's measurements before allowing an automatic finish."""
            if monitor is None:
                raise ValueError("Unexpected automatic check in a fixed training run.")
            summary = monitor.observe(item["step"], item["samples"])
            if summary != item["summary"]:
                raise ValueError("Auto Train progress does not match the measurements.")
            self.scene["last_check"] = summary
            with (self.logs / "auto-train.jsonl").open("a", encoding="utf8") as history:
                history.write(
                    json.dumps(dict(**summary, seconds=item["seconds"]), allow_nan=False) + "\n"
                )
            self.emit(
                "progress",
                f"{summary['step']:,} steps   ·   {progress_text(summary)}",
                value=summary["step"],
                total=steps,
                trainer=WARPSPEED,
                automatic=True,
                finalizing=summary["stop"],
                assessment=summary,
            )

        def poll(path):
            """Read whole lines only. Leave a partial line for the next poll."""
            nonlocal position, terminal
            with path.open("rb") as log:
                log.seek(position)
                for raw in log:
                    if not raw.endswith(b"\n"):
                        break
                    position += len(raw)
                    if not raw.startswith(b"WARPSPEED "):
                        continue
                    item = json.loads(raw.removeprefix(b"WARPSPEED ").decode("utf8"))
                    kind = item["kind"]
                    if kind == "error":
                        self.trainer_error = item.get("text", "Unknown training error.")
                    elif kind == "assessment":
                        check_progress(item)
                    elif kind == "progress":
                        self.emit(
                            "progress",
                            item["text"],
                            value=int(item["step"]),
                            total=steps,
                            trainer=WARPSPEED,
                            automatic=monitor is not None,
                            finalizing=bool(item.get("finalizing")),
                        )
                    elif kind == "detail":
                        self.emit("detail", item["text"])
                    elif kind == "checkpoint":
                        step = item["step"]
                        if terminal is not None or type(step) is not int:
                            raise ValueError("Unexpected training checkpoint.")
                        reason = item.get("stop_reason")
                        verify_stop(
                            step, steps, reason, monitor, (self.root / "finish.request").is_file()
                        )
                        if reason is None and (
                            job.get("final_only") or step % self.scene["interval"]
                        ):
                            raise ValueError("Unexpected intermediate checkpoint.")
                        checkpoint = self.fit / f"step_{step:04d}.ply"
                        if not (
                            self.scene["step"] < step <= steps
                            and is_complete_ply(checkpoint)
                            and item["learned"] + item["estimated"]
                            == item["count"]
                            <= self.scene["cap"]
                        ):
                            raise RuntimeError(
                                "Incomplete Warpspeed checkpoint. See logs/warpspeed.log."
                            )
                        allocation = item.get("allocation")
                        if allocation is not None or self.scene["auto_splat"]:
                            from warpspeed.allocation import validate_summary

                            validate_summary(
                                allocation,
                                step,
                                item["count"],
                                self.scene["cap"],
                                self.scene["auto_splat"],
                                self.scene["surface_recovery"],
                            )
                            self.scene["allocation"] = allocation
                        if self.scene["protect_surfaces"]:
                            from fit_options import validate_surface_finish

                            finish = item.get("surface_finish")
                            validate_surface_finish(finish, step, item["learned"])
                            self.scene["surface_finish"] = finish
                        routing = item.get("spatial_training")
                        if routing is not None:
                            if (
                                not isinstance(routing, dict)
                                or type(routing.get("tiled")) is not bool
                            ):
                                raise ValueError("Invalid tile report")
                            self.scene["spatial_training"] = routing
                        terminal = reason
                        if job.get("keep_all"):
                            # All files remain on disk. Only retention needs a list.
                            saved.clear()
                        saved.append(checkpoint)
                        self.scene.update(
                            stop_reason=reason,
                            model=checkpoint.relative_to(self.root).as_posix(),
                            step=step,
                            splats=item["count"],
                            learned_splats=item["learned"],
                            estimated_splats=item["estimated"],
                            color_pass=bool(item.get("color")),
                            color_views=item.get("color", {}).get("views", 0),
                        )
                        self.persist()
                        self.emit(
                            "checkpoint",
                            f"Warpspeed   ·   Saved {step:,} / {steps:,} steps",
                            value=step,
                            total=steps,
                            model=self.scene["model"],
                            bytes=checkpoint.stat().st_size,
                            trainer=WARPSPEED,
                            automatic=monitor is not None,
                            finalizing=reason is not None,
                        )
                        self._trim_checkpoints(saved)
            return False

        self.process(
            WARPSPEED,
            [
                PYTHON,
                "-B",
                "-u",
                Path(__file__).with_name("train_warpspeed.py"),
                self.dataset,
                self.fit,
            ],
            poll,
        )
        if not saved or terminal is None:
            raise RuntimeError("Warpspeed did not write the expected PLY. See logs/warpspeed.log.")
        self.scene.update(
            early=terminal == "manual",
            fit_seconds=round(time.perf_counter() - self.active_start, 3),
        )
        self.stage("complete", "Splat ready")
        self.emit(
            "complete",
            f"{REASONS[terminal]}   ·   Saved {self.scene['model']}",
            project=str(self.project),
            step=self.scene["step"],
            stop_reason=terminal,
        )

    def train_brush(self):
        """Watch for completed Brush exports. An early finish keeps the latest valid file."""
        from splat_io import is_complete_ply

        job = self.job
        steps = clip_number(job["steps"], 50, 100000, "Training steps")
        interval = min(steps, clip_number(job["interval"], 50, 10000, "Checkpoint interval"))
        cap = clip_number(job["cap"], 50000, 2000000, "Maximum splats")
        resolution = clip_number(job["resolution"], 320, 4096, "Training resolution")
        degree = clip_number(job["degree"], 0, 3, "Harmonic degree")
        self.stage("fit", "Brush   ·   Training Gaussian splats")
        self.fit.mkdir()
        self.scene.update(degree=degree, cap=cap, resolution=resolution)
        self.scene["setup_seconds"] = round(time.perf_counter() - BOOT, 3)
        saves = []

        def poll(path, may_stop=True):
            """Discover complete PLY files in step order, ignoring partial writes."""
            current = []
            for checkpoint in self.fit.glob("step_*.ply"):
                match = re.fullmatch(r"step_(\d+)\.ply", checkpoint.name)
                if (
                    match
                    and self.scene["step"] < int(match[1]) <= steps
                    and is_complete_ply(checkpoint)
                ):
                    current.append((int(match[1]), checkpoint))
            for step, checkpoint in sorted(current):
                saves.append(checkpoint)
                self.scene["model"] = checkpoint.relative_to(self.root).as_posix()
                self.scene["step"] = step
                self.persist()
                self.emit(
                    "checkpoint",
                    f"Saved step {step:,} of {steps:,}",
                    value=step,
                    total=steps,
                    model=self.scene["model"],
                    bytes=checkpoint.stat().st_size,
                )
                self._trim_checkpoints(saves)
            return (
                may_stop
                and bool(saves)
                and self.scene["step"] < steps
                and (self.root / "finish.request").exists()
            )

        early = self.process(
            "brush",
            [
                BRUSH,
                self.dataset / "input",
                "--seed",
                42,
                "--max-resolution",
                resolution,
                "--sh-degree",
                degree,
                "--max-splats",
                cap,
                "--total-steps",
                steps,
                "--export-every",
                interval,
                "--export-path",
                self.fit,
                "--export-name",
                "step_{iter}.ply",
            ],
            poll,
        )
        poll(None, False)
        if not saves or (not early and self.scene["step"] != steps):
            raise RuntimeError(
                "Brush did not produce the requested complete PLY. See logs/brush.log."
            )
        self.scene["early"] = early and self.scene["step"] < steps
        self.scene["fit_seconds"] = round(time.perf_counter() - self.active_start, 3)
        self.stage("complete", "Splat ready")
        self.emit(
            "complete",
            "Saved " + self.scene["model"],
            project=str(self.project),
            step=self.scene["step"],
        )

    def run(self):
        """Check prerequisites, obtain a verified dataset and start the selected engine."""
        self.stage("starting", "Checking the runtime")
        check_settings(self.job)
        required = [PYTHON, SOLVER / "verify_export.py"]
        if self.job.get("kind") == "colmap":
            if self.job.get("rebuild_seed"):
                required.append(COLMAP)
        elif self.job.get("mode") == "panorama":
            required.extend(
                [SOLVER / "engine/WarpPoseWorker.exe", SOLVER.parent / "solve_panorama.py"]
            )
        elif self.job.get("kind") != "reuse":
            required.extend([COLMAP, SOLVER / "engine/WarpPoseWorker.exe"])
        required.append(
            BRUSH
            if engine_key(self.job) == BRUSH_ENGINE
            else Path(__file__).with_name("train_warpspeed.py")
        )
        for path in required:
            if not path.is_file():
                raise FileNotFoundError(f"Missing runtime file {path}. Re-extract the app.")
        if shutil.disk_usage(self.root).free < 1_000_000_000:
            raise ValueError("Choose a disk with several gigabytes of free space.")
        try:
            # External poses need no GPU matching or optical flow. Native
            # video waits at least until GPU feature matching has exited.
            if self.job["mode"] in ("colmap", "reuse") and not self.job.get("rebuild_seed"):
                self._prepare_trainer()
            self.prepare_during_verification = True
            self.solve()
            self.check()
            self.train()
        finally:
            self.prepare_during_verification = False
            if self.video_detector is not None:
                self.video_detector.close()
                self.video_detector = None
            if self.pending_trainer is not None:
                self._stop_child(self.pending_trainer[0])
                self.pending_trainer = None


def main():
    """Own the Windows job handle and translate terminal outcomes into persisted status."""
    _handle = containment()
    if len(sys.argv) > 2 and os.name == "nt":
        # A GUI crash must not leave a reconstruction running indefinitely.
        import threading

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
        kernel.OpenProcess.restype = wt.HANDLE
        kernel.WaitForSingleObject.argtypes = [wt.HANDLE, wt.DWORD]
        owner = kernel.OpenProcess(0x00100000, False, int(sys.argv[2]))
        if not owner:
            raise RuntimeError("The host window has already closed.")

        def watch_owner():
            if kernel.WaitForSingleObject(owner, 0xFFFFFFFF) == 0:
                os._exit(4)

        threading.Thread(target=watch_owner, daemon=True).start()
    task = Reconstruction(sys.argv[1])
    try:
        task.run()
        return 0
    except Stopped:
        task.stage("cancelled", "Generation cancelled")
        task.emit("cancelled", "Original inputs and any previously saved checkpoints were kept.")
        return 2
    except Exception as exc:
        (task.logs / "failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
        task.scene["error"] = str(exc)
        task.stage("failed", "Generation stopped")
        task.emit("error", str(exc) or type(exc).__name__)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
