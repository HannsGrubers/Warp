"""Record the packaged Warp workspace offscreen with actual presentation times.

Supply a video and a fresh output directory. Pass --preflight to check the settings
without starting the worker. A real run writes both the model and the recording.
Use clock.csv for comparisons. The fixed-rate stream alone cannot measure elapsed time.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import os
import queue
import sys
import threading
import time
import traceback
from fractions import Fraction
from pathlib import Path

import av
import cv2 as cv
import numpy as np
from PySide6.QtGui import QImage

# The packaged runtime intentionally omits the caller's directory from sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from workspace import close_window, compare_job, isolated_home, open_window

FPS = 12
SIZE = (1760, 1070)
KEYFRAMES = ("import", "source", "configured", "launch", "finish")


def iso():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="milliseconds")


class Recorder:
    """Copy Qt frames on the UI thread and compress those copies on a bounded CPU queue."""

    def __init__(self, app, window, folder: Path, tag: str):
        from studio_config import ROOT, VERSION

        self.app = app
        self.window = window
        self.folder = folder
        self.errors = []
        self.frames = queue.Queue(maxsize=12)
        self.encoder = threading.Thread(target=self._encode, daemon=True)
        self.number = 0
        self.next_frame = 0.0
        self.last_status = -10.0
        self.max_lag = 0.0
        self.events = {"keyframes": {}}
        self.log = (folder / "clock.csv").open("x", newline="", encoding="utf-8")
        self.rows = csv.writer(self.log)
        self.rows.writerow(
            ["n", "target", "wall_s", "received_s", "presentation_ticks_100ns", "width", "height"]
        )
        self.encoder.start()
        self.start = time.perf_counter()
        self.status = dict(
            tag=tag,
            fps=FPS,
            size=list(SIZE),
            monotonic=self.start,
            utc_ns=time.time_ns(),
            first=iso(),
            audio=False,
            method="Offscreen Qt at 12 Hz with monotonic presentation timestamps and CPU x264",
            build=str(ROOT),
            version=VERSION,
            complete=False,
        )

    def elapsed(self):
        return time.perf_counter() - self.start

    def _encode(self):
        """Respect capture order. A slow frame creates a gap in clock.csv, never a fake frame."""
        try:
            with av.open(
                str(self.folder / "window.mkv"),
                "w",
                format="matroska",
                options={"cluster_time_limit": "2000"},
            ) as movie:
                stream = movie.add_stream("libx264", rate=FPS)
                stream.width, stream.height = SIZE
                stream.pix_fmt = "yuv444p"
                stream.thread_count = 3
                stream.options = {
                    "preset": "veryfast",
                    "crf": "13",
                    "tune": "zerolatency",
                    "keyint_min": "12",
                    "g": "36",
                }
                while (item := self.frames.get()) is not None:
                    number, pixels = item
                    frame = av.VideoFrame.from_ndarray(pixels, format="bgra").reformat(
                        format="yuv444p"
                    )
                    frame.time_base = Fraction(1, FPS)
                    frame.pts = number
                    for packet in stream.encode(frame):
                        movie.mux(packet)
                for packet in stream.encode():
                    movie.mux(packet)
        except Exception:
            self.errors.append(traceback.format_exc())

    def capture(self, phase: str):
        """Sample the widget and record actual wall time separately from video time."""
        from studio_config import json_write

        if self.errors:
            raise RuntimeError(self.errors[0])
        before = self.elapsed()
        image = self.window.grab().toImage().convertToFormat(QImage.Format_RGB32)
        assert (image.width(), image.height()) == SIZE
        pixels = np.frombuffer(image.bits(), dtype=np.uint8).reshape(SIZE[1], SIZE[0], 4).copy()
        now = self.elapsed()
        self.frames.put((self.number, pixels), timeout=8)
        self.rows.writerow(
            [
                self.number,
                round(self.number / FPS, 7),
                round(now, 7),
                round(now, 7),
                round((self.start + now) * 1e7),
                *SIZE,
            ]
        )
        if now - self.last_status > 1 or phase in KEYFRAMES:
            self.log.flush()
            self.status.update(
                time=iso(),
                seconds=now,
                frames=self.number + 1,
                phase=phase,
                updated=self.number + 1,
                lag=self.max_lag,
                grab_ms=round(1000 * (now - before), 2),
            )
            json_write(self.folder / "status.json", self.status)
            temporary = self.folder / "current.tmp.jpg"
            assert cv.imwrite(str(temporary), pixels, [cv.IMWRITE_JPEG_QUALITY, 93])
            os.replace(temporary, self.folder / "current.jpg")
            self.last_status = now
        if phase in KEYFRAMES and phase not in self.events["keyframes"]:
            self.events["keyframes"][phase] = [self.number, now]
            assert cv.imwrite(str(self.folder / (phase + ".png")), pixels)
        self.number += 1
        self.max_lag = max(self.max_lag, now - self.next_frame)
        self.next_frame = max(self.next_frame + 1 / FPS, now + 0.001)
        return now

    def wait(self, predicate, phase, timeout):
        """Process Qt callbacks while recording at a target of twelve samples per second."""
        deadline = self.elapsed() + timeout
        while True:
            self.app.processEvents()
            if self.window.errors:
                raise RuntimeError(str(self.window.errors))
            if predicate():
                return
            if self.elapsed() >= deadline:
                raise TimeoutError(phase)
            if self.elapsed() >= self.next_frame:
                self.capture(phase)
            else:
                time.sleep(min(0.005, max(0.0001, self.next_frame - self.elapsed())))

    def hold(self, seconds):
        until = self.elapsed() + seconds
        self.wait(lambda: self.elapsed() >= until, "setup", seconds + 3)

    def mark(self, name):
        from studio_config import json_write

        self.events[name] = self.elapsed()
        print(name, round(self.events[name], 4), iso(), flush=True)
        json_write(self.folder / "marks.json", self.events)

    def close(self):
        from studio_config import json_write

        self.log.close()
        if self.encoder.is_alive():
            self.frames.put(None, timeout=10)
        self.encoder.join(timeout=30)
        if self.encoder.is_alive():
            self.errors.append("Encoder did not finish")
        if self.errors:
            self.status["complete"] = False
        self.status.update(
            time=iso(),
            frames=self.number,
            seconds=self.elapsed(),
            stop_time=iso(),
            lag=self.max_lag,
        )
        json_write(self.folder / "status.json", self.status)
        json_write(self.folder / "marks.json", self.events)
        if self.errors:
            raise RuntimeError(self.errors[0])


def record_session(recorder, args):
    """Replay the original import and setup cadence before starting a real job."""
    from fit_options import WARPSPEED
    from studio_config import json_read, json_write

    window = recorder.window
    panel = window.setup
    recorder.hold(0.65 if args.preflight else 3.0)
    recorder.mark("import_action")
    window.import_paths([args.video.resolve(strict=True)])
    recorder.app.processEvents()
    recorder.capture("import")
    recorder.wait(lambda: not window.probing and panel.source is not None, "loading", 45)
    assert panel.source.poster and not panel.source.poster.isNull()
    recorder.capture("source")
    recorder.mark("source_visible")
    recorder.hold(0.3 if args.preflight else 2.2)
    recorder.mark("set_views")
    panel.frames.setValue(args.views)
    recorder.hold(0.15 if args.preflight else 0.75)
    panel.adaptive.setChecked(False)
    recorder.app.processEvents()
    job = panel.job()
    assert (
        panel.centered.isChecked() and job["frames"] == args.views and job["trainer"] == WARPSPEED
    )
    if args.reference:
        compare_job(job, args.reference)
    json_write(recorder.folder / "spec.json", job)
    recorder.capture("configured")
    recorder.mark("setup_ready")
    recorder.hold(0.35 if args.preflight else 3.8)
    if args.preflight:
        return

    # The measurement starts on entry to the normal Generate handler and ends
    # after the first grab of the completed model, including the final upload.
    recorder.events["launch"] = recorder.elapsed()
    window.generate()
    assert window.generation and window._job_folder.is_dir()
    recorder.app.processEvents()
    recorder.capture("launch")
    json_write(recorder.folder / "marks.json", recorder.events)
    recorder.wait(lambda: window.generation is None, "generating", 1500)
    assert window.scene and window.scene.path == window._job_folder / "project.warp"
    recorder.app.processEvents()
    finished = recorder.capture("finish")
    recorder.events.update(finish=finished, result=str(window._job_folder))
    info = json_read(window.scene.path)
    assert info["step"] == job["steps"] and info["status"] == "complete"
    assert info["trainer"] == WARPSPEED and info["splats"] == window.scene.cloud.count
    print("Saved", info["views"], info["splats"], finished - recorder.events["launch"], flush=True)
    json_write(recorder.folder / "marks.json", recorder.events)
    recorder.wait(lambda: recorder.elapsed() >= finished + 6.3, "display", 12)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("video", type=Path)
    cli.add_argument("output", type=Path, help="Create a new sibling workspace and recording here")
    cli.add_argument("--views", type=int, default=240)
    cli.add_argument("--preflight", action="store_true")
    cli.add_argument("--reference", type=Path, help="Compare this job.json before fitting")
    args = cli.parse_args()
    tag = "preflight" if args.preflight else "warp"
    args.output.mkdir(parents=True, exist_ok=False)
    isolated_home(args.output / tag)
    folder = args.output / "recordings" / tag
    folder.mkdir(parents=True, exist_ok=False)
    cv.setNumThreads(1)
    app, window = open_window(SIZE)
    try:
        recorder = Recorder(app, window, folder, tag)
        try:
            record_session(recorder, args)
            recorder.status["complete"] = True
        finally:
            recorder.close()
    finally:
        close_window(app, window)
    print("Capture complete", recorder.number, "frames", flush=True)


if __name__ == "__main__":
    main()
