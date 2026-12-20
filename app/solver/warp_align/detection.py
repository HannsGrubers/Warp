"""Share one SIFT configuration between video batches and ordinary extraction.

The video supervisor may let COLMAP read a prefix of completed JPEGs during
decoding. Each process appends a disjoint list to the same per-job database.
There is at most one writer. Matching cannot start until the normal solver
checks the complete manifest and inspects every feature row.
"""

from __future__ import annotations

import json
import sqlite3
import subprocess
import time
from contextlib import closing
from pathlib import Path

# The pipe carries only one status word. Neither a stale database nor a
# blank/closed pipe constitutes permission to use in-flight measurements.
READY = b"features-ready\n"
RETRY = b"features-retry\n"


def arguments(images, device):
    """Return exactly the flags used on the full set, apart from the input list."""
    options = [
        "--image_path",
        images,
        "--FeatureExtraction.use_gpu",
        int(device == "gpu"),
        "--SiftExtraction.max_num_features",
        6144,
    ]
    if device == "cpu":
        options.extend(["--FeatureExtraction.num_threads", 12])
    return options


def eligible(shape):
    """Keep the existing small-image CPU route on both sides of the handoff."""
    return int(shape[0]) * int(shape[1]) > 640 * 480


class VideoDetector:
    """Queue immutable JPEGs from a single capture, without a second decode.

    The ordered writer calls committed after closing each new file. The main
    process polls one native child there and while draining the queue. In the
    common case staging ends with just one final list still to run. A failure
    here sends the solver down the ordinary fresh extraction route once.
    """

    def __init__(self, root: Path, executable: Path, launch, check, stop):
        self.folder = root / "detecting"
        self.images = root / "staged"
        self.executable = executable
        self.launch = launch
        self.check = check
        self.stop = stop
        self.start = time.perf_counter()
        self.frames = []
        self.sent = 0
        self.child = None
        self.history = []
        self.failed = ""

    def _clock(self):
        return round(time.perf_counter() - self.start, 6)

    def committed(self, name, digest):
        """Consume only successful writes. Never infer completion by listing a directory."""
        if self.failed:
            return
        self.frames.append((name, digest))
        self._poll()
        # Limit launches on slow decoders. Do not delay file writes for a
        # busy extractor. Every later call sees the entire remaining prefix.
        threshold = (24, 48, 80, 128)
        i = len(self.history)
        if not self.child and i < len(threshold) and len(self.frames) - self.sent >= threshold[i]:
            self._submit()

    def _submit(self):
        if self.failed or self.sent == len(self.frames):
            return
        self.check()
        batch = len(self.history) + 1
        try:
            if not self.sent:
                self.folder.mkdir(exist_ok=False)
            listing = self.folder / f"batch_{batch}.txt"
            names = [row[0] for row in self.frames[self.sent :]]
            with listing.open("x", encoding="utf-8", newline="\n") as file:
                file.writelines(name + "\n" for name in names)
            command = [
                self.executable,
                "feature_extractor",
                "--database_path",
                self.folder / "features.db",
                "--log_target",
                "stderr",
                *arguments(self.images, "gpu"),
                "--image_list_path",
                listing,
            ]
            record = dict(first=self.sent, count=len(names), start=self._clock())
            self.child, _ = self.launch(f"features_{batch}", command)
            self.history.append(record)
            self.sent = len(self.frames)
        except OSError as exc:
            self.failed = str(exc)

    def _poll(self):
        if self.child is None:
            return
        code = self.child.poll()
        if code is None:
            return
        self.history[-1].update(end=self._clock(), code=code)
        self.child = None
        if code:
            self.failed = f"Feature batch exited with code {code}."

    def seal(self, source):
        """Check the final names and bytes, including duplicate resolution, before handoff."""
        if not self.history:
            return False
        self.staged = self._clock()
        self._poll()
        if self.frames != list(zip(source["names"], source["hashes"], strict=True)):
            self.failed = "The final frame list changed during sampling."
        if self.child is None:
            self._submit()
        return True

    def drain(self, receiver):
        """Finish remaining measurements while the solver validates images and builds pairs."""
        while True:
            self.check()
            if receiver.poll() is not None:
                self.failed = "Camera worker stopped before the feature handoff."
                self.close()
                break
            if self.failed:
                self.close()
                break
            if self.child is None:
                if self.sent == len(self.frames):
                    break
                self._submit()
                continue
            try:
                self.child.wait(timeout=0.10)
            except subprocess.TimeoutExpired:
                continue
            self._poll()
        report = dict(
            frames=self.frames,
            batches=self.history,
            staged_s=self.staged,
            elapsed_s=self._clock(),
            failure=self.failed,
        )
        (self.folder / "batches.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        return RETRY if self.failed else READY

    def close(self):
        """A cancelled decode or solver error must not leave a separate GPU writer running."""
        if self.child is not None:
            self.stop(self.child)
            self._poll()


def adopt(bank, manifest, signal):
    """Adopt a complete, closed database from this job only, or request fresh detection.

    This is an optimization, never a path for importing arbitrary databases.
    The camera worker has already hashed the staged files. Require an exact
    match to the ordered producer record and one image row per staged JPEG.
    """
    if signal == RETRY:
        return False
    if signal != READY:
        raise RuntimeError("Video feature handoff interrupted.")
    incoming = bank.parent.parent / "detecting"
    db = incoming / "features.db"
    try:
        record = json.loads((incoming / "batches.json").read_text(encoding="utf-8"))
        expected = list(zip(manifest["names"], manifest["hashes"], strict=True))
        if record["failure"] or [tuple(row) for row in record["frames"]] != expected:
            return False
        # Only move the main file after all writers and the handoff check
        # have closed. Never detach live SQLite journals from their database.
        with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=rw", uri=True)) as con:
            # Reopening in read/write mode allows SQLite to close its own WAL files.
            con.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
            observed = [
                name for (name,) in con.execute("SELECT name FROM images ORDER BY image_id")
            ]
            # COLMAP can finish decoding images in a different order. These
            # row IDs belong to this database, not to the video timeline.
            # The producer order and image digests above remain mandatory.
            names = manifest["names"]
            if len(observed) != len(names) or set(observed) != set(names):
                return False
            displaced = sum(a != b for a, b in zip(observed, names, strict=True))
            for table in ("matches", "two_view_geometries"):
                if con.execute("SELECT 1 FROM " + table + " LIMIT 1").fetchone():
                    return False
        if any(incoming.glob("features.db-*")):
            return False
        db.rename(bank / "features.db")
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as exc:
        print(f"Feature batch unavailable, measuring all frames again. {exc}", flush=True)
        return False
    if displaced:
        print(f"Restoring capture order for {displaced} database rows by filename.", flush=True)
    print(
        f"Adopted {len(expected)} frames from {len(record['batches'])} feature batches.", flush=True
    )
    return True
