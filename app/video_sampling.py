"""Stage video once. Some exposures support camera motion only and never enter the trainer."""

from __future__ import annotations

import hashlib
import math
import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import numpy as np

from intake import (
    MIN_FRAMES,
    IntakeError,
    _decode_selected,
    _file,
    _fit_size,
    _fresh,
    _integer,
    _pixels,
    _presentation_samples,
    _result,
    _seek,
    _time,
    _VideoReadError,
    av,
    cv,
    probe_video,
)


def schedule(primary, metadata, available, enable=True):
    """Retain every requested PTS. Keep a bounded set of between-view candidates."""
    primary_ticks = {x for x, _ in primary}
    if not enable or "pts" not in available or len(primary) >= 850:
        return primary, primary_ticks
    pts = available["pts"]
    # Sparse selections can span very rapid turns. Discover support exposures in
    # the original time domain and only keep the ones the motion check needs.
    indices = np.searchsorted(pts, np.asarray([t for t, _ in primary], dtype=np.int64))
    assert np.array_equal(pts[indices], [t for t, _ in primary])
    seconds_per_tick = (
        1 / metadata["fps"]
        if len(pts) < 2
        else (primary[-1][1] - primary[0][1]) / (primary[-1][0] - primary[0][0])
    )
    selection = [primary[0]]
    max_extra = min(5, max(1, math.floor((1100 - len(primary)) / (len(primary) - 1))))
    for index, ((left_tick, left_seconds), (right_tick, right_seconds)) in enumerate(
        zip(primary, primary[1:])
    ):
        gap_seconds = right_seconds - left_seconds
        extra_count = min(
            max_extra,
            int(indices[index + 1] - indices[index]) - 1,
            max(0, int(math.ceil(4 * gap_seconds - 1.1))),
        )
        if extra_count:
            for x in range(1, extra_count + 1):
                slot = int(
                    round(
                        indices[index]
                        + (indices[index + 1] - indices[index]) * x / (extra_count + 1)
                    )
                )
                value = int(pts[slot])
                selection.append(
                    (value, float(left_seconds + (value - left_tick) * seconds_per_tick))
                )
        selection.append((right_tick, right_seconds))
    if any(after[0] <= before[0] for before, after in zip(selection, selection[1:])):
        raise IntakeError("Video timestamps are not in increasing order.")
    return selection, primary_ticks


def reduced(path, metadata, samples, target):
    """Use a decoder-side resize to avoid copying full 8K frames onto the CPU."""
    try:
        with av.open(str(path)) as container:
            stream = container.streams[metadata["stream_index"]]
            preroll = math.ceil(1.0 / float(stream.time_base))
            if not _seek(container, stream, samples[0][0] - preroll):
                raise _VideoReadError("No hardware seek.")
            decoder = av.CodecContext.create(metadata["codec"] + "_cuvid", "r")
            decoder.extradata = stream.codec_context.extradata
            decoder.options = {"resize": "%dx%d" % target}
            next_index = 0
            for packet in container.demux(stream):
                decoded = decoder.decode(packet if packet.size else None)
                for frame in decoded:
                    if frame.pts is None or frame.pts < samples[next_index][0]:
                        continue
                    if frame.pts != samples[next_index][0]:
                        raise _VideoReadError("Decoder skipped a requested time.")
                    if (frame.width, frame.height) != target:
                        raise _VideoReadError("Resize unavailable in hardware.")
                    yield frame, samples[next_index]
                    next_index += 1
                    if next_index >= len(samples):
                        return
            raise _VideoReadError("Delayed frames were missing.")
    except _VideoReadError:
        raise
    except (
        av.error.FFmpegError,
        OSError,
        ValueError,
        RuntimeError,
        OverflowError,
        ImportError,
        TypeError,
        NotImplementedError,
    ) as e:
        raise _VideoReadError(str(e)) from e


def scout(image):
    """Describe a small grayscale preview. These features only decide whether to add support."""
    h, w = image.shape[:2]
    factor = min(1.0, 480 / max(w, h))
    thumb = cv.resize(image, (round(w * factor), round(h * factor)), interpolation=cv.INTER_AREA)
    small = cv.cvtColor(thumb, cv.COLOR_BGR2GRAY)
    keypoints, descriptors = cv.ORB_create(
        nfeatures=520, edgeThreshold=12, fastThreshold=8, nlevels=5
    ).detectAndCompute(small, None)
    return np.array([k.pt for k in keypoints], dtype="f4"), descriptors, min(small.shape)


def support_demand(prev, next_, available):
    """Estimate intervening frames needed from normalized image motion or use all candidates if uncertain."""
    first_points, first_descriptors, span = prev
    last_points, last_descriptors, _ = next_
    if (
        first_descriptors is None
        or last_descriptors is None
        or min(len(first_descriptors), len(last_descriptors)) < 18
    ):
        return available, None
    links = cv.BFMatcher(cv.NORM_HAMMING).knnMatch(first_descriptors, last_descriptors, k=2)
    matches = [m for m, n in links if m.distance < 0.78 * n.distance]
    if len(matches) < 16:
        return available, None
    delta = np.array([first_points[m.queryIdx] - last_points[m.trainIdx] for m in matches])
    motion = float(np.median(np.linalg.norm(delta, axis=1)) / span)
    need = min(available, max(0, math.ceil(motion / 0.15) - 1))
    return need, round(motion, 4)


def _decoder_order(metadata, mode, size):
    """Prefer decoder-side scaling when the coded orientation and pixel format allow it."""
    # Decoders resize in coded orientation. The manifest uses displayed orientation.
    target = size[::-1] if metadata["rotation"] % 180 else size
    methods = []
    cuda = os.environ.get("WARP_VIDEO_CUDA", "1").lower() in ("1", "true", "on", "yes")
    if cuda and metadata["codec"] in ("hevc", "h264") and mode == "pts":
        if (
            not metadata["rotation"] % 90
            and not any(x % 2 for x in target)
            and target != (metadata["coded_width"], metadata["coded_height"])
        ):
            methods.append("cuvid")
        methods.append("hardware")
    methods.extend(["software", "software_linear"])
    return methods, target


def _decoded_samples(path, metadata, samples, mode, size, used, fallback):
    """Resume on the next decoder at the first sample that was not delivered.

    Keep the interval buffer in the caller. If one method fails between two
    training views, candidates already decoded for that interval still count.
    """
    methods, target = _decoder_order(metadata, mode, size)
    position = 0
    for method in methods:
        if position >= len(samples):
            break
        try:
            if method == "cuvid":
                stream = reduced(path, metadata, samples[position:], target)
                shape = dict(metadata, coded_width=target[0], coded_height=target[1])
            else:
                stream = _decode_selected(
                    path,
                    metadata,
                    samples[position:],
                    mode,
                    hardware=method == "hardware",
                    seek=method != "software_linear",
                )
                shape = metadata
            with closing(stream) as frames:
                for frame, sample in frames:
                    if not used or used[-1] != method:
                        used.append(method)
                    try:
                        image = _pixels(frame, shape, size)
                    except (av.error.FFmpegError, RuntimeError) as e:
                        raise _VideoReadError(str(e)) from e
                    if image.shape != (size[1], size[0], 3):
                        raise IntakeError("Inconsistent video frame dimensions.")
                    yield image, sample
                    position += 1
        except _VideoReadError as error:
            fallback.append(dict(decoder=method, message=str(error)))
    if position != len(samples):
        detail = fallback[-1]["message"] if fallback else ""
        raise IntakeError("The decoder could not deliver all requested frames. " + detail)


def _encode(image):
    """Hash the exact bytes the writer will publish, including the JPEG compression."""
    ok, blob = cv.imencode(".jpg", image, [cv.IMWRITE_JPEG_QUALITY, 96])
    if not ok:
        raise IntakeError("JPEG encoding failed.")
    return blob, hashlib.sha256(blob).hexdigest()


class _OrderedWriter:
    """Encode in parallel but resolve duplicates and assign names in capture order."""

    def __init__(self, pool, path, staging_folder, metadata, mode, on_commit=None):
        self.on_commit = on_commit
        self.pool = pool
        self.path = path
        self.folder = staging_folder
        self.metadata = metadata
        self.mode = mode
        self.pending = deque()
        self.records = []
        self.conflicts = []
        self.written = set()

    def push(self, image, sample, is_training):
        # Each pending item can own a large array. Block on the oldest once
        # there are six in flight, even when a later image has finished first.
        if len(self.pending) >= 6:
            self._commit_oldest()
        self.pending.append((self.pool.submit(_encode, image), sample[0], sample[1], is_training))

    def _commit_oldest(self):
        """Give a requested training exposure priority over a byte-identical helper."""
        future, pts, seconds, is_training = self.pending.popleft()
        blob, digest = future.result()
        if digest in self.written:
            if is_training and not any(
                record["hash"] == digest and record["training"] for record in self.records
            ):
                # A duplicate helper must never steal a primary exposure.
                for record in self.records:
                    if record["hash"] == digest and not record.get("skip"):
                        record["skip"] = True
                        (self.folder / record["name"]).unlink()
            else:
                if is_training:
                    self.conflicts.append(dict(path=str(self.path), seconds=seconds))
                return
        filename = "frame_%06d.jpg" % len(self.records)
        with (self.folder / filename).open("xb") as fp:
            fp.write(blob)
        if self.on_commit is not None:
            self.on_commit(filename, digest)
        self.written.add(digest)
        self.records.append(
            dict(
                name=filename,
                path=str(self.path),
                seconds=seconds,
                pts=pts if self.mode == "pts" else None,
                time_base=self.metadata["time_base"],
                frame_index=pts if self.mode == "index" else None,
                rotation=self.metadata["rotation"],
                training=bool(is_training),
                hash=digest,
            )
        )

    def finish(self):
        """Keep gaps in filenames after a collision. Only surviving rows reach the solver."""
        while self.pending:
            self._commit_oldest()
        records = [row for row in self.records if not row.get("skip")]
        training = [row["name"] for row in records if row["training"]]
        hashes = [row.pop("hash") for row in records]
        return records, training, hashes


def stage_sequence(
    path,
    dest,
    frames=120,
    start=0.0,
    end=None,
    max_side=1920,
    progress=None,
    *,
    adaptive=True,
    on_commit=None,
):
    """Stage a video once in presentation order, retaining every requested distinct training frame.

    Sample optional support frames between adjacent primaries. Commit a helper
    only after testing motion at both ends. A failed decoder resumes at the
    first unfinished sample. The manifest distinguishes both types of frame.
    """
    requested = _integer(frames, "Frame count", MIN_FRAMES)
    side = _integer(max_side, "Maximum side")
    path = _file(path)
    start = _time(start, "Start")
    metadata = probe_video(path)
    stop = metadata["duration"] if end is None else min(_time(end, "End"), metadata["duration"])
    if start < 0 or start >= stop:
        raise IntakeError("Select a nonempty interval inside the clip.")
    if progress:
        progress(0, requested, "Reading presentation times")
    available = {}
    primary, mode = _presentation_samples(
        path, metadata, start, stop, requested, available=available
    )
    samples, wanted = schedule(primary, metadata, available, adaptive)
    staging_folder = _fresh(dest)
    size = _fit_size(metadata["width"], metadata["height"], side)
    scouts = []
    fallback = []
    used = []
    primary_count = 0
    support_count = 0
    between_views = []
    previous_scout = None
    # Limit optional support only. Never shrink a larger explicit training request.
    support_limit = max(0, min(650, 850 - len(primary)))
    with ThreadPoolExecutor(4) as pool:
        # A helper may later be superseded by a byte-identical requested
        # view. Only publish to the early detector when every write is final.
        from solver.warp_align.detection import eligible

        immutable = len(samples) == len(wanted) and len(primary) >= 120 and eligible(size)
        writer = _OrderedWriter(
            pool, path, staging_folder, metadata, mode, on_commit if immutable else None
        )
        stream = _decoded_samples(path, metadata, samples, mode, size, used, fallback)
        with closing(stream):
            for image, sample in stream:
                if sample[0] in wanted:
                    if len(samples) > len(wanted):
                        current_scout = scout(image)
                        if previous_scout is not None and between_views:
                            take, motion = support_demand(
                                previous_scout, current_scout, len(between_views)
                            )
                            take = min(take, support_limit - support_count)
                            scouts.append(dict(end=primary_count, motion=motion, added=take))
                            for rank in range(take):
                                slot = (
                                    int(round((len(between_views) + 1) * (rank + 1) / (take + 1)))
                                    - 1
                                )
                                writer.push(*between_views[slot], False)
                                support_count += 1
                        previous_scout = current_scout
                    between_views.clear()
                    writer.push(image, sample, True)
                    primary_count += 1
                    if progress:
                        progress(
                            primary_count,
                            len(primary),
                            f"Read {primary_count} views and {support_count} support frames through {sample[1]:.2f} s",
                        )
                else:
                    between_views.append((image, sample))
        records, training, hashes = writer.finish()
    if primary_count != len(primary):
        raise IntakeError("The decoder could not deliver all requested frames.")
    if len(training) < MIN_FRAMES:
        raise IntakeError("Fewer than 12 distinct training frames remained.")
    manifest = _result(
        records,
        size[::-1],
        hashes,
        requested,
        writer.conflicts,
        kind="video",
        timing=mode,
        start=start,
        end=stop,
        software_retry=bool(fallback),
        video=metadata,
        decoders=used,
        fallback=fallback,
        training_names=training,
        training_count=len(training),
        support_count=len(records) - len(training),
        motion=scouts,
    )
    if mode == "index":
        manifest["warnings"].append("Elapsed times use the stream's nominal frame rate.")
    return manifest
