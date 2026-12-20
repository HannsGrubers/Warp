"""Offline still and video intake for Warp.

Neither probe writes files. Staging requires a new output directory and never
removes or overwrites anything. Source paths and display timestamps are retained
in the returned manifest. Only the chosen images are sent to the output folder.
"""

from __future__ import annotations

import hashlib
import math
import operator
import os
import re
import shutil
import statistics
import sys
from array import array
from contextlib import closing
from pathlib import Path

# ruff: noqa: E402
# In development, add the local image libraries before importing native modules.
_library = Path(__file__).resolve().parents[1] / "library"
if (_library / "PIL").is_dir() and str(_library) not in sys.path:
    sys.path.insert(0, str(_library))
import av
import cv2 as cv
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

PHOTO_EXTENSIONS = frozenset(
    {".jpg", ".jpeg", ".jpe", ".jfif", ".png", ".bmp", ".tif", ".tiff", ".webp", ".avif"}
)
MIN_FRAMES = 12


class IntakeError(ValueError):
    """An actionable problem with a requested input or its selected samples."""


def _integer(value, label, minimum=0):
    """Accept only integer-like counts above the specified minimum."""
    try:
        x = operator.index(value)
    except TypeError:
        raise IntakeError(f"{label} must be an integer.") from None
    if isinstance(value, bool) or x < minimum:
        raise IntakeError(f"{label} must be at least {minimum}.")
    return x


def _file(path):
    """Resolve one existing, regular input file."""
    p = Path(path).expanduser()
    if not p.is_file():
        raise IntakeError(f"File not found: {p}")
    return p.resolve()


def _fresh(dest):
    """Reserve an unused destination. Refuse to mix leftovers with a new set of observations."""
    out = Path(dest).expanduser().absolute()
    try:
        out.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise FileExistsError(
            f"Choose a new staging folder. This path already exists: {out}"
        ) from exc
    return out


def _natural(path):
    """Build a stable path sort key in which frame 2 precedes frame 10."""
    # File 2 before file 10, with a deterministic tie-break between file 2 and file 02.
    key = tuple(
        (0, int(v)) if v.isdecimal() else (1, v.casefold()) for v in re.split(r"(\d+)", str(path))
    )
    return key, str(path).casefold(), str(path)


def order_photos(paths):
    """Expand local folders one level and naturally sort by absolute path.

    Direct selections can include any still format that this Pillow build reads.
    Folder scans ignore unrelated files. A repeated file path is only counted once.
    """
    if isinstance(paths, (str, os.PathLike)):
        paths = [paths]
    found = {}
    for entry in paths:
        p = Path(entry).expanduser()
        if p.is_dir():
            items = (
                x
                for x in p.iterdir()
                if x.is_file()
                and x.suffix.casefold() in PHOTO_EXTENSIONS
                and not x.name.startswith("._")
            )
        else:
            items = [_file(p)]
        for item in items:
            real = item.resolve()
            found.setdefault(os.path.normcase(str(real)), real)
    return sorted(found.values(), key=_natural)


def _fit_size(w, h, limit):
    """Return (width, height), scaling down only when the long edge exceeds the limit."""
    if not limit or max(w, h) <= limit:
        return w, h
    scale = limit / max(w, h)
    return max(1, round(w * scale)), max(1, round(h * scale))


def _equivalent(exif):
    """Read a valid 35 mm equivalent focal length if the camera recorded one."""
    # EXIF FocalLengthIn35mmFilm. Actual lens millimeters alone are insufficient.
    try:
        value = exif.get(41989)
        if not value and exif.get(34665):
            value = exif.get_ifd(34665).get(41989)
        value = float(value)
        return value if math.isfinite(value) and value > 0 else None
    except (ValueError, TypeError, SyntaxError, ArithmeticError, OSError, KeyError):
        return None


def _photo_info(im):
    """Take EXIF orientation into account before computing displayed dimensions and focal length."""
    if getattr(im, "is_animated", False) or getattr(im, "n_frames", 1) != 1:
        raise IntakeError("Choose a single-frame still image, or import the sequence as a video.")
    exif = im.getexif()
    try:
        orientation = int(exif.get(274, 1))
    except (TypeError, ValueError):
        orientation = 1
    if orientation not in range(1, 9):
        orientation = 1
    w, h = im.size
    if orientation >= 5:
        w, h = h, w
    equivalent = _equivalent(exif)
    px = equivalent * math.hypot(w, h) / math.hypot(36, 24) if equivalent else None
    return dict(
        width=w,
        height=h,
        orientation=orientation,
        rotation={3: 180, 4: 180, 5: 90, 6: -90, 7: -90, 8: 90}.get(orientation, 0),
        focal_px=px,
        equivalent_mm=equivalent,
        format=im.format,
    )


def probe_photo(path):
    """Read image dimensions after EXIF orientation and an optional focal estimate.

    focal_px is the full-resolution, square-pixel estimate using equivalent diagonal
    field of view on 36 × 24 mm film. orientation is EXIF tag 274 (1 through 8).
    """
    p = _file(path)
    try:
        with Image.open(p) as image:
            return _photo_info(image)
    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
        SyntaxError,
        Image.DecompressionBombError,
    ) as exc:
        raise IntakeError(
            f"Cannot read photo {p.name}. Check the format and file integrity. {exc}"
        ) from exc


def _sha(path):
    """Hash the staged file as bytes. This value will be rechecked before training."""
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _uniform_indices(n, take):
    """Sample both ends of an ordered sequence, preferring the earlier input on ties."""
    # Exact integer rounding, resolving equal-distance choices toward the earlier input.
    for j in range(take):
        yield (2 * j * (n - 1) + take - 2) // (2 * (take - 1))


def _photo_write(source_path, dest, info, target_size, ordinal):
    """Copy an already suitable photo or bake orientation and size into a training image."""
    keep = (
        info["orientation"] == 1
        and info["format"] in {"JPEG", "PNG"}
        and target_size == (info["width"], info["height"])
    )
    fmt = "JPEG" if info["format"] == "JPEG" else "PNG"
    out = dest / ("frame_%06d.%s" % (ordinal, "jpg" if fmt == "JPEG" else "png"))
    try:
        with Image.open(source_path) as im:
            if _photo_info(im) != info:
                raise IntakeError(f"Photo metadata changed during staging: {source_path.name}")
            if keep:
                # Validate compressed image data while preserving original bytes.
                im.load()
            else:
                if im.format == "JPEG":
                    im.draft("RGB", target_size[::-1] if info["orientation"] >= 5 else target_size)
                image = ImageOps.exif_transpose(im)
                if image.mode != "RGB":
                    image = image.convert("RGB")
                if image.size != target_size:
                    image = image.resize(target_size, Image.Resampling.LANCZOS, reducing_gap=3.0)
                image.info.clear()
                with out.open("xb") as f:
                    if fmt == "JPEG":
                        image.save(f, "JPEG", quality=96, subsampling=0)
                    else:
                        image.save(f, "PNG", compress_level=2)
        if keep:
            with source_path.open("rb") as source, out.open("xb") as f:
                shutil.copyfileobj(source, f, 1024 * 1024)
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
        raise IntakeError(f"Could not stage {source_path.name} into {dest}. {exc}") from exc
    return out, keep


def _result(sources, shape, hashes, requested, duplicates, **extra):
    """Build a manifest linking each output name to its source, dimensions and checksum."""
    n = len(sources)
    if n < MIN_FRAMES:
        raise IntakeError(
            f"Only {n} distinct images remained. At least {MIN_FRAMES} are required. "
            "Choose a longer moving sequence or more unique photos."
        )
    focal = [s["focal_px"] for s in sources if s.get("focal_px")]
    warnings = []
    estimate = None
    if focal:
        med = statistics.median(focal)
        if max(focal) - min(focal) > 0.05 * med:
            warnings.append("Focal estimates vary by more than 5%. Check for lens or zoom changes.")
        else:
            estimate = float(med)
    if duplicates:
        warnings.append(f"Skipped {len(duplicates)} duplicate images.")
    if requested and n < requested:
        warnings.append(
            f"Only {n} distinct frames were available for {requested} requested samples."
        )
    return dict(
        names=[s["name"] for s in sources],
        shape=list(shape),
        hashes=hashes,
        sources=sources,
        focal_px=estimate,
        frames=n,
        requested=requested,
        skipped_duplicates=duplicates,
        warnings=warnings,
        **extra,
    )


def stage_photos(paths, dest, limit=0, max_side=1920, progress=None, *, ordered=False):
    """Stage natural folder order or the caller's explicit sequence in capture order.

    Pass max_side=0 for original dimensions. No input is enlarged. A source JPEG
    or PNG without an orientation or size change is preserved byte-for-byte.
    """
    cap = _integer(limit, "Photo limit")
    size = _integer(max_side, "Maximum side")
    if 0 < cap < MIN_FRAMES:
        raise IntakeError(f"Photo limit must be zero or at least {MIN_FRAMES}.")
    files = [Path(_file(Path(p))).resolve() for p in paths] if ordered else order_photos(paths)
    if len(files) < MIN_FRAMES:
        raise IntakeError(
            f"Found {len(files)} unique photo paths. Select at least {MIN_FRAMES} photos."
        )
    if cap and cap < len(files):
        files = [files[i] for i in _uniform_indices(len(files), cap)]
    total = len(files)
    if progress is not None:
        progress(0, total, "Checking photo sizes and orientation")
    plan = []
    target_size = None
    for p in files:
        meta = probe_photo(p)
        scaled = _fit_size(meta["width"], meta["height"], size)
        if target_size is None:
            target_size = scaled
        if scaled != target_size:
            raise IntakeError(
                f"{p.name} would be {scaled[0]} × {scaled[1]} after orientation and scaling. "
                f"The other photos are {target_size[0]} × {target_size[1]}. Use one orientation and aspect ratio."
            )
        plan.append((p, meta))
    out = _fresh(dest)
    entries, hashes, duplicates = [], [], []
    seen = set()
    for i, (p, meta) in enumerate(plan):
        source_hash = _sha(p)
        if source_hash in seen:
            duplicates.append(dict(path=str(p), seconds=None))
        else:
            staged, keep = _photo_write(p, out, meta, target_size, len(entries))
            value = _sha(staged)
            if keep and source_hash != value:
                raise IntakeError(f"Photo changed while being copied: {p.name}")
            # If visually equivalent re-encodes collide we cannot retract an already
            # committed file, so reject the folder explicitly rather than silently overwrite.
            if value in hashes:
                raise IntakeError(
                    f"{p.name} duplicates another photo after scaling. "
                    "Remove the duplicate from the selection and use a new folder."
                )
            seen.add(source_hash)
            hashes.append(value)
            scaled_f = (
                meta["equivalent_mm"] * math.hypot(*target_size) / math.hypot(36, 24)
                if meta["equivalent_mm"]
                else None
            )
            entries.append(
                dict(
                    name=staged.name,
                    path=str(p),
                    seconds=None,
                    orientation=meta["orientation"],
                    rotation=meta["rotation"],
                    source_size=[meta["width"], meta["height"]],
                    focal_px=scaled_f,
                    equivalent_mm=meta["equivalent_mm"],
                    copied=keep,
                )
            )
        if progress is not None:
            progress(i + 1, total, f"Staged {len(entries)} distinct photos")
    return _result(entries, target_size[::-1], hashes, cap, duplicates, kind="photos")


def _video_stream(container):
    """Choose the video stream used consistently for probing, sampling and decoding."""
    streams = [
        s
        for s in container.streams.video
        if not (int(s.disposition) & int(s.disposition.attached_pic))
    ]
    if not streams:
        raise IntakeError(
            "No playable video stream was found. Select a video rather than a still or audio file."
        )
    return max(streams, key=lambda s: (bool(int(s.disposition) & 1), s.width * s.height))


def _fps(stream):
    """Use a finite stream rate for metadata and the timestamp-free fallback."""
    for name in ("average_rate", "guessed_rate", "base_rate"):
        try:
            r = float(getattr(stream, name))
        except (AttributeError, TypeError, ArithmeticError, ValueError, OverflowError):
            continue
        if math.isfinite(r) and r > 0:
            return r
    return 0.0


def _display_size(w, h, rotation):
    """Compute displayed dimensions after applying the stream rotation."""
    if rotation % 180 == 0:
        return w, h
    if rotation % 90 == 0:
        return h, w
    angle = math.radians(rotation)
    a, b = abs(math.cos(angle)), abs(math.sin(angle))
    return math.ceil(w * a + h * b), math.ceil(w * b + h * a)


def probe_video(path):
    """Inspect the first presented frame. Rotation is counterclockwise degrees.

    frames comes from the stream header or an estimate if its count is absent.
    Staging selects from actual presentation times, never from the estimated count.
    """
    p = _file(path)
    try:
        with av.open(str(p)) as container:
            st = _video_stream(container)
            st.codec_context.thread_count = 1
            first = next(container.decode(st), None)
            if first is None:
                raise IntakeError("The stream contains no decodable video frames.")
            rotation = int(first.rotation or 0)
            w, h = _display_size(first.width, first.height, rotation)
            rate = _fps(st)
            tb = st.time_base
            pts = first.pts
            origin = pts if pts is not None else st.start_time or 0
            frames = int(st.frames or 0)
            duration = float(st.duration * tb) if st.duration and st.duration > 0 else 0.0
            if not duration and container.duration:
                duration = float(container.duration / av.time_base)
            if duration <= 0 and frames and rate:
                duration = frames / rate
            if duration <= 0:
                # Streams such as elementary video may have no declared length.
                latest, count = int(origin), 1
                for frame in container.decode(st):
                    if frame.pts is not None:
                        latest = max(latest, frame.pts)
                    count += 1
                frames = count
                if rate:
                    duration = (
                        float((latest - origin) * tb) + 1 / rate
                        if latest > origin
                        else count / rate
                    )
                elif latest > origin and count > 1:
                    duration = float((latest - origin) * tb) * count / (count - 1)
            if duration <= 0 or not math.isfinite(duration):
                raise IntakeError(
                    "No reliable duration could be read. Export the clip with presentation timestamps."
                )
            if not rate and frames:
                rate = frames / duration
            if not rate:
                raise IntakeError(
                    "No reliable frame rate could be read. Export the clip with presentation timestamps."
                )
            return dict(
                width=w,
                height=h,
                rotation=rotation,
                spherical=any(item.type.name == "SPHERICAL" for item in first.side_data.values()),
                codec=st.codec_context.name,
                frames=frames or max(1, round(duration * rate)),
                frames_estimated=not bool(frames),
                duration=float(duration),
                fps=float(rate),
                time_base=str(tb),
                start_pts=int(origin),
                has_pts=pts is not None,
                stream_index=int(st.index),
                coded_width=first.width,
                coded_height=first.height,
            )
    except IntakeError:
        raise
    except (av.error.FFmpegError, OSError, ValueError, OverflowError) as exc:
        raise IntakeError(
            f"Cannot read video {p.name}. Check the file format and codec. {exc}"
        ) from exc


def _time(value, name):
    """Parse a finite time in seconds."""
    try:
        t = float(value)
    except (TypeError, ValueError, OverflowError):
        raise IntakeError(f"{name} must be a finite time in seconds.") from None
    if not math.isfinite(t):
        raise IntakeError(f"{name} must be a finite time in seconds.")
    return t


def _seek(file, stream, first):
    """Try a backward seek. The caller can retry with linear decoding if unsupported."""
    if first > int(stream.start_time or 0):
        try:
            file.seek(int(first), stream=stream, backward=True)
        except (av.error.FFmpegError, ValueError):
            return False
    return True


def _presentation_samples(path, info, start, end, count, *, available=None):
    """Read packet metadata, not image data, to support variable-rate streams."""
    ticks = array("q")
    with av.open(str(path)) as file:
        st = file.streams[info["stream_index"]]
        seconds_per_tick = float(st.time_base)
        lo = info["start_pts"] + math.ceil(start / seconds_per_tick - 1.0e-6)
        hi = info["start_pts"] + math.ceil(end / seconds_per_tick - 1.0e-6)
        if info["has_pts"]:
            # Some MPEG containers seek to the first packet of the following GOP
            # even with backward=True. Include a short preroll, then filter by PTS.
            if start > 3.0:
                _seek(file, st, lo - math.ceil(3.0 / seconds_per_tick))
            for packet in file.demux(st):
                if packet.pts is not None and lo <= packet.pts < hi:
                    ticks.append(packet.pts)
                if packet.dts is not None and packet.dts > hi + math.ceil(0.25 / seconds_per_tick):
                    break
    if ticks:
        values = np.unique(np.frombuffer(ticks, dtype=np.int64))
        origin = info["start_pts"]
        mode = "pts"
        if available is not None:
            available["pts"] = values
    else:
        # No packet timestamps, e.g. raw bitstreams. Use the decoded order and nominal FPS.
        origin = 0
        seconds_per_tick = 1.0 / info["fps"]
        lo = math.ceil(start / seconds_per_tick - 1.0e-6)
        hi = min(info["frames"], math.ceil(end / seconds_per_tick - 1.0e-6))
        # This may use an approximate header count. Allocate only the requested
        # sample indices, never an array spanning the whole reported duration.
        n = max(0, hi - lo)
        if n < MIN_FRAMES:
            raise IntakeError(
                f"Only {n} frames are available in the selected interval. "
                f"Choose a longer range with at least {MIN_FRAMES} frames."
            )
        mode = "index"
        return [
            (lo + i, float((lo + i) * seconds_per_tick)) for i in _uniform_indices(n, min(count, n))
        ], mode
    if len(values) < MIN_FRAMES:
        raise IntakeError(
            f"Only {len(values)} presentation times are available in the selected interval. "
            f"Choose a longer range with at least {MIN_FRAMES} frames."
        )
    k = min(count, len(values))
    if k == len(values):
        choices = values
    else:
        # Keep both endpoints, and never use the same PTS twice even across a long gap.
        goals = np.linspace(values[0], values[-1], k)
        rights = np.searchsorted(values, goals)
        answer = []
        last = -1
        for i, (g, j) in enumerate(zip(goals, rights)):
            j = min(int(j), len(values) - 1)
            if j and abs(g - values[j - 1]) <= abs(g - values[j]):
                j -= 1
            j = min(max(last + 1, j), len(values) - k + i)
            answer.append(values[j])
            last = j
        choices = answer
    return [(int(v), float((int(v) - origin) * seconds_per_tick)) for v in choices], mode


class _VideoReadError(Exception):
    """A decoder-specific failure eligible for fallback, distinct from a bad input selection."""

    pass


def _decode_selected(path, info, samples, mode, *, hardware=False, seek=True):
    """Yield each requested presentation timestamp or index exactly once and in order."""
    options = {}
    try:
        if hardware:
            from av.codec.hwaccel import HWAccel

            options["hwaccel"] = HWAccel("cuda", allow_software_fallback=True)
        with av.open(str(path), **options) as file:
            stream = file.streams[info["stream_index"]]
            if not hardware:
                stream.codec_context.thread_count = 2
            requested = iter(samples)
            target = next(requested, None)
            preroll = math.ceil(1.0 / float(stream.time_base))
            if mode == "pts" and seek and target and not _seek(file, stream, target[0] - preroll):
                raise _VideoReadError("The stream does not support seeking")
            for i, frame in enumerate(file.decode(stream)):
                if target is None:
                    return
                value = frame.pts if mode == "pts" else i
                if value is None or value < target[0]:
                    continue
                if value > target[0]:
                    raise _VideoReadError(f"Missing requested video time {target[1]:.3f} s")
                yield frame, target
                target = next(requested, None)
                if target is None:
                    return
            if target is not None:
                raise _VideoReadError(f"Video ended before {target[1]:.3f} s")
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
    ) as exc:
        raise _VideoReadError(str(exc)) from exc


def _pixels(frame, meta, size):
    """Return a display-oriented BGR frame after scaling and rotation checks."""
    if (frame.width, frame.height) != (meta["coded_width"], meta["coded_height"]):
        raise IntakeError("The video changes resolution. Choose a section with one resolution.")
    rotation = meta["rotation"]
    if frame.rotation and int(frame.rotation) != rotation:
        raise IntakeError(
            "Video rotation changed during the clip. Import each orientation separately."
        )
    width, height = size
    if rotation % 90:
        ratio = min(width / meta["width"], height / meta["height"])
        target = max(1, round(frame.width * ratio)), max(1, round(frame.height * ratio))
    else:
        target = (height, width) if rotation % 180 else (width, height)
    settings = {"width": target[0], "height": target[1], "format": "bgr24"}
    if int(frame.colorspace or 0) == 1:
        settings["src_colorspace"] = "ITU709"
    bgr = frame.reformat(**settings).to_ndarray()
    if rotation % 90:
        transform = cv.getRotationMatrix2D(
            ((target[0] - 1) / 2, (target[1] - 1) / 2), rotation, 1.0
        )
        transform[0, 2] += (width - target[0]) / 2
        transform[1, 2] += (height - target[1]) / 2
        return cv.warpAffine(bgr, transform, (width, height))
    if rotation % 360 == 90:
        return cv.rotate(bgr, cv.ROTATE_90_COUNTERCLOCKWISE)
    if rotation % 360 == 270:
        return cv.rotate(bgr, cv.ROTATE_90_CLOCKWISE)
    if rotation % 360 == 180:
        return cv.rotate(bgr, cv.ROTATE_180)
    return bgr


def stage_video(path, dest, frames=120, start=0.0, end=None, max_side=1920, progress=None):
    """Uniformly select display times from a local clip, with start <= seconds < end.

    Times are elapsed from the first displayed frame. Set WARP_VIDEO_CUDA=1 for
    optional HEVC hardware decoding with automatic software retry. No display
    frames are retained after their JPEGs are written. Missing timestamps use a
    flagged nominal-FPS fallback only when the stream supplies no usable PTS.
    """
    requested = _integer(frames, "Frame count", MIN_FRAMES)
    side = _integer(max_side, "Maximum side")
    p = _file(path)
    begin = _time(start, "Start")
    meta = probe_video(p)
    stop = meta["duration"] if end is None else min(_time(end, "End"), meta["duration"])
    if begin < 0 or begin >= stop:
        raise IntakeError("Select a nonempty interval inside the clip, with start before end.")
    if progress is not None:
        progress(0, requested, "Reading video timestamps")
    try:
        samples, mode = _presentation_samples(p, meta, begin, stop, requested)
    except (av.error.FFmpegError, OSError, OverflowError) as exc:
        raise IntakeError(f"Could not read frame timestamps from {p.name}. {exc}") from exc
    out = _fresh(dest)
    size = _fit_size(meta["width"], meta["height"], side)
    gpu = meta["codec"] == "hevc" and os.environ.get("WARP_VIDEO_CUDA", "").lower() in (
        "1",
        "yes",
        "true",
        "on",
    )
    methods = ([(True, True)] if gpu else []) + [(False, True), (False, False)]
    sources = []
    hashes = []
    seen = set()
    duplicates = []
    index = 0
    fallback = False
    last_error = None
    for hardware, seek in methods:
        if index == len(samples):
            break
        try:
            with closing(
                _decode_selected(p, meta, samples[index:], mode, hardware=hardware, seek=seek)
            ) as iterator:
                for frame, (pts, seconds) in iterator:
                    try:
                        image = _pixels(frame, meta, size)
                    except (av.error.FFmpegError, RuntimeError) as exc:
                        raise _VideoReadError(str(exc)) from exc
                    if image.shape != (size[1], size[0], 3):
                        raise IntakeError("Decoded video frames do not have equal sizes.")
                    ok, encoded = cv.imencode(".jpg", image, [cv.IMWRITE_JPEG_QUALITY, 96])
                    if not ok:
                        raise IntakeError(f"JPEG encoding failed at {seconds:.3f} s.")
                    digest = hashlib.sha256(encoded).hexdigest()
                    if digest in seen:
                        duplicates.append(dict(path=str(p), seconds=seconds))
                    else:
                        target = out / ("frame_%06d.jpg" % len(sources))
                        with target.open("xb") as f:
                            f.write(encoded)
                        seen.add(digest)
                        hashes.append(digest)
                        sources.append(
                            dict(
                                name=target.name,
                                path=str(p),
                                seconds=seconds,
                                pts=pts if mode == "pts" else None,
                                time_base=meta["time_base"],
                                rotation=meta["rotation"],
                                frame_index=pts if mode == "index" else None,
                            )
                        )
                    index += 1
                    if progress is not None:
                        progress(
                            index,
                            len(samples),
                            f"Selected {len(sources)} frames through {seconds:.2f} s",
                        )
        except _VideoReadError as exc:
            fallback = True
            last_error = exc
    if index != len(samples):
        raise IntakeError(
            f"Could not decode all selected frames in {p.name}. {last_error}"
        ) from last_error
    result = _result(
        sources,
        size[::-1],
        hashes,
        requested,
        duplicates,
        kind="video",
        timing=mode,
        start=begin,
        end=stop,
        software_retry=fallback,
        video=meta,
    )
    if mode == "index":
        result["warnings"].append(
            "The file lacks presentation timestamps. Elapsed times use its nominal frame rate."
        )
    return result
