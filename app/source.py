"""Metadata-only import and preview. The reconstruction worker revalidates all files."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from PySide6.QtGui import QImage

from studio_config import VIDEO_EXTS


@dataclass
class Source:
    """Input selection and a disposable preview. size returns (width, height) after orientation."""

    kind: str
    paths: list[Path]
    meta: dict
    name: str
    title: str
    poster: QImage | None

    def size(self, side, views=None):
        """Limit the long edge without enlarging an image."""
        if self.kind == "colmap":
            from colmap_import.discovery import output_size, selection_indices

            indices = selection_indices(len(self.paths), views) if views else range(len(self.paths))
            return output_size([self.meta["dimensions"][i] for i in indices], side)
        w, h = self.meta["width"], self.meta["height"]
        factor = min(1.0, side / max(w, h))
        return max(1, round(w * factor)), max(1, round(h * factor))


def preview(source, at=0.0):
    """Return a detached QImage at a time in seconds or an index into an ordered photo list."""
    from PIL import Image, ImageOps
    from PySide6.QtGui import QImage

    from intake import _fit_size, _pixels

    if source.kind in ("photos", "reuse", "colmap"):
        index = min(len(source.paths) - 1, max(0, int(at)))
        with Image.open(source.paths[index]) as im:
            im.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
            # External calibrations are defined in the stored raster, before EXIF rotation.
            rgb = (im if source.kind == "colmap" else ImageOps.exif_transpose(im)).convert("RGB")
            return QImage(
                rgb.tobytes(), rgb.width, rgb.height, rgb.width * 3, QImage.Format_RGB888
            ).copy()
    import av

    with av.open(str(source.paths[0])) as file:
        metadata = source.meta
        stream = file.streams[metadata["stream_index"]]
        stream.codec_context.thread_count = 2
        if at > 0 and metadata.get("has_pts"):
            try:
                file.seek(
                    round(at / float(stream.time_base)) + metadata["start_pts"], stream=stream
                )
            except av.error.FFmpegError:
                pass
        size = _fit_size(metadata["width"], metadata["height"], 1080)
        frame = None
        for index, frame in enumerate(file.decode(stream)):
            if (
                frame.pts is None
                or (frame.pts - metadata["start_pts"]) * float(stream.time_base) >= at - 0.001
                or index > 70
            ):
                break
        if frame is not None:
            # PyAV may pad rows of a scaled preview. Qt requires a packed buffer.
            # This copy is private to the preview and never enters training.
            import numpy as np

            bgr = np.ascontiguousarray(_pixels(frame, metadata, size))
            return QImage(bgr.data, size[0], size[1], bgr.strides[0], QImage.Format_BGR888).copy()
    return None


def probe(paths, *, poster=True, ordered=False):
    """Inspect one clip or a photo sequence and try to decode a poster without staging data."""
    from intake import PHOTO_EXTENSIONS, order_photos, probe_photo, probe_video

    files = [Path(p).resolve() for p in paths]
    if not files:
        raise ValueError("Choose a video or a photo sequence.")
    videos = [p for p in files if p.is_file() and p.suffix.lower() in VIDEO_EXTS]
    if videos:
        if len(files) != 1:
            raise ValueError("Choose one continuous video, or import an ordered photo sequence.")
        p = videos[0]
        meta = probe_video(p)
        source = Source("video", [p], meta, p.stem, p.name, None)
    else:
        if any(p.is_file() and p.suffix.lower() not in PHOTO_EXTENSIONS for p in files):
            raise ValueError("Choose one splat, one video or a set of still photographs.")
        photos = files if ordered else order_photos(files)
        if len(photos) < 12:
            raise ValueError(
                f"Only {len(photos)} photos found. Include at least 12 overlapping stills in capture order."
            )
        p = photos[0]
        meta = probe_photo(p)
        source = Source(
            "photos",
            photos,
            meta,
            p.parent.name,
            f"{len(photos):,} photos in {p.parent.name}",
            None,
        )
    if poster:
        try:
            source.poster = preview(source, 0)
        except Exception:
            pass
    return source


def saved_cameras(project, *, poster=True):
    """Expose a verified project as a training source without copying files yet."""
    from solved import validated

    file, info, _, images, manifest, verified = validated(project)
    h, w = manifest["shape"]
    name = str(info.get("name") or file.parent.name)
    data = dict(
        project=str(file),
        width=w,
        height=h,
        points=verified["points"],
        colmap=info.get("colmap"),
        panorama=info.get("panorama"),
    )
    source = Source("reuse", images, data, name, name + "  ·  Saved cameras", None)
    if poster:
        try:
            source.poster = preview(source, 0)
        except Exception:
            pass
    return source


@dataclass(frozen=True)
class ImportChoice:
    """Return a choice from an asynchronous probe. Only the Qt thread may show a dialog."""

    selection: Path
    components: tuple[Path, ...] = ()
    photo_problem: str = ""


def colmap_source(model, *, poster=True):
    """Retain external IDs and paths separately from the eventual safe staging names."""
    dimensions = model.dimensions()
    name = model.title
    data = dict(
        model=str(model.file),
        photo_root=str(model.photo_root),
        width=dimensions[0][0],
        height=dimensions[0][1],
        dimensions=dimensions,
        calibration_count=len({image.camera_id for image in model.images}),
        models=model.lens_models,
        has_points=model.point_file is not None,
        has_observations=any(image.count for image in model.images),
        signature=model.signature,
        image_ids=[image.id for image in model.images],
    )
    source = Source("colmap", model.photos, data, name, name + "  ·  COLMAP", None)
    if poster:
        source.poster = preview(source)
    return source


def probe_input(paths, *, colmap=False, photo_root=None, poster=True):
    """Route a dataset folder or dropped table before the ordinary photo-folder importer."""
    from colmap_import.discovery import MODEL_FILES, PhotoLocationError, inspect_model, model_files

    selection = Path(paths[0])
    if selection.suffix.lower() == ".insv":
        raise ValueError(
            "Export this recording as a stitched 2:1 equirectangular MP4 before opening it in Warp."
        )
    if selection.suffix.lower() == ".zip" and selection.is_file():
        raise ValueError("Extract the COLMAP dataset ZIP first, then import its folder.")
    if len(paths) > 1 and all(Path(path).name.casefold() in MODEL_FILES for path in paths):
        if len({(Path(p).parent, Path(p).suffix.lower()) for p in paths}) != 1:
            raise ValueError(
                "Drop the camera tables for one sparse component in a single encoding."
            )
    elif len(paths) != 1 or not (
        colmap or selection.is_dir() or selection.name.casefold() in MODEL_FILES
    ):
        return probe(paths, poster=poster)
    components = model_files(selection)
    if not components:
        if colmap:
            raise ValueError(
                "No COLMAP camera tables found. Select the export folder, sparse, or one "
                "component such as sparse/0. Extract ZIP files first."
            )
        return probe(paths, poster=poster)
    if len(components) > 1:
        return ImportChoice(selection, tuple(components))
    try:
        model = inspect_model(components[0], photo_root)
    except PhotoLocationError as exc:
        return ImportChoice(components[0], photo_problem=str(exc))
    if len(model.images) < 12:
        raise ValueError(
            f"This component has {len(model.images):,} registered images. "
            "Choose a component with at least 12 for training."
        )
    return colmap_source(model, poster=poster)
