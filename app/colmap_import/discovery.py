"""Find one sparse component and bind its image names to an approved photo directory."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath

from PIL import Image as Photo

from fit_options import MAX_COLMAP_VIEWS

from .records import Camera, Image, has_points, read_cameras, read_images

TABLES = ("cameras", "images", "points3D")
MODEL_FILES = {f"{name}.{ext}".casefold() for name in TABLES for ext in ("bin", "txt")}
PHOTO_SUFFIXES = {".jpg", ".jpeg", ".jpe", ".jfif", ".png", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass(frozen=True)
class Model:
    """The selected files and the original, ascending IMAGE_ID order."""

    file: Path
    photo_root: Path
    cameras: dict[int, Camera]
    images: list[Image]
    photos: list[Path]
    point_file: Path | None
    signature: str

    def check_unchanged(self):
        """Reject edits that occurred after we started copying the calibrated inputs."""
        files = [_table(self.file.parent, name, self.file.suffix) for name in TABLES]
        if signature(files, self.photos) != self.signature:
            raise ValueError(
                "The COLMAP files or photographs changed during import. Reopen the solve."
            )

    @property
    def title(self):
        folder = self.file.parent
        if folder.parent.name.lower() in ("sparse", "models"):
            folder = folder.parent
        if folder.name.lower() in ("sparse", "models"):
            folder = folder.parent
        return folder.name or "COLMAP"

    @property
    def lens_models(self):
        return sorted({self.cameras[image.camera_id].model for image in self.images})

    def dimensions(self):
        return [
            (self.cameras[view.camera_id].width, self.cameras[view.camera_id].height)
            for view in self.images
        ]


class PhotoLocationError(ValueError):
    """The model is readable but the UI needs to prompt for a different photo root."""


def _table(folder, name, extension):
    path = folder / (name + extension)
    if path.is_file():
        if not path.resolve().is_relative_to(folder.resolve()):
            raise ValueError(f"COLMAP table {path.name} points outside its model directory.")
        return path
    return None


def _component(folder, requested=None):
    """When both encodings are present, follow COLMAP's binary-first convention."""
    encodings = [requested] if requested else [".bin", ".txt"]
    for ext in encodings:
        if _table(folder, "cameras", ext) and _table(folder, "images", ext):
            return folder / ("images" + ext)
    return None


def model_files(selection: Path) -> list[Path]:
    """Recognize a table, a flat export, a sparse directory or a standard dataset root.

    Search only the documented directory levels. Never silently merge independent
    reconstructions or pick the first component of a multi-model export.
    """
    path = Path(selection).resolve(strict=True)
    if path.is_file():
        if path.name.casefold() not in MODEL_FILES:
            return []
        result = _component(path.parent, path.suffix.lower())
        if not result:
            raise ValueError("Choose a folder with matching COLMAP cameras and images tables.")
        return [result]
    result = _component(path)
    if result:
        return [result]

    folder = path / "sparse" if (path / "sparse").is_dir() else path
    if not folder.resolve().is_relative_to(path):
        raise ValueError("Select the actual COLMAP sparse directory directly.")
    result = _component(folder)
    if result:
        return [result]
    candidates = []
    for child in folder.iterdir():
        if child.is_dir() and child.resolve().is_relative_to(path):
            component = _component(child)
            if component:
                candidates.append(component)
    if not candidates and (
        folder != path or any((folder / name).is_file() for name in MODEL_FILES)
    ):
        raise ValueError(
            "Incomplete COLMAP export. Choose one component with cameras and images in "
            "the same format (.bin or .txt)."
        )
    return sorted(candidates, key=lambda item: item.parent.name.casefold())


def select_file(path: Path) -> Path:
    files = model_files(path)
    if not files:
        raise ValueError(
            "No COLMAP model here. Select the dataset root, sparse/0 or a model table."
        )
    if len(files) > 1:
        where = ", ".join(item.parent.name for item in files[:8])
        raise ValueError(f"Multiple COLMAP components ({where}). Choose one component directory.")
    return files[0]


def _relative_photo(name: str) -> Path:
    """Interpret either path separator without following absolute, UNC or alternate stream names."""
    path = PureWindowsPath(name)
    if (
        path.anchor
        or not path.parts
        or path.suffix.casefold() not in PHOTO_SUFFIXES
        or any(
            part == ".."
            or part.endswith((" ", "."))
            or PureWindowsPath(part).is_reserved()
            or re.search(r'[\x00-\x1f<>:"|?*]', part)
            for part in path.parts
        )
    ):
        raise ValueError(
            f"Unsafe or unsupported photo name {name!r}. Export relative JPEG, PNG, TIFF, BMP "
            "or WebP names inside the photo folder."
        )
    return Path(*path.parts)


def _roots(folder: Path):
    """Prefer calibrated images/ beside sparse/. A flat export may use the model folder itself."""
    parents = [folder]
    if folder.parent.name.lower() in ("sparse", "models"):
        parents.append(folder.parent.parent)
    elif folder.name.lower() in ("sparse", "models"):
        parents.append(folder.parent)
    for parent in reversed(parents):
        for child in ("images", "undistorted", ""):
            candidate = parent / child
            if candidate.is_dir() and candidate.resolve().is_relative_to(parent.resolve()):
                yield candidate.resolve()


def _locate_photos(folder, images, photo_root):
    relative = [_relative_photo(image.name) for image in images]
    if len(set(str(p).casefold() for p in relative)) != len(images):
        raise ValueError("Two registered images resolve to the same relative name.")
    roots = [Path(photo_root).resolve(strict=True)] if photo_root else list(_roots(folder))
    best = []
    for root in dict.fromkeys(roots):
        if not root.is_dir():
            raise PhotoLocationError("Choose the folder containing the calibrated photographs.")
        found, missing = [], []
        for filename in relative:
            photo = (root / filename).resolve()
            if not photo.is_relative_to(root):
                raise ValueError(f"Image {filename} resolves outside the selected photo folder.")
            if not photo.is_file():
                missing.append(filename)
            found.append(photo)
        if not missing:
            if len(set(found)) != len(found):
                raise ValueError("Two registered photo paths resolve to the same file.")
            return root, found
        if not best or len(missing) < len(best):
            best = missing

    examples = ", ".join(str(f) for f in best[:3])
    raise PhotoLocationError(
        f"Could not locate {len(best):,} of {len(images):,} registered photos. "
        f"Missing {examples}. Choose the matching photo folder, including any subfolders."
    )


def signature(files, photos):
    """Detect model changes between preview and training without hashing every original photo twice."""
    digest = hashlib.sha256()
    for path in files:
        if path is not None:
            digest.update(path.name.encode("utf-8"))
            with path.open("rb") as stream:
                digest.update(hashlib.file_digest(stream, "sha256").digest())
    for path in photos:
        stat = path.stat()
        digest.update(f"{path}\0{stat.st_size}\0{stat.st_mtime_ns}\n".encode("utf-8"))
    return digest.hexdigest()


def inspect_model(selection: Path, photo_root: Path | None = None, *, preview=True) -> Model:
    """Bind exact names to photos. EXIF orientation cannot change the exported pixel coordinates."""
    images_file = select_file(selection)
    folder, ext = images_file.parent, images_file.suffix
    cameras_file = _table(folder, "cameras", ext)
    points_file = _table(folder, "points3D", ext)
    if not points_file and _table(folder, "points3D", ".txt" if ext == ".bin" else ".bin"):
        raise ValueError("Mixed COLMAP encodings. Export all tables together as text or binary.")
    cameras = read_cameras(cameras_file)
    images = read_images(images_file, cameras, preview=preview)
    root, photos = _locate_photos(folder, images, photo_root)
    for image, path in zip(images, photos, strict=True):
        camera = cameras[image.camera_id]
        try:
            with Photo.open(path) as photo:
                actual = photo.size
        except (OSError, Photo.DecompressionBombError) as exc:
            raise ValueError(f"Cannot read the calibrated image {image.name}.") from exc
        if actual != (camera.width, camera.height):
            raise PhotoLocationError(
                f"{image.name} is {actual[0]} × {actual[1]}. Its camera expects "
                f"{camera.width} × {camera.height}. Choose the original matching image folder."
            )
    stamp = signature([cameras_file, images_file, points_file], photos)
    return Model(
        images_file,
        root,
        cameras,
        images,
        photos,
        points_file if has_points(points_file) else None,
        stamp,
    )


def selection_indices(total: int, count: int | None):
    """Keep both endpoints when the caller explicitly samples a large registration."""
    if count is None:
        count = total
    if not 1 <= count <= min(total, MAX_COLMAP_VIEWS):
        raise ValueError(
            f"Choose between 1 and {min(total, MAX_COLMAP_VIEWS):,} of the {total:,} poses."
        )
    if count == 1:
        return [0]
    return [round(i * (total - 1) / (count - 1)) for i in range(count)]


def output_size(sizes, limit):
    """Fit all selected views to one raster using separate horizontal and vertical lens scales."""
    if not 120 <= limit <= 4096:
        raise ValueError("Set the COLMAP long edge between 120 and 4,096 pixels.")
    scaled = []
    for width, height in sizes:
        shrink = min(1.0, limit / max(width, height))
        scaled.append((round(width * shrink), round(height * shrink)))
    return tuple(min(axis) for axis in zip(*scaled, strict=True))
