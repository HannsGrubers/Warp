"""Resolve only explicitly allowed sources and bind plans to file identities."""

from __future__ import annotations

import contextlib
import hashlib
import os
from pathlib import Path

from automation.policy import (
    Problem,
    check_entry,
    denied,
    digest,
    member,
    trusted_directory,
)
from studio_config import PROJECT_EXTS, VIDEO_EXTS, project_info


def file_record(root, path):
    if not path.is_relative_to(root):
        denied()
    file = member(root, path.relative_to(root), directory=False)
    s = file.stat()
    return [file.relative_to(root).as_posix(), s.st_size, s.st_mtime_ns, s.st_dev, s.st_ino]


def inventory(profile, root, files):
    """Fingerprint the ordered list without decoding an entire clip twice."""
    paths = list(dict.fromkeys(files))
    if len(paths) > profile.limits["max_files"]:
        raise Problem("INPUT_LIMIT", "Too many input files for this profile.")
    records = [file_record(root, p) for p in paths]
    size = sum(i[1] for i in records)
    if size > profile.limits["max_input_gib"] * 1024**3:
        raise Problem("INPUT_LIMIT", "Input exceeds the configured byte limit.")
    return dict(root=str(root), files=records, bytes=size, fingerprint=digest(records))


def recheck(source):
    root = trusted_directory(source["root"])
    for expected in source["files"]:
        if file_record(root, root / expected[0]) != expected:
            raise Problem("INPUT_CHANGED", "A file changed after inspection. Make a new plan.")


@contextlib.contextmanager
def pin_files(source):
    """On Windows hold non-inheritable read leases through staging and delivery.

    Directories may receive files, but cannot be renamed out from under the
    worker. Input files cannot be replaced or opened for writing during use.
    """
    recheck(source)
    if os.name != "nt":
        yield
        return
    import pywintypes
    import win32file

    root = Path(source["root"])
    seen = set()
    with contextlib.ExitStack() as stack:

        def pin(path, is_folder):
            if path in seen:
                return
            flags = 0x00200000 | (0x02000000 if is_folder else 0)
            try:
                handle = win32file.CreateFile(
                    str(path),
                    0 if is_folder else win32file.GENERIC_READ,
                    3 if is_folder else win32file.FILE_SHARE_READ,
                    None,
                    win32file.OPEN_EXISTING,
                    flags,
                    None,
                )
            except (OSError, pywintypes.error) as exc:
                raise Problem(
                    "INPUT_BUSY", "Close the input writer, then retry.", retryable=True
                ) from exc
            stack.callback(handle.Close)
            final = win32file.GetFinalPathNameByHandle(handle, 0)
            if final.startswith("\\\\?\\"):
                final = final[4:]
            if Path(final) != path or not path.is_relative_to(root):
                denied()
            check_entry(path)
            seen.add(path)

        pin(root, True)
        for expected in source["files"]:
            file = root / expected[0]
            for ancestor in reversed(file.parents):
                if ancestor.is_relative_to(root):
                    pin(ancestor, True)
            pin(file, False)
        recheck(source)
        yield


def project_members(path, record, include_dataset=False):
    """Guard the native members used by delivery and the optional PNG reader."""
    members = [path]
    for key in (
        "model",
        "cameras",
        "camera_csv",
        "coverage_file",
        "panorama_path",
        "exposure_report",
    ):
        if record.get(key):
            members.append(member(path.parent, record[key], directory=False))
    for key in ("images", "previews", "dataset"):
        if record.get(key):
            member(path.parent, record[key], directory=True)
    if include_dataset:
        # A dataset ZIP contains the original training photographs. Freeze
        # those file identities along with the model before accepting it.
        from scene import Cameras

        if not record.get("dataset") or not record.get("cameras"):
            raise Problem("INVALID_INPUT", "Choose a project with its training data.")
        dataset = member(path.parent, record["dataset"], directory=True)
        track = Cameras.load(
            member(path.parent, record["cameras"], directory=False), record.get("shape")
        )
        for leaf in ("cameras.bin", "images.bin", "points3D.bin"):
            members.append(member(dataset, "sparse/0/" + leaf, directory=False))
        for name in track.names:
            members.append(member(dataset, "images/" + name, directory=False))
    return members


def _component(profile, spec, root, selected):
    from colmap_import.discovery import TABLES, PhotoLocationError, inspect_model, model_files
    from source import colmap_source

    if (
        selected.is_file()
        and selected.parent == root
        and selected.name.lower()
        not in (
            "cameras.bin",
            "images.bin",
            "points3d.bin",
            "cameras.txt",
            "images.txt",
            "points3d.txt",
        )
    ):
        raise Problem("INVALID_INPUT", "Choose a COLMAP component folder or a camera table.")
    parts = model_files(selected)
    if not parts:
        raise Problem("INVALID_INPUT", "No matching images and cameras tables.")
    if len(parts) > 128:
        raise Problem("INPUT_LIMIT", "Choose a smaller component directory.")
    choices = {}
    for file in parts:
        rel = file.relative_to(root)
        file = member(root, rel, directory=False)
        key = "c_" + hashlib.sha256(rel.as_posix().encode()).hexdigest()[:20]
        choices[key] = file
    if spec.component_id and spec.component_id not in choices:
        raise Problem("INPUT_CHANGED", "Choose a component from a fresh plan.")
    if not spec.component_id and len(parts) > 1:
        return dict(
            state="needs_input",
            code="AMBIGUOUS_COMPONENT",
            field="source.component_id",
            choices=[
                dict(component_id=k, directory=v.parent.relative_to(root).as_posix())
                for k, v in choices.items()
            ],
        )
    file = choices[spec.component_id] if spec.component_id else parts[0]
    # Native discovery may also look above sparse/0. Restrict all search
    # candidates to the same profile alias before opening a photograph.
    candidates = []
    if spec.photo_root:
        candidates = [member(root, spec.photo_root, directory=True)]
    else:
        folders = [file.parent]
        if file.parent.parent.name.lower() in ("sparse", "models"):
            folders.insert(0, file.parent.parent.parent)
        if file.parent.name.lower() in ("sparse", "models"):
            folders.insert(0, file.parent.parent)
        for parent in folders:
            if not parent.is_relative_to(root):
                continue
            for sub in ("images", "undistorted", ""):
                folder = parent / sub
                if folder.is_dir():
                    candidates.append(member(root, folder.relative_to(root), directory=True))
    tables = [file.with_name(stem + file.suffix) for stem in TABLES]
    tables = [member(root, x.relative_to(root), directory=False) for x in tables if x.exists()]
    for candidate in candidates:
        try:
            model = inspect_model(file, candidate)
        except PhotoLocationError:
            continue
        if len(model.images) < 12:
            raise Problem("INVALID_INPUT", "Choose a component with 12 or more registered views.")
        source = colmap_source(model, poster=False)
        return source, inventory(profile, root, tables + model.photos)
    return dict(
        state="needs_input",
        code="PHOTO_ROOT_REQUIRED",
        field="source.photo_root",
        message="Specify the calibrated image directory under the same input root.",
    )


def resolve(profile, spec, lookup, include_dataset=False):
    import source
    from intake import PHOTO_EXTENSIONS, order_photos

    if spec.job_id:
        root, selected = lookup(spec.job_id, "project")
    else:
        if spec.root not in profile.inputs:
            denied()
        root = profile.inputs[spec.root]
        selected = profile.input(spec.root, spec.path) if spec.path else None
    if spec.kind == "video":
        if not selected.is_file() or selected.suffix.lower() not in VIDEO_EXTS:
            raise Problem(
                "INVALID_INPUT",
                "Choose one supported video. Stitch dual-fisheye captures before import.",
            )
        listing = inventory(profile, root, [selected])
        return source.probe([selected], poster=False), listing
    if spec.kind == "photos":
        if spec.paths:
            photos = [member(root, p, directory=False) for p in spec.paths]
            if len(set(photos)) != len(photos):
                raise Problem("INVALID_INPUT", "Explicit photo lists cannot repeat a path.")
        else:
            if not selected.is_dir():
                raise Problem("INVALID_INPUT", "Choose a folder or explicit photo paths.")
            paths = []
            for file in selected.iterdir():
                if file.suffix.lower() in PHOTO_EXTENSIONS and not file.name.startswith("._"):
                    paths.append(member(root, file.relative_to(root), directory=False))
                    if len(paths) > profile.limits["max_files"]:
                        raise Problem("INPUT_LIMIT", "Too many photographs.")
            photos = order_photos(paths)
        if any(p.suffix.lower() not in PHOTO_EXTENSIONS for p in photos):
            raise Problem("INVALID_INPUT", "Provide only supported photos.")
        listing = inventory(profile, root, photos)
        return source.probe(photos, poster=False, ordered=True), listing
    if spec.kind == "colmap":
        return _component(profile, spec, root, selected)
    if spec.kind == "reuse":
        from solved import validated

        project, info, parts, images, meta, verified = validated(selected)
        listing = inventory(profile, root, [project, *parts.values(), *images])
        return source.saved_cameras(project, poster=False), listing
    if (
        not selected.is_file()
        or selected.suffix.lower()
        not in {"model": {".ply", ".splat"}, "edit": {".warpedit"}, "project": PROJECT_EXTS}[
            spec.kind
        ]
    ):
        raise Problem("INVALID_INPUT", "Choose the matching model, project or edit file.")
    assets = [selected]
    if spec.kind == "project":
        assets = project_members(selected, project_info(selected), include_dataset)
    return selected, inventory(profile, root, assets)
