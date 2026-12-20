"""Load verified project members, prepare viewer buffers and navigate in camera coordinates."""

from __future__ import annotations

import hashlib
import math
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from edit_model import ESTIMATED, Document

from splat_io import Cloud, read_cloud
from studio_config import MODEL_EXTS, PROJECT_EXTS, json_read, local_member, project_info


def unit(x, fallback=(0.0, 0.0, 1.0)):
    """Return a unit vector or the requested fallback for a degenerate direction."""
    vector = np.asarray(x, dtype=np.float64)
    length = np.linalg.norm(vector)
    if length < 1e-10:
        return np.array(fallback, dtype=np.float64)
    return vector / length


def rot(axis, angle):
    """Construct a rotation matrix from a world axis and an angle in radians."""
    x, y, z = unit(axis)
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * (k @ k)


def look(forward, up):
    """Build orthonormal camera rows, choosing another up axis at the poles."""
    z = unit(forward)
    if abs(up @ z) > 0.9999:
        up = np.eye(3)[np.argmin(abs(z))]
    x = unit(np.cross(z, up))
    return np.array([x, np.cross(z, x), z])


def orbit_up(rotations):
    """Estimate a fixed vertical from the playback cameras, in scene coordinates.

    A camera looking down at a table still has a horizontal right axis. The
    camera's top edge therefore constrains vertical even when its view is
    steeply pitched. This is a navigation hint only. Never alter a pose.
    """
    sample = rotations[:: max(1, len(rotations) // 2048)]
    right, tops = sample[:, 0], -sample[:, 1]
    fallback = unit(np.median(tops, axis=0), tops[len(tops) // 2])
    weights = np.ones(len(right))
    for _ in range(3):
        # The least-constrained direction is perpendicular to the image
        # horizontals. With little change of heading that direction is
        # ambiguous, so prefer the typical camera top instead.
        values, axes = np.linalg.eigh(right.T @ (right * weights[:, None]) / weights.sum())
        if values[1] < 0.02 or values[0] > 0.2 * values[1]:
            return fallback
        vertical = axes[:, 0]
        # Downweight rolled captures without discarding any cameras.
        weights = (0.08 / np.maximum(0.08, np.abs(right @ vertical))) ** 2
    facing = np.median(tops @ vertical)
    if abs(facing) < 0.1:
        return fallback
    return vertical if facing > 0 else -vertical


@dataclass
class Cameras:
    """One row per retained photo, including its name, lens and pose in dataset order."""

    centers: np.ndarray
    rotation: np.ndarray
    focal: np.ndarray
    principal: np.ndarray
    names: list
    shape: tuple
    photos: Path | None

    def __len__(self):
        return len(self.names)

    @classmethod
    def load(cls, path, shape, photos=None):
        """Check archive size, shapes, rotations, finite values and photo basenames."""
        with zipfile.ZipFile(path) as archive:
            if sum(i.file_size for i in archive.infolist()) > 128 * 1024**2:
                raise ValueError("Camera archive is too large.")
        with np.load(path, allow_pickle=False) as archive_data:
            centers, rotations, fx, principal = (
                archive_data[k].astype("f8") for k in ("C", "R", "f", "pp")
            )
            fy = archive_data["fy"].astype("f8") if "fy" in archive_data else fx.copy()
            count = len(centers)
            if (
                not 0 < count <= 100000
                or centers.shape != (count, 3)
                or rotations.shape != (count, 3, 3)
                or principal.shape not in ((2,), (count, 2))
                or fx.shape != (count,)
                or fy.shape != (count,)
            ):
                raise ValueError("Invalid camera data.")
            if (
                not all(np.isfinite(a).all() for a in (centers, rotations, principal, fx, fy))
                or min(fx.min(), fy.min()) <= 0
            ):
                raise ValueError("Invalid camera parameters.")
            if (
                np.abs(np.linalg.det(rotations) - 1).max() > 0.002
                or np.abs(rotations @ rotations.transpose(0, 2, 1) - np.eye(3)).max() > 0.002
            ):
                raise ValueError("Invalid camera rotation.")
            names = [str(x) for x in archive_data["names"]]
            if len(names) != count or any(
                Path(s).name != s or ":" in s or s in (".", "..") for s in names
            ):
                raise ValueError("Invalid camera names.")
            if shape is None:
                first = principal if principal.ndim == 1 else principal[0]
                shape = (round(2 * first[1]), round(2 * first[0]))
            if len(shape) != 2 or not all(0 < float(d) < 1000000 for d in shape):
                raise ValueError("Invalid camera resolution.")
            return cls(
                centers, rotations, np.c_[fx, fy], principal, names, tuple(map(int, shape)), photos
            )


@dataclass
class Scene:
    """A loaded cloud plus optional calibrated assets and lazily computed display evidence."""

    path: Path
    name: str
    cloud: Cloud
    cameras: Cameras | None
    info: dict
    center: np.ndarray
    radius: float
    low: np.ndarray
    high: np.ndarray
    upright: np.ndarray
    geometry: np.ndarray
    warning: str = ""
    suggested: tuple | None = None
    initial_view: dict | None = None
    scored: bool = False
    continuity: np.ndarray | None = None
    checking_support: bool = False
    path_radius: float = 0.0
    exposure_offsets: np.ndarray | None = None
    panorama_track: Cameras | None = None
    edits: Document | None = None
    model_version: int = 0
    analysis_version: int = 0

    @property
    def visible_count(self):
        return self.edits.visible_count if self.edits else self.cloud.count

    def analysis_job(self, compute):
        """Freeze the visible geometry when scheduling a background support check.

        A scene can be edited again before the worker starts. Capture references
        to these read-only arrays and scatter results back to the original IDs.
        Never copy the much larger color coefficients for a geometry-only job.
        """
        from types import SimpleNamespace

        cloud = self.cloud
        opacity = self.geometry[:, 3]
        mask = self.edits.visible if self.edits and self.visible_count < cloud.count else None

        def work():
            if mask is None:
                return compute(cloud, opacity)
            data = SimpleNamespace(
                count=int(mask.sum()),
                centers=cloud.centers[mask],
                log_scales=cloud.log_scales[mask],
                rotations=cloud.rotations[mask],
                logits=cloud.logits[mask],
            )
            result = compute(data, opacity[mask])
            expanded = np.zeros((cloud.count, *result.shape[1:]), dtype=result.dtype)
            expanded[mask] = result
            return expanded

        return work

    def refresh_edits(self, visibility=False):
        """Return whether a geometry-dependent analysis needs to be recomputed."""
        cloud = self.edits.state.cloud
        changed = cloud is not self.cloud
        if not changed and not visibility:
            return False
        if (
            changed
            and not visibility
            and all(
                getattr(cloud, name) is getattr(self.cloud, name)
                for name in ("centers", "rotations", "logits", "log_scales")
            )
        ):
            # A pure color change leaves surface evidence, the crop and the
            # orbit pivot valid. Do not restart the spatial neighbor search.
            self.cloud = cloud
            self.model_version += 1
            return False
        # Allocate before publishing changes. Readers doing analysis can finish
        # safely on the previous arrays. Discard their result by version.
        bounds, _ = cloud_bounds(cloud, self.edits.visible)
        geometry = viewer_geometry(cloud) if changed else self.geometry
        self.cloud = cloud
        self.geometry = geometry
        self.center, self.radius, self.low, self.high = bounds
        self.scored = False
        self.continuity = None
        self.checking_support = False
        self.analysis_version += 1
        if changed:
            self.model_version += 1
        return True

    @property
    def playback(self):
        """Show one heading per physical position. Keep all calibrated views for export."""
        return self.panorama_track or self.cameras

    @property
    def estimated(self):
        """Expose an estimated suffix only when both recorded counts account for the entire cloud."""
        if self.edits:
            return self.edits.estimated_count
        n = self.info.get("estimated_splats", 0)
        learned = self.info.get("learned_splats")
        if (
            type(n) is int
            and type(learned) is int
            and 0 < n < self.cloud.count
            and learned + n == self.cloud.count
        ):
            return n
        return 0

    def asset(self, key):
        """Resolve a named project member inside the project root."""
        if self.info.get(key):
            return local_member(self.path, self.info[key])
        return None

    @property
    def home(self):
        """Return the selected opening camera, or -1 for a stand-alone model."""
        if not self.cameras:
            return -1
        return int(
            np.clip(self.info.get("home", len(self.playback) // 2), 0, len(self.playback) - 1)
        )


def shape_key(centers, indices=None):
    """A compact preference key. Does not alter any exported file."""
    n = len(centers) if indices is None else len(indices)
    ix = np.linspace(0, n - 1, min(512, n)).astype("int64")
    if indices is not None:
        ix = indices[ix]
    points = np.ascontiguousarray(centers[ix], dtype="<f4")
    return str(n) + "-" + hashlib.blake2b(points, digest_size=16).hexdigest()


def suggested_view(sample, center, radius, up):
    """Choose a useful initial direction from the distribution of standalone cloud centers."""
    # Most single-sided scans are dense along a sheet. Looking along its long
    # axis makes a file appear empty on open. Use a robust normal and choose
    # the side nearest the reconstruction origin when it is informative.
    offset = sample - center
    local = offset[np.linalg.norm(offset, axis=1) < radius]
    if len(local) < 32:
        return look([0.0, 0.0, 1.0], up), radius * 2.35
    values, axes = np.linalg.eigh(np.cov(local.T))
    if values[0] > 0.68 * max(1e-20, values[1]):
        return look([0.0, 0.0, 1.0], up), radius * 2.3
    forward = axes[:, 0].copy()
    orientation = float(forward @ center)
    if abs(orientation) < 0.08 * radius:
        orientation = forward[2] if abs(forward[2]) > 0.16 else forward[np.argmax(abs(forward))]
    if orientation < 0:
        forward = -forward
    upright = up.copy()
    if abs(forward @ up) > 0.86:
        upright = np.array([0.0, 0.0, -1.0])
    if abs(axes[:, 2] @ upright) > 0.8:
        upright = axes[:, 2] * np.sign(axes[:, 2] @ upright)
    # Enough distance for context while avoiding empty background outliers.
    return look(forward, upright), radius * 1.23


def viewer_geometry(cloud):
    """Pack CPU attributes for the viewer's 12-float storage buffer."""
    geometry = np.zeros((cloud.count, 12), dtype="f4")
    geometry[:, :3] = cloud.centers
    geometry[:, 3] = 1.0 / (1.0 + np.exp(-np.clip(cloud.logits, -60.0, 60.0)))
    geometry[:, 4:8] = cloud.rotations
    geometry[:, 8:11] = np.exp(2.0 * np.clip(cloud.log_scales, -30.0, 30.0))
    return geometry


def cloud_bounds(cloud, visible=None):
    """Use visible rows when framing a cleaned or layered scene."""
    if visible is None or visible.all() or not visible.any():
        sample = slice(None, None, max(1, cloud.count // 100000))
    else:
        ids = np.flatnonzero(visible)
        sample = ids[:: max(1, len(ids) // 100000)]
    subset = cloud.centers[sample].astype("f8")
    opacity = cloud.logits[sample]
    if (opacity > -3).sum() > 200:
        subset = subset[opacity > -3]
    lo, center, hi = np.percentile(subset, [0.3, 50, 99.7], axis=0)
    radius = float(max(np.percentile(np.linalg.norm(subset - center, axis=1), 92.0), 1e-5))
    return (center, radius, lo, hi), subset


def load_scene(path):
    """Load a model and attach any available cameras. Keep a valid splat usable if cameras fail."""
    path = Path(path).resolve()
    if path.suffix.lower() == ".warpedit":
        from edit_file import load_document

        return load_document(path)
    project = path.suffix.lower() in PROJECT_EXTS
    info = project_info(path) if project else {}
    model = local_member(path, info["model"]) if project else path
    if model.suffix.lower() not in MODEL_EXTS:
        raise ValueError("Choose a .ply, .splat or .warp file.")
    cloud = read_cloud(model)
    # Some projects store the verified layer split only
    # on the adjacent checkpoint entry. Never guess from color or position.
    if project and "estimated_splats" not in info:
        try:
            run = local_member(path, "run.json")
            if run.is_file() and run.stat().st_size < 2_000_000:
                d = json_read(run)
                if d.get("config", {}).get("profile") == "regular+gradient+tone":
                    entry = next(
                        (v for v in d.get("checkpoints", []) if v.get("step") == info.get("step")),
                        None,
                    )
                    if entry and entry["count"] == cloud.count:
                        with model.open("rb") as src:
                            match = hashlib.file_digest(src, "sha256").hexdigest() == entry["sha"]
                        if match:
                            extra = entry["extra"]
                            info.update(
                                trainer="warpspeed",
                                learned_splats=extra["learned"],
                                estimated_splats=extra["estimated"],
                                color_pass=bool(extra.get("color")),
                            )
        except (AttributeError, KeyError, OSError, TypeError, ValueError):
            pass
    title = info.get("name") or model.stem
    warning = ""
    cameras = None
    if info.get("cameras"):
        try:
            photos = local_member(path, info["images"]) if info.get("images") else None
            cameras = Cameras.load(local_member(path, info["cameras"]), info.get("shape"), photos)
        except Exception as e:
            warning = "Camera track unavailable. " + str(e)
    (center, radius, lo, hi), subset = cloud_bounds(cloud)
    up = np.array([0.0, -1.0, 0.0])
    geometry = viewer_geometry(cloud)
    result = Scene(
        path, str(title), cloud, cameras, info, center, radius, lo, hi, up, geometry, warning
    )
    if cameras:
        result.path_radius = float(
            np.percentile(
                np.linalg.norm(cameras.centers - np.median(cameras.centers, axis=0), axis=1), 75
            )
        )
    if cameras and info.get("panorama_path"):
        try:
            path_cameras = Cameras.load(
                result.asset("panorama_path"), None, result.asset("previews")
            )
            if len(cameras) != 6 * len(path_cameras) or not np.allclose(
                cameras.centers.reshape(-1, 6, 3),
                path_cameras.centers[:, None],
                atol=1.0e-8,
                rtol=0,
            ):
                raise ValueError("The walk and training cameras have different centers.")
            result.panorama_track = path_cameras
        except (
            ValueError,
            AttributeError,
            KeyError,
            OSError,
            TypeError,
            zipfile.BadZipFile,
        ) as exc:
            result.warning = f"Panorama playback unavailable. Showing the training faces. {exc}"
    if cameras and info.get("exposure_balanced") and info.get("exposure_report"):
        try:
            report = local_member(path, info["exposure_report"])
            if not report.is_file() or report.stat().st_size > 2_000_000:
                raise ValueError("Missing or invalid brightness data.")
            brightness_offsets = np.asarray(json_read(report)["offsets"], dtype="f8")
            if (
                brightness_offsets.shape != (len(cameras),)
                or not np.isfinite(brightness_offsets).all()
                or np.max(abs(brightness_offsets)) > 1.25
            ):
                raise ValueError("Invalid brightness curve.")
            result.exposure_offsets = brightness_offsets
        except (OSError, ValueError, KeyError, TypeError, OverflowError):
            result.warning = "Recorded brightness unavailable. Showing the balanced model."
    if cameras:
        # One physical heading per panorama, not the six perspective faces.
        result.upright = orbit_up(result.playback.rotation)
    else:
        result.suggested = suggested_view(subset, center, radius, up)
    return result


def validate_view(view):
    """Guard persisted camera transforms before passing them to the renderer."""
    try:
        return (
            isinstance(view, dict)
            and 1.0e-3 < float(view["fovy"]) < 179.99
            and 1.0e-20 < float(view["distance"]) < 1.0e20
            and 0.001 < float(view["aspect"]) < 1000
            and -1 <= int(view["camera"]) < 100000
            and all(
                np.shape(view[k]) == shape and np.isfinite(view[k]).all()
                for k, shape in (("target", (3,)), ("rotation", (3, 3)), ("offset", (2,)))
            )
            and np.max(np.abs(view["target"])) < 1.0e25
            and np.max(np.abs(view["offset"])) < 1000.0
            and np.max(
                np.abs(np.array(view["rotation"]) @ np.array(view["rotation"]).T - np.eye(3))
            )
            < 1.0e-4
            and abs(np.linalg.det(view["rotation"]) - 1.0) < 1e-4
        )
    except (ValueError, TypeError, KeyError, OverflowError):
        return False


def restore_opening_view(scene):
    """Apply a validated saved camera in either the desktop or offscreen renderer."""
    if scene and validate_view(scene.info.get("opening_view")):
        view = scene.info["opening_view"]
        rotation = np.asarray(view["rotation"], dtype="f8")
        if (
            int(view["camera"]) == -1
            and 2 <= float(view["fovy"]) <= 150
            and np.max(np.abs(rotation @ rotation.T - np.eye(3))) < 1.0e-5
        ):
            scene.initial_view = view


class Navigation:
    """OpenCV camera coordinates. Positive X right, positive Y down and positive Z forward."""

    # Leave room for a well-defined horizontal axis on either side of the model.
    PITCH_LIMIT = math.radians(89.0)

    def __init__(self):
        self.keep_upright = True
        self.reset()

    def reset(self, scene=None):
        """Choose a remembered view, a calibrated camera or a bounding view in that order."""
        self.scene = scene
        self.radius = scene.radius if scene else 1.0
        self.up = unit(scene.upright) if scene else np.array([0.0, 0.0, 1.0])
        self.fovy = 53.0
        self.camera = -1
        self.target = scene.center.copy() if scene else np.zeros(3)
        self.distance = self.radius * 2.3
        self.R = (
            look(np.array([-1.0, 1.0, -0.7]), self.up)
            if not scene
            else look(np.array([0.0, 0.0, 1.0]), self.up)
        )
        self.pixel_aspect = 1.0
        self.offset = np.zeros(2)
        if scene and scene.initial_view:
            self.restore(scene.initial_view)
            self.camera = -1
        elif scene is not None and scene.cameras:
            self.goto(scene.home)
        elif scene and scene.suggested:
            self.R, self.distance = scene.suggested
            self.R = self.R.copy()
        elif scene:
            self.frame()
        if scene and not scene.cameras and not getattr(scene, "edits", None):
            # A loose PLY or splat has no gravity metadata. Use the orientation
            # we actually opened, including a remembered export viewpoint.
            self.up = unit(-self.R[1])

    @property
    def C(self):
        """Recover the eye position from the target and orbit radius."""
        return self.target - self.distance * self.R[2]

    def state(self):
        """Serialize the current orbit, field of view and calibrated lens offsets."""
        return dict(
            target=self.target.tolist(),
            rotation=self.R.tolist(),
            distance=float(self.distance),
            fovy=float(self.fovy),
            camera=int(self.camera),
            aspect=float(self.pixel_aspect),
            offset=self.offset.tolist(),
        )

    def restore(self, state):
        """Restore a previously validated view state."""
        self.target = np.array(state["target"], float)
        self.R = np.array(state["rotation"], float)
        self.distance = float(state["distance"])
        self.fovy = float(state["fovy"])
        self.camera = int(state.get("camera", -1))
        self.pixel_aspect = float(state.get("aspect", 1.0))
        self.offset = np.array(state.get("offset", [0, 0]), float)

    def lens(self, w, h):
        """Express the current field of view and off-center lens in target pixel units."""
        vertical_focal = h * 0.5 / math.tan(math.radians(self.fovy) * 0.5)
        return np.array([vertical_focal * self.pixel_aspect, vertical_focal]), np.array(
            [w * 0.5, h * 0.5]
        ) + self.offset * h

    def goto(self, i):
        """Recover a training camera exactly while choosing a useful depth for its orbit pivot."""
        if not self.scene or not self.scene.cameras:
            return
        cameras = self.scene.playback
        index = int(np.clip(i, 0, len(cameras) - 1))
        self.camera = index
        self.R = cameras.rotation[index].copy()
        fx, fy = cameras.focal[index]
        height, width = cameras.shape
        self.fovy = math.degrees(2 * math.atan(height * 0.5 / fy))
        self.pixel_aspect = fx / fy
        principal = cameras.principal
        if principal.ndim == 2:
            principal = principal[index]
        self.offset = (principal - [width * 0.5, height * 0.5]) / height
        center = cameras.centers[index]
        centers = self.scene.cloud.centers
        stride = max(1, len(centers) // 40000)
        camera_points = (centers[::stride] - center) @ self.R.T
        valid = (
            (camera_points[:, 2] > 0)
            & (np.abs(camera_points[:, 0]) < camera_points[:, 2] * 0.15)
            & (np.abs(camera_points[:, 1]) < camera_points[:, 2] * 0.15)
        )
        self.distance = (
            float(np.median(camera_points[valid, 2]))
            if valid.any()
            else max(self.radius * 0.2, (self.scene.center - center) @ self.R[2])
        )
        self.distance = max(self.distance, self.radius * 1e-5)
        self.target = center + self.R[2] * self.distance

    def frame(self, aspect=1.0):
        """Fit the robust scene bounds inside the viewport."""
        if not self.scene:
            return
        self.camera = -1
        self.fovy = 53.0
        self.offset[:] = 0
        self.pixel_aspect = 1.0
        self.target = self.scene.center.copy()
        self.distance = self.radius * 2.35 / max(0.1, min(aspect, 1.0))

    def orbit(self, dx, dy):
        """Turn around the pivot, preserving the lens, radius and any intentional roll."""
        if not dx and not dy:
            return
        self.camera = -1
        if not self.keep_upright:
            # Original free orbit, including the ability to pass over a pole.
            self.R = rot([1.0, 0.0, 0.0], -dy) @ rot([0.0, 1.0, 0.0], dx) @ self.R
            return

        # Yaw around one scene axis, never around the last tilted camera.
        # Pitch around the horizon. At an exact top/bottom view use the
        # existing screen right as the heading for the first step away.
        forward = self.R[2]
        horizontal = np.cross(forward, self.up)
        elevation = math.atan2(forward @ self.up, np.linalg.norm(horizontal))
        pitch = max(-self.PITCH_LIMIT, min(self.PITCH_LIMIT, elevation + dy)) - elevation
        right = unit(horizontal, self.R[0])
        # R maps world to camera, so world rotations act on its right with
        # inverse angles. Moving the whole basis keeps the first drag smooth
        # when starting at a calibrated photo or a deliberately rolled view.
        self.R = self.R @ rot(right, -pitch) @ rot(self.up, -dx)

    def level_horizon(self):
        """Clear roll in place. At a pole every heading is equally level."""
        forward = self.R[2]
        horizontal = np.cross(forward, self.up)
        if np.linalg.norm(horizontal) < 1e-10:
            return
        right = unit(horizontal)
        self.R = np.array([right, np.cross(forward, right), forward])
        self.camera = -1

    def opposite(self):
        """Move to the antipode even when the camera looks up or down."""
        self.camera = -1
        right, down, forward = self.R
        self.R = np.array([-right, down, -forward])

    def roll(self, radians):
        self.camera = -1
        self.R = rot([0.0, 0.0, 1.0], radians) @ self.R

    def pan(self, dx, dy, height):
        self.camera = -1
        k = self.distance * 2 * math.tan(math.radians(self.fovy) * 0.5) / max(height, 1)
        self.target -= k * (dx * self.R[0] / self.pixel_aspect + dy * self.R[1])

    def dolly(self, steps):
        self.camera = -1
        self.distance = float(
            np.clip(
                self.distance * math.exp(-0.15 * float(np.clip(steps, -50, 50))),
                self.radius * 0.0001,
                self.radius * 1000.0,
            )
        )

    def axis(self, axis, sign=1):
        self.camera = -1
        self.R = look(
            -np.eye(3)[axis] * sign,
            np.array([0.0, 0.0, 1.0]) if axis != 2 else np.array([0.0, 1.0, 0.0]),
        )

    def focus(self, x, y, width, height):
        """Choose a stable pivot from nearby visible point centers without translating the camera."""
        if not self.scene:
            return False
        focal, principal = self.lens(width, height)
        ray = (np.array([x, y]) - principal) / focal
        data = self.scene.geometry
        camera_points = (data[:, :3] - self.C.astype("f")) @ self.R.T.astype("f")
        scaled_distance_squared = (
            (camera_points[:, 0] - ray[0] * camera_points[:, 2]) * focal[0]
        ) ** 2 + ((camera_points[:, 1] - ray[1] * camera_points[:, 2]) * focal[1]) ** 2
        mask = (
            (camera_points[:, 2] > 1e-5 * self.radius)
            & (data[:, 3] > 0.08)
            & (scaled_distance_squared < (10.0 * camera_points[:, 2]) ** 2)
        )
        if getattr(self.scene, "edits", None):
            mask &= self.scene.edits.visible
        if not mask.any():
            return False
        # A near-side quantile ignores isolated front specks without picking a far wall.
        depth = np.percentile(camera_points[mask, 2], 35)
        if not np.isfinite(depth):
            return False
        self.camera = -1
        self.target = self.C + depth * (self.R[2] + self.R[0] * ray[0] + self.R[1] * ray[1])
        self.distance = float(depth)
        return True


def selection(
    scene, bounds, minimum, surface_limit=0.0, exclude_estimated=False, selected_only=False
):
    """A single shared rule for the live view and crop exports. Values are scene units."""
    edits = getattr(scene, "edits", None)
    if (
        bounds is None
        and not minimum
        and not surface_limit
        and not (exclude_estimated and scene.estimated)
        and not selected_only
        and (edits is None or edits.visible_count == scene.cloud.count)
    ):
        return None
    mask = scene.geometry[:, 3] >= minimum
    if edits:
        mask &= edits.visible
    if selected_only:
        if edits is None or not edits.selected_count:
            raise ValueError("Select splats in Edit before exporting a selection.")
        mask &= edits.selected
    if exclude_estimated and scene.estimated:
        if edits:
            mask &= (edits.state.flags & ESTIMATED) == 0
        else:
            mask[-scene.estimated :] = False
    if surface_limit:
        if not scene.scored:
            raise ValueError("Surface analysis is not ready.")
        mask &= scene.geometry[:, 11] <= np.float32(surface_limit)
    if bounds is not None:
        for axis in range(3):
            mask &= (scene.geometry[:, axis] >= bounds[0, axis]) & (
                scene.geometry[:, axis] <= bounds[1, axis]
            )
    return np.flatnonzero(mask)
