"""Local, non-executable Gaussian cloud interchange for Warp.

Spatial axes are always preserved. Rotations store w,x,y,z and SH coefficients
use [vertex, basis, RGB]. PLY f_rest indices group by color, then by basis.
A .splat carries only the DC color, linear scales, and 8-bit RGBA and rotation.
"""

from __future__ import annotations

import hashlib
import os
import stat
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

__all__ = ["Cloud", "CloudError", "read_cloud", "export_cloud", "is_complete_ply"]

_C0 = 0.28209479177387814
_MAX_VERTICES = 8_000_000  # ~1.9 GB of decoded float32 fields
_MAX_HEADER = 256 * 1024
_MAX_LINE = 16 * 1024
_MAX_FIELDS = 256
_BLOCK = 32768
_PLY_TYPES = {
    "char": "i1",
    "int8": "i1",
    "uchar": "u1",
    "uint8": "u1",
    "short": "<i2",
    "int16": "<i2",
    "ushort": "<u2",
    "uint16": "<u2",
    "int": "<i4",
    "int32": "<i4",
    "uint": "<u4",
    "uint32": "<u4",
    "float": "<f4",
    "float32": "<f4",
    "double": "<f8",
    "float64": "<f8",
}
_SPLAT = np.dtype(
    [("position", "<f4", (3,)), ("size", "<f4", (3,)), ("color", "u1", (4,)), ("quat", "u1", (4,))]
)
_XYZ = ("x", "y", "z")
_DC = ("f_dc_0", "f_dc_1", "f_dc_2")
_SCALE = ("scale_0", "scale_1", "scale_2")
_ROT = ("rot_0", "rot_1", "rot_2", "rot_3")
_COLORS = (
    ("red", "green", "blue"),
    ("r", "g", "b"),
    ("diffuse_red", "diffuse_green", "diffuse_blue"),
)


class CloudError(ValueError):
    """The selected file or requested export cannot represent a valid cloud."""


@dataclass
class Cloud:
    """CPU representation with log scales, opacity logits, scalar-first quaternions and 16 RGB SH rows."""

    centers: np.ndarray
    log_scales: np.ndarray
    rotations: np.ndarray
    logits: np.ndarray
    sh: np.ndarray
    degree: int
    path: Path
    # Exact-copy export requires the original bytes AND the unchanged decoded arrays.
    _original: tuple[Path, int, bytes, bytes] | None = field(default=None, init=False, repr=False)

    @property
    def count(self) -> int:
        return len(self.centers)


@dataclass(frozen=True)
class _Ply:
    """Validated scalar layout of a binary or ASCII vertex table."""

    count: int
    dtype: np.dtype
    ascii: bool
    degree: int
    colors: tuple[str, ...] | None
    alpha: str | None


def _count(n):
    """Apply the count bound before allocating vertex buffers."""
    if n < 1:
        raise CloudError("This file contains no points or splats.")
    if n > _MAX_VERTICES:
        raise CloudError(f"Too many points ({n:,}). Export a crop with at most {_MAX_VERTICES:,}.")
    return n


def _header(stream, digest=None):
    """Parse a bounded scalar schema without trusting property strings as dtypes."""
    mode = element = count = None
    fields = {}
    elements = set()
    used = 0
    while True:
        line = stream.readline(_MAX_LINE + 1)
        used += len(line)
        if not line or used > _MAX_HEADER or len(line) > _MAX_LINE or not line.endswith(b"\n"):
            raise CloudError("The PLY header is missing, incomplete or too large.")
        if digest is not None:
            digest.update(line)
        if used == len(line):
            if line.strip() != b"ply":
                raise CloudError(
                    "Expected a PLY file. Unpack compressed files before opening them."
                )
            continue
        tokens = line.split()
        if not tokens or tokens[0] in (b"comment", b"obj_info"):
            continue
        try:
            parts = [token.decode("ascii").lower() for token in tokens]
        except UnicodeDecodeError as exc:
            raise CloudError("Invalid PLY header. Property names must be ASCII.") from exc
        key = parts[0]
        if key == "format" and mode is None and len(parts) == 3:
            if parts[1] not in ("ascii", "binary_little_endian") or parts[2] != "1.0":
                raise CloudError("Use a little-endian binary or ASCII PLY 1.0 file.")
            mode = parts[1]
        elif key == "element" and mode and len(parts) == 3:
            element = parts[1]
            # Some exporters reserve 20 places in the ASCII header for a zero-padded count.
            if (
                element in elements
                or not parts[2].isdecimal()
                or len(parts[2]) > 20
                or len(parts[2].lstrip("0")) > 16
            ):
                raise CloudError("Invalid or duplicate PLY element count.")
            elements.add(element)
            n = int(parts[2])
            if element == "vertex":
                count = _count(n)
            elif element in ("chunk", "sh", "codebook"):
                raise CloudError("Compressed PLY detected. Export uncompressed 3DGS PLY instead.")
            elif n:
                raise CloudError(
                    "This PLY contains a mesh or other non-vertex data. Export a point cloud or 3DGS PLY."
                )
        elif key == "property" and element:
            if element != "vertex":  # Empty face and other zero-length elements
                continue
            if len(parts) != 3 or parts[1] not in _PLY_TYPES:
                raise CloudError(
                    "Unsupported vertex property. Only scalar PLY fields are supported."
                )
            name = parts[2]
            if name.startswith("packed_"):
                raise CloudError(
                    "Packed PLY data is unsupported. Export uncompressed 3DGS PLY instead."
                )
            if (
                name in fields
                or len(fields) >= _MAX_FIELDS
                or len(name) > 128
                or not name.isprintable()
            ):
                raise CloudError("Invalid, duplicate or excessive PLY properties.")
            fields[name] = _PLY_TYPES[parts[1]]
        elif parts == ["end_header"]:
            break
        else:
            raise CloudError("Unexpected PLY header entry. Export an uncompressed PLY 1.0 file.")
    if not mode or not count or not all(k in fields for k in _XYZ):
        raise CloudError("Expected a PLY vertex table with x, y and z coordinates.")
    dtype = np.dtype(list(fields.items()))
    degree = 0
    colors = alpha = None
    if any(k.startswith(("f_dc_", "f_rest_", "rot_", "scale_")) for k in fields):
        required = (*_DC, "opacity", *_SCALE, *_ROT)
        missing = [key for key in required if key not in fields]
        if missing:
            raise CloudError("Incomplete Gaussian PLY. Missing " + ", ".join(missing) + ".")
        if any(k.startswith(("f_dc_", "rot_", "scale_")) and k not in required for k in fields):
            raise CloudError(
                "Unsupported Gaussian dimensions. Export three scales, a quaternion and RGB coefficients."
            )
        rest = {k for k in fields if k.startswith("f_rest_")}
        if len(rest) not in (0, 9, 24, 45) or rest != {f"f_rest_{i}" for i in range(len(rest))}:
            raise CloudError(
                "Incomplete or unsupported spherical harmonics. Expected SH degree 0 through 3."
            )
        degree = (0, 9, 24, 45).index(len(rest))
    else:
        colors = next((group for group in _COLORS if all(k in fields for k in group)), None)
        if colors is None:
            raise CloudError(
                "Expected 3DGS parameters or an XYZ point cloud with red, green and blue fields."
            )
        if len({fields[k] for k in colors}) != 1:
            raise CloudError("Use the same PLY data type for red, green and blue.")
        alpha = next((k for k in ("alpha", "a") if k in fields), None)
    return _Ply(count, dtype, mode == "ascii", degree, colors, alpha)


def _regular(path):
    """Check that the resolved source is a regular file before streaming it."""
    if not stat.S_ISREG(path.stat().st_mode):
        raise CloudError("Select a regular cloud file.")


def is_complete_ply(path) -> bool:
    """Check fixed-size binary PLY layout only. ASCII cannot be verified by length."""
    try:
        path = Path(path)
        _regular(path)
        with path.open("rb") as stream:
            layout = _header(stream)
            return (
                not layout.ascii
                and os.fstat(stream.fileno()).st_size
                == stream.tell() + layout.count * layout.dtype.itemsize
            )
    except (OSError, TypeError, ValueError, OverflowError):
        return False


def _path(path):
    """Resolve the parent and preserve the final path component for overwrite checks."""
    p = Path(path).expanduser()
    if p.suffix.lower() not in (".ply", ".splat"):
        raise CloudError("Choose a .ply or standard 32-byte .splat file.")
    if os.name == "nt" and (p.is_reserved() or ":" in p.name):
        raise CloudError("Choose a standard Windows file name.")
    # Resolve the parent only. A destination symlink is never an instruction to overwrite its target.
    return p.parent.resolve() / p.name


def _allocate(n, degree, path):
    """Allocate the common in-memory layout. Unused high-order SH bands start at zero."""
    return Cloud(
        np.empty((n, 3), np.float32),
        np.empty((n, 3), np.float32),
        np.empty((n, 4), np.float32),
        np.empty(n, np.float32),
        np.zeros((n, 16, 3), np.float32),
        degree,
        path,
    )


def _signature(cloud):
    """Fingerprint the arrays to decide whether exact-copy export is still valid."""
    digest = hashlib.sha256()
    digest.update(bytes([int(cloud.degree)]))
    for a in (cloud.centers, cloud.log_scales, cloud.rotations, cloud.logits, cloud.sh):
        digest.update(memoryview(np.ascontiguousarray(a)).cast("B"))
    return digest.digest()


def _unit(q):
    """Normalize quaternion rows and reject rotations whose norm cannot be used."""
    v = np.asarray(q, dtype=np.float64)
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    if (norms == 0).any() or not np.isfinite(norms).all():
        raise CloudError("A splat has an invalid or zero-length quaternion.")
    return (v / norms).astype(np.float32)


def _logit(alpha):
    """Invert compact opacity quantization while keeping exact byte endpoints representable."""
    # Keep even 0 and 255 finite and recover the exact byte on quantization.
    a = np.clip(alpha, 1e-6, 1 - 1e-6)
    return np.log(a) - np.log1p(-a)


def _validate(cloud):
    """Validate all per-point arrays before accepting a decoded cloud or writing an export."""
    n = _count(cloud.count)
    if not isinstance(cloud.degree, (int, np.integer)) or not 0 <= cloud.degree <= 3:
        raise CloudError("Choose a spherical harmonic degree from 0 through 3.")
    for name, shape in (
        ("centers", (n, 3)),
        ("log_scales", (n, 3)),
        ("rotations", (n, 4)),
        ("logits", (n,)),
        ("sh", (n, 16, 3)),
    ):
        a = getattr(cloud, name)
        if not isinstance(a, np.ndarray) or a.shape != shape or a.dtype.kind != "f":
            raise CloudError(
                f"Invalid {name} array. Expected floating-point data of shape {shape}."
            )
        for start in range(0, n, _BLOCK):
            block = a[start : start + _BLOCK]
            if not np.isfinite(block).all() or (
                a.itemsize > 4 and (np.abs(block) > np.finfo("f4").max).any()
            ):
                raise CloudError(
                    f"Invalid numeric values in {name}. Check for damaged or compressed data."
                )


def _blocks(stream, n, dtype, digest, ascii_mode=False):
    """Read scalar fields in bounded chunks and update the digest over the original bytes."""
    step = min(_BLOCK, 65536 // len(dtype.names)) if ascii_mode else _BLOCK
    for start in range(0, n, step):
        size = min(n - start, step)
        if ascii_mode:
            lines = []
            for _ in range(size):
                line = stream.readline(_MAX_LINE + 1)
                digest.update(line)
                values = line.split()
                if len(line) > _MAX_LINE or len(values) != len(dtype.names):
                    raise CloudError(
                        f"Incomplete or malformed ASCII PLY at vertex {start + len(lines) + 1:,}."
                    )
                lines.append(values)
            try:
                numbers = np.array(lines, dtype=np.float64)
            except (OverflowError, ValueError) as exc:
                raise CloudError("Invalid number in the ASCII PLY.") from exc
            if not np.isfinite(numbers).all():
                raise CloudError("Invalid non-finite ASCII PLY value.")
            block = np.empty(size, dtype=dtype)
            for j, k in enumerate(dtype.names):
                v, dt = numbers[:, j], dtype[k]
                if dt.kind in "iu":
                    bounds = np.iinfo(dt)
                    if v.min() < bounds.min or v.max() > bounds.max or (v != np.trunc(v)).any():
                        raise CloudError(f"Invalid integer in PLY property {k}.")
                block[k] = v
        else:
            raw = stream.read(size * dtype.itemsize)
            if len(raw) != size * dtype.itemsize:
                raise CloudError("The file is incomplete. Wait for the export to finish.")
            digest.update(raw)
            block = np.frombuffer(raw, dtype=dtype)
        yield slice(start, start + size), block
    trailing = stream.read(_MAX_LINE + 1)
    if trailing and (not ascii_mode or len(trailing) > _MAX_LINE or trailing.strip()):
        raise CloudError("Unexpected extra data after the last vertex.")
    digest.update(trailing)


def _point_channels(a, dtype):
    """Scale point colors or alpha to unit range using the source type and values."""
    high = float(a.max())
    if not np.isfinite(a).all() or a.min() < 0:
        raise CloudError("Point colors and alpha must be nonnegative finite values.")
    divisor = 65535 if dtype.kind == "u" and dtype.itemsize == 2 else 255
    if dtype.kind == "f" and high <= 1:
        divisor = 1
    if high > divisor:
        raise CloudError("Use point colors in the 0–1 or 0–255 range, or uint16 colors.")
    a /= divisor


def _finish_points(cloud, layout):
    """Estimate a display scale for plain points with no Gaussian footprint."""
    # A point PLY contains no footprint. Estimate a display radius from the middle
    # 96% of the extent, assuming a roughly uniformly sampled surface.
    rgb = cloud.sh[:, 0, :]
    _point_channels(rgb, layout.dtype[layout.colors[0]])
    rgb -= 0.5
    rgb /= _C0
    if layout.alpha:
        _point_channels(cloud.logits, layout.dtype[layout.alpha])
        cloud.logits[:] = _logit(cloud.logits)
    else:
        cloud.logits.fill(float(_logit(0.99)))
    cloud.rotations.fill(0)
    cloud.rotations[:, 0] = 1
    subset = cloud.centers[:: max(1, cloud.count // 65536)]
    extent = np.percentile(subset, [2, 98], axis=0)
    width = np.linalg.norm(extent[1] - extent[0])
    radius = 0.45 * width / np.sqrt(cloud.count) if width > 0 else 0.001
    cloud.log_scales.fill(np.log(radius))


def _read_ply(stream, path, digest, length):
    """Decode a validated vertex table into Gaussian rows, including optional SH bands."""
    layout = _header(stream, digest)
    n, dtype = layout.count, layout.dtype
    remaining = length - stream.tell()
    minimum = n * (2 * len(dtype.names) - 1) if layout.ascii else n * dtype.itemsize
    if remaining < minimum:
        raise CloudError("The PLY is incomplete. Wait for the export to finish.")
    if not layout.ascii and remaining != minimum:
        raise CloudError("PLY size does not match the declared vertices. Check the file format.")
    cloud = _allocate(n, layout.degree, path)
    rest = (layout.degree + 1) ** 2 - 1
    for sl, a in _blocks(stream, n, dtype, digest, layout.ascii):
        for j, k in enumerate(_XYZ):
            cloud.centers[sl, j] = a[k]
        if layout.colors:
            for j, k in enumerate(layout.colors):
                cloud.sh[sl, 0, j] = a[k]
            if layout.alpha:
                cloud.logits[sl] = a[layout.alpha]
            continue
        cloud.logits[sl] = a["opacity"]
        for j, k in enumerate(_SCALE):
            cloud.log_scales[sl, j] = a[k]
        cloud.rotations[sl] = _unit(np.column_stack([a[k] for k in _ROT]))
        for c, k in enumerate(_DC):
            cloud.sh[sl, 0, c] = a[k]
            for i in range(rest):
                cloud.sh[sl, 1 + i, c] = a[f"f_rest_{c * rest + i}"]
    if layout.colors:
        if not np.isfinite(cloud.centers).all():
            raise CloudError("Invalid coordinates in the point cloud.")
        _finish_points(cloud, layout)
    return cloud


def _read_splat(stream, path, digest, length):
    """Convert 32-byte rows to log scales, logits, normalized rotations and constant color."""
    if length % _SPLAT.itemsize:
        raise CloudError(
            "A standard .splat must contain whole 32-byte records. Check for compression or an incomplete export."
        )
    n = _count(length // _SPLAT.itemsize)
    cloud = _allocate(n, 0, path)
    for sl, a in _blocks(stream, n, _SPLAT, digest):
        if not np.isfinite(a["size"]).all() or (a["size"] <= 0).any():
            raise CloudError(
                "Expected positive finite .splat sizes. Check for compressed or damaged data."
            )
        cloud.centers[sl] = a["position"]
        cloud.log_scales[sl] = np.log(a["size"])
        cloud.rotations[sl] = _unit(a["quat"].astype(np.float32) - 128)
        rgba = a["color"].astype(np.float32) / 255
        cloud.sh[sl, 0] = (rgba[:, :3] - 0.5) / _C0
        cloud.logits[sl] = _logit(rgba[:, 3])
    return cloud


def read_cloud(path) -> Cloud:
    """Read a 3DGS PLY, an XYZ/RGB PLY, or ordinary 32-byte .splat records."""
    path = _path(path)
    _regular(path)
    digest = hashlib.sha256()
    with path.open("rb") as stream, np.errstate(over="ignore", invalid="ignore"):
        before = os.fstat(stream.fileno())
        read = _read_ply if path.suffix.lower() == ".ply" else _read_splat
        try:
            cloud = read(stream, path, digest, before.st_size)
        except MemoryError as exc:
            raise CloudError("Insufficient memory for this cloud. Try a smaller export.") from exc
        after = os.fstat(stream.fileno())
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise CloudError("The file changed while opening. Wait for its export to finish.")
    _validate(cloud)
    cloud._original = (path, before.st_size, digest.digest(), _signature(cloud))
    return cloud


def _copy_original(cloud, stream):
    """Copy unchanged source bytes when the on-disk and decoded fingerprints both agree."""
    src, length, raw_hash, array_hash = cloud._original
    if src != cloud.path or _signature(cloud) != array_hash:
        return False
    try:
        _regular(src)
        source = src.open("rb")
    except (OSError, CloudError):
        return False
    digest = hashlib.sha256()
    with source:
        if os.fstat(source.fileno()).st_size != length:
            return False
        remaining = length
        while remaining:
            chunk = source.read(min(remaining, 1024 * 1024))
            if not chunk:
                break
            digest.update(chunk)
            stream.write(chunk)
            remaining -= len(chunk)
    if not remaining and digest.digest() == raw_hash:
        return True
    # A different model may have replaced the path after loading.
    stream.seek(0)
    stream.truncate()
    return False


def _write(stream, cloud, indices, ply):
    """Serialize only selected points, preserving degree for PLY and quantizing compact records."""
    count = cloud.count if indices is None else len(indices)
    rest = (int(cloud.degree) + 1) ** 2 - 1
    if ply:
        keys = (*_XYZ, *_DC, *(f"f_rest_{i}" for i in range(rest * 3)), "opacity", *_SCALE, *_ROT)
        dtype = np.dtype([(k, "<f4") for k in keys])
        header = [
            "ply",
            "format binary_little_endian 1.0",
            "comment Warp",
            f"comment SH degree: {cloud.degree}",
            f"element vertex {count}",
        ]
        header.extend("property float " + k for k in keys)
        stream.write(("\n".join(header) + "\nend_header\n").encode("ascii"))
    for start in range(0, count, _BLOCK):
        sl = slice(start, min(start + _BLOCK, count))
        ix = sl if indices is None else indices[sl]
        q = _unit(cloud.rotations[ix])
        if ply:
            records = np.empty(len(q), dtype=dtype)
            for j, k in enumerate(_XYZ):
                records[k] = cloud.centers[ix, j]
            for j, k in enumerate(_SCALE):
                records[k] = cloud.log_scales[ix, j]
            for j, k in enumerate(_ROT):
                records[k] = q[:, j]
            records["opacity"] = cloud.logits[ix]
            for c, k in enumerate(_DC):
                records[k] = cloud.sh[ix, 0, c]
                for i in range(rest):
                    records[f"f_rest_{c * rest + i}"] = cloud.sh[ix, 1 + i, c]
        else:
            records = np.empty(len(q), dtype=_SPLAT)
            records["position"] = cloud.centers[ix]
            with np.errstate(over="ignore", under="ignore"):
                records["size"] = np.exp(cloud.log_scales[ix])
            if not np.isfinite(records["size"]).all() or (records["size"] <= 0).any():
                raise CloudError(
                    "These scales cannot be represented in a .splat. Save as PLY instead."
                )
            rgb = np.clip(0.5 + _C0 * cloud.sh[ix, 0, :], 0.0, 1.0)
            alpha = 1.0 / (1.0 + np.exp(-np.clip(cloud.logits[ix], -80, 80)))
            records["color"][:, :3] = np.rint(255 * rgb).astype("u1")
            records["color"][:, 3] = np.rint(255 * alpha).astype("u1")
            records["quat"] = np.clip(np.rint(q * 128 + 128), 0, 255).astype("u1")
        stream.write(memoryview(records).cast("B"))


def _publish(temporary, destination):
    """Commit the finished file without replacing a concurrently created destination."""
    # rename() refuses replacement on Windows. POSIX rename() would overwrite,
    # so use a single exclusive hard-link operation there.
    if os.name == "nt":
        os.rename(temporary, destination)
    else:
        os.link(temporary, destination)


def export_cloud(cloud: Cloud, destination, indices=None) -> Path:
    """Publish without replacing a file. Optional crop indices are zero-based and ordered.

    An untouched, uncropped same-format cloud preserves the original bytes.
    Other PLY exports store canonical 3DGS fields with the same SH degree.
    """
    target = _path(destination)
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"{target.name} already exists. Choose a new file name.")
    if indices is not None:
        indices = np.asarray(indices)
        if indices.size == 0:
            raise CloudError("Select at least one splat to export.")
        if indices.ndim != 1 or indices.dtype.kind not in "iu":
            raise CloudError("Crop indices must be a one-dimensional list of integers.")
        _count(len(indices))
        if indices.min() < 0 or indices.max() >= cloud.count:
            raise CloudError("A crop index is outside the current cloud.")
        indices = indices.astype(np.intp, copy=True)
    _validate(cloud)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            "wb", prefix=".warp-", suffix=".part", dir=target.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            same = (
                indices is None
                and cloud._original is not None
                and target.suffix.lower() == cloud._original[0].suffix.lower()
            )
            if not (same and _copy_original(cloud, stream)):
                _write(stream, cloud, indices, target.suffix.lower() == ".ply")
            stream.flush()
            os.fsync(stream.fileno())
        _publish(temporary, target)
        if os.name == "nt":
            temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return target
