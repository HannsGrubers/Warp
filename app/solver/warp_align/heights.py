"""Measurement encoder. No global camera orientations or 3D points are used."""

import numpy as np


def norm(x):
    """Compute the length along the last dimension."""
    return np.sqrt(np.sum(x * x, axis=-1))


def unit(x):
    """Normalize rays or plane normals while handling zero length."""
    return x / np.maximum(norm(x)[..., None], 1e-20)


def bearings(uv, f, principal=(960.0, 540.0)):
    """Unproject pixel coordinates to unit camera rays using a focal length per view."""
    normalized_pixels = (uv - np.asarray(principal)) / np.asarray(f).reshape(-1, 1, 1)
    return unit(
        np.concatenate((normalized_pixels, np.ones((*normalized_pixels.shape[:2], 1))), axis=2)
    )


def random_measurements(uv, visible, f, triples):
    """Signed sine of altitude above the AB plane, and signed spherical area.
    Only jointly observed triples are meaningful. Missing observations are NaN.
    """
    rays = bearings(uv, f)
    heights = np.empty((len(rays), len(triples)), float)
    area = np.empty_like(heights)

    def dot(a, b):
        return np.einsum("ijk,ijk->ij", a, b)

    for start in range(0, len(triples), 4096):
        batch = slice(start, start + 4096)
        i, j, k = triples[batch].T
        first_ray, second_ray, probe_ray = rays[:, i], rays[:, j], rays[:, k]
        plane_normal = np.cross(first_ray, second_ray)
        triple_product = dot(plane_normal, probe_ray)
        span = norm(plane_normal)
        usable = visible[:, i] & visible[:, j] & visible[:, k] & (span > 1.0e-10)
        heights[:, batch] = np.where(usable, triple_product / np.maximum(span, 1.0e-10), np.nan)
        area[:, batch] = np.where(
            usable,
            2
            * np.arctan2(
                triple_product,
                1
                + dot(first_ray, second_ray)
                + dot(second_ray, probe_ray)
                + dot(probe_ray, first_ray),
            ),
            np.nan,
        )
    return heights, area


def height_packet(uv, visible, f, principal=(960.0, 540.0)):
    """For each image independently, use 3 local landmark pairs as angular axes.
    Each entry in the packet is a signed sine. Anchor IDs are not required by
    the decoder. No pixel coordinates or directions leave the encoder.
    """
    rays = bearings(uv, f, principal)
    packet = np.full_like(rays, np.nan)
    for view_rays, mask, heights in zip(rays, visible, packet):
        points = view_rays[mask]
        if len(points) < 6:
            continue
        # Broad anchors condition the encoding. They can differ in every image.
        first = points[np.argmin(points @ unit(points.mean(0)))]
        second = points[np.argmin(points @ first)]
        third = points[np.argmax(np.abs(points @ np.cross(first, second)))]
        # Each plane passes through the camera and a pair of spread-out rays.
        normals = unit(np.cross([second, third, first], [third, first, second]))
        # Nearly dependent normals cannot serve as three independent angular axes.
        if abs(np.linalg.det(normals)) < 1e-10:
            continue
        heights[mask] = points @ normals.T
    return packet
