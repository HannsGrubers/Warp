"""Local geometric evidence for Clear view. No scene coordinates, names, camera indices or colors.

Return two independent fields per Gaussian. A compact, supported splat may
guide the surface estimate. An outlier can only be a candidate, and only a
separate depth test in the renderer can reduce its contribution.
"""

import numpy as np


def smooth(lo, hi, x):
    """Smoothly interpolate a confidence from zero to one over a bounded interval."""
    z = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return z * z * (3.0 - 2.0 * z)


def thin_axis(q, logs):
    """Rotate the local axis of smallest scale into world coordinates."""
    # Unit vector for the most compressed local axis. Quaternion is wxyz.
    ax = np.eye(3, dtype="f4")[np.argmin(logs, axis=1)]
    u = q[:, 1:]
    t = 2.0 * np.cross(u, ax)
    return ax + q[:, :1] * t + np.cross(u, t)


def evidence(cloud):
    """Return (guide strength, foreground risk) per splat for the two-pass viewer.

    Evidence depends on the cloud alone. The renderer makes a separate
    per-pixel depth decision, so assigning risk here never deletes geometry.
    """
    from scipy.spatial import cKDTree

    count = cloud.count
    result = np.zeros((count, 2), "f4")
    if count < 24:
        return result
    centers = cloud.centers
    log_scales = np.clip(cloud.log_scales, -30.0, 30.0)
    sorted_scales = np.sort(log_scales, axis=1)
    # Geometric mean disk size with a limit on how far a needle can shrink.
    footprint = np.exp(
        np.maximum(0.5 * (sorted_scales[:, 1] + sorted_scales[:, 2]), sorted_scales[:, 2] - 1.5)
    )
    thickness = np.exp(sorted_scales[:, 0])
    opacity = 1.0 / (1.0 + np.exp(-np.clip(cloud.logits, -50.0, 50.0)))
    substantial = opacity > 0.12
    typical_radius = float(
        np.median(
            footprint[substantial] if np.count_nonzero(substantial) > count * 0.1 else footprint
        )
    )
    normals = thin_axis(cloud.rotations, log_scales)
    # Use blocks to bound peak temporary memory. Distances use scene units.
    tree = cKDTree(centers, leafsize=24)
    chunk = 65536
    spacing = np.empty(count, "f4")
    nearest_distance = np.empty(count, "f4")
    # Above two million points, trade a second query for a smaller temporary allocation.
    neighbors = np.empty((count, 8), "i4") if count <= 2000000 else None
    workers = 5
    for start in range(0, count, chunk):
        rows = slice(start, min(count, start + chunk))
        distances, indices = tree.query(centers[rows], k=9, workers=workers)
        spacing[rows] = distances[:, 8]
        nearest_distance[rows] = distances[:, 1]
        if neighbors is not None:
            neighbors[rows] = indices[:, 1:]
    step = max(np.median(spacing), typical_radius * 0.1)
    for start in range(0, count, chunk):
        rows = slice(start, min(count, start + chunk))
        indices = (
            neighbors[rows]
            if neighbors is not None
            else tree.query(centers[rows], k=9, workers=workers)[1][:, 1:]
        )
        peer = np.median(footprint[indices], axis=1)
        local = np.maximum(np.median(spacing[indices], axis=1), step * 0.1)
        radius = footprint[rows]
        wide = smooth(2.4, 7.0, radius / (peer + typical_radius * 0.04))
        sparse = smooth(1.5, 3.4, spacing[rows] / local)
        remote = smooth(3.0, 13.0, spacing[rows] / step)
        giant = smooth(6.0, 24.0, radius / typical_radius)
        # A coherent sheet or thin strip can be a real surface even when
        # well in front of a more detailed wall. Protect its members.
        axis = normals[rows]
        normal_offset = np.abs(
            np.einsum("nij,nj->ni", centers[indices] - centers[rows, None], axis)
        )
        normal_agreement = np.abs(np.einsum("nij,nj->ni", normals[indices], axis))
        # Wide sheets require mutual normal agreement within local thickness.
        # Two thin, parallel but separated layers must not validate each other.
        thickness_band = 2.5 * np.hypot(thickness[rows, None], thickness[indices])
        plane_width = np.clip(
            thickness_band, 0.03 * spacing[rows, None], 0.20 * spacing[rows, None]
        )
        planar = (normal_offset <= plane_width) & (normal_agreement > 0.90)
        similar = (footprint[indices] > 0.25 * radius[:, None]) & (
            footprint[indices] < 4.0 * radius[:, None]
        )
        connected = smooth(1.0, 4.0, np.sum(planar & similar, axis=1).astype("f4"))
        solid = smooth(0.64, 0.9, opacity[rows])
        isolated = smooth(1.2, 2.7, nearest_distance[rows] / local)
        # An isolated speck can be smaller than its nearest surface. Avoid
        # tagging small but locally packed detail or connected thin strands.
        speck = (
            smooth(2.0, 4.0, nearest_distance[rows] / np.maximum(radius, 0.6 * typical_radius))
            * smooth(1.4, 3.0, nearest_distance[rows] / step)
            * smooth(0.85, 1.5, spacing[rows] / local)
        )
        large = np.maximum(wide * np.maximum(remote, giant), giant * remote)
        risk = np.maximum.reduce(
            [large, isolated, speck, sparse * smooth(1.5, 4.0, radius / typical_radius)]
        )
        risk *= (1.0 - connected) * (1.0 - solid)
        # Small coherent material can guide even at large projection scales.
        guide = (1.0 - smooth(0.05, 0.55, risk)) * (1.0 - smooth(2.5, 8.0, radius / typical_radius))
        guide = np.maximum(guide, connected * (1.0 - smooth(6.0, 16.0, radius / typical_radius)))
        # Sparse smooth walls can be represented by broad, opaque layers.
        # Density and local organization, not width, establish surface support.
        stable = (1.0 - smooth(0.16, 0.56, risk)) * (1.0 - smooth(7.0, 20.0, spacing[rows] / step))
        guide = np.maximum(guide, stable)
        guide = np.maximum(guide, solid * (1.0 - smooth(7.0, 26.0, spacing[rows] / step)))
        result[rows, 0] = guide
        result[rows, 1] = risk
    return result
