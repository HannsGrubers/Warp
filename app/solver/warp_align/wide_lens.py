"""Bounded pre-pose calibration for video with strong, consistent barrel distortion.

A severely bowed image can force the ordinary pinhole estimate to the bottom
of its search range. After that, the default focal can produce a path too
poor to initialize the late per-frame correction. Test a *shared* division
lens directly on original matches before attempting camera placement.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2 as cv
import numpy as np

from . import calibration, recovery, video_lens
from .division import Division
from .patches import frame_data
from .support import norm


def short_focal(report, shape):
    """Start with a wide lens only for a strong cluster of very short focal estimates."""
    side = max(shape)
    return (
        not report["accepted"]
        and report.get("candidate", side) <= 0.38 * side
        and report["pair_percentiles"][2] <= 0.42 * side
    )


def select(bank, use):
    """Keep entire track IDs and compact them for the native solver."""
    t, v, u = bank
    take = use[t]
    return (np.cumsum(use, dtype="i4") - 1)[t[take]], v[take], u[take]


@dataclass(frozen=True)
class Pair:
    """Correspondences for one pair, in original sensor coordinates divided by half-width."""

    a: int
    b: int
    x: np.ndarray
    y: np.ndarray


def _pair(rows, a, b, limit):
    ta, xa = rows[a]
    tb, xb = rows[b]
    ids, i, j = np.intersect1d(ta, tb, assume_unique=True, return_indices=True)
    keep = np.linspace(0, len(ids) - 1, min(len(ids), limit), dtype=int)
    return ids[keep], Pair(a, b, xa[i[keep]], xb[j[keep]])


def _sample(fit, count, center):
    """Spread calibration across time, ignoring pairs with little motion or edge support."""
    t, v, u = fit
    support, rows = frame_data(t, v, (u - center) / max(center), count)
    candidates = []
    for a, b in calibration.choose_pairs(support):
        if support[a, b] < 180:
            continue
        _, pair = _pair(rows, a, b, 600)
        if np.median(norm(pair.x - pair.y)) < 0.09:
            continue
        near, far = np.percentile(norm(np.vstack([pair.x, pair.y])), [15, 85])
        if far >= 0.68 and far - near >= 0.25:
            candidates.append(pair)
    n = len(candidates)
    if n < 12 or len({p.a for p in candidates}) < 6:
        raise ValueError("Too few overlapping pairs with motion across the image")
    return [candidates[i] for i in np.linspace(0, n - 1, min(36, n), dtype=int)]


def _lift(x, k):
    # [x, y, 1+k*r²] represents the straight ray without dividing by a small number.
    return np.c_[x, 1 + k * np.sum(x * x, axis=1)]


def _residual(fundamental, u, v, k, half):
    """Return the epipolar residual and its squared gradient in measured pixels.

    Ordinary straight-image distances change units when k changes. Include the
    derivative of the lifted third coordinate so the search cannot win by
    rescaling the image or hiding an edge behind a crop.
    """
    left, right = v @ fundamental, u @ fundamental.T
    dx = left[:, :2] + 2 * k * left[:, 2:] * u[:, :2]
    dy = right[:, :2] + 2 * k * right[:, 2:] * v[:, :2]
    return np.sum(left * u, axis=1) * half, np.sum(dx * dx + dy * dy, axis=1) + 1e-25


def _errors(matrix, pair, k, half):
    error, denom = _residual(matrix, _lift(pair.x, k), _lift(pair.y, k), k, half)
    return np.abs(error) / np.sqrt(denom)


def _matrix(pair, k, half):
    """Estimate a rank-two constraint per pair, with robust weights in raw pixels."""
    u, v = _lift(pair.x, k), _lift(pair.y, k)
    try:
        matrix, mask = cv.findFundamentalMat(
            u[:, :2] * half / u[:, 2:],
            v[:, :2] * half / v[:, 2:],
            cv.USAC_MAGSAC,
            2.5,
            0.999,
            600,
        )
        if matrix is None or matrix.shape != (3, 3) or mask is None or mask.sum() < 48:
            return None
        scale = np.array([half, half, 1.0])
        matrix = scale[:, None] * matrix * scale
        design = (v[:, :, None] * u[:, None, :]).reshape(-1, 9)
        for cutoff in (4.0, 2.0, 1.0):
            error, denom = _residual(matrix, u, v, k, half)
            weighted = design / np.sqrt(denom + (error / cutoff) ** 2)[:, None]
            _, vectors = np.linalg.eigh(weighted.T @ weighted)
            left, singular, right = np.linalg.svd(vectors[:, 0].reshape(3, 3))
            matrix = (left[:, :2] * singular[:2]) @ right[:2]
        return matrix if np.isfinite(matrix).all() else None
    except (cv.error, np.linalg.LinAlgError):
        return None


def _search(pairs, center, log):
    """One bounded coarse-to-fine search. All pairs carry equal weight, including failures."""
    half = max(center)
    radius = center / half
    limit = min(0.48, 0.75 / (radius @ radius))
    step = limit / 6

    def fit(k):
        matrices = [_matrix(pair, k, half) for pair in pairs]
        scores = []
        for pair, matrix in zip(pairs, matrices, strict=True):
            if matrix is None:
                scores.append(np.log1p(12.0**2))
                continue
            error = np.minimum(_errors(matrix, pair, k, half), 12.0)
            scores.append(np.mean(np.log1p(error**2)))
        return float(np.mean(scores)), matrices

    results = {}
    with ThreadPoolExecutor(6) as pool:
        trial = np.linspace(0, -limit, 7)
        for _ in range(3):
            keys = [round(float(k), 8) for k in trial if -limit <= k <= 0]
            keys = [k for k in keys if k not in results]
            results.update(zip(keys, pool.map(fit, keys), strict=True))
            best = min(results, key=lambda k: results[k][0])
            if abs(best) < 1e-8 or abs(best + limit) < 1e-8:
                break
            step /= 4
            trial = best + step * np.array([-3, -2, -1, 1, 2, 3])
    log.update(
        coefficients=[dict(k=k, cost=result[0]) for k, result in sorted(results.items())],
        division_k=best,
    )
    if abs(best) < 0.05 or abs(best) >= limit - 0.008:
        raise ValueError("No interior wide-angle lens estimate")
    return best, results[0.0][1], results[best][1]


def _validate(pairs, check, count, center, k, baseline, candidate, log):
    """Score a locked choice on the same reserved tracks before and after correction."""
    t, v, u = check
    half = max(center)
    _, rows = frame_data(t, v, (u - center) / half, count)
    scores = []
    ids = set()
    for pair, plain, wide in zip(pairs, baseline, candidate, strict=True):
        held, probe = _pair(rows, pair.a, pair.b, 300)
        if len(held) < 24 or plain is None or wide is None:
            continue
        a = _errors(plain, probe, 0.0, half)
        b = _errors(wide, probe, k, half)
        scores.append(np.percentile([a, b], [50, 85], axis=1))
        ids.update(held.tolist())
    if len(scores) < max(12, 0.8 * len(pairs)) or len(ids) < 200:
        raise ValueError("Too little separate evidence for the wide-angle lens")
    (plain50, wide50), (plain85, wide85) = np.median(scores, axis=0)
    win = float(np.mean([s[0, 1] < s[0, 0] for s in scores]))
    log["reserved_pairs"] = dict(
        attempted=len(pairs),
        compared=len(scores),
        tracks=len(ids),
        improved_fraction=win,
        before_p50=plain50,
        after_p50=wide50,
        before_p85=plain85,
        after_p85=wide85,
    )
    if not (win >= 0.70 and wide50 < min(1.5, 0.65 * plain50) and wide85 < 0.75 * plain85):
        raise ValueError("Reserved matches do not confirm strong barrel distortion")


@dataclass(frozen=True)
class Proposal:
    model: Division
    scale: np.ndarray
    reserved: np.ndarray
    focal: float
    lens: dict
    fit: tuple


def propose(bank, shape, count, center, prior, log):
    """Fit distortion and focal on one partition. Keep the other out of pose estimation."""
    reserved = video_lens.checks(bank[0])
    if min(reserved.sum(), (~reserved).sum()) < 200:
        raise ValueError("Too few separate feature tracks to check lens distortion")
    fit = select(bank, ~reserved)
    pairs = _sample(fit, count, center)
    k, plain, wide = _search(pairs, center, log)
    model = Division(center, k)
    scale, layout = model.layout()
    log.update(
        rectification=layout, fit_tracks=int((~reserved).sum()), reserved_tracks=int(reserved.sum())
    )
    _validate(pairs, select(bank, reserved), count, center, k, plain, wide, log)
    t, v, u = fit
    straight = (t, v, model.straighten(u))
    focal, lens = calibration.estimate(*straight, shape, count, center, prior)
    log["straight_lens"] = lens
    if not lens["accepted"]:
        raise ValueError("The corrected pairs do not agree on a focal length")
    return Proposal(model, scale, reserved, focal, lens, straight)


@dataclass(frozen=True)
class Correction:
    """The camera and the resampler must use exactly the same two axis scales."""

    calibration: tuple
    fy: float
    tracks: tuple
    index: np.ndarray
    model: Division
    scale: np.ndarray

    def mapper(self, shape):
        """All frames share a checked map, including when they are written concurrently."""
        maps = video_lens.checked_map(shape, *self.model.image_map(shape, self.scale))
        return lambda _index: maps


def finish(proposal, cal, bank, active, train, shape, trace, folder, log):
    """Keep poses frozen while auditing reserved tracks and reintroducing all seed data."""
    model, scale = proposal.model, proposal.scale
    t, v, raw = bank
    full = (t, v, model.straighten(raw))
    reserved = select(full, proposal.reserved)

    def audit(label, camera, data, to_sensor=None):
        results = video_lens.inspect_all(camera, data, active, train, trace, to_sensor=to_sensor)
        log[label] = results
        if not all(item["ok"] for item in results.values()):
            raise ValueError(f"Wide-angle geometry failed on {label.replace('_', ' ')}")
        return results

    # These are uncropped predictions. A coefficient cannot be accepted by
    # sacrificing the corners or hiding poorly predicted tracks from the test.
    checks = audit("reserved_sensor", cal, reserved, model.sensor)
    if any(item["long_count"] < 100 for item in checks.values()):
        raise ValueError("Insufficient reserved long tracks to confirm wide-angle geometry")
    audit("sensor", cal, full, model.sensor)
    audit("before_bounds", cal, full)

    focal, pp, centers, rotations = cal
    fx, fy = (focal * scale).tolist()
    virtual = (fx, pp, centers, rotations)
    pixels = pp + (full[2] - pp) * scale
    bounded, log["bounds"] = video_lens.inbounds((t, v, pixels), shape)
    hits = np.bincount(bounded[1], minlength=len(active))
    if hits[active].min() < recovery.MIN_MARKS:
        raise ValueError("A camera lost support in the wide-angle projection")
    # Ray operations use square pixels. Check the result in the true training
    # raster as well, since fx and fy may be different after resampling.
    ids, views, pixels = bounded
    square = (ids, views, pp + (pixels - pp) * [1.0, fx / fy])
    audit("after_bounds", virtual, square, lambda p: pp + (p - pp) * [1.0, fy / fx])
    log["rectification"].update(fx=fx, fy=fy)
    source_ids = np.flatnonzero(active)
    np.savez(
        folder / "video_lens.npz",
        model="division",
        division_k=model.k,
        half_side=model.half,
        pixel_scale=scale,
        straight_f=focal,
        active=source_ids,
        C=centers[active],
        R=rotations[active],
        f=fx,
        fy=fy,
        pp=pp,
        reserved=np.flatnonzero(proposal.reserved),
    )
    return Correction(virtual, fy, bounded, source_ids, model, scale)
