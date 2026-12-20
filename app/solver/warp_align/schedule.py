"""Discover candidate return visits without a pose estimate or an exhaustive match table."""

import hashlib
import sqlite3

import numpy as np
from scipy.ndimage import gaussian_filter
from threadpoolctl import threadpool_limits

from .support import table, write


def stable_sample(descriptors, keypoints, limit):
    """Keep half the largest features. Use a content hash to sample the remainder reproducibly."""
    # Keypoint ordering and optional orientations differ across parallel extractions.
    # Draw by a hash of the observed record, not its ordinal or the population size.
    location_bits = np.ascontiguousarray(keypoints[:, :4], dtype="<f4").view("<u4")
    descriptor_bits = np.ascontiguousarray(descriptors).view("<u4")
    fingerprint = (
        location_bits[:, 0] * np.uint32(0x9E3779B9)
        ^ location_bits[:, 1] * np.uint32(0xA3C59AC3)
        ^ location_bits[:, 2]
        ^ location_bits[:, 3]
        ^ descriptor_bits[:, 9]
        ^ descriptor_bits[:, 24]
    )
    fingerprint ^= fingerprint >> 16
    fingerprint *= np.uint32(0x7FEB352D)
    fingerprint ^= fingerprint >> 15
    fingerprint *= np.uint32(0x846CA68B)
    fingerprint ^= fingerprint >> 16
    size = (keypoints[:, 2:4] ** 2).sum(1)
    # Lexicographic secondary keys avoid GPU row-number tie breaks.
    by_size = np.lexsort((descriptor_bits[:, 12], fingerprint, -size))
    lead = by_size[: limit // 2]
    rest = by_size[limit // 2 :]
    picked = rest[np.argsort(fingerprint[rest], kind="stable")[: limit - len(lead)]]
    return descriptors[np.r_[lead, picked]]


def probes(db, names, limit=2048):
    """Load a bounded descriptor sample per image from a feature database."""
    # Large-scale features are likely to survive a change of sampling and viewpoint.
    # Half the sample is spread over the remaining octave range.
    with sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True) as con:
        mapping = {
            name: image_id for image_id, name in con.execute("SELECT image_id,name FROM images")
        }
        assert set(mapping) == set(names)
        picked = []
        for name in names:
            image_id = mapping[name]
            rows, cols, blob = con.execute(
                "select rows,cols,data from descriptors where image_id=?", (image_id,)
            ).fetchone()
            assert cols == 128
            descriptors = np.frombuffer(blob, np.uint8).reshape(rows, cols)
            if rows > limit:
                kp_rows, kp_cols, keypoint_blob = con.execute(
                    "select rows,cols,data from keypoints where image_id=?", (image_id,)
                ).fetchone()
                assert kp_rows == rows
                keypoints = np.frombuffer(keypoint_blob, dtype="<f4").reshape(rows, kp_cols)
                descriptors = stable_sample(descriptors, keypoints, limit)
            picked.append(descriptors)
    return np.vstack(picked), np.repeat(
        np.arange(len(names), dtype=np.int32), [len(descriptors) for descriptors in picked]
    )


def votes(descriptors, views, view_count):
    """Score likely overlaps with eight independent 21-bit projections.

    Reduce the effect of common directions in descriptor space, vote only
    for small hash buckets, and verify similarity before crediting a pair.
    The result schedules work. It does not establish a correspondence.
    """
    # This is only a pair proposal. The final point associations still require full matching.
    if not len(views):
        return np.zeros((view_count, view_count)), np.zeros((view_count, view_count))
    rng = np.random.default_rng(603701)
    tables = 8
    bits = 21
    center = descriptors.mean(0, dtype="f")
    with threadpool_limits(limits=4):
        gram = np.zeros((128, 128), float)
        for j in range(0, len(descriptors), 8192):
            window = descriptors[j : j + 8192].astype("f") - center
            gram += window.T @ window
        roots, eigenvectors = np.linalg.eigh((gram / len(descriptors)).astype("f"))
        white = (eigenvectors * np.maximum(roots, 40.0) ** (-0.23)) @ eigenvectors.T
        projection = white @ rng.standard_normal((128, tables * bits), dtype="f")
        bias = center @ projection
        hashes = np.empty((tables, len(descriptors)), np.uint32)
        for j in range(0, len(descriptors), 24000):
            x = descriptors[j : j + 24000].astype("f")
            signs = (x @ projection > bias).reshape(-1, tables, bits)
            # Pack each table into 3 bytes. Last five bits are zero.
            packed = np.packbits(signs, axis=2, bitorder="little").astype("u4")
            hashes[:, j : j + len(x)] = (
                packed[:, :, 0] + (packed[:, :, 1] << 8) + (packed[:, :, 2] << 16)
            ).T
    weights = np.zeros(view_count * view_count)
    votes_per_pair = np.zeros(view_count * view_count, np.int32)
    for code in hashes:
        order = np.argsort(code, kind="stable")
        sorted_codes = code[order]
        # Limit fan-out from repeated texture and ambiguous descriptors.
        boundaries = np.r_[
            0, np.flatnonzero(sorted_codes[1:] != sorted_codes[:-1]) + 1, len(sorted_codes)
        ]
        lengths = np.diff(boundaries)
        multiplicity = np.repeat(lengths, lengths)
        for step in (1, 2, 3):
            idx = np.flatnonzero(
                (sorted_codes[step:] == sorted_codes[:-step]) & (multiplicity[:-step] <= 8)
            )
            i, j = order[idx], order[idx + step]
            ok = views[i] != views[j]
            i = i[ok]
            j = j[ok]
            # Check actual descriptor agreement, including a vote for weaker but credible returns.
            value = np.einsum("ij,ij->i", descriptors[i], descriptors[j], dtype="i4") * (
                1.0 / 512**2
            )
            positive = value > 0.84
            key = views[i[positive]] * view_count + views[j[positive]]
            w = (value[positive] - 0.84) ** 2 / np.sqrt(multiplicity[idx[ok][positive]] - 1.0)
            weights += np.bincount(key, w, minlength=view_count * view_count)
            votes_per_pair += np.bincount(key, minlength=view_count * view_count).astype(np.int32)
    weights = weights.reshape(view_count, view_count)
    votes_per_pair = votes_per_pair.reshape(view_count, view_count)
    symmetric_weights = weights + weights.T
    count = np.maximum(np.bincount(views, minlength=view_count), 256)
    symmetric_weights /= np.sqrt(count[:, None] * count[None, :]) / 2048.0
    # Nearby origins and destinations independently reinforce a visit.
    score = 0.72 * symmetric_weights + 0.28 * gaussian_filter(
        symmetric_weights, 0.95, mode="constant"
    )
    return score, votes_per_pair + votes_per_pair.T


def plan(scores, counts):
    """Combine local continuity, midrange overlap, separated revisits and supporting triplets."""
    view_count = len(scores)
    indices = np.arange(view_count)
    pairs = {}

    def add(i, j, why):
        if i != j:
            pairs.setdefault((int(min(i, j)), int(max(i, j))), why)

    for i in range(view_count):
        # Every adjacent temporal triplet is measured, including fast transitions.
        for j in range(i + 1, min(view_count, i + 6)):
            add(i, j, "local")
    # Reserve alternatives for large changes of angle and repeat visits.
    for i in range(view_count):
        distance = abs(indices - i)
        for low, high, quota, suppression, why in [
            (6, 17, 3, 2, "mid"),
            (18, view_count, 5, 4, "return"),
        ]:
            candidates = np.flatnonzero((distance >= low) & (distance <= high))
            rank = candidates[np.argsort(-scores[i, candidates], kind="stable")]
            kept = []
            for j in rank:
                if len(kept) >= quota:
                    break
                if not any(abs(j - q) < suppression for q in kept):
                    add(i, j, why)
                    kept.append(j)
    # A sparse secondary set of neighbors around strong distant proposals makes
    # the long matches independently observable in at least three photographs.
    for i in range(0, view_count, 3):
        candidates = np.flatnonzero(abs(indices - i) >= max(14, view_count // 7))
        if not len(candidates):
            continue
        for j in candidates[np.argsort(-scores[i, candidates], kind="stable")[:2]]:
            if counts[i, j] > 0:
                for a, b in (
                    (i, j),
                    (i, min(view_count - 1, j + 1)),
                    (min(view_count - 1, i + 1), j),
                ):
                    add(a, b, "triplet")
    return pairs


def schedule(db, names, out, scouts=None):
    """Write the pair list and provenance before handing the selected pairs to the matcher."""
    if scouts is not None:
        from .preview import stack

        descriptors, views = stack(scouts)
    else:
        descriptors, views = probes(db, names)
    scores, counts = votes(descriptors, views, len(names))
    pairs = plan(scores, counts)
    rows = [
        dict(i=i, j=j, type=pairs[i, j], score=scores[i, j], votes=counts[i, j])
        for i, j in sorted(pairs)
    ]
    with open(out / "pairs.txt", "w", encoding="utf8") as fp:
        for r in rows:
            fp.write(names[r["i"]] + " " + names[r["j"]] + "\n")
    table(out / "pairs.csv", rows)
    np.savez(out / "votes.npz", scores=scores, counts=counts)
    meta = dict(
        queries=len(descriptors),
        sample_hash=hashlib.sha256(descriptors).hexdigest(),
        images=len(names),
        pairs=len(pairs),
        possible=len(names) * (len(names) - 1) // 2,
        types={
            key: list(pairs.values()).count(key) for key in ["local", "mid", "return", "triplet"]
        },
    )
    write(out / "schedule.json", meta)
    return meta
