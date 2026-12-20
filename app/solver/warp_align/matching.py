"""Descriptor measurement and sparse, symmetric image links. No external poses."""

import sqlite3
import subprocess
from concurrent.futures import ThreadPoolExecutor

import cv2 as cv
import numpy as np
from scipy.spatial import cKDTree

from . import detection, reciprocal
from .guardian import PAIR_BASE
from .support import sha, write


def call(exe, folder, cmd, *args):
    """Save the exact COLMAP command and its combined output beside the feature database."""
    argv = [
        str(exe),
        cmd,
        "--database_path",
        str(folder / "features.db"),
        "--log_target",
        "stderr",
        *map(str, args),
    ]
    write(folder / (cmd + ".json"), argv)
    with open(folder / (cmd + ".txt"), "wb") as log:
        subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, check=True)


# The optional runner can restrict detection to a committed batch without
# duplicating the feature extraction settings.
def detect(exe, folder, images, device="gpu", *, runner=call):
    """Extract up to 6,144 SIFT features per view using the requested backend."""
    runner(exe, folder, "feature_extractor", *detection.arguments(images, device))


def match(exe, folder, *, runner=call):
    """Measure descriptor matches only on scheduled pairs. verify_pairs handles geometry."""
    runner(
        exe,
        folder,
        "matches_importer",
        "--match_list_path",
        folder / "pairs.txt",
        "--match_type",
        "pairs",
        "--FeatureMatching.use_gpu",
        1,
        "--FeatureMatching.guided_matching",
        0,
        "--FeatureMatching.skip_geometric_verification",
        1,
        "--SiftMatching.cross_check",
        1,
        "--SiftMatching.max_ratio",
        0.78,
    )


def read_pairs(db, names, plans):
    """Check the database against the schedule and index all keypoints in manifest order.

    Database IDs can differ from frame numbers. A per-image offset converts
    a keypoint index into the corresponding row of the flat coordinate array.
    """
    with sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True) as conn:
        by_name = {name: i for name, i in conn.execute("select name,image_id from images")}
        assert set(names) == set(by_name)
        ids = np.array([by_name[n] for n in names])
        keypoints = {
            i: np.frombuffer(data, "<f4").reshape(n, m)[:, :2].copy()
            if n
            else np.empty((0, 2), np.float32)
            for i, n, m, data in conn.execute("select image_id,rows,cols,data from keypoints")
        }
        lengths = np.array([len(keypoints[i]) for i in ids])
        offsets = dict(zip(ids, np.r_[0, lengths.cumsum()[:-1]]))
        coordinates = np.vstack([keypoints[i] for i in ids])
        frames = np.repeat(np.arange(len(ids)), lengths).astype(np.int32)
        raw = conn.execute("select pair_id,rows,data from matches order by pair_id").fetchall()
        # COLMAP packs the smaller and larger image ID into one integer with this radix.
        expected = {
            min(by_name[i], by_name[j]) * PAIR_BASE + max(by_name[i], by_name[j]) for i, j in plans
        }
        assert expected == {key for key, n, buf in raw}
        assert conn.execute("select count(*) from two_view_geometries").fetchone()[0] == 0
    return raw, keypoints, offsets, frames, coordinates


def _capture_pairs(raw, offsets):
    """Return pair records in capture order, keeping the original database ID.

    The frame offsets were built from the manifest. A pair's storage key
    uses database order instead. If they disagree, swap the two feature
    columns and order matches by their first feature. This gives MAGSAC
    the same correspondence sequence as an ordered database. Never
    rewrite SQLite, descriptor bytes or the keypoint indices themselves.
    """
    ordered = []
    for key, size, blob in raw:
        left, right = divmod(key, PAIR_BASE)
        if offsets[left] > offsets[right]:
            left, right = right, left
            if size:
                points = np.frombuffer(blob, "<u4").reshape(-1, 2)[:, ::-1]
                blob = points[np.argsort(points[:, 0], kind="stable")].tobytes()
        ordered.append((key, size, blob, left, right))
    ordered.sort(key=lambda r: (offsets[r[3]], offsets[r[4]]))
    return ordered


def verify_pairs(raw, keypoints, offsets, *, capture_order=False):
    """Require at least 24 geometric inliers and a 20 percent inlier fraction per pair."""
    failed = []

    def one(entry):
        """Map accepted keypoint indices into the global feature table."""
        key, size, blob, i, j = entry
        if size < 24:
            return
        left_indices, right_indices = np.frombuffer(blob, "<u4").reshape(-1, 2).T
        try:
            fundamental, mask = cv.findFundamentalMat(
                keypoints[i][left_indices],
                keypoints[j][right_indices],
                cv.USAC_MAGSAC,
                2.0,
                0.999,
                2500,
            )
        except cv.error as err:
            if "model.empty()" not in str(err):
                raise
            failed.append(key)
            return
        if fundamental is None or mask is None or mask.sum() < 24 or mask.mean() < 0.20:
            return
        inliers = mask.ravel() > 0
        return key, np.array(
            [left_indices[inliers] + offsets[i], right_indices[inliers] + offsets[j]], np.int32
        )

    # The ordinary path is already ordered for a sequential GPU extractor.
    # A CPU reader or batched GPU run may finish out of order. Only
    # normalize the data if the database order differs from the capture order.
    if capture_order and list(offsets) != sorted(offsets):
        print("Verifying matches in capture order.", flush=True)
        pairs = _capture_pairs(raw, offsets)
    else:
        pairs = ((k, n, data, *divmod(k, PAIR_BASE)) for k, n, data in raw)
    with ThreadPoolExecutor(10) as pool:
        valid = [r for r in pool.map(one, pairs) if r is not None]
    if not valid:
        raise ValueError("No reliable image matches")
    return valid, failed


def form(folder, names, *, capture_order=False):
    """Produce sorted, uncontested multi-view tracks and a separate pool of unresolved links."""
    plans = [
        track_ids.split()
        for track_ids in (folder / "pairs.txt").read_text(encoding="utf8").splitlines()
    ]
    raw, keypoints, offsets, frames, coordinates = read_pairs(folder / "features.db", names, plans)
    verified, failed = verify_pairs(raw, keypoints, offsets, capture_order=capture_order)
    sizes = {int(k): p.shape[1] for k, p in verified}
    links = np.hstack([p for k, p in verified])
    (track_ids, order), contested, pair_tracks, labels, stats = reciprocal.parts(links, frames)
    ratio = contested.shape[1] / links.shape[1]
    stats.update(
        conflicted_fraction=ratio,
        contested_edges=contested.shape[1],
        pair_candidates=len(pair_tracks[0]) // 2,
    )
    extra = (frames, coordinates.astype(float), contested, pair_tracks, labels, ratio)
    stats.update(
        keypoints=len(frames),
        raw_sum=int(sum(r[1] for r in raw)),
        pairs=len(raw),
        verified_pairs=len(verified),
        verified_links=links.shape[1],
        observations=len(order),
        empty_models=sorted(failed),
        min_count=int(np.bincount(frames[order], minlength=len(names)).min()),
    )
    np.savez(
        folder / "pairs.npz",
        index=np.array([k for k, a, b in raw]),
        raw=np.array([a for k, a, b in raw]),
        accepted=[sizes.get(k, 0) for k, a, b in raw],
    )
    write(folder / "bank.json", stats)
    track_ids = track_ids.astype(np.int32)
    view_ids = frames[order]
    pixels = coordinates[order].astype(float)
    np.savez(
        folder / "tracks.npz", track=track_ids, view=view_ids, xy=pixels, key=order, names=names
    )
    return (track_ids, view_ids, pixels), extra


def quarantine(mask, track_ids, view_ids, xy, view_count, allow_empty=False):
    """Exclude whole tracks touching a benchmark mask, including duplicate features."""
    # A benchmarking-only negative mask. Normal usage does not require a reference bank.
    if mask is None:
        return np.ones(len(track_ids), bool), dict(
            observations=len(track_ids), tracks=int(track_ids.max() + 1), excluded=0
        )
    excluded = np.load(mask)
    forbidden = np.c_[excluded["v"] * 10.0, excluded["xy"]]
    limit = float(excluded["radius"])
    distance = cKDTree(forbidden).query(
        np.c_[view_ids * 10.0, xy], distance_upper_bound=limit + 1.0e-5, workers=6
    )[0]
    blocked = np.bincount(track_ids[np.isfinite(distance)], minlength=track_ids.max() + 1) > 0
    if "duplicates" in excluded and len(excluded["duplicates"]):
        duplicate_distance = cKDTree(excluded["duplicates"]).query(
            np.c_[view_ids * 10.0, xy], distance_upper_bound=0.05001, workers=6
        )[0]
        blocked[track_ids[np.isfinite(duplicate_distance)]] = True
    use = ~blocked[track_ids]
    assert (allow_empty or use.sum()) and not np.isfinite(distance[use]).any()
    return use, dict(
        observations=int(use.sum()),
        tracks=int((~blocked).sum()),
        excluded=int(blocked.sum()),
        min_count=int(np.bincount(view_ids[use], minlength=view_count).min()),
        source=sha(mask),
    )
