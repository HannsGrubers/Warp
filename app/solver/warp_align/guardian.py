"""Inspect one committed, still-unmatched SIFT batch and repair only faulty images.

Call guard(exe, bank, images, names, batch=ordinal) on the *single* database
writer, between detection and matching. The non-streamed call omits batch.
No camera, image, match, geometry or rig records are copied from retry databases.
"""

import datetime
import hashlib
import json
import os
import sqlite3
import subprocess
import time
from contextlib import closing
from pathlib import Path

import numpy as np

PAIR_BASE = 2147483647
TABLES = ("keypoints", "descriptors")


class GuardianError(RuntimeError):
    """The caller must stop before matching this batch."""


def _connect(path, writable=False):
    """Open an existing feature database and keep SQLite locking and WAL visibility."""
    # Use normal SQLite locking / WAL visibility, never create an absent main DB.
    uri = path.resolve().as_uri() + ("?mode=rw" if writable else "?mode=ro")
    return closing(sqlite3.connect(uri, uri=True, timeout=5.0, isolation_level=None))


def _layout(conn):
    """Check the keypoint/descriptor schema before preparing any replacement."""
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    required = {"images", "keypoints", "descriptors", "matches", "two_view_geometries"}
    if not required <= tables:
        raise GuardianError("Missing COLMAP tables: " + ", ".join(sorted(required - tables)))
    fields = {}
    for table in TABLES:
        # Explicit lists support keypoints with no type and typed descriptors.
        cols = {r[1] for r in conn.execute("PRAGMA table_info(" + table + ")")}
        if cols - {"type"} != {"image_id", "rows", "cols", "data"}:
            raise GuardianError("Unsupported " + table + " schema")
        fields[table] = (("type",) if "type" in cols else ()) + ("rows", "cols", "data")
    if conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='trigger' "
        "AND tbl_name IN ('keypoints','descriptors') LIMIT 1"
    ).fetchone():
        raise GuardianError("Unexpected feature-table trigger")
    return fields


def _identities(conn):
    """Map each unique input name to its database identity."""
    rows = list(conn.execute("SELECT image_id,name FROM images"))
    result = {name: idx for idx, name in rows}
    if len(result) != len(rows) or any(not 0 < i < PAIR_BASE for i in result.values()):
        raise GuardianError("Ambiguous or invalid image IDs")
    return result


def _ensure_unmatched(conn, ids):
    """Reject edits after a matching record has been created, even if the match is empty."""
    # Even an empty matching record means the image has already been processed.
    ids = set(ids)
    for table in ("matches", "two_view_geometries"):
        for (pair,) in conn.execute("SELECT pair_id FROM " + table):
            i, j = divmod(pair, PAIR_BASE)
            if i in ids or j in ids:
                raise GuardianError(
                    f"Refusing to replace a feature already referenced by {table} pair {pair}"
                )


def _get(conn, fields, image_id, full=False):
    """Read coordinates and row metadata. Read full descriptor bytes only when needed."""
    pair = {}
    for table in TABLES:
        cols = fields[table]
        # A healthy image does not require reading its whole descriptor blob.
        data = "data" if full or table == "keypoints" else "length(data)"
        sql = (
            "SELECT " + ",".join(cols[:-1]) + "," + data + ",typeof(data) "
            "FROM " + table + " WHERE image_id=?"
        )
        row = conn.execute(sql, (image_id,)).fetchone()
        pair[table] = dict(zip(cols + ("storage",), row)) if row is not None else None
    return pair


def _fingerprint(pair):
    """Detect changes to a suspect pair of rows while another process retries extraction."""
    digest = hashlib.sha256()
    for table in TABLES:
        row = pair[table]
        if row is None:
            digest.update(b"absent")
            continue
        digest.update(repr((row.get("type"), row["rows"], row["cols"], row["storage"])).encode())
        data = row["data"]
        digest.update(data if isinstance(data, bytes) else repr(data).encode())
    return digest.hexdigest()


def _describe(pair):
    """Classify invalid layouts, nonfinite coordinates and implausibly repeated sensor samples."""
    keypoints, descriptors = pair["keypoints"], pair["descriptors"]
    faults = []
    count = 0
    corner = zero = nonfinite = lost = cluster = near = max_repeat = 0
    for table, row in pair.items():
        if row is None:
            faults.append(table + "_absent")
            continue
        row_count, columns = row["rows"], row["cols"]
        if not isinstance(row_count, int) or not isinstance(columns, int) or row_count < 0:
            faults.append(table + "_shape")
            continue
        count = max(count, row_count)
        if "type" in row and not isinstance(row["type"], int):
            faults.append(table + "_type")
        if table == "descriptors" and row.get("type", 0) != 0:
            faults.append("not_sift")
        if (table == "keypoints" and columns not in (2, 4, 6)) or (
            table == "descriptors" and columns != 128
        ):
            faults.append(table + "_cols")
            continue
        payload = row["data"]
        size = len(payload) if isinstance(payload, bytes) else payload
        if row_count == 0 and row["storage"] == "null":
            size = 0  # Some versions represent zero features as a NULL blob.
        elif row["storage"] != "blob":
            faults.append(table + "_storage")
            continue
        if size != row_count * columns * (4 if table == "keypoints" else 1):
            faults.append(table + "_length")
            continue
        if table == "keypoints" and row_count:
            values = np.frombuffer(payload, dtype="<f4").reshape(row_count, columns)
            at_origin = (values[:, 0] == 0.5) & (values[:, 1] == 0.5)
            zero_shape = (
                np.all(values[:, 2:] == 0.0, axis=1)
                if columns > 2
                else np.zeros(row_count, dtype=bool)
            )
            nonfinite_row = ~np.isfinite(values).all(axis=1)
            # A valid SIFT point can have more than one orientation. A batch
            # with hundreds of identical subpixel positions is a readout fault.
            packed = np.ascontiguousarray(values[:, :2]).view("<u8").ravel()
            _, codes, counts = np.unique(packed, return_inverse=True, return_counts=True)
            max_repeat = int(counts.max(initial=0))
            repeated = counts[codes] >= 8
            tile = (values[:, 0] < 2) & (values[:, 1] < 2)
            dense_corner = tile & (tile.sum() >= 4)
            cluster = int(repeated.sum())
            near = int(dense_corner.sum())
            corner, zero, nonfinite, lost = map(
                int,
                (
                    at_origin.sum(),
                    zero_shape.sum(),
                    nonfinite_row.sum(),
                    (at_origin | zero_shape | nonfinite_row | repeated | dense_corner).sum(),
                ),
            )
    if keypoints and descriptors and keypoints["rows"] != descriptors["rows"]:
        faults.append("row_mismatch")
    if faults:
        lost = count  # no reliable index pairing when structure is malformed
    if corner:
        faults.append("corner")
    if cluster:
        faults.append("repeated_position")
    if near:
        faults.append("corner_concentration")
    if zero:
        faults.append("zero_geometry")
    if nonfinite:
        faults.append("nonfinite")
    return dict(
        points=count,
        corner=corner,
        zero=zero,
        nonfinite=nonfinite,
        lost=lost,
        cluster=cluster,
        near=near,
        max_repeat=max_repeat,
        good=count - lost,
        faults=faults,
        ok=not faults,
    )


def _scan(db, names):
    """Inspect the requested batch and record enough state for an atomic retry."""
    before = {}
    bad = {}
    with _connect(db) as conn:
        conn.execute("BEGIN")
        fields = _layout(conn)
        ids = _identities(conn)
        missing = set(names) - set(ids)
        if missing:
            raise GuardianError("Batch has absent image records: " + ", ".join(sorted(missing)))
        for name in names:
            before[name] = _describe(_get(conn, fields, ids[name]))
            if not before[name]["ok"]:
                bad[name] = _fingerprint(_get(conn, fields, ids[name], full=True))
    return ids, fields, before, bad


def _read_retries(db, requested, fields, before):
    """Accept only replacement rows that satisfy the original layout and validity checks."""
    found = {}
    detail = {}
    with _connect(db) as conn:
        conn.execute("BEGIN")
        if _layout(conn) != fields:
            raise GuardianError("Retry schema differs from main database")
        ids = _identities(conn)
        if set(ids) - set(requested):
            raise GuardianError("Retry extractor read images outside the retry list")
        for name in requested:
            if name not in ids:
                detail[name] = dict(ok=False, faults=["missing_retry_image"])
                continue
            pair = _get(conn, fields, ids[name], full=True)
            report = _describe(pair)
            if report["ok"] and not report["points"]:
                report.update(ok=False, faults=["empty_retry"])
            detail[name] = report
            if report["ok"]:
                found[name] = pair
    return found, detail


def _commit(db, ids, fields, bad, replacements):
    """Recheck identities and fingerprints, then commit the row replacements in one transaction."""
    if set(replacements) != set(bad):
        raise GuardianError("Incomplete replacement pool")
    with _connect(db, writable=True) as conn:
        conn.execute("BEGIN IMMEDIATE")
        try:
            if _layout(conn) != fields or _identities(conn) != ids:
                raise GuardianError("Image map or database schema changed during retries")
            _ensure_unmatched(conn, (ids[name] for name in bad))
            for name, old in bad.items():
                image_id = ids[name]
                existing = _get(conn, fields, image_id, full=True)
                if _fingerprint(existing) != old:
                    raise GuardianError("Target features changed during retries: " + name)
                pair = replacements[name]
                for table in TABLES:
                    cols = fields[table]
                    values = tuple(pair[table][k] for k in cols)
                    if existing[table] is None:
                        sql = (
                            "INSERT INTO " + table + " (" + ",".join(cols) + ",image_id) "
                            "VALUES (" + ",".join(["?"] * (len(cols) + 1)) + ")"
                        )
                    else:
                        sql = (
                            "UPDATE "
                            + table
                            + " SET "
                            + ",".join(k + "=?" for k in cols)
                            + " WHERE image_id=?"
                        )
                    if conn.execute(sql, values + (image_id,)).rowcount != 1:
                        raise GuardianError("Failed row update: " + name)
                reread = _get(conn, fields, image_id, full=True)
                if _fingerprint(reread) != _fingerprint(pair) or not _describe(reread)["ok"]:
                    raise GuardianError("Post-write feature validation failed: " + name)
            if conn.total_changes != 2 * len(bad):
                raise GuardianError("Unexpected database changes")
            conn.commit()
        except BaseException:
            conn.rollback()
            raise


def _retry(exe, images, folder, names, max_features, gpu, timeout):
    """Extract a subset in an isolated scratch database under the same job."""
    folder.mkdir(exist_ok=False)
    listing = folder / "images.txt"
    listing.write_text("\n".join(names) + "\n", encoding="utf8")
    db = folder / "retry.db"
    command = [
        str(exe),
        "feature_extractor",
        "--database_path",
        str(db),
        "--log_target",
        "stderr",
        "--image_path",
        str(images),
        "--image_list_path",
        str(listing),
        "--FeatureExtraction.use_gpu",
        str(int(gpu)),
        "--SiftExtraction.max_num_features",
        str(max_features),
    ]
    if not gpu:
        command.extend(["--FeatureExtraction.num_threads", "1"])
    _save(folder / "command.json", command)
    flags = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
    with (folder / "extract.log").open("wb") as log:
        subprocess.run(
            command, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=timeout, **flags
        )
    return db


def _save(path, data):
    """Write the feature audit without depending on NumPy serialization."""
    path.write_text(
        json.dumps(data, allow_nan=False, ensure_ascii=False, indent=1), encoding="utf8"
    )


def guard(
    exe,
    bank,
    images,
    names,
    *,
    batch=None,
    max_features=6144,
    gpu_retries=2,
    cpu_fallback=True,
    timeout=60,
):
    """Check only the newly extracted images. Return the audit or stop before matching.

    Pass the actual feature cap. The extractor may produce more rows than that cap.
    Retry candidates are accepted on structural validity alone, in attempt order.
    """
    started = time.perf_counter()
    names = list(names)
    bank = Path(bank)
    db = bank / "features.db"
    if not db.is_file():
        raise GuardianError("Missing feature database")
    if batch is not None and (type(batch) is not int or batch < 1):
        raise ValueError("Expected a positive batch number")
    if gpu_retries not in (0, 1, 2) or max_features <= 0 or timeout <= 0:
        raise ValueError("Expected 0–2 GPU retries and positive feature and timeout limits")
    if (
        not names
        or len(names) != len(set(names))
        or any(
            not name
            or name != name.strip()
            or name.startswith("#")
            or any(c in name for c in ("\n", "\r", "\0"))
            for name in names
        )
    ):
        raise ValueError("Expected unique, nonempty staged image names")
    folder = bank / "guardian" / ("full" if batch is None else f"batch_{batch:02d}")
    folder.mkdir(exist_ok=False, parents=True)
    log = dict(
        batch=batch,
        started=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        frames=len(names),
        max_features=max_features,
        affected=0,
        lost=0,
        repaired=0,
        remaining=0,
        gpu_passes=0,
        cpu_passes=0,
        retries=[],
        ok=False,
    )
    target = folder / "record.json"
    try:
        ids, fields, before, bad = _scan(db, names)
        log.update(
            scan_s=time.perf_counter() - started,
            before=before,
            affected=len(bad),
            remaining=len(bad),
            lost=sum(r["lost"] for r in before.values()),
            affected_names=list(bad),
            original_hashes=bad,
        )
        if bad:
            with _connect(db) as conn:
                _ensure_unmatched(conn, (ids[name] for name in bad))
        pending = list(bad)
        replacements = {}
        origins = {}
        for attempt, gpu in enumerate([True] * gpu_retries + ([False] if cpu_fallback else []), 1):
            if not pending:
                break
            device = "gpu" if gpu else "cpu"
            log[device + "_passes"] += 1
            retry_dir = folder / f"{attempt:02d}_{device}"
            attempt_start = time.perf_counter()
            retry = dict(
                attempt=attempt,
                device=device,
                requested=pending,
                accepted=[],
                directory=retry_dir.name,
            )
            try:
                fresh = _retry(exe, images, retry_dir, pending, max_features, gpu, timeout)
                retry["command_s"] = time.perf_counter() - attempt_start
                good, detail = _read_retries(fresh, pending, fields, before)
                retry.update(accepted=list(good), reports=detail)
                for name in good:
                    origins[name] = retry_dir.name
                replacements.update(good)
                pending = [name for name in pending if name not in good]
            except (OSError, subprocess.SubprocessError, sqlite3.Error, GuardianError) as exc:
                retry.update(error=str(exc), kind=type(exc).__name__)
            finally:
                retry.update(seconds=time.perf_counter() - attempt_start, unresolved=pending)
                log["retries"].append(retry)
                if retry_dir.is_dir():
                    _save(retry_dir / "result.json", retry)
        log["unresolved"] = pending
        if pending:
            raise GuardianError(
                "Insufficient valid retries. No rows replaced: " + ", ".join(pending)
            )
        if bad:
            attempt_start = time.perf_counter()
            _commit(db, ids, fields, bad, replacements)
            log["commit_s"] = time.perf_counter() - attempt_start
        log.update(
            ok=True,
            repaired=len(replacements),
            remaining=0,
            origins=origins,
            replacement_hashes={k: _fingerprint(v) for k, v in replacements.items()},
            after={k: _describe(v) for k, v in replacements.items()},
        )
        return log
    except Exception as exc:
        log["error"] = str(exc)
        if isinstance(exc, GuardianError):
            raise
        raise GuardianError("Feature guardian failed: " + str(exc)) from exc
    finally:
        log["seconds"] = time.perf_counter() - started
        _save(target, log)
