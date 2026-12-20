"""Camera solver for ordinary video and ordered photos.

Start at run for files and timing, or reconstruct for geometry. The worker
consumes the stage names and stdout events. Keep these strings stable.
"""

import argparse
import shutil
import sys
import time
import traceback
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import cv2 as cv
import numpy as np
from solve import STEPS
from threadpoolctl import threadpool_limits

from engine import core as native
from warp_align import (
    calibration,
    detection,
    exporter,
    guardian,
    health,
    matching,
    pipeline,
    preview,
    recovery,
    schedule,
)
from warp_align.support import load, sha, stamp, table, write


def parse():
    """Parse the solver command line. The UI supplies absolute paths to the staged data."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--images", required=True, type=Path)
    ap.add_argument("--frame-list", required=True, type=Path)
    ap.add_argument("--fx", type=float, required=True)
    ap.add_argument("--fy", type=float, required=True)
    ap.add_argument("--pp", nargs=2, type=float, required=True)
    ap.add_argument("--estimate-lens", action="store_true")
    ap.add_argument(
        "--locked-center", action="store_true", help="Respect an explicitly entered principal point"
    )
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--receive-video-features", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--colmap", required=True, type=Path)
    ap.add_argument("--out", type=Path, required=True)
    return ap.parse_args()


def validate(manifest, images):
    """Check image identity before matching and return the original training mask."""
    names = manifest["names"]
    hashes = manifest["hashes"]
    if not 12 <= len(names) <= 3000 or len(set(names)) != len(names) or len(names) != len(hashes):
        raise ValueError("Choose 12 to 3,000 distinct overlapping views.")
    if any(
        Path(n).name != n
        or not n.isascii()
        or ":" in n
        or Path(n).suffix.lower() not in (".png", ".jpg", ".jpeg")
        for n in names
    ):
        raise ValueError("Invalid staged file name")
    if set(names) != {
        p.name
        for p in images.iterdir()
        if p.is_file() and p.suffix.lower() in (".jpg", ".png", ".jpeg")
    }:
        raise ValueError("The staged image folder changed while preparing the cameras.")
    with ThreadPoolExecutor(6) as pool:
        got = list(pool.map(lambda name: sha(images / name), names))
    if got != hashes:
        raise ValueError("One or more staged images changed before matching.")
    train = set(manifest.get("training_names", names))
    if not train.issubset(set(names)) or len(train) < 12:
        raise ValueError("No valid training selection.")
    return names, np.asarray([s in train for s in names], bool)


def measure(stage, options, names, shape, bank, *, manifest=None):
    """Overlap thumbnail-based pair scheduling with extraction and feature validation."""
    device = "gpu" if detection.eligible(shape) else "cpu"

    def extract():
        # Video decoding and detection can overlap. Count the remaining wait
        # here. The per-batch log holds the full extractor times.
        if getattr(options, "receive_video_features", False):
            if device != "gpu" or manifest is None:
                raise ValueError("A video handoff requires a GPU frame manifest.")
            if detection.adopt(bank, manifest, sys.stdin.buffer.readline()):
                return
            print("Video feature batch not used. Starting ordinary extraction.", flush=True)
        matching.detect(options.colmap, bank, options.images, device)

    def shortlist():
        with ThreadPoolExecutor(8) as pool:
            scouts = list(pool.map(preview.thumbnail, [options.images / n for n in names]))
        return schedule.schedule(bank / "features.db", names, bank, scouts=scouts)

    with ThreadPoolExecutor(1) as pool:
        pair_job = pool.submit(shortlist)
        stage("features", extract)
        stage(
            "sensor_guard",
            guardian.guard,
            options.colmap,
            bank,
            options.images,
            names,
            gpu_retries=0 if device == "cpu" else 2,
            cpu_fallback=device == "gpu",
        )
        pairs = stage("schedule", pair_job.result)
    stage("matching", matching.match, options.colmap, bank)
    # The CPU reader can also number its images in completion order.
    # Always verify ordinary scans in manifest order on either backend.
    tracks, _unused = stage("components", matching.form, bank, names, capture_order=True)
    del _unused
    return tracks, pairs


def training_coverage(training_mask, active, strict):
    """Measure coverage in requested-view order so support frames cannot hide a gap."""
    chosen = np.where(training_mask)[0]
    retained = active[training_mask]
    missing = np.where(~retained)[0]
    gaps = np.split(missing, np.where(np.diff(missing) > 1)[0] + 1)
    longest = max(map(len, gaps))
    requested = len(chosen)
    placed = int(retained.sum())
    ok = (
        placed >= 12
        and placed >= 0.9 * requested
        and longest <= max(2, int(np.ceil(0.05 * requested)))
        and (not strict or not len(missing))
    )
    return dict(
        n=requested,
        placed=placed,
        complete=placed == requested,
        missing=missing.tolist(),
        max_gap=longest,
        coverage_ok=bool(ok),
        support_requested=int((~training_mask).sum()),
        support_placed=int(active[~training_mask].sum()),
    )


@dataclass(frozen=True)
class Scan:
    """Inputs and reporting hooks shared across the four camera stages.

    train and active are different masks. train is the user's original choice
    of views for the trainer. active describes the current camera solution.
    The masks share the full observation order until the final export.
    """

    args: argparse.Namespace
    manifest: dict
    names: list[str]
    train: np.ndarray
    log: dict
    stage: Callable
    mark: Callable


def reconstruct(args, stage, manifest, names, train, full, log, mark, *, executor=None):
    """Fit all observed cameras, check the lens, then export only the requested subset."""
    scan = Scan(args, manifest, names, train, log, stage, mark)
    principal = np.asarray(args.pp, dtype=float)
    shape = manifest["shape"]
    if args.estimate_lens:
        _, lens = stage("lens", calibration.estimate, *full, shape, len(names), principal, args.fx)
    else:
        lens = dict(prior=args.fx, focal=args.fx, accepted=False, reason="User calibration")

    # Test a wide lens first only when the pinhole estimate runs into its
    # short-focal limit. Otherwise leave every successful path untouched.
    can_try = _auto_video(scan) and lens.get("conditioned", 0) >= 12
    wide_first = False
    if can_try and not lens["accepted"]:
        from warp_align import wide_lens

        wide_first = wide_lens.short_focal(lens, shape)

    trial = _try_wide(scan, full, lens, executor) if wide_first else None
    if trial is None:
        try:
            camera_model, fy, active, trace, health_report, recovered, refined = _fixed_lens(
                scan, full, lens, executor=executor
            )
            camera_model, fy, tracks, correction = _check_lens(
                scan, camera_model, fy, active, full, trace, health_report
            )
        except ValueError as failure:
            # Camera motion can make a bent lens look plausible to the focal
            # estimator. Start over on the raw matches, at most once. Preserve
            # the original error if the independent test also says no.
            if not can_try or wide_first:
                raise
            trial = _try_wide(scan, full, lens, executor, previous_error=str(failure))
            if trial is None:
                raise

    if trial is not None:
        correction, active, trace, recovered, refined = trial
        camera_model, fy, tracks = correction.calibration, correction.fy, correction.tracks

    _export_training_set(
        scan, camera_model, fy, active, tracks, trace, correction, recovered, refined
    )


def _auto_video(scan):
    """A user-supplied lens or principal point always wins, even at the image center."""
    args = scan.args
    return (
        args.estimate_lens
        and scan.manifest.get("kind") == "video"
        and not getattr(args, "locked_center", False)
        and np.allclose(args.pp, np.asarray(scan.manifest["shape"][::-1]) * 0.5)
    )


def _try_wide(scan, full, original, executor, *, previous_error=None):
    """Fit one lens from raw matches. Keep trial evidence separate from the ordinary solve."""
    from warp_align import wide_lens

    start = time.perf_counter()
    args, report, stage = scan.args, scan.log, scan.stage
    pose_dir = args.out / "poses"
    trial_dir = pose_dir / "wide_trial"
    shape = scan.manifest["shape"]
    decision = dict(model="division", attempted=True, accepted=False, pinhole=original)
    if previous_error is not None:
        decision["previous_error"] = previous_error
    print("wide_lens_begin", len(scan.names), flush=True)
    try:
        proposal = stage(
            "wide_lens",
            wide_lens.propose,
            full,
            shape,
            len(scan.names),
            np.asarray(args.pp, dtype=float),
            args.fx,
            decision,
        )
        trial_dir.mkdir()
        # The original pinhole solution remains available on rejection. Never
        # pass trial cameras, pixels or coverage flags into that fallback.
        trial = replace(scan, log={})
        cal, _, active, trace, check, records, refined = _fixed_lens(
            trial, proposal.fit, proposal.lens, pose_dir=trial_dir, executor=executor
        )
        decision["fit_health"] = check
        if not check["ok"]:
            raise ValueError("Wide-angle camera solution failed the consistency check")
        corrected = stage(
            "wide_check",
            wide_lens.finish,
            proposal,
            cal,
            full,
            active,
            scan.train,
            shape,
            trace,
            trial_dir,
            decision,
        )
    except (ValueError, ArithmeticError, np.linalg.LinAlgError, cv.error) as exc:
        reason = str(exc) or type(exc).__name__
        decision.update(reason=reason, seconds=time.perf_counter() - start)
        write(pose_dir / "wide_lens.json", decision)
        report["wide_lens"] = dict(accepted=False, reason=reason, report="poses/wide_lens.json")
        if previous_error is None:
            print("wide_lens_rejected", len(scan.names), reason, flush=True)
        scan.mark()
        return None

    if previous_error is not None:
        # Retain the first solve's diagnostics while keeping the published
        # poses directory internally consistent for saved camera reuse.
        old = pose_dir / "pinhole_trial"
        old.mkdir()
        for artifact in list(pose_dir.iterdir()):
            if artifact.is_file():
                artifact.rename(old / artifact.name)
        report.pop("first_check", None)
    for artifact in trial_dir.iterdir():
        artifact.replace(pose_dir / artifact.name)
    trial_dir.rmdir()
    decision.update(accepted=True, seconds=time.perf_counter() - start)
    write(pose_dir / "video_lens.json", decision)
    checked = decision["after_bounds"]["all"]
    write(pose_dir / "health.json", checked)
    area = decision["rectification"]["area_fraction"]
    fx = corrected.calibration[0]
    report.update(trial.log)
    report.update(
        fx=fx,
        fy=corrected.fy,
        lens_recovery=dict(
            attempted=True,
            accepted=True,
            model="division",
            seconds=decision["seconds"],
            report="poses/video_lens.json",
            area_median=area,
            sensor_long_median=decision["sensor"]["all"]["long_median"],
            geometry_after=checked["long_median"],
        ),
    )
    print("video_lens_accepted", round(fx, 2), round(area * 100, 1), flush=True)
    scan.mark()
    return corrected, active, trace, records, refined


def _fixed_lens(scan, all_tracks, lens, *, pose_dir=None, executor=None):
    """Connect local groups, retry weak cameras, then refine in image space."""
    options, names, training_mask = scan.args, scan.names, scan.train
    stage, report, mark = scan.stage, scan.log, scan.mark
    if pose_dir is None:
        pose_dir = options.out / "poses"
    view_count = len(names)
    fx = lens["focal"]
    fy = fx if options.estimate_lens else options.fy
    principal = np.asarray(options.pp, dtype=float)
    track_ids, view_ids, sensor_pixels = all_tracks
    report.update(lens=lens, fx=fx, fy=fy, pp=principal.tolist())
    write(pose_dir / "lens.json", lens)
    print(
        "calibration",
        round(fx, 3),
        round(fy, 3),
        "matched" if lens["accepted"] else "fixed" if not options.estimate_lens else "fallback",
        flush=True,
    )
    # Solve with square pixels. Undo this temporary y scaling when exporting.
    square_pixels = (
        (sensor_pixels - principal) * [1.0, fx / fy] + principal if fy != fx else sensor_pixels
    )
    metric_tracks = (track_ids, view_ids, square_pixels)
    _, (centers, rotations), groups = stage(
        "angular_groups",
        pipeline.merge,
        None,
        track_ids,
        view_ids,
        square_pixels,
        view_count,
        fx,
        principal,
        pose_dir,
        options.workers,
        names,
        executor=executor,
    )
    camera_model = (fx, principal, centers, rotations)
    active, graph = stage("support_graph", recovery.strong_component, camera_model, metric_tracks)
    write(pose_dir / "support.json", graph)
    report["initial"] = groups["coverage"]
    report["connected"] = int(active.sum())
    mark()
    print("connected", active.sum(), view_count, flush=True)
    camera_model, active, anchor_fit = stage(
        "anchor_fit", recovery.adjust, camera_model, active, metric_tracks, STEPS
    )
    write(pose_dir / "anchor_fit.json", anchor_fit)
    trace = anchor_fit["trace"]
    records = []
    if not active.all():
        camera_model, active, records = stage(
            "missing_camera_check", recovery.recover, camera_model, active, metric_tracks
        )
        if records:
            camera_model, active, combined_fit = stage(
                "angular_fit", recovery.adjust, camera_model, active, metric_tracks, STEPS
            )
            trace = combined_fit["trace"]
            write(pose_dir / "combined_fit.json", combined_fit)
    write(pose_dir / "recovery.json", records)
    report["recovered"] = len(records)
    print("recovered", len(records), int(active.sum()), view_count, flush=True)
    report.update(training_coverage(training_mask, active, options.strict))
    mark()
    if not report["coverage_ok"]:
        raise ValueError(
            f"Only {report['placed']} of {report['n']} requested cameras have reliable geometry. Largest gap: {report['max_gap']} views. Check for a cut or increase overlap."
        )
    write(pose_dir / "angular_fit.json", trace)
    camera_model, active, health_report, refined = stage(
        "pixel_fit", recovery.refine, camera_model, active, metric_tracks, trace
    )
    write(pose_dir / "refinement.json", refined)
    write(pose_dir / "health.json", health_report)
    write(pose_dir / "engine.json", native.timings())
    report.update(training_coverage(training_mask, active, options.strict))
    report["consistent"] = health_report["ok"]
    mark()
    if not report["coverage_ok"]:
        raise ValueError(
            f"{report['placed']} of {report['n']} cameras survived the spatial check. More image overlap is required."
        )
    return camera_model, fy, active, trace, health_report, records, refined


def _check_lens(scan, camera_model, fy, active, all_tracks, trace, health_report):
    """Try one bounded correction only for eligible automatically calibrated videos.

    If accepted, return the corrected camera model and its remapped observations
    together. A failed geometry check must never silently proceed to fitting.
    """
    options, manifest, training_mask = scan.args, scan.manifest, scan.train
    stage, report, mark = scan.stage, scan.log, scan.mark
    shape = manifest["shape"]
    pose_dir = options.out / "poses"
    fx, principal = camera_model[:2]
    correction = None
    first_check = health_report
    allow_recovery = _auto_video(scan)
    if allow_recovery and health_report["ok"] and np.any(active & ~training_mask):
        # A path can pass with intervening observations but fail after they
        # are removed. Compare the unchanged training subset before export.
        training_ids, observed, _ = recovery.subset(active & training_mask, all_tracks)
        first_check = health.inspect(
            recovery.restrict(camera_model, training_ids), *observed, trace
        )
    if first_check["ok"]:
        return camera_model, fy, all_tracks, None

    # Only a specific, stable pattern of failure merits the extra video solve.
    flags = first_check.get("flags", {})
    report["first_check"] = first_check
    if (
        allow_recovery
        and not flags.get("unsettled")
        and (flags.get("long_failed") or flags.get("large_fraction"))
    ):
        from warp_align import video_lens

        decision = {}
        write(pose_dir / "fixed_health.json", health_report)
        report["lens_recovery"] = dict(attempted=True, accepted=False)
        mark()
        print("video_lens_begin", int(active.sum()), flush=True)
        correction = stage(
            "video_lens",
            video_lens.attempt,
            camera_model,
            active,
            all_tracks,
            training_mask,
            shape,
            trace,
            pose_dir,
            decision,
        )
        report["lens_recovery"] = dict(
            attempted=True,
            accepted=bool(correction),
            seconds=decision["seconds"],
            reason=decision.get("reason"),
            report="poses/video_lens.json",
        )
        if correction is not None:
            camera_model = correction.calibration
            all_tracks = correction.tracks
            fx, principal = camera_model[:2]
            fy = fx
            health_report = decision["after_bounds"]["all"]
            report.update(fx=fx, fy=fx, pp=principal.tolist(), consistent=health_report["ok"])
            lens_report = report["lens_recovery"]
            lens_report["area_median"] = decision["rectification"]["area_percentiles"][2]
            lens_report["geometry_before"] = first_check.get("long_median")
            lens_report["geometry_after"] = health_report.get("long_median")
            write(pose_dir / "health.json", health_report)
            print(
                "video_lens_accepted",
                round(fx, 2),
                round(lens_report["area_median"] * 100, 1),
                flush=True,
            )
        mark()
    if correction is None:
        report["consistent"] = False
        detail = ""
        if flags.get("long_failed"):
            detail = f" Long-track prediction error was {first_check['long_median']:.3f} px (limit 3.000 px)."
        elif flags.get("large_fraction"):
            detail = f" {first_check['over5']:.1%} of feature tracks exceeded 5 px."
        why = report.get("lens_recovery", {}).get("reason")
        if why:
            detail += " Lens recovery stopped. " + why + "."
        help_text = " Try a continuous section with overlap and a fixed lens."
        if not allow_recovery and manifest.get("kind") == "video":
            help_text = " Automatic lens recovery requires Auto from matches with a centered principal point."
        raise ValueError(
            "The recovered path failed the multi-view geometry check." + detail + help_text
        )
    return camera_model, fy, all_tracks, correction


def _export_training_set(
    scan, camera_model, fy, active, all_tracks, trace, correction, records, refined
):
    """Validate and triangulate the exact set of cameras the trainer will see."""
    options, manifest, names, training_mask = scan.args, scan.manifest, scan.names, scan.train
    stage, report, mark = scan.stage, scan.log, scan.mark
    output = options.out
    pose_dir = output / "poses"
    shape = manifest["shape"]
    fx, principal = camera_model[:2]
    # Re-index exactly once. Support frames contribute to poses, never to the image
    # directory, seed colors, landmark observations or training camera count.
    original_to_train = np.cumsum(training_mask) - 1
    requested_names = np.array(names)[training_mask].tolist()
    training_images = options.images
    adjusted_indices = None
    adjusted_hashes = None
    if correction is not None:
        from warp_align import video_lens

        adjusted_indices = np.flatnonzero(active & training_mask)
        training_images = output / "input/images"
        adjusted_hashes, rectification = stage(
            "rectification",
            video_lens.rectify_images,
            correction,
            options.images,
            training_images,
            [names[j] for j in adjusted_indices],
            adjusted_indices,
            shape,
        )
        report["rectification"] = rectification
        mark()

    def export_bank(keep):
        """Compact track and view indices together, then check the selected cameras again."""
        source_ids, tracks, _selection = recovery.subset(keep, all_tracks)
        track_ids, view_ids, pixels = tracks
        square_pixels = (pixels - principal) * [1.0, fx / fy] + principal if fy != fx else pixels
        subset_cal = recovery.restrict(camera_model, source_ids)
        stats = health.inspect(subset_cal, track_ids, view_ids, square_pixels, trace)
        return source_ids, tracks, subset_cal, stats

    # The training set can be less dense than the solving set. Recheck exact
    # three-view support on the training images, even on an all-camera success.
    removed_ids = []
    for attempt in range(2):
        keep = training_mask & active
        source_ids, tracks, training_model, check = stage("training_check", export_bank, keep)
        report["training_consistent"] = check["ok"]
        write(pose_dir / "training_health.json", check)
        mark()
        if not check["ok"]:
            raise ValueError(
                "The requested training views disagree across the scan. Increase Views or shorten the capture interval."
            )
        if not np.isfinite(training_model[2]).all() or not np.isfinite(training_model[3]).all():
            raise ValueError("A camera was not finite.")
        selected = [names[i] for i in source_ids]
        seed_model = stage(
            "triangulate",
            exporter.triangulate,
            tracks,
            training_model,
            fy,
            training_images,
            selected,
            output,
        )
        support_counts = np.bincount(tracks[1][seed_model[3]], minlength=len(source_ids))
        weak_ids = source_ids[support_counts < recovery.MIN_MARKS]
        if not len(weak_ids):
            break
        if correction is not None:
            raise ValueError(
                "The corrected views lost spatial support during triangulation. No training views were silently removed."
            )
        removed_ids.extend(weak_ids.tolist())
        write(
            pose_dir / "low_seed.json",
            dict(index=removed_ids, counts=support_counts[support_counts < recovery.MIN_MARKS]),
        )
        active = active.copy()
        active[weak_ids] = False
        report.update(training_coverage(training_mask, active, options.strict))
        mark()
        if attempt or not report["coverage_ok"]:
            raise ValueError(
                f"{len(removed_ids)} training views lack three-view seed support. Increase Views or choose a shorter interval."
            )

    # Once this point is reached, source_ids is the authoritative map from trainer
    # rows to original observations. Every exported file must use this order.
    def commit():
        """Write the validated poses, observations and matching images in the same order."""
        root = output / "input"
        images = root / "images"
        if correction is None:
            images.mkdir(parents=True)

            def copy(name):
                shutil.copyfile(options.images / name, images / name)

            with ThreadPoolExecutor(6) as pool:
                list(pool.map(copy, selected))
            hashes = [manifest["hashes"][i] for i in source_ids]
        else:
            if not np.array_equal(source_ids, adjusted_indices):
                raise RuntimeError("Rectified camera list changed")
            hashes = adjusted_hashes
        write(output / "images.json", dict(names=selected, hashes=hashes, shape=shape))
        exporter.save_poses(
            output / "cameras", requested_names, training_model, original_to_train[source_ids], fy
        )
        np.savez(
            output / "matches/tracks.npz",
            track=tracks[0],
            view=tracks[1],
            xy=tracks[2],
            names=selected,
        )
        return exporter.export(seed_model, root, selected, tracks, training_model, shape, fy)

    counts = stage("seed_export", commit)
    write(output / "seed.json", counts)
    report.update(
        has_seed=True,
        points=int(counts["points"]),
        median_coverage=counts["median_coverage"],
        min_seed=int(support_counts.min()),
    )
    _coverage_report(scan, active, keep, source_ids, support_counts, removed_ids, records, refined)


def _coverage_report(scan, active, keep, source_ids, support_counts, removed_ids, records, refined):
    """Explain the disposition of every original frame, including exclusions."""
    report, mark = scan.log, scan.mark
    training_mask, manifest, names = scan.train, scan.manifest, scan.names
    output = scan.args.out
    # This audit distinguishes registered observations, support-only frames and exclusions.
    info = manifest.get("sources", [])
    links_per_camera = dict(zip(source_ids.tolist(), support_counts.tolist()))
    repaired = {d["index"] for d in records}

    def reason(i):
        if i in removed_ids:
            return "insufficient training seed support"
        if i in refined["removed"]:
            return "insufficient spatial support"
        if not active[i]:
            return "not reliably placed"
        return "training" if training_mask[i] else "motion only"

    table(
        output / "coverage.csv",
        [
            dict(
                name=name,
                elapsed_s=info[i].get("seconds") if i < len(info) else None,
                requested=bool(training_mask[i]),
                placed=bool(active[i]),
                recovered=i in repaired,
                used_for_training=bool(keep[i]),
                seed_observations=links_per_camera.get(i, 0),
                status=reason(i),
            )
            for i, name in enumerate(names)
        ],
    )
    report["recovered_training"] = int(sum(i in repaired for i in source_ids))
    mark()
    print(
        "training_views",
        len(source_ids),
        int(training_mask.sum()),
        int(active[~training_mask].sum()),
        int(report["recovered_training"]),
        flush=True,
    )


def run(options):
    """Own a fresh output tree and keep failure reports readable even if a stage raises."""
    cv.setNumThreads(1)
    out = options.out
    out.mkdir(exist_ok=False, parents=True)
    observation_dir = out / "observations"
    for p in (observation_dir, out / "poses", out / "matches"):
        p.mkdir()
    start_time = time.perf_counter()
    times = {}
    log = dict(start=stamp(), stages=times, complete=False, has_seed=False)

    def mark():
        log["wall"] = time.perf_counter() - start_time
        write(out / "timing.json", log)

    def stage(label, func, *args, **kwargs):
        """Accumulate repeated stage times and flush the current record, including on failure."""
        start = time.perf_counter()
        try:
            return func(*args, **kwargs)
        finally:
            duration = time.perf_counter() - start
            times[label] = times.get(label, 0.0) + duration
            print(label, round(duration, 3), flush=True)
            mark()

    try:
        manifest = load(options.frame_list)
        names, training_mask = stage("staging_and_checks", validate, manifest, options.images)
        log.update(n=int(training_mask.sum()), observations=len(names))
        with pipeline.waiting_workers(options.workers, len(names)) as executor:
            all_tracks, pair_report = measure(
                stage, options, names, manifest["shape"], observation_dir, manifest=manifest
            )
            log.update(pairs=pair_report["pairs"], possible=pair_report["possible"])
            with threadpool_limits(limits=2):
                reconstruct(
                    options,
                    stage,
                    manifest,
                    names,
                    training_mask,
                    all_tracks,
                    log,
                    mark,
                    executor=executor,
                )
        mark()
        print("Complete", log["placed"], log["n"], round(log["wall"], 2), flush=True)
    except Exception as exc:
        log["error"] = str(exc) or type(exc).__name__
        mark()
        (out / "error.txt").write_text(traceback.format_exc(), encoding="utf8")
        raise


if __name__ == "__main__":
    run(parse())
