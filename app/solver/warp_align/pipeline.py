"""Recover a single camera path from independently solved, overlapping groups.

Start with merge, then follow _fit_groups and _main_component.
Each worker receives just the measurements for its group. Graph assembly and
the final fusion run in the parent process.
"""

import os
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager, nullcontext

import numpy as np

from .compact import frontload, gate
from .join import connectivity, edges, fuse, synchronize, tree
from .patches import frame_data, groups, local
from .support import write


@contextmanager
def waiting_workers(workers, views):
    """Pay Windows spawn/import latency while COLMAP processes the images.

    Start processes only for substantial scans. No image or partial track
    data enters the workers until the normal geometric checks have run.
    The context owns shutdown, including when extraction or matching fails.
    """
    if workers < 2 or views < 120 or os.name != "nt":
        yield None
        return
    with ProcessPoolExecutor(max_workers=workers) as pool:
        # The executor creates processes on demand. These tiny independent
        # calls populate the pool without blocking the GPU work.
        for _ in range(workers):
            pool.submit(os.getpid)
        yield pool


def _fit_groups(tasks, jobs, view_count, workers, folder, executor=None):
    """Try the smallest scheduled batch, then expand once if coverage is weak."""
    initial, deferred, group_counts = frontload(tasks, view_count)
    print("Proposals", len(jobs), "first", len(initial), flush=True)
    expanded = False

    def run(pool, indices):
        """Use the same proposal order in serial and parallel runs."""
        batch = [jobs[j] for j in indices]
        return list(pool.map(local, batch, chunksize=1)) if pool else list(map(local, batch))

    context = (
        ProcessPoolExecutor(max_workers=workers)
        if executor is None and workers > 1
        else nullcontext(executor)
    )
    with context as pool:
        results = run(pool, initial)
        fit_end = time.perf_counter()
        verdict = gate(results, view_count) if len(deferred) else False
        if len(deferred) and (not verdict or not verdict[0]):
            expanded = True
            results += run(pool, deferred)
            # Restore proposal order to make edge tie breaking independent of the fast path.
            results.sort(key=lambda r: r[0]["id"])
            fit_end = time.perf_counter()
            verdict = False
    write(
        folder / "budget.json",
        dict(
            initial=initial,
            deferred=deferred,
            exposure=group_counts,
            expanded=expanded,
            evaluated=len(results),
        ),
    )
    return results, verdict, fit_end


def _main_component(results, verdict, view_count, folder):
    """Return one connected reconstruction and diagnostics for every candidate component."""
    stats = [stats_row for stats_row, _ in results]
    patches = [patch for _, patch in results if patch]
    write(folder / "patches.json", stats)
    if not patches:
        raise ValueError(
            "No rigid groups. Insufficient spread, usable tracks or consistent local poses."
        )
    # If the first set passed, the graph is already available from the gate.
    if verdict:
        links, graph = verdict[1:]
    else:
        links = edges(patches, view_count)
        graph = connectivity(patches, links)
    camera_graph = connectivity(patches, links, True)
    component = graph[0]["patches"]
    # Disconnected components have no measurable relative pose. Remap the largest
    # component to contiguous indices so edge endpoints still refer to the correct fits.
    remap = {old_index: index for index, old_index in enumerate(component)}
    links = [
        dict(edge, i=remap[edge["i"]], j=remap[edge["j"]])
        for edge in links
        if edge["i"] in remap and edge["j"] in remap
    ]
    patches = [patches[index] for index in component]
    write(
        folder / "graph.json",
        dict(
            components=graph,
            shared_camera_only=camera_graph,
            patch_ids=[member["id"] for member in patches],
        ),
    )
    return patches, links, graph, camera_graph, stats


def merge(
    tasks,
    track_ids,
    view_ids,
    xy,
    view_count,
    focal,
    principal,
    folder,
    workers=8,
    names=None,
    *,
    executor=None,
):
    """Estimate camera centers and world-to-camera rotations in one arbitrary frame.

    A tie can come from shared cameras or shared landmarks. The camera-only
    graph is a diagnostic. Return both the tree initialization and the
    synchronized result so the effect of loop constraints remains auditable.
    """
    started = time.perf_counter()
    incidence, rows = frame_data(track_ids, view_ids, xy, view_count)
    if tasks is None:
        tasks = groups(incidence)
    jobs = [
        (i, tag, members, [rows[j] for j in members], focal, principal) for i, tag, members in tasks
    ]
    results, verdict, fit_end = _fit_groups(tasks, jobs, view_count, workers, folder, executor)
    patches, links, graph, camera_graph, stats = _main_component(
        results, verdict, view_count, folder
    )
    links_end = time.perf_counter()
    print(
        "Fits",
        len(patches),
        "links",
        len(links),
        "components",
        [len(component["cameras"]) for component in graph],
        "camera only",
        [len(component["cameras"]) for component in camera_graph],
        flush=True,
    )
    if not links:
        raise ValueError("no measurable ties")
    # The tree fixes an initial coordinate frame. Synchronization also uses non-tree edges.
    start, root, used = tree(patches, links)
    tree_solution = fuse(patches, start, view_count)
    transforms, trace, energy = synchronize(start, links, root)
    joint_solution = fuse(patches, transforms, view_count)
    end = time.perf_counter()
    write(folder / "consensus.json", joint_solution[-1])
    write(folder / "sync.json", trace)
    write(
        folder / "edges.json",
        [
            dict(edge, in_tree=edge_index in used, residual=float(energy[edge_index]))
            for edge_index, edge in enumerate(links)
        ],
    )
    for name, solution in [("tree", tree_solution), ("joint", joint_solution)]:
        centers, rotations = solution[:2]
        np.savez(
            folder / (name + ".npz"),
            C=centers,
            R=rotations,
            names=names if names is not None else np.arange(view_count),
            f=focal,
            pp=principal,
        )
    log = dict(
        nproposals=len(tasks),
        nvalid=len([r for r in stats if r["status"] == "ok"]),
        accepted=len(patches),
        nlinks=len(links),
        landmarks_only=sum(edge["ncam"] == 0 for edge in links),
        root=patches[root]["id"],
        component_sizes=[len(component["cameras"]) for component in graph],
        camera_only_sizes=[len(component["cameras"]) for component in camera_graph],
        coverage=int(np.isfinite(joint_solution[0]).all(1).sum()),
        local_s=fit_end - started,
        links_s=links_end - fit_end,
        sync_s=end - links_end,
    )
    write(folder / "merge.json", log)
    print(log, flush=True)
    return tree_solution[:2], joint_solution[:2], log
