"""Decide how many overlapping camera groups warrant a local fit."""

import numpy as np


def frontload(tasks, view_count, quota=3):
    """Keep all revisit groups and greedily cover the remaining cameras up to quota.

    Return indices into the proposal list, not camera IDs. The withheld proposals
    stay available if the fast subset fails the connectivity test.
    """
    # All nonlocal returns stay. Cover each view with several candidate local fits.
    membership = np.zeros((len(tasks), view_count), dtype=np.int16)
    for i, (uid, kind, members) in enumerate(tasks):
        membership[i, members] = 1
    scheduled = np.array([kind == "revisit" for _, kind, _ in tasks], dtype=bool)
    proposal_counts = membership[scheduled].sum(0)
    while (proposal_counts < quota).any() and (~scheduled).any():
        score = membership @ np.maximum(quota - proposal_counts, 0)
        score[scheduled] = -1
        best = int(score.argmax())
        if score[best] <= 0:
            break
        scheduled[best] = True
        proposal_counts += membership[best]
    return np.where(scheduled)[0], np.where(~scheduled)[0], proposal_counts


def gate(results, view_count):
    """Return reusable links only when the candidate graph covers the entire scan.

    False means no usable test. A tuple with a false first element means a
    disconnected graph. merge handles both by running the deferred groups.
    """
    # Coverage-only decision. No scoring measurements or camera reference data.
    from .join import connectivity, edges

    patches = [p for d, p in results if p]
    if not patches:
        return False
    camera_hits = np.bincount(np.concatenate([p["cam"] for p in patches]), minlength=view_count)
    if not np.all(camera_hits):
        return False
    links = edges(patches, view_count)
    graph = connectivity(patches, links)
    return (len(graph[0]["cameras"]) == view_count, links, graph)
