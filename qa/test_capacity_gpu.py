"""Exercise the packed key layout, all legacy IDs and the wide scan overflow guard."""

import unittest

import numpy as np

from warpspeed.engine import Model, cp, grid, module

N = 1 << 21
i32 = np.int32
f32 = np.float32
ID20 = 1 << 20


def every_id(prog):
    """Check all IDs. Use a single rectangle per ID, with an independent tuple-order oracle."""
    rng = np.random.default_rng(1203)
    tile = rng.integers(0, 1 << 14, N, dtype=np.int32)
    depth = rng.integers(0x00800000, 0x7F800000, N, dtype=np.uint32)
    tile[:4096] = 16383
    depth[:4096] = 0x7F7FFFFF
    tile[4096:8192] = 0
    depth[4096:8192] = 0x00800000
    # All equal after the existing two-bit truncation. Numeric ID breaks the tie.
    tile[ID20 - 1024 : ID20 + 1024] = 9200
    depth[ID20 - 1024 : ID20 + 1024] = 0x3F800000 + np.arange(2048, dtype=np.uint32) % 4
    tile[-1] = 16383
    depth[-1] = 0x7F7FFFFF
    assert len(np.unique(tile)) == 16384
    assert np.isfinite(depth.view("f4")).all() and (depth.view("f4") > 0).all()
    ids = np.arange(N, dtype=np.uint32)
    projected = cp.zeros((N, 12), dtype="f4")
    projected[:, 2] = cp.asarray(depth.view("f4"))
    x = tile % 128
    y = tile // 128
    rects = cp.asarray(
        np.column_stack((x, y, np.full(N, (1 << 16) | 1), np.full(N, -1))), dtype="i4"
    )
    ends = cp.arange(1, N + 1, dtype="u8")
    pairs = cp.empty(N, dtype="u8")
    fault = cp.zeros(1, "u4")
    prog.get_function("emit")(
        grid(N),
        (256,),
        (projected, rects, ends, i32(N), i32(128), pairs, i32(21), np.uint32(0), fault),
    )
    assert not int(fault[0])
    raw = pairs.get()
    assert np.array_equal(raw & (N - 1), ids)
    assert np.array_equal(raw >> 50, tile)
    assert np.array_equal((raw >> 21) & ((1 << 29) - 1), depth >> 2)
    pairs.sort()
    ordered = pairs.get()
    assert np.all(ordered[1:] > ordered[:-1])
    order = np.lexsort((ids, depth >> 2, tile))
    assert np.array_equal(ordered & (N - 1), order)
    ranges = cp.zeros((16384, 2), dtype="i4")
    prog.get_function("ranges")(
        grid(N), (256,), (pairs, i32(N), ranges, i32(21), cp.uint64(0), i32(50))
    )
    np.testing.assert_array_equal(pairs.get().astype("u4"), order)
    boundaries = np.r_[0, np.cumsum(np.bincount(tile))]
    assert np.array_equal(ranges.get(), np.column_stack([boundaries[:-1], boundaries[1:]]))
    return dict(
        ids=N,
        sampled_tiles=len(boundaries) - 1,
        first_id=int(ids[0]),
        last_id=int(ids[-1]),
        order_errors=0,
        quantization_shift=2,
        range_errors=0,
        duplicate_keys=0,
    )


def render(prog, indices, *, invalid):
    """Put six contributors at sparse indices in a 3-tile scene, test both replay passes."""
    n = indices[-1] + 1
    which = cp.asarray(indices, "i4")
    w, h = 48, 16
    k = 6
    sh = cp.zeros((48, n), "f4")
    points = cp.zeros((n, 12), "f4")
    # All other rows have zero depth. Four more explicitly exercise the new validity condition.
    z = np.array([1.0, 1.05, 1.07, 1.07, 1.12, 1.08], np.float32)
    world = np.zeros((k, 12), "f4")
    world[:, 0] = (np.array([6, 14, 21, 27, 33, 41]) - 24) * z / 36.0
    world[:, 1] = np.array([0.02, -0.03, -0.06, 0.05, 0.025, 0.015])
    world[:, 2] = z
    world[:, 3] = 0.9
    world[:, 4:7] = np.log(0.086)
    world[:, 8] = 1.0
    points[which] = cp.asarray(world)
    sh[:3, which] = cp.asarray(np.random.default_rng(248).uniform(-1.0, 1.0, (3, k)), dtype="f4")
    if invalid:
        points[1:5, 2] = cp.asarray([np.nan, -np.inf, np.inf, -1.0], dtype="f4")
    projection = cp.zeros((n, 12), "f4")
    boxes = cp.zeros((n, 4), "i4")
    counts = cp.zeros(n, "i4")
    camera = cp.asarray(
        [
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
            1.0,
            36.0,
            36.0,
            24.0,
            8.0,
            1.0e-5,
            1.0,
        ],
        "f4",
    )
    prog.get_function("project")(
        grid(n),
        (256,),
        (
            points,
            sh,
            camera,
            i32(n),
            i32(n),
            i32(3),
            i32(w),
            i32(h),
            projection,
            boxes,
            counts,
            cp.uint64(0),
        ),
    )
    assert np.array_equal(np.flatnonzero(counts.get()), np.array(indices))
    offsets = cp.cumsum(counts, dtype="u8")
    total = int(offsets[-1])
    keys = cp.empty(total, dtype="u8")
    fault = cp.zeros(1, "u4")
    prog.get_function("emit")(
        grid(n),
        (256,),
        (projection, boxes, offsets, i32(n), i32(3), keys, i32(21), np.uint32(0), fault),
    )
    keys.sort()
    packed = keys.get()
    assert np.array_equal(np.unique(packed & ((N) - 1)), np.asarray(indices))
    bounds = cp.zeros((3, 2), "i4")
    prog.get_function("ranges")(
        grid(total), (256,), (keys, i32(total), bounds, i32(21), cp.uint64(0), i32(50))
    )
    pred = cp.zeros((h, w, 4), "f4")
    cutoff = cp.zeros((h, w), "i4")
    grad = cp.zeros((n, 12), "i8")
    vis = cp.zeros((n, 4), "i8")
    residual = cp.asarray(np.random.default_rng(1203).uniform(-0.4, 0.4, (h, w, 4)), dtype="f4")
    residual[:, :, 3] = 0.0
    depths = cp.zeros((1, 1, 2), "f4")
    common = (projection, keys, bounds, i32(w), i32(h))
    raster = common + (depths, i32(1), i32(1), f32(0.27))
    prog.get_function("forward")((3, 1), (256,), raster + (pred, cutoff))
    prog.get_function("backward")((3, 1), (256,), raster + (pred, cutoff, residual, grad, fault))
    assert not int(fault[0])
    prog.get_function("color_visibility")((3, 1), (256,), common + (cutoff, residual, vis))
    out = dict(
        prediction=pred.get(),
        cutoff=cutoff.get(),
        bounds=bounds.get(),
        gradients=grad[which].get().astype("f8") * (2.0**-32),
        final_color_visibility=vis[which].get().astype("f8") * (2.0**-32),
        geometry=projection[which].get(),
    )
    assert all(np.isfinite(v).all() for v in out.values())
    assert np.all(out["gradients"][:, 11] > 0) and np.all(out["final_color_visibility"][:, 3] > 0)
    assert np.array_equal(np.flatnonzero(grad[:, 11].get()), np.array(indices))
    assert np.array_equal(np.flatnonzero(vis[:, 3].get()), np.array(indices))
    return out


class AddressTests(unittest.TestCase):
    def tearDown(self):
        cp.get_default_memory_pool().free_all_blocks()

    def test_every_id_survives_sort(self):
        result = every_id(module())
        self.assertEqual(result["ids"], N)
        self.assertEqual(result["range_errors"], 0)

    def test_projection_backward_and_final_color(self):
        small = render(module(), list(range(6)), invalid=False)
        large = render(module(), [0, ID20 - 1, ID20, ID20 + 1, 1999999, N - 1], invalid=True)
        for key, reference in small.items():
            if key in ("gradients", "final_color_visibility"):
                np.testing.assert_allclose(reference, large[key], rtol=3e-5, atol=2e-5)
            else:
                np.testing.assert_array_equal(reference, large[key])

    def test_huge_footprints_rejected_before_emit(self):
        # The true number is just over 2**32, but the wrapped low word
        # would pass the guard and allow writes beyond the scratch buffer.
        n = 298262
        points = np.zeros((n, 12), dtype="f4")
        points[:, 2] = 1.0
        points[:, 8] = 1.0
        m = Model(points, np.zeros((48, n), dtype="f4"), world=1.0)
        self.assertEqual(m.pair_offsets.dtype, cp.uint64)
        camera = np.array(
            [
                0.0,
                0.0,
                0.0,
                1.0,
                0.0,
                0.0,
                0.0,
                1.0,
                0.0,
                0.0,
                0.0,
                1.0,
                1000.0,
                1000.0,
                960.0,
                960.0,
            ],
            dtype="f4",
        )
        with self.assertRaisesRegex(ValueError, "guarded limit"):
            m.project(camera, 1920, 1920, 3)
        self.assertEqual(int(m.pair_offsets[-1]), n * 14400)
        self.assertGreater(int(m.pair_offsets[-1]), 2**32)
        self.assertEqual(m.sort_keys.size, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
