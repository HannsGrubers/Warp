"""Choose 3D work for a view without changing the scene's mathematical order.

Each step has a logical row order, also used by the exhaustive renderer. At a
storage change we may put the rows next to nearby geometry. The low 32 bits of
keys[physical] give the logical row. reverse[logical] gives its storage slot.
Sorting uses logical IDs even on ties. Growth, reuse, removal and export all
observe the same canonical order as an ordinary run.
"""

from __future__ import annotations

import numpy as np

from .device import cp
from .engine import grid

PAGE = 128
REGIONS = 512


class Atlas:
    """Conservative bounds for groups of at most 128 splats within a 3D region."""

    def __init__(self, model):
        self.training_step = 0
        self.needs_layout = True
        self.n = 0
        self.calls = 0
        self.evaluated = 0
        self.submitted = 0
        self.rebuilds = []
        self.high_address = 0
        self.max_active = 0
        self.rebased = 0
        self.dirty = False
        self.visible = cp.empty(model.capacity, dtype="i4")
        self.keys = cp.empty(model.capacity, dtype="u8")
        self.reverse = cp.empty(model.capacity, dtype="i4")
        self.mapped = False
        self.edges = cp.empty(REGIONS + 1, dtype="i4")
        maxpages = (model.capacity + PAGE - 1) // PAGE + REGIONS
        self.counts = cp.empty(maxpages, dtype="u8")
        self.spans = cp.empty((maxpages, 2), dtype="i4")
        self.boxes = cp.empty((maxpages, 8), dtype="f4")

    def restore(self, m):
        """Undo only our permutation, retaining all updates made since packing."""
        if not self.mapped:
            return
        from .layout import gather_rows

        if m.count != self.n:
            raise RuntimeError("The model changed before restoring its row order.")
        m.clear_last()
        # gather_rows accepts 64-bit keys and reads their low word.
        order = self.reverse[: m.count].astype(cp.uint64)
        self.mapped = False
        gather_rows(m, order)

    def invalidate(self):
        if self.mapped:
            raise RuntimeError("Restore row identity before changing the population")
        self.needs_layout = True

    def layout(self, m, pack=False):
        """Pack before an update or build an indirect view for read-only queries."""
        if self.mapped:
            raise RuntimeError("Cannot overwrite the current row mapping.")
        n = m.count
        order = self.keys[:n]
        m.kernel("morton_keys")(
            grid(n),
            (256,),
            (m.points, np.int32(n), *m.origin, np.float32(1.0 / m.world), order),
        )
        order.sort()
        m.kernel("region_edges")(grid(REGIONS + 1), (256,), (order, np.int32(n), self.edges))
        starts = self.edges.get()
        # Pack only at the beginning of an update. A query during a guard
        # vote must never move global IDs out from under the voter's mask.
        if pack:
            from .layout import gather_rows

            m.clear_last()
            gather_rows(m, order)
            m.kernel("inverse_map")(grid(n), (256,), (order, np.int32(n), self.reverse))
            self.mapped = True
        self.pointer = cp.uint64(0) if pack else self.keys
        sizes = np.diff(starts)
        blocks = (sizes + PAGE - 1) // PAGE
        page_cell = np.repeat(np.arange(REGIONS), blocks)
        first = np.cumsum(blocks) - blocks
        lo = starts[page_cell] + (np.arange(len(page_cell)) - first[page_cell]) * PAGE
        hi = np.minimum(lo + PAGE, starts[page_cell + 1])
        table = np.column_stack((lo, hi)).astype("i4")
        if (
            not len(table)
            or lo[0] != 0
            or hi[-1] != n
            or (hi <= lo).any()
            or not np.array_equal(lo[1:], hi[:-1])
            or len(table) > len(self.spans)
        ):
            raise RuntimeError("Invalid region ownership")
        self.spans[: len(lo)].set(table)
        self.n = n
        self.pages = len(lo)
        self.rebuilds.append(
            dict(
                step=self.training_step,
                rows=n,
                pages=self.pages,
                occupied=int((sizes > 0).sum()),
                largest=int(sizes.max()),
            )
        )
        self.needs_layout = False
        self.dirty = False
        self.refit(m, True)

    def begin(self, m, step):
        """Only an update may move physical rows. Guard masks keep their original IDs."""
        self.training_step = step
        if self.needs_layout or not self.mapped or self.n != m.count:
            self.layout(m, True)

    def refit(self, m, full):
        """Refresh changed bounds before testing another camera, including after a move."""
        m.kernel("fit_pages")(
            (self.pages,),
            (PAGE,),
            (m.points, self.pointer, self.spans, cp.uint64(0) if full else self.counts, self.boxes),
        )
        self.dirty = False

    def project(self, m):
        """Combine visible rows and intersection counts into one prefix scan."""
        if self.needs_layout or self.n != m.count:
            self.layout(m)
        if self.dirty:
            self.refit(m, False)
        i = np.int32
        count = self.pages
        m.kernel("project_pages")(
            (count,),
            (PAGE,),
            (
                m.points,
                m.sh,
                m.camera_params,
                i(m.capacity),
                i(m.degree),
                i(m.width),
                i(m.height),
                m.projected,
                m.tile_rectangles,
                self.boxes,
                self.pointer,
                self.spans,
                m.tile_counts,
                self.counts,
            ),
        )
        cp.cumsum(self.counts[:count], dtype=cp.uint64, out=m.pair_offsets[:count])
        both = int(m.pair_offsets[count - 1])
        m.active = both >> 39
        m.visit = self.visible
        pairs = both & ((1 << 39) - 1)
        if m.active > m.count or m.active > pairs or bool(pairs) != bool(m.active):
            raise ValueError("Invalid packed spatial work totals")
        self.calls += 1
        self.submitted += m.count
        self.evaluated += m.active
        self.high_address += m.count > 2097152
        self.max_active = max(self.max_active, m.active)
        return pairs

    def emit(self, m):
        """Build the physical update list and logical sort keys together."""
        self.rebased += int(m.near_code != 0)
        m.kernel("emit_pages")(
            (self.pages,),
            (PAGE,),
            (
                m.projected,
                m.tile_rectangles,
                np.int32(m.tiles[0]),
                m.sort_keys,
                self.pointer,
                self.spans,
                m.tile_counts,
                m.pair_offsets,
                self.visible,
                np.int32(m.key_bits),
                self.keys if self.mapped else cp.uint64(0),
                m.near_code,
                m.numerical_error,
            ),
        )

    def moved(self):
        self.dirty = True

    def summary(self):
        """Record observed work. Active rows may still be occluded by another row."""
        return dict(
            calls=self.calls,
            eligible=self.submitted,
            intersecting=self.evaluated,
            over_old_limit=self.high_address,
            max_active=self.max_active,
            rebased_views=self.rebased,
            layouts=self.rebuilds,
            active_share=self.evaluated / max(1, self.submitted),
            page_rows=PAGE,
            regions=REGIONS,
        )
