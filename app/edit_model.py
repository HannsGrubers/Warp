"""Non-destructive Gaussian edits. All row IDs are local to one document.

Only changed arrays are copied. History entries share all the others, so
selecting, hiding or locking points does not duplicate the SH coefficients.
The original model, camera poses and training dataset are never written.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from edit_transform import Adjustment
from edit_volume import Volume

from splat_io import _MAX_VERTICES, Cloud

# Keep these bits in sync with project.comp. Only the first five are persisted.
DELETED = 1
HIDDEN = 2
LOCKED = 4
SELECTED = 8
ESTIMATED = 16
INACTIVE = 32
TARGET = 64
EXCLUDED = HIDDEN | DELETED
MAX_LAYERS = 1024
ARRAYS = ("centers", "log_scales", "rotations", "logits", "sh")


@dataclass(frozen=True)
class Layer:
    name: str
    visible: bool = True
    locked: bool = False


@dataclass(frozen=True)
class State:
    cloud: Cloud
    flags: np.ndarray
    membership: np.ndarray
    layers: tuple[Layer, ...]
    active: int = 0
    revision: int = 0
    region: Volume | None = None

    def buffers(self):
        yield self.flags
        yield self.membership
        for name in ARRAYS:
            yield getattr(self.cloud, name)


def subset(cloud, ids):
    """Slice all attributes in the same order, preserving every SH band."""
    return replace(cloud, **{key: getattr(cloud, key)[ids] for key in ARRAYS})


def join(left, right):
    if left.count + right.count > _MAX_VERTICES:
        raise ValueError(f"The combined document exceeds {_MAX_VERTICES:,} splats.")
    return replace(
        left,
        degree=max(left.degree, right.degree),
        **{key: np.concatenate((getattr(left, key), getattr(right, key))) for key in ARRAYS},
    )


class Document:
    """The active state is immutable by convention. Changes are committed atomically."""

    HISTORY_BYTES = 384 * 1024**2
    HISTORY_COUNT = 80

    def __init__(self, state: State, path: Path | None = None):
        self.path = path
        self.disk_tag = None
        self.sources = {state.cloud.path.resolve()}
        self.undo_stack = []
        self.redo_stack = []
        self.serial = self.saved = state.revision
        self.preview = Adjustment()
        self._install(state)

    @classmethod
    def for_scene(cls, scene):
        n = scene.cloud.count
        flags = np.zeros(n, np.uint8)
        if scene.estimated:
            flags[-scene.estimated :] = ESTIMATED
        state = State(scene.cloud, flags, np.zeros(n, "u2"), (Layer(scene.name[:100]),))
        doc = cls(state)
        doc.sources.add(scene.path.resolve())
        return doc

    @property
    def dirty(self):
        return self.saved != self.state.revision or self.preview.changed

    @property
    def layer(self):
        return self.state.layers[self.state.active]

    def _install(self, state):
        previous = getattr(self, "state", None)
        if (
            previous is not None
            and previous.active == state.active
            and all(
                getattr(previous, key) is getattr(state, key)
                for key in ("cloud", "membership", "flags", "layers")
            )
        ):
            # Moving a selection guide leaves every GPU row and cached
            # selection statistic valid, including during undo and redo.
            self.state = state
            self.preview = Adjustment()
            return
        # A locked or hidden layer takes precedence over individual row flags.
        layer_flags = np.array(
            [(0 if v.visible else HIDDEN) | (LOCKED if v.locked else 0) for v in state.layers],
            dtype="u1",
        )
        effective = state.flags | layer_flags[state.membership]
        effective[state.membership != state.active] |= INACTIVE
        editable = (effective & (EXCLUDED | LOCKED | INACTIVE)) == 0
        selected = (effective & SELECTED) != 0
        if np.any(selected & ~editable):
            raise ValueError("Invalid selection on a hidden or protected splat.")
        target = selected if selected.any() else editable
        effective[target] |= TARGET
        self.gpu_flags = effective.astype("u4")
        self.visible = (effective & EXCLUDED) == 0
        self.visible_count = int(np.count_nonzero(self.visible))
        self.selected = selected
        self.selected_count = int(np.count_nonzero(selected))
        self.editable = editable
        self.target = target
        self.target_count = self.selected_count or int(np.count_nonzero(editable))
        self.estimated_count = int(np.count_nonzero(effective & ESTIMATED))
        self.state = state
        self.preview = Adjustment()
        self._bounds = None

    def _trim(self):
        """Limit retained memory by counting distinct allocations, not dataclass references."""
        used = {id(a) for a in self.state.buffers()}
        extra = 0
        for n, (_, state) in enumerate(reversed(self.undo_stack)):
            for a in state.buffers():
                if id(a) not in used:
                    extra += a.nbytes
                    used.add(id(a))
            # One large operation must still be undoable.
            if n >= self.HISTORY_COUNT or (n and extra > self.HISTORY_BYTES):
                del self.undo_stack[: len(self.undo_stack) - n]
                break

    def _commit(self, label, persistent=True, **updates):
        old = self.state
        if persistent:
            self.serial += 1
            updates["revision"] = self.serial
        self._install(replace(old, **updates))
        self.undo_stack.append((label, old))
        self.redo_stack.clear()
        self._trim()
        return True

    def _travel(self, src, dst):
        if not src:
            return False
        label, state = src[-1]
        current = self.state
        self._install(state)
        dst.append((label, current))
        src.pop()
        return True

    def undo(self):
        return self._travel(self.undo_stack, self.redo_stack)

    def redo(self):
        return self._travel(self.redo_stack, self.undo_stack)

    def set_region(self, region):
        """Remember a completed drag as one step, independently of its hit mask."""
        if self.state.region == region:
            return False
        return self._commit("Selection volume", False, region=region)

    def select(self, mask, operation="set"):
        """Combine with the prior selection, always respecting editability."""
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != self.selected.shape:
            raise ValueError("Selection no longer matches the model.")
        marks = mask & self.editable
        if operation == "add":
            marks |= self.selected
        elif operation == "remove":
            marks = self.selected & ~marks
        elif operation == "intersect":
            marks &= self.selected
        elif operation != "set":
            raise ValueError("Unknown selection operation.")
        if np.array_equal(marks, self.selected):
            return False
        flags = self.state.flags & np.uint8(255 - SELECTED)
        flags[marks] |= SELECTED
        return self._commit("Selection", False, flags=flags)

    def mark(self, command):
        """Edit the active layer. Hide and delete never affect locked rows."""
        s = self.state
        flags = s.flags.copy()
        member = s.membership == s.active
        if self.layer.locked or not self.layer.visible:
            raise ValueError("Show and unlock the active layer first.")
        if command in ("delete", "lock", "hide", "isolate"):
            if not self.selected_count:
                raise ValueError("Select some splats first.")
            if command == "isolate":
                flags[self.editable & ~self.selected] |= HIDDEN
            else:
                flags[self.selected] |= {"delete": DELETED, "lock": LOCKED, "hide": HIDDEN}[command]
                flags[self.selected] &= np.uint8(255 - SELECTED)
        else:
            bit = {"unlock": LOCKED, "show": HIDDEN, "restore": DELETED}[command]
            flags[member] &= np.uint8(255 - bit)
        if np.array_equal(s.flags, flags):
            return False
        labels = {"show": "Reveal hidden", "restore": "Restore deleted", "unlock": "Unlock all"}
        return self._commit(labels.get(command, command.title()), flags=flags)

    def change_layer(self, index=None, **fields):
        """Changing the active layer is independent of hiding or renaming it."""
        s = self.state
        index = s.active if index is None else index
        if not 0 <= index < len(s.layers):
            raise ValueError("No such layer.")
        layers = list(s.layers)
        if "name" in fields:
            fields["name"] = fields["name"].strip()[:100]
            if not fields["name"]:
                raise ValueError("Enter a layer name.")
        layers[index] = replace(layers[index], **fields)
        if index == s.active and tuple(layers) == s.layers:
            return False
        flags = s.flags
        if index != s.active or layers[index].locked or not layers[index].visible:
            flags = flags & np.uint8(255 - SELECTED)
        return self._commit(
            "Layer" if fields else "Active layer",
            bool(fields),
            active=index,
            layers=tuple(layers),
            flags=flags,
        )

    def show_layers(self, solo=False):
        """Group visibility changes into one undo step, preserving per-row flags."""
        state = self.state
        layers = tuple(
            replace(layer, visible=not solo or i == state.active)
            for i, layer in enumerate(state.layers)
        )
        if layers == state.layers:
            return False
        return self._commit("Isolate layer" if solo else "Show layers", layers=layers)

    def merge(self):
        """Regroup visible layers, retaining all per-row protection and restore flags."""
        s = self.state
        ids = [i for i, layer in enumerate(s.layers) if layer.visible]
        if len(ids) < 2:
            raise ValueError("Show at least two layers to merge.")
        if any(s.layers[i].locked for i in ids):
            raise ValueError("Unlock the visible layers before merging.")
        # Rows never move. Remap their layer IDs in one pass.
        remap = np.zeros(len(s.layers), dtype="u2")
        layers = [Layer("Merged")]
        for index, layer in enumerate(s.layers):
            if not layer.visible:
                remap[index] = len(layers)
                layers.append(layer)
        return self._commit(
            "Merge layers",
            layers=tuple(layers),
            membership=remap[s.membership],
            active=0,
            flags=s.flags & np.uint8(255 - SELECTED),
        )

    def remove_layer(self):
        s = self.state
        if len(s.layers) == 1:
            raise ValueError("Keep at least one layer.")
        remove = s.membership == s.active
        if remove.all():
            raise ValueError("Keep at least one layer containing splats.")
        if self.layer.locked or np.any(s.flags[remove] & LOCKED):
            raise ValueError("Unlock the layer and its protected splats first.")
        groups = s.membership[~remove].copy()
        groups[groups > s.active] -= 1
        layers = s.layers[: s.active] + s.layers[s.active + 1 :]
        return self._commit(
            "Remove layer",
            cloud=subset(s.cloud, ~remove),
            membership=groups,
            flags=s.flags[~remove],
            layers=layers,
            active=min(s.active, len(layers) - 1),
        )

    def add(self, cloud: Cloud, name=None):
        s = self.state
        if len(s.layers) >= MAX_LAYERS:
            raise ValueError("Too many layers.")
        added = len(s.layers)
        combined = join(s.cloud, cloud)
        flags = np.concatenate((s.flags & np.uint8(255 - SELECTED), np.zeros(cloud.count, "u1")))
        groups = np.concatenate((s.membership, np.full(cloud.count, added, "u2")))
        self.sources.add(cloud.path.resolve())
        return self._commit(
            "Add layer",
            cloud=combined,
            flags=flags,
            membership=groups,
            layers=s.layers + (Layer((name or cloud.path.stem)[:100]),),
            active=added,
        )

    def split(self, duplicate=False):
        s = self.state
        if not self.selected_count:
            raise ValueError("Select some splats first.")
        if len(s.layers) >= MAX_LAYERS:
            raise ValueError("Too many layers.")
        new = len(s.layers)
        if not duplicate and self.selected_count == np.count_nonzero(s.membership == s.active):
            raise ValueError("This selection already fills the layer. Choose Duplicate to copy it.")
        if duplicate:
            if s.cloud.count + self.selected_count > _MAX_VERTICES:
                raise ValueError("Too many splats to duplicate.")
            cloud = join(s.cloud, subset(s.cloud, self.selected))
            groups = np.concatenate((s.membership, np.full(self.selected_count, new, "u2")))
            flags = np.concatenate((s.flags & np.uint8(255 - SELECTED), s.flags[self.selected]))
            label = "Duplicate"
        else:
            flags = s.flags
            cloud = s.cloud
            groups = s.membership.copy()
            groups[self.selected] = new
            label = "Separate"
        name = f"{self.layer.name[:80]} · {label} {new + 1}"
        return self._commit(
            label,
            cloud=cloud,
            flags=flags,
            membership=groups,
            active=new,
            layers=s.layers + (Layer(name),),
        )

    def target_bounds(self, exact=False):
        """Use a practical pivot in scans with far background shells.

        This affects the initial handle position only. Every targeted row
        still receives the same transform, including distant background.
        """
        if not self.target_count:
            raise ValueError("No editable splats in this layer.")
        if exact:
            xyz = self.state.cloud.centers[self.target]
            return xyz.min(0).astype("f8"), xyz.max(0).astype("f8")
        if self._bounds is None:
            mask = self.target
            if self.estimated_count and not self.selected_count:
                captured = mask & ((self.state.flags & ESTIMATED) == 0)
                if captured.any():
                    mask = captured
            ids = np.flatnonzero(mask)
            sample = ids[:: max(1, len(ids) // 100000)]
            xyz = self.state.cloud.centers[sample].astype("f8")
            if len(xyz) > 500 and not self.selected_count:
                # Use the center of the main mass as the default whole-layer
                # pivot, even when distant background extends to just one side.
                center = np.median(xyz, axis=0)
                radius = np.percentile(np.abs(xyz - center), 95, axis=0)
                self._bounds = (center - radius, center + radius)
            else:
                self._bounds = (xyz.min(0), xyz.max(0))
        return self._bounds

    def apply(self, adjustment):
        if not self.target_count:
            raise ValueError("No editable splats in this layer.")
        if not adjustment.changed:
            return False
        cloud = adjustment.apply(self.state.cloud, np.flatnonzero(self.target))
        return self._commit("Transform" if adjustment.spatial else "Appearance", cloud=cloud)
