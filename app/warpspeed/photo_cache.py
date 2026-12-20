"""Small, explicitly synchronized RGB ring. Preserve both pixels and camera order.

The host holds one decoded image bank. The GPU can consume a ready copy
while a non-blocking stream loads the next one. No call returns a view that
outlives the next request for an image. Surface checks and appearance
correction may request arbitrary camera IDs in between training updates.
"""

from __future__ import annotations

import ctypes

import numpy as np

from .device import cp


def available_ram():
    info = (ctypes.c_uint64 * 8)()
    info[0] = ctypes.sizeof(info)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(info)):
        raise OSError("Cannot verify available host memory")
    return int(info[2])


class PhotoCache:
    def __init__(self, source, slots=4):
        if (
            source.dtype != np.uint8
            or source.ndim != 4
            or source.shape[-1] != 3
            or not source.flags.c_contiguous
        ):
            raise ValueError("Expected a contiguous RGB8 host bank")
        if slots < 2:
            raise ValueError("Need a second transfer slot")
        self.host = source
        self.shape = source.shape
        self.stream = cp.cuda.Stream(non_blocking=True)
        self.frame_bytes = self.host[0].nbytes
        self.staging = cp.cuda.alloc_pinned_memory(slots * self.frame_bytes)
        self.batch = np.frombuffer(
            self.staging, dtype="u1", count=slots * self.frame_bytes
        ).reshape(slots, *source.shape[1:])
        self.gpu = cp.empty(self.batch.shape, "u1")
        self.ready = [cp.cuda.Event(disable_timing=True) for _ in range(slots)]
        self.done = [cp.cuda.Event(disable_timing=True) for _ in range(slots)]
        self.occupied = [False] * slots
        self.read = [False] * slots
        self.location = {}
        self.ids = [None] * slots
        self.cursor = 0
        self.borrowed = None
        self.views = 0
        self.transfers = 0
        self.requests = 0
        self.hits = 0

    def __len__(self):
        return len(self.host)

    def prefetch(self, index):
        index = int(index)
        if not 0 <= index < len(self.host):
            raise IndexError("Camera outside photo bank")
        if index in self.location:
            return self.location[index]
        i = self.cursor
        if i == self.borrowed:
            i = (i + 1) % len(self.ids)
        self.cursor = (i + 1) % len(self.ids)
        # The CPU must not change a source still being copied. The DMA
        # stream must not overwrite a destination still read by training.
        if self.occupied[i]:
            self.ready[i].synchronize()
            del self.location[self.ids[i]]
        if self.read[i]:
            self.stream.wait_event(self.done[i])
            self.read[i] = False
        np.copyto(self.batch[i], self.host[index])
        cp.cuda.runtime.memcpyAsync(
            self.gpu[i].data.ptr,
            self.batch[i].ctypes.data,
            self.frame_bytes,
            cp.cuda.runtime.memcpyHostToDevice,
            self.stream.ptr,
        )
        self.ready[i].record(self.stream)
        self.occupied[i] = True
        self.location[index] = i
        self.ids[i] = index
        self.transfers += 1
        return i

    def __getitem__(self, index):
        cur = cp.cuda.get_current_stream()
        if self.borrowed is not None:
            old = self.borrowed
            self.done[old].record(cur)
            self.read[old] = True
            self.borrowed = None
        self.requests += 1
        self.hits += int(int(index) in self.location)
        i = self.prefetch(index)
        cur.wait_event(self.ready[i])
        self.borrowed = i
        return self.gpu[i]

    def report(self):
        self.stream.synchronize()
        return dict(
            slots=len(self.ids),
            image_bytes=self.host.nbytes,
            resident_image_bytes=self.gpu.nbytes,
            requests=self.requests,
            hits=self.hits,
            transfers=self.transfers,
            transferred_bytes=self.transfers * self.frame_bytes,
        )
