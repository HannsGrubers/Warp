"""Read the active adapter's temperature without a process launch at every check.

The training child owns one CUDA device for its lifetime. On Windows the NVIDIA
driver normally supplies NVML. Keep nvidia-smi as the optional-library fallback.
"""

from __future__ import annotations

import atexit
import ctypes
from functools import lru_cache


@lru_cache(maxsize=1)
def _reader(bus: str):
    """Bind by PCI address so CUDA device selection also works on multi-GPU hosts."""
    try:
        # LOAD_LIBRARY_SEARCH_SYSTEM32 avoids looking in a project or user directory.
        lib = ctypes.WinDLL("nvml.dll", winmode=0x800)
        start, close = lib.nvmlInit_v2, lib.nvmlShutdown
        find = lib.nvmlDeviceGetHandleByPciBusId_v2
        get = lib.nvmlDeviceGetTemperature
        start.argtypes = close.argtypes = []
        find.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
        get.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.POINTER(ctypes.c_uint)]
        handle = ctypes.c_void_p()
        address = bus.encode("ascii")
        if start() != 0:
            return None
        atexit.register(close)
        if find(address, ctypes.byref(handle)) != 0 or not handle.value:
            return None
    except (OSError, AttributeError, ValueError, ctypes.ArgumentError):
        return None

    def read():
        value = ctypes.c_uint()
        if get(handle, 0, ctypes.byref(value)) == 0 and 0 < value.value <= 150:
            return float(value.value)
        return None

    return read


def temperature(bus: str, fallback):
    """Preserve the original observation path if the driver cannot supply a reading."""
    try:
        read = _reader(bus) if bus else None
        if read is not None:
            value = read()
            if value is not None:
                return value
    except (OSError, ValueError, ctypes.ArgumentError):
        pass
    return fallback()[1]
