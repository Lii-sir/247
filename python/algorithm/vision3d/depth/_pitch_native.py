"""Optional Windows x64 Rust backend for SmartRay pitch projection."""
from ctypes import CDLL, c_bool, c_size_t, c_void_p
from functools import lru_cache
import os
from pathlib import Path
import platform

import numpy as np


@lru_cache(maxsize=1)
def _load_kernels():
    if (os.name != "nt"
            or platform.machine().lower() not in {"amd64", "x86_64"}
            or os.environ.get("YINXKJ_DISABLE_RUST_PITCH") == "1"):
        return None
    try:
        lib = CDLL(str(Path(__file__).with_name("native") / "pitch_correct.dll"))
        lib.pitch_has_sse41.argtypes = []
        lib.pitch_has_sse41.restype = c_bool
        if not lib.pitch_has_sse41():
            return None
        rows = lib.project_pitch_rows_strip
        rows.argtypes = (
            c_void_p, c_void_p, c_size_t, c_size_t, c_size_t, c_size_t,
            c_void_p, c_void_p, c_void_p,
        )
        rows.restype = None
        cols = lib.project_pitch_cols_strip
        cols.argtypes = (
            c_void_p, c_void_p, c_size_t, c_size_t, c_size_t,
            c_void_p, c_void_p, c_void_p,
        )
        cols.restype = None
        return rows, cols
    except (AttributeError, OSError):
        return None


def project_strip_native(
    depth: np.ndarray,
    output: np.ndarray,
    axis: str,
    begin: int,
    end: int,
    packed_lut: np.ndarray,
    shifts: np.ndarray,
):
    """Project one disjoint strip using the native Rust kernel. Returns (in, proj, out) or None."""
    if os.environ.get("YINXKJ_DISABLE_RUST_PITCH") == "1":
        return None
    kernels = _load_kernels()
    if kernels is None:
        return None
    if not (depth.flags.c_contiguous and output.flags.c_contiguous):
        return None
    h, w = depth.shape
    stats = np.empty(3, dtype=np.uint64)
    rows_fn, cols_fn = kernels
    if axis == "rows":
        rows_fn(
            depth.ctypes.data, output.ctypes.data, w, h, int(begin), int(end),
            packed_lut.ctypes.data, shifts.ctypes.data, stats.ctypes.data,
        )
    else:
        cols_fn(
            depth.ctypes.data, output.ctypes.data, w, int(begin), int(end),
            packed_lut.ctypes.data, shifts.ctypes.data, stats.ctypes.data,
        )
    return int(stats[0]), int(stats[1]), int(stats[2])
