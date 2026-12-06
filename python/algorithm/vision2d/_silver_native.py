"""Optional native scan for silver outside an axis-aligned boundary."""
from ctypes import CDLL, POINTER, c_double, c_size_t, c_void_p
from functools import lru_cache
from math import ceil, floor
import os
from pathlib import Path
import platform

import numpy as np


@lru_cache(maxsize=1)
def _load_library():
    try:
        return CDLL(str(Path(__file__).with_name("native") / "silver_scan.dll"))
    except OSError:
        return None


@lru_cache(maxsize=1)
def _load_kernel():
    try:
        library = _load_library()
        if library is None:
            return None
        kernel = library.scan_silver_rectangle
        kernel.argtypes = (c_void_p, c_size_t, c_size_t, c_size_t, c_size_t,
                           c_size_t, c_size_t, c_void_p, POINTER(c_size_t))
        kernel.restype = c_size_t
        return kernel
    except AttributeError:
        return None


@lru_cache(maxsize=1)
def _load_continuity_kernel():
    try:
        library = _load_library()
        if library is None:
            return None
        kernel = library.scan_silver_continuity_strips
        kernel.argtypes = (
            c_void_p, c_void_p, c_void_p,
            c_size_t,
            c_size_t, c_size_t, c_size_t, c_size_t,
            c_size_t, c_size_t, c_size_t, c_size_t,
            c_double, c_double,
            c_size_t, c_void_p, c_void_p,
            c_void_p, c_void_p, c_void_p, c_void_p,
        )
        kernel.restype = c_size_t
        return kernel
    except AttributeError:
        return None


@lru_cache(maxsize=8)
def _sector_ray_tables(sector_count: int) -> tuple[np.ndarray, np.ndarray]:
    angles = np.arange(sector_count, dtype=np.float64) * (2.0 * np.pi / sector_count)
    return np.ascontiguousarray(np.cos(angles)), np.ascontiguousarray(np.sin(angles))


def continuity_strip_counts(
    chip: np.ndarray,
    silver: np.ndarray,
    occlusion: np.ndarray,
    outer_box: tuple[int, int, int, int],
    chip_box: tuple[int, int, int, int],
    center: tuple[float, float],
    sector_count: int,
):
    """Native Rust scan of the 4 border strips around a chip bbox."""
    if (os.name != "nt" or platform.machine().lower() not in {"amd64", "x86_64"}
            or os.environ.get("YINXKJ_DISABLE_RUST_SILVER") == "1"
            or sector_count < 4 or sector_count % 2 != 0
            or not (chip.flags.c_contiguous and silver.flags.c_contiguous and occlusion.flags.c_contiguous)
            or chip.itemsize != 1 or silver.itemsize != 1 or occlusion.itemsize != 1):
        return None
    kernel = _load_continuity_kernel()
    if kernel is None:
        return None
    cos_table, sin_table = _sector_ray_tables(sector_count)
    ring_counts = np.zeros(sector_count, dtype=np.uint32)
    silver_counts = np.zeros(sector_count, dtype=np.uint32)
    occ_counts = np.zeros(sector_count, dtype=np.uint32)
    cov_counts = np.zeros(sector_count, dtype=np.uint32)
    total = kernel(
        chip.ctypes.data, silver.ctypes.data, occlusion.ctypes.data,
        int(chip.shape[1]),
        int(outer_box[0]), int(outer_box[1]), int(outer_box[2]), int(outer_box[3]),
        int(chip_box[0]), int(chip_box[1]), int(chip_box[2]), int(chip_box[3]),
        float(center[0]), float(center[1]),
        int(sector_count), cos_table.ctypes.data, sin_table.ctypes.data,
        ring_counts.ctypes.data, silver_counts.ctypes.data,
        occ_counts.ctypes.data, cov_counts.ctypes.data,
    )
    return int(total), ring_counts, silver_counts, occ_counts, cov_counts


def rectangle_pixels(mask: np.ndarray, bounds):
    """Return the silver count and row/column indices of outside pixels."""
    if (os.name != "nt" or platform.machine().lower() not in {"amd64", "x86_64"}
            or os.environ.get("YINXKJ_DISABLE_RUST_SILVER") == "1"
            or not mask.flags.c_contiguous or mask.size < 65_536):
        return None
    kernel = _load_kernel()
    if kernel is None:
        return None

    height, width = mask.shape
    left, top, right, bottom = bounds
    x0, x1 = (min(width, max(0, value)) for value in (ceil(left), floor(right) + 1))
    y0, y1 = (min(height, max(0, value)) for value in (ceil(top), floor(bottom) + 1))
    indices = np.empty(mask.size - (x1 - x0) * (y1 - y0), dtype=np.intp)
    silver = c_size_t()
    outside = kernel(mask.ctypes.data, width, height, x0, x1, y0, y1, indices.ctypes.data, silver)
    rows, columns = np.divmod(indices[:outside], width)
    return silver.value, rows, columns
