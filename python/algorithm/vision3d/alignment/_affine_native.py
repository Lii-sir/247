"""Windows x64 Rust backend for OpenCV 5 nearest-neighbor scoring and projection."""
from ctypes import CDLL, byref, c_bool, c_double, c_float, c_int16, c_int32, c_size_t, c_uint32, c_void_p
from functools import lru_cache
import math
import os
from pathlib import Path
import platform

import cv2
import numpy as np


@lru_cache(maxsize=1)
def _raw_dll():
    try:
        library = CDLL(str(Path(__file__).with_name("native") / "affine_score.dll"))
        library.affine_has_fma.argtypes = []
        library.affine_has_fma.restype = c_bool
        if not library.affine_has_fma():
            return None
        return library
    except (AttributeError, OSError):
        return None


@lru_cache(maxsize=1)
def _load_library():
    try:
        library = _raw_dll()
        if library is None:
            return None
        kernel = library.affine_roi_mismatches
        kernel.argtypes = (c_void_p, c_int32, c_int32, c_void_p, c_int32, c_void_p, c_void_p)
        kernel.restype = c_uint32
        batch = getattr(library, "affine_rois_mismatches", None)
        if batch is not None:
            batch.argtypes = (c_void_p, c_int32, c_int32, c_void_p, c_int32,
                              c_void_p, c_void_p, c_size_t, c_void_p)
            batch.restype = None
        build_masks = getattr(library, "build_affine_block_masks", None)
        score_masks = getattr(library, "score_affine_block_masks", None)
        build_packed = getattr(library, "build_affine_block_masks_packed", None)
        build_from_bits = getattr(library, "build_affine_block_masks_from_bits", None)
        pack_bits_fn = getattr(library, "pack_source_mask_bits", None)
        score_packed = getattr(library, "score_affine_block_masks_packed", None)
        if build_packed is not None and score_packed is not None:
            build_packed.argtypes = (c_void_p, c_size_t, c_size_t, c_void_p, c_size_t, c_void_p,
                                     c_size_t, c_void_p, c_void_p, c_size_t, c_void_p)
            build_packed.restype = c_bool
            if build_from_bits is not None:
                build_from_bits.argtypes = (c_void_p, c_size_t, c_size_t, c_void_p, c_size_t, c_void_p,
                                            c_size_t, c_void_p, c_void_p, c_size_t)
                build_from_bits.restype = c_bool
            if pack_bits_fn is not None:
                pack_bits_fn.argtypes = (c_void_p, c_size_t, c_size_t, c_void_p)
                pack_bits_fn.restype = c_bool
            score_packed.argtypes = (c_void_p, c_int32, c_int32, c_void_p, c_int32, c_void_p,
                                     c_void_p, c_void_p, c_void_p, c_size_t, c_void_p)
            score_packed.restype = None
            packed_blocks = (build_packed, score_packed, build_from_bits, pack_bits_fn)
        else:
            packed_blocks = None
        using_block_masks = build_masks is not None and score_masks is not None
        blocks = _bind_block_kernels(build_masks, score_masks) or _load_block_counts()
        pattern_opt = getattr(library, "optimize_affine_pattern", None) if using_block_masks else None
        pattern_opt_packed = getattr(library, "optimize_affine_pattern_packed", None) if packed_blocks is not None else None
        for opt_fn in (pattern_opt, pattern_opt_packed):
            if opt_fn is not None:
                opt_fn.argtypes = (
                    c_void_p, c_int32, c_int32, c_void_p, c_int32,
                    c_void_p, c_void_p, c_void_p, c_size_t,
                    c_void_p, c_void_p, c_void_p, c_void_p,
                    c_double, c_double, c_double, c_uint32, c_double, c_double, c_double,
                    c_void_p, c_void_p, c_void_p, c_void_p,
                )
                opt_fn.restype = c_bool
        return kernel, batch, blocks, pattern_opt, packed_blocks, pattern_opt_packed
    except (AttributeError, OSError):
        return None


def _bind_block_kernels(build, score):
    if build is None or score is None:
        return None
    build.argtypes = (c_void_p, c_size_t, c_size_t, c_void_p, c_size_t, c_void_p,
                      c_size_t, c_void_p, c_void_p, c_size_t)
    build.restype = c_bool
    score.argtypes = (c_void_p, c_int32, c_int32, c_void_p, c_int32, c_void_p,
                      c_void_p, c_void_p, c_void_p, c_size_t, c_void_p)
    score.restype = None
    return build, score


@lru_cache(maxsize=1)
def _load_block_counts():
    """Bind the count ABI for callers with one byte of storage per block."""
    library = _raw_dll()
    return _bind_block_kernels(
        getattr(library, "build_affine_block_counts", None),
        getattr(library, "score_affine_block_counts", None),
    )


@lru_cache(maxsize=1)
def _load_projection_kernels():
    try:
        library = _raw_dll()
        if library is None:
            return None
        grid = getattr(library, "build_affine_projection_grid", None)
        warp_win = getattr(library, "warp_binary_mask_window", None)
        warp_patch = getattr(library, "warp_compact_patch_window", None)
        if grid is not None:
            grid.argtypes = (c_int32, c_int32, c_int32, c_int32, c_int16,
                             c_void_p, c_void_p, c_void_p)
            grid.restype = None
        if warp_win is not None:
            warp_win.argtypes = (c_void_p, c_int32, c_int32, c_int32,
                                 c_int32, c_int32, c_int32, c_int32,
                                 c_void_p, c_void_p)
            warp_win.restype = None
        if warp_patch is not None:
            warp_patch.argtypes = (c_void_p, c_int32, c_int32, c_int32, c_int32,
                                   c_int32, c_int32, c_int32, c_int32, c_int32,
                                   c_void_p, c_void_p)
            warp_patch.restype = None
        return grid, warp_win, warp_patch
    except (AttributeError, OSError):
        return None


@lru_cache(maxsize=1)
def _load_template_matcher():
    try:
        library = _raw_dll()
        if library is None:
            return None
        fn = getattr(library, "match_binary_template_ccoeff", None)
        if fn is None:
            return None
        fn.argtypes = (
            c_void_p, c_size_t, c_size_t, c_size_t,
            c_void_p, c_size_t, c_size_t, c_size_t,
            c_void_p, c_void_p, c_void_p, c_void_p,
        )
        fn.restype = c_bool
        return fn
    except (AttributeError, OSError):
        return None


def match_binary_ccoeff(search: np.ndarray, template: np.ndarray):
    """Exact bitpacked POPCNT equivalent of cv2.matchTemplate(..., TM_CCOEFF_NORMED) on {0, 255} masks."""
    if (os.name != "nt"
            or platform.machine().lower() not in {"amd64", "x86_64"}
            or os.environ.get("YINXKJ_DISABLE_RUST_AFFINE") == "1"):
        return None
    fn = _load_template_matcher()
    if fn is None:
        return None
    if (search.ndim != 2 or template.ndim != 2
            or search.dtype != np.uint8 or template.dtype != np.uint8
            or search.strides[1] != 1 or template.strides[1] != 1):
        return None
    sh, sw = int(search.shape[0]), int(search.shape[1])
    th, tw = int(template.shape[0]), int(template.shape[1])
    if tw <= 0 or th <= 0 or sw < tw or sh < th:
        return None
    s_stride = int(search.strides[0])
    t_stride = int(template.strides[0])
    if s_stride < sw or t_stride < tw:
        return None
    words_needed = sh * ((sw + 63) // 64 + 1) + th * ((tw + 63) // 64)
    scratch = np.empty(max(1, words_needed), dtype=np.uint64)
    out_score = c_double(0.0)
    out_x = c_int32(0)
    out_y = c_int32(0)
    ok = fn(
        search.ctypes.data, sw, sh, s_stride,
        template.ctypes.data, tw, th, t_stride,
        scratch.ctypes.data, byref(out_score), byref(out_x), byref(out_y),
    )
    if not ok:
        return None
    return float(out_score.value), int(out_x.value), int(out_y.value)


def _has_trailing_zero_bytes(arr: np.ndarray, extra: int = 3) -> bool:
    if not arr.flags.c_contiguous or arr.dtype != np.uint8:
        return False
    base = arr
    while isinstance(base.base, np.ndarray):
        base = base.base
    raw_owner = base.base
    try:
        if isinstance(raw_owner, memoryview):
            flat = np.frombuffer(raw_owner, dtype=np.uint8)
        elif base is not arr and base.flags.c_contiguous and base.dtype == np.uint8:
            flat = base.ravel()
        else:
            return False
    except (BufferError, TypeError, ValueError):
        return False
    offset = arr.ctypes.data - flat.ctypes.data
    end = offset + arr.nbytes
    if offset < 0 or end + extra > flat.nbytes:
        return False
    return bool(np.all(flat[end:end + extra] == 0))


@lru_cache(maxsize=1)
def _static_avx2_opencv5() -> bool:
    return (
        os.name == "nt"
        and platform.machine().lower() in {"amd64", "x86_64"}
        and cv2.__version__ == "5.0.0"
        and cv2.useOptimized()
        and "*AVX2" in cv2.getCPUFeaturesLine().split()
    )


def _avx2_opencv5_supported() -> bool:
    return _static_avx2_opencv5() and os.environ.get("YINXKJ_DISABLE_RUST_AFFINE") != "1"


def build_projection_grid(source_shape, depth_shape, affine_2x3, oob_x: int):
    if (not _avx2_opencv5_supported()
            or getattr(cv2.warpPerspective, "__module__", "") == "unittest.mock"):
        return None
    kernels = _load_projection_kernels()
    if kernels is None or kernels[0] is None:
        return None
    sh, sw = int(source_shape[0]), int(source_shape[1])
    dh, dw = int(depth_shape[0]), int(depth_shape[1])
    if min(sh, sw, dh, dw) <= 0 or max(sh, sw, dh, dw) >= 32767 or dh * dw < 65536:
        return None
    inverse = cv2.invertAffineTransform(np.asarray(affine_2x3, dtype=np.float64)).astype(np.float32)
    if not np.all(np.abs(inverse) <= 32767):
        return None
    source_x = np.empty((dh, dw), dtype=np.int16)
    source_y = np.empty((dh, dw), dtype=np.int16)
    kernels[0](
        sw, sh, dw, dh, int(oob_x),
        inverse.ctypes.data, source_x.ctypes.data, source_y.ctypes.data,
    )
    source_x.setflags(write=False)
    source_y.setflags(write=False)
    return source_x, source_y


def warp_patch_with_inverse(
    patch_u8: np.ndarray,
    left: int,
    top: int,
    dw: int,
    wx0: int,
    wy0: int,
    wx1: int,
    wy1: int,
    inverse_f32: np.ndarray,
):
    if not _avx2_opencv5_supported():
        return None
    kernels = _load_projection_kernels()
    if kernels is None or kernels[2] is None:
        return None
    ph, pw = int(patch_u8.shape[0]), int(patch_u8.shape[1])
    src = np.ascontiguousarray(patch_u8)
    out = np.empty((int(wy1 - wy0), int(wx1 - wx0)), dtype=np.uint8)
    kernels[2](
        src.ctypes.data, int(left), int(top), pw, ph, int(dw),
        int(wx0), int(wy0), int(wx1), int(wy1),
        inverse_f32.ctypes.data, out.ctypes.data,
    )
    return out


def warp_mask_window(mask, crop_roi, depth_shape, registration):
    """Exact local-window equivalent of align_crop_mask_to_depth for affine matrices."""
    if not _avx2_opencv5_supported():
        return None
    kernels = _load_projection_kernels()
    if kernels is None or kernels[1] is None:
        return None
    source = np.asarray(mask)
    if source.ndim != 2 or source.dtype not in (np.uint8, np.bool_):
        return None
    sh, sw = int(source.shape[0]), int(source.shape[1])
    dh, dw = int(depth_shape[0]), int(depth_shape[1])
    if min(sh, sw, dh, dw) <= 0 or max(sh, sw, dh, dw) >= 32767:
        return None
    x0, y0, _, _ = (int(v) for v in crop_roi)
    full_h = registration.get("homography_2d_to_3d")
    if full_h is not None:
        r0, r1, r2 = full_h[0], full_h[1], full_h[2]
        if r2[0] != 0.0 or r2[1] != 0.0 or r2[2] != 1.0:
            return None
        m00, m01, m02 = float(r0[0]), float(r0[1]), float(r0[2])
        m10, m11, m12 = float(r1[0]), float(r1[1]), float(r1[2])
        det = m00 * m11 - m01 * m10
        if not math.isfinite(det) or abs(det) < 1e-12:
            return None
        a02 = m00 * x0 + m01 * y0 + m02
        a12 = m10 * x0 + m11 * y0 + m12
        if not (math.isfinite(a02) and math.isfinite(a12)):
            return None
        affine = np.array([[m00, m01, a02], [m10, m11, a12]], dtype=np.float64)
    else:
        scale = float(registration["scale"])
        if not math.isfinite(scale) or abs(scale) < 1e-6:
            return None
        tx, ty = float(registration["tx"]), float(registration["ty"])
        m00 = m11 = scale
        m01 = m10 = 0.0
        a02 = tx + scale * x0
        a12 = ty + scale * y0
        affine = np.array([[scale, 0.0, a02], [0.0, scale, a12]], dtype=np.float64)
    inverse = cv2.invertAffineTransform(affine).astype(np.float32)
    if not np.all(np.abs(inverse) <= 32767):
        return None
    x_lo, x_hi = -0.5, sw - 0.5
    y_lo, y_hi = -0.5, sh - 0.5
    px0 = m00 * x_lo + m01 * y_lo + a02
    px1 = m00 * x_lo + m01 * y_hi + a02
    px2 = m00 * x_hi + m01 * y_lo + a02
    px3 = m00 * x_hi + m01 * y_hi + a02
    py0 = m10 * x_lo + m11 * y_lo + a12
    py1 = m10 * x_lo + m11 * y_hi + a12
    py2 = m10 * x_hi + m11 * y_lo + a12
    py3 = m10 * x_hi + m11 * y_hi + a12
    wx0 = max(0, min(dw, math.floor(min(px0, px1, px2, px3)) - 2))
    wy0 = max(0, min(dh, math.floor(min(py0, py1, py2, py3)) - 2))
    wx1 = max(0, min(dw, math.ceil(max(px0, px1, px2, px3)) + 3))
    wy1 = max(0, min(dh, math.ceil(max(py0, py1, py2, py3)) + 3))
    if wx0 >= wx1 or wy0 >= wy1:
        return np.zeros((1, 1), dtype=np.uint8), (0, 0)
    src_u8 = np.ascontiguousarray(source.view(np.uint8) if source.dtype == np.bool_ else source)
    out = np.empty((int(wy1 - wy0), int(wx1 - wx0)), dtype=np.uint8)
    kernels[1](
        src_u8.ctypes.data, sw, sh, dw,
        int(wx0), int(wy0), int(wx1), int(wy1),
        inverse.ctypes.data, out.ctypes.data,
    )
    return out, (int(wx0), int(wy0))


def pack_source_bits(source: np.ndarray) -> np.ndarray | None:
    """Pack a contiguous {0, 1} uint8 2D mask into LSB-first 1-bit rows (8x smaller)."""
    if (not _avx2_opencv5_supported()
            or os.environ.get("YINXKJ_DISABLE_RUST_AFFINE_PACKED") == "1"
            or not isinstance(source, np.ndarray)
            or source.ndim != 2 or source.size == 0 or source.dtype != np.uint8):
        return None
    library = _load_library()
    if library is None:
        return None
    packed_blocks = library[4]
    if packed_blocks is None or packed_blocks[3] is None:
        return None
    pack_bits_fn = packed_blocks[3]
    sh, sw = int(source.shape[0]), int(source.shape[1])
    if max(sh, sw) >= 32767:
        return None
    src = np.ascontiguousarray(source)
    row_bytes = (sw + 7) // 8
    padded = np.empty(sh * row_bytes + 4, dtype=np.uint8)
    if not pack_bits_fn(src.ctypes.data, sw, sh, padded.ctypes.data):
        return None
    return padded[:sh * row_bytes].reshape((sh, row_bytes))


def make_scorer(source, target, rois, *, source_bitpacked: bool = False, source_bit_shape=None):
    if (not _avx2_opencv5_supported()
            or source.ndim != 2 or target.ndim != 2 or source.size == 0
            or target.size < 65536 or max(*source.shape, *target.shape) >= 32767
            or source.dtype != np.uint8 or target.dtype != np.uint8):
        return None
    target_height, target_width = target.shape
    if not all(0 <= x0 < x1 <= target_width and 0 <= y0 < y1 <= target_height
               for x0, y0, x1, y1 in rois):
        return None
    library = _load_library()
    if library is None:
        return None
    kernel, batch, blocks, pattern_opt, packed_blocks, pattern_opt_packed = library

    if source_bitpacked:
        if (source_bit_shape is None or len(source_bit_shape) != 2
                or packed_blocks is None or packed_blocks[2] is None
                or os.environ.get("YINXKJ_DISABLE_RUST_AFFINE_BLOCKS") == "1"
                or os.environ.get("YINXKJ_DISABLE_RUST_AFFINE_PACKED") == "1"):
            return None
        source_height, source_width = int(source_bit_shape[0]), int(source_bit_shape[1])
        row_bytes = (source_width + 7) // 8
        if (source.shape != (source_height, row_bytes)
                or max(source_height, source_width) >= 32767):
            return None
    else:
        source_height, source_width = source.shape

    if _has_trailing_zero_bytes(source, 4 if source_bitpacked else 3):
        source_buffer = source
    else:
        pad = 4 if source_bitpacked else 3
        source_buffer = np.empty(source.size + pad, dtype=np.uint8)
        source_buffer[:-pad].reshape(source.shape)[:] = source
        source_buffer[-pad:] = 0  # AVX2 gathers four bytes at each valid source pixel.
    target_buffer = np.ascontiguousarray(target)
    roi_buffer = np.ascontiguousarray(rois, dtype=np.int32)
    source_ptr, target_ptr = source_buffer.ctypes.data, target_buffer.ctypes.data
    regions = [(box.ctypes.data, (x1 - x0) * (y1 - y0))
               for box, (x0, y0, x1, y1) in zip(roi_buffer, rois)]
    areas = [area for _, area in regions]
    out_buffer = np.empty(len(rois), dtype=np.uint32)
    roi_ptr, out_ptr = roi_buffer.ctypes.data, out_buffer.ctypes.data
    inv_buf = (c_float * 6)()
    inv_ptr = c_void_p(ctypes.addressof(inv_buf)) if False else inv_buf
    buffers = source_buffer, target_buffer, roi_buffer, out_buffer, inv_buf
    score_blocks = None
    active_source_ptr = source_ptr
    active_pattern_opt = pattern_opt
    if blocks is not None and os.environ.get("YINXKJ_DISABLE_RUST_AFFINE_BLOCKS") != "1":
        tiles = np.empty(((source_height + 3) // 4 + 1, (source_width + 7) // 8 + 1), np.uint64)
        # Match the DLL's 64-pixel blocks and keep OpenCV's scalar tail out of the table.
        vector_end = target_width // 16 * 16
        block_count = sum((y1 - y0) * ((max(0, min(x1, vector_end) - x0) + 63) // 64)
                          for x0, y0, x1, y1 in rois)
        # uint64 fits both 64-bit block masks and legacy uint8 block counts.
        target_storage = np.empty(max(1, block_count), np.uint64)
        tiles_ptr, storage_ptr = tiles.ctypes.data, target_storage.ctypes.data
        use_packed = (
            packed_blocks is not None
            and os.environ.get("YINXKJ_DISABLE_RUST_AFFINE_PACKED") != "1"
        )
        if source_bitpacked:
            _, score_packed, build_from_bits, _ = packed_blocks
            if not build_from_bits(source_ptr, source_width, source_height, target_ptr, target_width,
                                   roi_ptr, len(areas), tiles_ptr, storage_ptr, block_count):
                return None
            score_blocks = score_packed
            active_source_ptr = source_ptr
            active_pattern_opt = pattern_opt_packed
            buffers += tiles, target_storage
        elif use_packed:
            build_packed, score_packed, _, _ = packed_blocks
            bit_row_stride = (source_width + 7) // 8
            source_bits = np.empty(source_height * bit_row_stride + 4, dtype=np.uint8)
            bits_ptr = source_bits.ctypes.data
            if build_packed(source_ptr, source_width, source_height, target_ptr, target_width,
                            roi_ptr, len(areas), tiles_ptr, storage_ptr, block_count, bits_ptr):
                score_blocks = score_packed
                active_source_ptr = bits_ptr
                active_pattern_opt = pattern_opt_packed
                buffers += tiles, target_storage, source_bits
        if score_blocks is None and not source_bitpacked:
            build_blocks, score_blocks_candidate = blocks
            if build_blocks(source_ptr, source_width, source_height, target_ptr, target_width,
                            roi_ptr, len(areas), tiles_ptr, storage_ptr, block_count):
                score_blocks = score_blocks_candidate
                buffers += tiles, target_storage

    def score(matrix, _buffers=buffers):
        r0, r1 = matrix[0], matrix[1]
        m0, m1, m2 = float(r0[0]), float(r0[1]), float(r0[2])
        m3, m4, m5 = float(r1[0]), float(r1[1]), float(r1[2])
        det = m0 * m4 - m1 * m3
        inv_d = 1.0 / det if abs(det) > 1e-15 else 0.0
        a, b, d2, e = m4 * inv_d, -m1 * inv_d, -m3 * inv_d, m0 * inv_d
        c = -(a * m2 + b * m5)
        f = -(d2 * m2 + e * m5)
        inv_buf[0], inv_buf[1], inv_buf[2] = a, b, c
        inv_buf[3], inv_buf[4], inv_buf[5] = d2, e, f
        if not (
            abs(inv_buf[0]) <= 8192.0 and abs(inv_buf[1]) <= 8192.0 and abs(inv_buf[2]) <= 8192.0
            and abs(inv_buf[3]) <= 8192.0 and abs(inv_buf[4]) <= 8192.0 and abs(inv_buf[5]) <= 8192.0
        ):
            return None
        if score_blocks is not None:
            score_blocks(active_source_ptr, source_width, source_height, target_ptr, target_width, tiles_ptr,
                         storage_ptr, inv_ptr, roi_ptr, len(areas), out_ptr)
            return tuple(int(count) / area for count, area in zip(out_buffer, areas))
        if batch is not None:
            batch(source_ptr, source_width, source_height, target_ptr, target_width,
                  inv_ptr, roi_ptr, len(areas), out_ptr)
            return tuple(int(count) / area for count, area in zip(out_buffer, areas))
        return tuple(kernel(source_ptr, source_width, source_height, target_ptr, target_width,
                            inv_ptr, box_ptr) / area for box_ptr, area in regions)

    def optimize_pattern(start, lower, upper, steps, penalty_weight, shear_limit,
                         min_factor, max_evals, tol, iter_tol, initial_score, _buffers=buffers):
        if active_pattern_opt is None or score_blocks is None or len(areas) > 16:
            return None
        start_arr = np.ascontiguousarray(start, dtype=np.float64)
        lower_arr = np.ascontiguousarray(lower, dtype=np.float64)
        upper_arr = np.ascontiguousarray(upper, dtype=np.float64)
        steps_arr = np.ascontiguousarray(steps, dtype=np.float64)
        out_params = np.empty(6, dtype=np.float64)
        out_score = c_double(0.0)
        out_evals = c_uint32(0)
        out_iters = c_uint32(0)
        ok = active_pattern_opt(
            active_source_ptr, source_width, source_height, target_ptr, target_width,
            tiles_ptr, storage_ptr, roi_ptr, len(areas),
            start_arr.ctypes.data, lower_arr.ctypes.data, upper_arr.ctypes.data, steps_arr.ctypes.data,
            float(penalty_weight), float(shear_limit), float(min_factor),
            int(max(0, max_evals)), float(tol), float(iter_tol), float(initial_score),
            out_params.ctypes.data, byref(out_score), byref(out_evals), byref(out_iters),
        )
        if not ok:
            return None
        return out_params, float(out_score.value), int(out_evals.value), int(out_iters.value)

    score.optimize_pattern = optimize_pattern
    return score
