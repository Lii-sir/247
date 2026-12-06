"""Rust CPU kernels over borrowed NumPy buffers; optional, per-call fallback.

No model, Torch, process pool or buffer ownership crosses the C ABI. CDLL
releases the GIL while kernels run. Inputs, including read-only/strided views,
are retained until the call returns. No private/global mutable scratch exists.
"""
from ctypes import CDLL, Structure, POINTER, byref, c_void_p, c_size_t, c_ssize_t, c_int32, c_int64, c_uint32
from functools import lru_cache
import os
from pathlib import Path

import numpy as np


class _Mask(Structure):
    _fields_ = [("data", c_void_p), ("width", c_size_t), ("height", c_size_t),
                ("row", c_ssize_t), ("column", c_ssize_t)]


class _Patch(Structure):
    _fields_ = [("mask", _Mask), ("x", c_size_t), ("y", c_size_t)]


class _Component(Structure):
    _fields_ = [("label", c_int32), ("x", c_size_t), ("y", c_size_t),
                ("width", c_size_t), ("height", c_size_t), ("output", c_void_p),
                ("best_rank", c_size_t)]


@lru_cache(maxsize=1)
def _library():
    if os.name != "nt":
        return None
    try:
        dll = CDLL(str(Path(__file__).with_name("native") / "inspection_2d.dll"))
        dll.inspection_2d_abi_version.argtypes = ()
        dll.inspection_2d_abi_version.restype = c_uint32
        if dll.inspection_2d_abi_version() != 1:
            return None
        signatures = {
            "mask_statistics": ([POINTER(_Mask), c_void_p], None),
            "union_patches": ([POINTER(_Patch), c_size_t, c_size_t, c_void_p], None),
            "rank_patches": ([POINTER(_Patch), c_size_t, c_size_t, c_size_t, c_void_p], None),
            "neighbor_groups": ([c_void_p, c_size_t, c_void_p], None),
            "materialize_components": ([c_void_p, c_void_p, c_size_t, c_size_t, POINTER(_Component), c_size_t], None),
            "roi_counts": ([POINTER(_Mask), c_int64, c_int64, c_void_p, c_size_t, c_void_p], None),
            "wire_ports": ([POINTER(_Mask), c_int64, c_int64, c_void_p, c_size_t, c_void_p], None),
            "intersection_count": ([POINTER(_Mask), POINTER(_Mask)], c_size_t),
            "offset_points": ([c_void_p, c_size_t, c_int64, c_int64, c_void_p], None),
            "chip_long_edge": ([c_void_p, c_void_p], None),
        }
        for name, (arguments, result) in signatures.items():
            function = getattr(dll, name)
            function.argtypes, function.restype = arguments, result
        return dll
    except (OSError, AttributeError):
        return None


def available():
    return os.environ.get("YINXKJ_DISABLE_RUST_2D") != "1" and _library() is not None


def _descriptor(array):
    if array.ndim != 2 or array.dtype not in (np.dtype("uint8"), np.dtype("bool")):
        return None
    height, width = array.shape
    return _Mask(array.ctypes.data, width, height, *array.strides)


def mask_statistics(mask):
    """Return (area, x, y, width, height), or None for the original path."""
    if not available():
        return None
    descriptor = _descriptor(mask)
    if descriptor is None:
        return None
    output = np.empty(5, np.uintp)
    _library().mask_statistics(byref(descriptor), output.ctypes.data)
    return tuple(map(int, output))


def union_patches(patches, output):
    """OR validated (array, x, y) patches into a caller-owned bool output."""
    if (not available() or output.ndim != 2 or output.dtype not in (np.uint8, np.bool_)
            or not output.flags.c_contiguous or not output.flags.writeable):
        return False
    records = []
    for mask, x, y in patches:
        descriptor = _descriptor(mask)
        if (descriptor is None or not (0 <= x <= x + mask.shape[1] <= output.shape[1]
                and 0 <= y <= y + mask.shape[0] <= output.shape[0])):
            return False
        records.append(_Patch(descriptor, x, y))
    descriptors = (_Patch * len(records))(*records)
    _library().union_patches(descriptors, len(records), output.shape[1], output.ctypes.data)
    return True


def neighbor_groups(predictions):
    if not available() or len(predictions) < 8:
        return None
    boxes = np.ascontiguousarray([item[2] for item in predictions], dtype=np.int64)
    groups = np.empty(len(predictions), dtype=np.uintp)
    _library().neighbor_groups(boxes.ctypes.data, len(predictions), groups.ctypes.data)
    result = {}
    for group, prediction in zip(groups, predictions):
        result.setdefault(int(group), []).append(prediction)
    return list(result.values())


def rank_patches(patches, output):
    if (not available() or output.ndim != 2 or output.dtype not in (np.uint8, np.int32)
            or not output.flags.c_contiguous or not output.flags.writeable):
        return False
    records = []
    for mask, x, y in patches:
        descriptor = _descriptor(mask)
        if (descriptor is None or not (0 <= x <= x + mask.shape[1] <= output.shape[1]
                and 0 <= y <= y + mask.shape[0] <= output.shape[0])):
            return False
        records.append(_Patch(descriptor, x, y))
    if len(records) > np.iinfo(output.dtype).max:
        return False
    descriptors = (_Patch * len(records))(*records)
    _library().rank_patches(descriptors, len(records), output.shape[1], output.itemsize, output.ctypes.data)
    return True


def materialize_components(labels, stats, ranks, min_area):
    """Build all retained compact masks and determine their winning source rank."""
    if not available():
        return None
    if labels.dtype != np.int32 or not labels.flags.c_contiguous:
        return None
    if ranks is not None:
        if ranks.dtype not in (np.uint8, np.int32) or not ranks.flags.c_contiguous or ranks.shape != labels.shape:
            return None
    records, outputs = [], []
    for label, (x, y, width, height, area) in enumerate(stats[1:], 1):
        if area < min_area:
            continue
        x, y, width, height = map(int, (x, y, width, height))
        if not (0 <= x < x + width <= labels.shape[1] and 0 <= y < y + height <= labels.shape[0]):
            return None
        mask = np.empty((height, width), np.uint8)
        outputs.append((label, mask))
        records.append(_Component(label, x, y, width, height, mask.ctypes.data, 0))
    descriptors = (_Component * len(records))(*records)
    _library().materialize_components(labels.ctypes.data, ranks.ctypes.data if ranks is not None else None,
                                      ranks.itemsize if ranks is not None else 0,
                                      labels.shape[1], descriptors, len(records))
    return {label: (mask, int(record.best_rank)) for (label, mask), record in zip(outputs, descriptors)}


def roi_counts(mask, roi_boxes, offset=(0, 0)):
    if not available():
        return None
    descriptor = _descriptor(mask)
    if descriptor is None:
        return None
    boxes = np.ascontiguousarray(roi_boxes, dtype=np.int64).reshape(-1, 4)
    output = np.empty(len(boxes), dtype=np.uintp)
    _library().roi_counts(byref(descriptor), *map(int, offset), boxes.ctypes.data, len(boxes), output.ctypes.data)
    return output.tolist()


def wire_bending(mask, roi_boxes, min_ratio, mask_offset, output_offset):
    if not available():
        return None
    import cv2
    source = np.asarray(mask)
    binary = source if source.dtype in (np.dtype("uint8"), np.dtype("bool")) else (source > 0).astype(np.uint8)
    descriptor = _descriptor(binary)
    if descriptor is None:
        return None
    boxes = np.ascontiguousarray(roi_boxes, dtype=np.int64).reshape(-1, 4)
    ports = np.empty(11, np.int64)
    mx, my = map(int, mask_offset)
    _library().wire_ports(byref(descriptor), mx, my, boxes.ctypes.data, len(boxes), ports.ctypes.data)
    status, selected, pixels = map(int, ports[:3])
    result = dict(is_valid=False, is_ok=False, mask_ratio=0.0, rectangle=[],
                  status=("empty_mask", "outside_rois", "degenerate_shape", "ambiguous_intersections",
                          "insufficient_intersections", "ports")[status],
                  roi_id=selected + 1 if pixels else None, roi_mask_pixel_count=pixels,
                  covered_mask_pixel_count=0)
    if status != 5:
        return result
    x1, y1, x2, y2 = map(int, boxes[selected])
    hull = cv2.convexHull(ports[3:].astype(np.int32).reshape(4, 2)).reshape(-1, 2)
    if len(hull) != 4 or cv2.contourArea(hull) <= 0:
        result["status"] = "degenerate_shape"
        return result
    left, top = max(x1, mx), max(y1, my)
    right, bottom = min(x2, mx + binary.shape[1]), min(y2, my + binary.shape[0])
    sub = binary[top-my:bottom-my, left-mx:right-mx]
    local_hull = hull - np.array([left-x1, top-y1], dtype=np.int32)
    polygon = np.zeros(sub.shape, np.uint8)
    cv2.fillPoly(polygon, [local_hull], 1)
    covered = int(_library().intersection_count(byref(_descriptor(sub)), byref(_descriptor(polygon))))
    ratio = covered / pixels
    ox, oy = map(int, output_offset)
    result.update(is_valid=True, is_ok=bool(ratio >= min_ratio), mask_ratio=ratio,
                  rectangle=(hull + np.array([x1+ox, y1+oy])).tolist(),
                  covered_mask_pixel_count=covered,
                  status="ok" if ratio >= min_ratio else "bending_out_of_range")
    return result


def offset_points(points, offset):
    if not available():
        return None
    ox, oy = map(int, offset)
    # Python coordinates are unbounded integers; avoid narrowing large offsets.
    if not (-2**62 <= ox < 2**62 and -2**62 <= oy < 2**62):
        return None
    points = np.ascontiguousarray(points, dtype=np.int32).reshape(-1, 2)
    output = np.empty(points.shape, dtype=np.int64)
    _library().offset_points(points.ctypes.data, len(points), ox, oy, output.ctypes.data)
    return output.tolist()


def chip_long_edge(corners):
    """Preserve OpenCV corner order and NumPy float32 length tie-breaking."""
    if not available() or corners.shape != (4, 2) or corners.dtype != np.float32 or not corners.flags.c_contiguous:
        return None
    output = np.empty(2, np.float32)
    _library().chip_long_edge(corners.ctypes.data, output.ctypes.data)
    return output
