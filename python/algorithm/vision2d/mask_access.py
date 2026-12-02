"""Unified access layer for legacy full-frame and compact bbox-cropped instance masks."""
from __future__ import annotations

from typing import Any

import numpy as np


def is_compact(instance: dict[str, Any]) -> bool:
    """Return True when instance["mask"] stores only the bbox crop."""
    return bool(instance.get("_mask_is_crop"))


def mask_of(instance: dict[str, Any]) -> np.ndarray:
    """Return the raw 2D mask array (bbox crop when compact, full crop otherwise)."""
    mask = instance.get("mask")
    if not isinstance(mask, np.ndarray) or mask.ndim != 2:
        raise ValueError("instance['mask'] must be a 2D numpy ndarray")
    return mask


def bounds_of(instance: dict[str, Any]) -> tuple[int, int, int, int] | None:
    """Return the (x, y, w, h) bounding box in crop-image coordinates, or None."""
    bounds = instance.get("_mask_bbox")
    if bounds is None:
        return None
    if not isinstance(bounds, (tuple, list)) or len(bounds) != 4:
        raise ValueError(f"invalid _mask_bbox: {bounds!r}")
    x, y, width, height = (int(v) for v in bounds)
    return (x, y, width, height)


def full_shape_of(instance: dict[str, Any]) -> tuple[int, int]:
    """Return the full crop-image (H, W) shape; raises if compact lacks _mask_full_shape."""
    if is_compact(instance):
        full_shape = instance.get("_mask_full_shape")
        if not isinstance(full_shape, (tuple, list)) or len(full_shape) != 2:
            raise ValueError("compact instance mask requires _mask_full_shape=(H, W)")
        full_h, full_w = int(full_shape[0]), int(full_shape[1])
        if full_h <= 0 or full_w <= 0:
            raise ValueError(f"invalid _mask_full_shape: {full_shape!r}")
        return (full_h, full_w)
    mask = mask_of(instance)
    return (int(mask.shape[0]), int(mask.shape[1]))


def local_bounds_of(instance: dict[str, Any]) -> tuple[int, int, int, int]:
    """Return sliceable (x, y, w, h) bounds inside mask_of(instance)."""
    mask = mask_of(instance)
    bounds = bounds_of(instance)
    if is_compact(instance):
        if bounds is None:
            raise ValueError("compact instance mask requires _mask_bbox")
        _, _, width, height = bounds
        if mask.shape != (height, width):
            raise ValueError(
                f"compact mask shape {mask.shape} does not match _mask_bbox {(width, height)}"
            )
        return (0, 0, width, height)
    if bounds is None:
        return (0, 0, int(mask.shape[1]), int(mask.shape[0]))
    x, y, width, height = bounds
    if width == 0 and height == 0 and x == 0 and y == 0:
        return (0, 0, 0, 0)
    if not (0 <= x <= x + width <= mask.shape[1] and 0 <= y <= y + height <= mask.shape[0]):
        raise ValueError(
            f"legacy _mask_bbox {bounds} exceeds mask shape {mask.shape}"
        )
    return (x, y, width, height)


def view_of(instance: dict[str, Any]) -> np.ndarray:
    """Return a zero-copy 2D view covering the instance bounding box."""
    mask = mask_of(instance)
    x, y, width, height = local_bounds_of(instance)
    if is_compact(instance):
        return mask
    return mask[y:y + height, x:x + width]


def full_of(instance: dict[str, Any]) -> np.ndarray:
    """Return a full crop-image (H, W) mask array, expanding compact masks on demand."""
    mask = mask_of(instance)
    if not is_compact(instance):
        return mask
    full_h, full_w = full_shape_of(instance)
    bounds = bounds_of(instance)
    if bounds is None:
        raise ValueError("compact instance mask requires _mask_bbox")
    x, y, width, height = bounds
    if width == 0 or height == 0:
        return np.zeros((full_h, full_w), dtype=mask.dtype)
    if mask.shape != (height, width):
        raise ValueError(
            f"compact mask shape {mask.shape} does not match _mask_bbox {(width, height)}"
        )
    if not (0 <= x < x + width <= full_w and 0 <= y < y + height <= full_h):
        raise ValueError(
            f"compact _mask_bbox {bounds} exceeds _mask_full_shape {(full_h, full_w)}"
        )
    full = np.zeros((full_h, full_w), dtype=mask.dtype)
    full[y:y + height, x:x + width] = mask
    return full


def validate(instance: dict[str, Any]) -> None:
    """Raise ValueError immediately if mask metadata is inconsistent."""
    mask = mask_of(instance)
    full_h, full_w = full_shape_of(instance)
    bounds = bounds_of(instance)
    if is_compact(instance):
        if bounds is None:
            raise ValueError("compact instance mask requires _mask_bbox")
        x, y, width, height = bounds
        if mask.shape != (height, width):
            raise ValueError(
                f"compact mask shape {mask.shape} does not match _mask_bbox {(width, height)}"
            )
        if width > 0 and height > 0:
            if not (0 <= x < x + width <= full_w and 0 <= y < y + height <= full_h):
                raise ValueError(
                    f"compact _mask_bbox {bounds} exceeds _mask_full_shape {(full_h, full_w)}"
                )
    elif bounds is not None:
        x, y, width, height = bounds
        if not (width == 0 and height == 0 and x == 0 and y == 0):
            if not (0 <= x <= x + width <= full_w and 0 <= y <= y + height <= full_h):
                raise ValueError(
                    f"legacy _mask_bbox {bounds} exceeds mask shape {(full_h, full_w)}"
                )
