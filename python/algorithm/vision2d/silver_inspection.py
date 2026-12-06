"""Silver overflow and continuity checks for the streaming 2D pipeline.

The original silver-inspection project keeps the geometry independent from
YOLO and Qt.  This module keeps the same property, but accepts the already
decoded YOLO masks used by Bridge.  All masks are crop-local boolean arrays;
the caller supplies the crop box and the detected circle when a boundary is
defined in original-image or circle-relative coordinates.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import json
import hashlib
import os
from pathlib import Path
import threading
from typing import Any, Iterable, Mapping, Sequence

import cv2
import numpy as np
from algorithm.runtime.timing import timed_call, note
from algorithm.vision2d._silver_native import continuity_strip_counts, rectangle_pixels


EPSILON = 1e-6
# Bound retained full-resolution gray images across calibration/parameter edits.
_TEMPLATE_FEATURE_CACHE_MAX_ENTRIES = 4
_template_feature_cache: OrderedDict[tuple[str, str, int, int], "_TemplateFeatureCacheEntry"] = OrderedDict()
_template_feature_cache_lock = threading.RLock()


class CalibrationNotConfiguredError(ValueError):
    """Missing real calibration is not a passing inspection or a fallback boundary."""


@dataclass
class _TemplateFeatureCacheEntry:
    """Shared arrays are read-only; lazy feature initialization is lock-protected."""

    gray: np.ndarray
    width: int
    height: int
    sha256: str
    max_side: int
    max_features: int
    features: tuple[np.ndarray, np.ndarray | None] | None = None


def _key(name: str) -> str:
    return " ".join(str(name).strip().casefold().replace("_", " ").split())


@dataclass(frozen=True)
class Boundary:
    """An allowed silver boundary in the local 2D crop coordinate system."""

    points: tuple[tuple[float, float], ...]
    mode: str = "polygon"
    registration: dict[str, Any] | None = field(default=None, compare=False)
    _rectangle_bounds: tuple[float, float, float, float] | None = field(
        default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        points = np.asarray(self.points, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
            raise ValueError("silver boundary points must be finite 2D coordinates")
        object.__setattr__(self, "points", tuple(tuple(map(float, p)) for p in points))
        if self.mode not in {"polygon", "line", "roi_inset"}:
            raise ValueError("silver boundary mode must be polygon, line or roi_inset")
        if self.mode == "roi_inset":
            if len(points) != 4:
                raise ValueError("ROI inset boundary needs four rectangle vertices")
            left, top = points[0]
            right, bottom = points[2]
            expected = np.array([[left, top], [right, top], [right, bottom], [left, bottom]])
            if right <= left or bottom <= top or not np.array_equal(points, expected):
                raise ValueError("ROI inset boundary must be an ordered axis-aligned rectangle")
            object.__setattr__(self, "_rectangle_bounds", (left, top, right, bottom))
            return
        if len(points) < 3 or (self.mode == "line" and len(points) != 3):
            raise ValueError("silver boundary polygon needs at least 3 points; line needs 3 points")
        if len(np.unique(points, axis=0)) != len(points):
            raise ValueError("silver boundary points cannot repeat")
        if self.mode == "line":
            distance = abs(_cross(points[1] - points[0], points[2] - points[0]))
            distance /= max(np.linalg.norm(points[1] - points[0]), EPSILON)
            if distance <= EPSILON:
                raise ValueError("the inside point of a line boundary cannot be collinear")
            return
        if abs(float(np.sum(_cross(points, np.roll(points, -1, axis=0))))) <= EPSILON:
            raise ValueError("silver boundary area is zero")
        for i in range(len(points)):
            a, b, c = points[i - 1], points[i], points[(i + 1) % len(points)]
            if abs(_cross(b - a, c - b)) <= EPSILON and np.dot(b - a, c - b) < 0:
                raise ValueError("silver boundary contains a folded edge")
            for j in range(i + 1, len(points)):
                if j == i + 1 or (i == 0 and j == len(points) - 1):
                    continue
                if _segments_intersect(
                    points[i], points[(i + 1) % len(points)],
                    points[j], points[(j + 1) % len(points)],
                ):
                    raise ValueError("silver boundary cannot self-intersect")

    def validate_image(self, shape: Sequence[int]) -> None:
        height, width = int(shape[0]), int(shape[1])
        points = np.asarray(self.points)
        if (
            np.any(points < 0)
            or np.any(points[:, 0] > (width if self.mode == "roi_inset" else width - 1))
            or np.any(points[:, 1] > (height if self.mode == "roi_inset" else height - 1))
        ):
            raise ValueError("silver boundary is outside the 2D crop")

    def signed_distance(self, points: Sequence[Sequence[float]]) -> np.ndarray:
        """Return negative distances inside and positive distances outside."""
        query = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        if self._rectangle_bounds is not None:
            left, top, right, bottom = self._rectangle_bounds
            x, y = query.T
            dx = np.maximum(left - x, x - right)
            dy = np.maximum(top - y, y - bottom)
            # Euclidean distance at corners, exactly matching polygon distance;
            # a simple max(dx,dy) would change tolerance/diagnostic semantics.
            return (np.hypot(np.maximum(dx, 0), np.maximum(dy, 0))
                    + np.minimum(np.maximum(dx, dy), 0))
        vertices = np.asarray(self.points)
        if self.mode == "line":
            a, b, inside = vertices
            side = np.sign(_cross(b - a, inside - a))
            return -side * _cross(b - a, query - a) / np.linalg.norm(b - a)

        inside = np.zeros(len(query), dtype=bool)
        minimum = np.full(len(query), np.inf)
        x, y = query.T
        for a, b in zip(vertices, np.roll(vertices, -1, axis=0)):
            edge = b - a
            denominator = np.dot(edge, edge)
            projection = np.clip(((query - a) @ edge) / max(denominator, EPSILON), 0, 1)
            nearest = a + projection[:, None] * edge
            minimum = np.minimum(minimum, np.linalg.norm(query - nearest, axis=1))
            if abs(edge[1]) > EPSILON:
                crossing = ((a[1] > y) != (b[1] > y)) & (
                    x < a[0] + (y - a[1]) * edge[0] / edge[1]
                )
                inside ^= crossing
        return np.where(inside, -minimum, minimum)


def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray | float:
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _on_segment(a: np.ndarray, b: np.ndarray, p: np.ndarray) -> bool:
    return bool(
        abs(_cross(b - a, p - a)) <= EPSILON
        and np.all(p >= np.minimum(a, b) - EPSILON)
        and np.all(p <= np.maximum(a, b) + EPSILON)
    )


def _segments_intersect(
    a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray
) -> bool:
    ab_c, ab_d = _cross(b - a, c - a), _cross(b - a, d - a)
    cd_a, cd_b = _cross(d - c, a - c), _cross(d - c, b - c)
    if ab_c * ab_d < 0 and cd_a * cd_b < 0:
        return True
    return any(
        (
            _on_segment(a, b, c),
            _on_segment(a, b, d),
            _on_segment(c, d, a),
            _on_segment(c, d, b),
        )
    )


@dataclass(frozen=True)
class OverflowSettings:
    silver_class: str = "silver"
    tolerance_px: float = 0.0
    min_area_px: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.silver_class, str) or not self.silver_class.strip():
            raise ValueError("silver_class cannot be empty")
        object.__setattr__(self, "silver_class", self.silver_class.strip())
        if not np.isfinite(self.tolerance_px) or self.tolerance_px < 0:
            raise ValueError("silver overflow tolerance must be non-negative")
        if (
            isinstance(self.min_area_px, bool)
            or not isinstance(self.min_area_px, int)
            or self.min_area_px < 1
        ):
            raise ValueError("silver overflow min_area_px must be a positive integer")


def measure_chip_expansion_overflow(
    instances: Iterable[Mapping[str, Any]],
    image_shape: Sequence[int],
    settings: OverflowSettings,
    chip_class: str = "chip",
    outward_length_px: int = 20,
    min_chip_area_px: int = 100,
    *, mask_cache=None, include_masks: bool = True,
) -> OverflowMeasurement:
    """Measure silver outside expanded axis-aligned chip rectangles."""
    if isinstance(outward_length_px, bool) or int(outward_length_px) < 1:
        raise ValueError("chip expansion outward_length_px must be positive")
    shape = (int(image_shape[0]), int(image_shape[1]))
    cache = mask_cache or _MaskUnionCache(instances, shape)
    chip, chip_count = cache.union((chip_class,))
    if chip_count == 0 or not chip.any():
        raise ValueError(f"no {chip_class} mask was detected")
    components_count, labels, stats, origin = cache.components(chip_class)
    expanded = np.zeros_like(chip)
    for label in range(1, components_count):
        x, y, width, height, area = map(int, stats[label])
        if area < int(min_chip_area_px):
            continue
        distance = int(outward_length_px)
        x1, y1 = max(0, x - distance), max(0, y - distance)
        x2 = min(shape[1], x + width + distance)
        y2 = min(shape[0], y + height + distance)
        expanded[y1:y2, x1:x2] = True
    if not expanded.any():
        raise ValueError(f"no {chip_class} component reached min_chip_area_px")
    silver, silver_count = cache.union((settings.silver_class,))
    if silver_count == 0 or not silver.any():
        raise ValueError(f"no {settings.silver_class} mask was detected")
    outside = silver & ~expanded
    outside_area = int(outside.sum())
    regions: list[dict[str, Any]] = []
    defect_area = 0
    defects = None
    if outside_area:
        count, candidate_labels, stats, _ = cv2.connectedComponentsWithStats(
            outside.astype(np.uint8), 8
        )
        accepted = np.zeros(count, dtype=bool)
        for label in range(1, count):
            x, y, width, height, area = map(int, stats[label])
            if area >= settings.min_area_px:
                accepted[label] = True
                defect_area += area
                regions.append({
                    "area_px": area,
                    "box_xyxy": [x, y, x + width, y + height],
                    "max_outside_distance_px": float(outward_length_px),
                })
        if include_masks or defect_area:
            defects = accepted[candidate_labels]
    elif include_masks:
        defects = np.zeros_like(outside)
    return OverflowMeasurement(
        int(silver.sum()), outside_area, outside_area,
        defect_area, float(outward_length_px if outside_area else 0.0),
        regions, silver.copy() if include_masks else None,
        outside if include_masks else None, defects,
    )


@dataclass
class OverflowMeasurement:
    silver_area_px: int
    outside_area_px: int
    candidate_area_px: int
    defect_area_px: int
    max_outside_distance_px: float
    regions: list[dict[str, Any]]
    silver_mask: np.ndarray | None
    outside_mask: np.ndarray | None
    defect_mask: np.ndarray | None
    _defect_origin: tuple[int, int] = (0, 0)

    def summary(self) -> dict[str, Any]:
        if self.defect_area_px == 0 or self.defect_mask is None:
            contours = ()
        else:
            binary = (self.defect_mask if self.defect_mask.dtype == np.uint8
                      else self.defect_mask.astype(np.uint8))
            contours, _ = cv2.findContours(
                binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE, offset=self._defect_origin
            )
        return {
            "silver_area_px": self.silver_area_px,
            "outside_area_px": self.outside_area_px,
            "candidate_area_px": self.candidate_area_px,
            "defect_area_px": self.defect_area_px,
            "defect_ratio": (
                self.defect_area_px / self.silver_area_px
                if self.silver_area_px
                else 0.0
            ),
            "max_outside_distance_px": self.max_outside_distance_px,
            "regions": self.regions,
            "defect_contours": [cv2.approxPolyDP(contour, 0.5, True).reshape(-1, 2).tolist()
                                for contour in contours if len(contour) >= 3],
        }


def measure_overflow(
    mask: np.ndarray, boundary: Boundary, settings: OverflowSettings,
    *, include_masks: bool = True,
) -> OverflowMeasurement:
    if mask.ndim != 2 or mask.dtype != np.bool_:
        raise ValueError("silver mask must be a 2D boolean array")
    # The allowed polygon may extend beyond the detection ROI. Evaluate the
    # observed mask pixels against the full polygon without clipping its edges.
    rectangle = boundary._rectangle_bounds
    scanned = rectangle_pixels(mask, rectangle) if rectangle is not None else None
    if scanned is None:
        ys, xs = np.nonzero(mask)
        silver_area = len(xs)
    else:
        silver_area, ys, xs = scanned
    distances = np.empty(len(xs), dtype=np.float64)
    for offset in range(0, len(xs), 100_000):
        stop = offset + 100_000
        distances[offset:stop] = boundary.signed_distance(
            np.column_stack((xs[offset:stop], ys[offset:stop]))
        )
    outside_values = distances > EPSILON
    outside = None
    if include_masks:
        outside = np.zeros(mask.shape, dtype=bool)
        outside[ys, xs] = outside_values
    above_tolerance = distances > settings.tolerance_px + EPSILON
    candidate_x, candidate_y = xs[above_tolerance], ys[above_tolerance]
    defects = np.zeros(mask.shape, dtype=bool) if include_masks else None
    defect_origin = (0, 0)
    regions: list[dict[str, Any]] = []
    if candidate_x.size:
        # Keep the full-image 2x2 CCL scan alignment and region ordering while
        # labeling only the extent containing above-tolerance silver pixels.
        left = int(candidate_x.min()) // 2 * 2
        top = int(candidate_y.min()) // 2 * 2
        right, bottom = int(candidate_x.max()) + 1, int(candidate_y.max()) + 1
        candidates = np.zeros((bottom - top, right - left), dtype=np.uint8)
        local_x, local_y = candidate_x - left, candidate_y - top
        candidates[local_y, local_x] = 1
        count, labels, stats, _ = cv2.connectedComponentsWithStats(candidates, 8)
        accepted = np.zeros(count, dtype=bool)
        maximum = np.zeros(count, dtype=np.float64)
        np.maximum.at(maximum, labels[local_y, local_x], distances[above_tolerance])
        for label in range(1, count):
            x, y, width, height, area = map(int, stats[label])
            if area >= settings.min_area_px:
                accepted[label] = True
                regions.append(
                    {
                        "area_px": area,
                        "box_xyxy": [x + left, y + top, x + width + left, y + height + top],
                        "max_outside_distance_px": float(maximum[label]),
                    }
                )
        if include_masks:
            defects[top:bottom, left:right] = accepted[labels]
        elif regions:
            pad_left, pad_top = max(0, left - 1), max(0, top - 1)
            pad_right = min(mask.shape[1], right + 1)
            pad_bottom = min(mask.shape[0], bottom + 1)
            defects = np.zeros((pad_bottom - pad_top, pad_right - pad_left), dtype=np.uint8)
            defects[top - pad_top:bottom - pad_top, left - pad_left:right - pad_left] = accepted[labels]
            defect_origin = (pad_left, pad_top)
    return OverflowMeasurement(
        int(silver_area),
        int(outside_values.sum()),
        int(candidate_x.size),
        sum(region["area_px"] for region in regions),
        float(np.maximum(distances, 0).max()) if len(xs) else 0.0,
        regions,
        mask.copy() if include_masks else None,
        outside,
        defects,
        defect_origin,
    )


@dataclass(frozen=True)
class ContinuitySettings:
    silver_class: str = "silver"
    chip_class: str = "chip"
    occlusion_classes: tuple[str, ...] = ("thin", "bond", "wire")
    outward_length_px: int = 20
    sector_count: int = 72
    min_sector_silver_px: int = 3
    min_sector_coverage: float = 0.01
    min_valid_sector_px: int = 1
    occlusion_dilation_px: int = 0
    min_chip_area_px: int = 100
    min_visible_sector_ratio: float = 0.1

    def __post_init__(self) -> None:
        for field_name in ("silver_class", "chip_class"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} cannot be empty")
            object.__setattr__(self, field_name, value.strip())
        classes = tuple(
            str(value).strip()
            for value in self.occlusion_classes
            if str(value).strip()
        )
        if len(classes) != len({_key(value) for value in classes}):
            raise ValueError("occlusion classes cannot repeat")
        object.__setattr__(self, "occlusion_classes", classes)
        if (
            isinstance(self.outward_length_px, bool)
            or not isinstance(self.outward_length_px, int)
            or self.outward_length_px < 1
        ):
            raise ValueError("outward_length_px must be a positive integer")
        if (
            isinstance(self.sector_count, bool)
            or not isinstance(self.sector_count, int)
            or not 4 <= self.sector_count <= 720
        ):
            raise ValueError("sector_count must be in 4..720")
        if (
            isinstance(self.min_sector_silver_px, bool)
            or not isinstance(self.min_sector_silver_px, int)
            or self.min_sector_silver_px < 1
        ):
            raise ValueError("min_sector_silver_px must be positive")
        if not np.isfinite(self.min_sector_coverage) or not 0 <= self.min_sector_coverage <= 1:
            raise ValueError("min_sector_coverage must be in [0, 1]")
        if (
            isinstance(self.min_valid_sector_px, bool)
            or not isinstance(self.min_valid_sector_px, int)
            or self.min_valid_sector_px < 1
        ):
            raise ValueError("min_valid_sector_px must be positive")
        if (
            isinstance(self.occlusion_dilation_px, bool)
            or not isinstance(self.occlusion_dilation_px, int)
            or self.occlusion_dilation_px < 0
        ):
            raise ValueError("occlusion_dilation_px must be non-negative")
        if (
            isinstance(self.min_chip_area_px, bool)
            or not isinstance(self.min_chip_area_px, int)
            or self.min_chip_area_px < 1
        ):
            raise ValueError("min_chip_area_px must be positive")
        if not np.isfinite(self.min_visible_sector_ratio) or not 0 <= self.min_visible_sector_ratio <= 1:
            raise ValueError("min_visible_sector_ratio must be in [0, 1]")


@dataclass
class ContinuityMeasurement:
    chip_area_px: int
    ring_area_px: int
    silver_area_px: int
    occluded_area_px: int
    valid_area_px: int
    covered_sector_count: int
    valid_sector_count: int
    ignored_sector_count: int
    missing_sector_count: int
    center_xy: tuple[float, float]
    sectors: list[dict[str, Any]]
    chips: list[dict[str, Any]]
    chip_mask: np.ndarray | None
    ring_mask: np.ndarray | None
    silver_mask: np.ndarray | None
    occlusion_mask: np.ndarray | None
    missing_mask: np.ndarray | None

    @property
    def is_disconnected(self) -> bool | None:
        if self.valid_sector_count == 0:
            return None
        return self.missing_sector_count > 0

    def summary(self) -> dict[str, Any]:
        return {
            "chip_area_px": self.chip_area_px,
            "ring_area_px": self.ring_area_px,
            "silver_area_px": self.silver_area_px,
            "occluded_area_px": self.occluded_area_px,
            "valid_area_px": self.valid_area_px,
            "covered_sector_count": self.covered_sector_count,
            "valid_sector_count": self.valid_sector_count,
            "ignored_sector_count": self.ignored_sector_count,
            "missing_sector_count": self.missing_sector_count,
            "coverage_ratio": (
                self.covered_sector_count / self.valid_sector_count
                if self.valid_sector_count
                else None
            ),
            "center_xy": self.center_xy,
            "sectors": self.sectors,
            "chips": self.chips,
        }


def _union_masks_with_bounds(
    instances: Iterable[Mapping[str, Any]], names: Iterable[str], shape: tuple[int, int]
) -> tuple[np.ndarray, int, tuple[int, int, int, int] | None]:
    from algorithm.vision2d import _inspection_native as native
    wanted = {_key(name) for name in names}
    mask = np.zeros(shape, dtype=bool)
    count = 0
    all_bounded = True
    min_x, min_y = shape[1], shape[0]
    max_x = max_y = 0
    patches = []
    for item in instances:
        if _key(str(item.get("class_name", ""))) not in wanted:
            continue
        candidate = item.get("mask")
        if not isinstance(candidate, np.ndarray):
            continue
        bounds = item.get("_mask_bbox")
        if item.get("_mask_is_crop"):
            if tuple(item.get("_mask_full_shape", ())) != shape or bounds is None:
                raise ValueError("YOLO mask shape does not match the 2D crop")
            x, y, width, height = bounds
            if candidate.shape != (height, width):
                raise ValueError("YOLO mask shape does not match the 2D crop")
            # Match NumPy slice clipping, including legacy out-of-range bounds.
            target = mask[y:y+height, x:x+width]
            if target.shape != candidate.shape:
                target |= candidate > 0  # preserve the original broadcasting error
            patches.append((candidate, x, y))
        else:
            if candidate.shape != shape:
                raise ValueError("YOLO mask shape does not match the 2D crop")
            if bounds is None:
                patches.append((candidate, 0, 0))
                all_bounded = False
            else:
                x, y, width, height = bounds
                region = np.s_[y:y+height, x:x+width]
                sy, sx = slice(y, y+height).indices(shape[0]), slice(x, x+width).indices(shape[1])
                patches.append((candidate[region], sx[0], sy[0]))
        if bounds is not None and width > 0 and height > 0:
            min_x = min(min_x, int(x))
            min_y = min(min_y, int(y))
            max_x = max(max_x, int(x + width))
            max_y = max(max_y, int(y + height))
        count += 1
    if not native.union_patches(patches, mask):
        for candidate, x, y in patches:
            height, width = candidate.shape
            mask[y:y+height, x:x+width] |= candidate > 0
    if count == 0:
        union_bounds: tuple[int, int, int, int] | None = (0, 0, 0, 0)
    elif all_bounded:
        union_bounds = (min_x, min_y, max_x - min_x, max_y - min_y) if max_x > min_x and max_y > min_y else (0, 0, 0, 0)
    else:
        union_bounds = None
    return mask, count, union_bounds


def _union_masks(
    instances: Iterable[Mapping[str, Any]], names: Iterable[str], shape: tuple[int, int]
) -> tuple[np.ndarray, int]:
    mask, count, _ = _union_masks_with_bounds(instances, names, shape)
    return mask, count


class _MaskUnionCache:
    """One inspection owns this cache; never retain it across input images."""
    def __init__(self, instances, shape):
        self.instances = tuple(instances)
        self.shape = shape
        self.unions = {}
        self.union_bounds = {}
        self.component_cache = {}

    def union(self, names):
        key = tuple(sorted({_key(name) for name in names}))
        if key not in self.unions:
            mask, count, bounds = _union_masks_with_bounds(self.instances, key, self.shape)
            self.unions[key] = (mask, count)
            self.union_bounds[key] = bounds
        return self.unions[key]

    def components(self, name):
        key = _key(name)
        if key not in self.component_cache:
            mask, _ = self.union((name,))
            known_bounds = self.union_bounds.get((key,))
            if known_bounds is not None:
                bx, by, bw, bh = known_bounds
                if bw > 0 and bh > 0:
                    rx, ry, width, height = cv2.boundingRect(mask[by:by+bh, bx:bx+bw].astype(np.uint8))
                    x, y = (bx + rx, by + ry) if width and height else (0, 0)
                else:
                    x = y = width = height = 0
            else:
                x, y, width, height = cv2.boundingRect(mask.astype(np.uint8))
            # Keep the global 2x2 CCL scan alignment and component order.
            left, top = x // 2 * 2, y // 2 * 2
            local = mask[top:y+height, left:x+width].astype(np.uint8)
            count, labels, stats, _ = cv2.connectedComponentsWithStats(local, 8)
            stats = stats.copy()
            stats[1:, cv2.CC_STAT_LEFT] += left
            stats[1:, cv2.CC_STAT_TOP] += top
            self.component_cache[key] = count, labels, stats, (left, top)
        return self.component_cache[key]


def _outer_boxes_overlap(boxes: Sequence[Sequence[int]]) -> bool:
    for i in range(len(boxes)):
        ax1, ay1, ax2, ay2 = boxes[i]
        for j in range(i + 1, len(boxes)):
            bx1, by1, bx2, by2 = boxes[j]
            if ax1 < bx2 and bx1 < ax2 and ay1 < by2 and by1 < ay2:
                return True
    return False


def _disjoint_chip_components(instances: Sequence[Mapping[str, Any]], chip_class: str):
    """Return exact CCL-ordered chip components without running full-crop CCL when instances are already single disjoint components."""
    wanted = _key(chip_class)
    chips = []
    for item in instances:
        if _key(str(item.get("class_name", ""))) != wanted:
            continue
        mask = item.get("mask")
        bounds = item.get("_mask_bbox")
        area = item.get("_mask_area_px")
        if (not isinstance(mask, np.ndarray) or bounds is None or area is None
                or item.get("_mask_binary_255") is not True):
            return None
        x, y, width, height = (int(v) for v in bounds)
        if width <= 0 or height <= 0 or int(area) <= 0:
            continue
        first_row = mask[0] if item.get("_mask_is_crop") else mask[y, x:x + width]
        if not np.any(first_row):
            return None
        first_x = x + int(np.argmax(first_row > 0))
        chips.append(((y, first_x), (x, y, width, height), int(area)))
    if not chips:
        return None
    # Verify pairwise 8-connected disjointness (bboxes separated by at least 1 empty pixel).
    for i in range(len(chips)):
        ax, ay, aw, ah = chips[i][1]
        for j in range(i + 1, len(chips)):
            bx, by, bw, bh = chips[j][1]
            if ax <= bx + bw and bx <= ax + aw and ay <= by + bh and by <= ay + ah:
                return None
    chips.sort(key=lambda item: item[0])
    return [(bounds, area) for _, bounds, area in chips]


def _measure_chip_ring_strips(
    chip_union: np.ndarray,
    silver: np.ndarray,
    occlusion: np.ndarray,
    settings: ContinuitySettings,
    chip_index: int,
    component_bounds: tuple[int, int, int, int],
    component_area_px: int,
) -> dict[str, Any]:
    """Fast strip-only path for include_masks=False when chip outer rings do not overlap."""
    height, width = chip_union.shape
    x1, y1, box_width, box_height = component_bounds
    x2, y2 = x1 + box_width, y1 + box_height
    distance = settings.outward_length_px
    outer_x1, outer_x2 = max(0, x1 - distance), min(width, x2 + distance)
    outer_y1, outer_y2 = max(0, y1 - distance), min(height, y2 + distance)

    center = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
    native = continuity_strip_counts(
        chip_union, silver, occlusion,
        (outer_x1, outer_y1, outer_x2, outer_y2),
        (x1, y1, x2, y2),
        center,
        settings.sector_count,
    )
    if native is not None:
        ring_area_px, ring_counts, silver_counts, occluded_counts, covered_counts = native
        if ring_area_px == 0:
            raise ValueError(f"chip component {chip_index} has no valid outer ring")
        silver_area_px = int(silver_counts.sum())
        occluded_area_px = int(occluded_counts.sum())
    else:
        strips = (
            (outer_y1, y1, outer_x1, outer_x2),
            (y2, outer_y2, outer_x1, outer_x2),
            (y1, y2, outer_x1, x1),
            (y1, y2, x2, outer_x2),
        )
        ys_parts = []
        xs_parts = []
        sil_parts = []
        occ_parts = []
        for sy0, sy1, sx0, sx1 in strips:
            if sy0 >= sy1 or sx0 >= sx1:
                continue
            sl = np.s_[sy0:sy1, sx0:sx1]
            ring = ~chip_union[sl]
            ry, rx = np.nonzero(ring)
            if not ry.size:
                continue
            ys_parts.append(ry + sy0)
            xs_parts.append(rx + sx0)
            sil_parts.append(silver[sl][ry, rx])
            occ_parts.append(occlusion[sl][ry, rx])
        if not ys_parts:
            raise ValueError(f"chip component {chip_index} has no valid outer ring")

        yy = np.concatenate(ys_parts).astype(np.float64)
        xx = np.concatenate(xs_parts).astype(np.float64)
        is_silver = np.concatenate(sil_parts)
        is_occlusion = np.concatenate(occ_parts)
        is_covered = is_silver | is_occlusion

        angles = (np.arctan2(yy - center[1], xx - center[0]) + 2 * np.pi) % (2 * np.pi)
        indices = np.floor(angles / (2 * np.pi) * settings.sector_count).astype(np.int32)
        ring_counts = np.bincount(indices, minlength=settings.sector_count)
        silver_counts = np.bincount(indices[is_silver], minlength=settings.sector_count)
        covered_counts = np.bincount(indices[is_covered], minlength=settings.sector_count)
        occluded_counts = np.bincount(indices[is_occlusion], minlength=settings.sector_count)
        ring_area_px = int(yy.size)
        silver_area_px = int(np.count_nonzero(is_silver))
        occluded_area_px = int(np.count_nonzero(is_occlusion))

    sectors: list[dict[str, Any]] = []
    covered_count = valid_count = ignored_count = missing_count = 0
    for index in range(settings.sector_count):
        ring_px = valid_px = int(ring_counts[index])
        silver_px, occluded_px = int(silver_counts[index]), int(occluded_counts[index])
        covered_px = int(covered_counts[index])
        coverage = covered_px / valid_px if valid_px else None
        visible_ratio = valid_px / ring_px if ring_px else 0.0
        if valid_px < settings.min_valid_sector_px:
            status = "insufficient"
        else:
            valid_count += 1
            covered = (
                covered_px >= settings.min_sector_silver_px
                and coverage >= settings.min_sector_coverage
            )
            status = "covered" if covered else "missing"
            if covered:
                covered_count += 1
            else:
                missing_count += 1
        sectors.append(
            {
                "chip_index": chip_index,
                "index": index,
                "angle_start_deg": index * 360 / settings.sector_count,
                "angle_end_deg": (index + 1) * 360 / settings.sector_count,
                "ring_px": ring_px,
                "valid_px": valid_px,
                "silver_px": silver_px,
                "occluded_px": occluded_px,
                "covered_px": covered_px,
                "visible_ratio": visible_ratio,
                "coverage": coverage,
                "status": status,
            }
        )
    return {
        "center_xy": center,
        "chip_area_px": int(component_area_px),
        "bbox_xyxy": [x1, y1, x2, y2],
        "outer_bbox_xyxy": [outer_x1, outer_y1, outer_x2, outer_y2],
        "ring_area_px": ring_area_px,
        "silver_area_px": silver_area_px,
        "occluded_area_px": occluded_area_px,
        "valid_area_px": ring_area_px,
        "covered_sector_count": covered_count,
        "valid_sector_count": valid_count,
        "ignored_sector_count": ignored_count,
        "missing_sector_count": missing_count,
        "sectors": sectors,
    }


def _measure_chip_component(
    component: np.ndarray,
    chip_union: np.ndarray,
    silver: np.ndarray,
    occlusion: np.ndarray,
    settings: ContinuitySettings,
    chip_index: int,
    *,
    compact_masks: bool = False,
    include_masks: bool = True,
    component_origin: tuple[int, int] = (0, 0),
    component_bounds: tuple[int, int, int, int] | None = None,
    component_area_px: int | None = None,
) -> dict[str, Any]:
    height, width = chip_union.shape
    ox, oy = component_origin
    if component_bounds is None:
        ys, xs = np.nonzero(component)
        xs, ys = xs + ox, ys + oy
        if len(xs) == 0:
            raise ValueError(f"chip component {chip_index} has no pixels")
        x1, x2 = int(xs.min()), int(xs.max()) + 1
        y1, y2 = int(ys.min()), int(ys.max()) + 1
    else:
        # The caller already owns exact CCL stats for this tight component.
        x1, y1, box_width, box_height = component_bounds
        x2, y2 = x1 + box_width, y1 + box_height
    distance = settings.outward_length_px
    outer_x1, outer_x2 = max(0, x1 - distance), min(width, x2 + distance)
    outer_y1, outer_y2 = max(0, y1 - distance), min(height, y2 + distance)

    local_slice = np.s_[outer_y1:outer_y2, outer_x1:outer_x2]
    local_ring = np.ones((outer_y2 - outer_y1, outer_x2 - outer_x1), dtype=bool)
    local_ring[y1 - outer_y1:y2 - outer_y1, x1 - outer_x1:x2 - outer_x1] = False
    local_ring &= ~chip_union[local_slice]
    if not local_ring.any():
        raise ValueError(f"chip component {chip_index} has no valid outer ring")

    center = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
    local_occlusion = local_ring & occlusion[local_slice]
    local_silver = local_ring & silver[local_slice]
    # Silver hidden by a configured wire/bond/thin mask still counts as
    # present. Only pixels with neither silver nor an occlusion mask are
    # missing continuity coverage.
    local_covered = local_ring & (silver[local_slice] | occlusion[local_slice])
    # Sector angles are only needed inside this chip's expanded rectangle.
    # Computing them for the whole 5MP camera frame would allocate several
    # hundred MB for every piece in a streaming pipeline.
    # Only ring pixels contribute. Count their sectors once instead of
    # allocating and scanning five masks per sector (normally 72 times).
    ring_y, ring_x = np.nonzero(local_ring)
    yy = ring_y.astype(np.float64) + outer_y1
    xx = ring_x.astype(np.float64) + outer_x1
    angles = (np.arctan2(yy - center[1], xx - center[0]) + 2 * np.pi) % (2 * np.pi)
    indices = np.floor(angles / (2 * np.pi) * settings.sector_count).astype(np.int32)
    ring_counts = np.bincount(indices, minlength=settings.sector_count)
    silver_counts = np.bincount(
        indices[local_silver[ring_y, ring_x]], minlength=settings.sector_count
    )
    covered_counts = np.bincount(
        indices[local_covered[ring_y, ring_x]], minlength=settings.sector_count
    )
    occluded_counts = np.bincount(
        indices[local_occlusion[ring_y, ring_x]], minlength=settings.sector_count
    )
    missing_sectors = np.zeros(len(ring_counts), dtype=bool)
    sectors: list[dict[str, Any]] = []
    covered_count = valid_count = ignored_count = missing_count = 0
    for index in range(settings.sector_count):
        ring_px = valid_px = int(ring_counts[index])
        silver_px, occluded_px = int(silver_counts[index]), int(occluded_counts[index])
        covered_px = int(covered_counts[index])
        coverage = covered_px / valid_px if valid_px else None
        visible_ratio = valid_px / ring_px if ring_px else 0.0
        if valid_px < settings.min_valid_sector_px:
            status = "insufficient"
        else:
            valid_count += 1
            covered = (
                covered_px >= settings.min_sector_silver_px
                and coverage >= settings.min_sector_coverage
            )
            status = "covered" if covered else "missing"
            if covered:
                covered_count += 1
            else:
                missing_count += 1
                missing_sectors[index] = True
        sectors.append(
            {
                "chip_index": chip_index,
                "index": index,
                "angle_start_deg": index * 360 / settings.sector_count,
                "angle_end_deg": (index + 1) * 360 / settings.sector_count,
                "ring_px": ring_px,
                "valid_px": valid_px,
                "silver_px": silver_px,
                "occluded_px": occluded_px,
                "covered_px": covered_px,
                "visible_ratio": visible_ratio,
                "coverage": coverage,
                "status": status,
            }
        )
    local_chip = np.zeros(local_ring.shape, dtype=bool)
    left, top = max(outer_x1, ox), max(outer_y1, oy)
    right, bottom = min(outer_x2, ox + component.shape[1]), min(outer_y2, oy + component.shape[0])
    local_chip[top-outer_y1:bottom-outer_y1, left-outer_x1:right-outer_x1] = component[top-oy:bottom-oy, left-ox:right-ox]
    masks: dict[str, Any] = {
        "chip_mask": local_chip,
        "ring_mask": local_ring,
        "silver_mask": local_silver,
        "occlusion_mask": local_occlusion,
    }
    if include_masks:
        local_missing_mask = np.zeros(local_ring.shape, dtype=bool)
        local_missing_mask[ring_y, ring_x] = (
            missing_sectors[indices] & ~local_covered[ring_y, ring_x]
        )
        masks["missing_mask"] = local_missing_mask
    if compact_masks:
        masks["_mask_origin"] = (outer_x1, outer_y1)
    else:
        # Preserve the direct helper's existing full-image mask contract.
        for name, local in list(masks.items()):
            full = np.zeros(chip_union.shape, dtype=bool)
            full[local_slice] = local
            masks[name] = full
    return {
        **masks,
        "center_xy": center,
        "chip_area_px": int(component.sum()) if component_area_px is None else int(component_area_px),
        "bbox_xyxy": [x1, y1, x2, y2],
        "outer_bbox_xyxy": [outer_x1, outer_y1, outer_x2, outer_y2],
        "ring_area_px": int(local_ring.sum()),
        "silver_area_px": int(local_silver.sum()),
        "occluded_area_px": int(local_occlusion.sum()),
        "valid_area_px": int(local_ring.sum()),
        "covered_sector_count": covered_count,
        "valid_sector_count": valid_count,
        "ignored_sector_count": ignored_count,
        "missing_sector_count": missing_count,
        "sectors": sectors,
    }


def measure_continuity(
    instances: Iterable[Mapping[str, Any]],
    image_shape: Sequence[int],
    settings: ContinuitySettings,
    *, mask_cache=None, include_masks: bool = True,
) -> ContinuityMeasurement:
    shape = (int(image_shape[0]), int(image_shape[1]))
    cache = mask_cache or _MaskUnionCache(instances, shape)
    chip, chip_count = cache.union((settings.chip_class,))
    if chip_count == 0 or not chip.any():
        raise ValueError(f"no {settings.chip_class} mask was detected")
    silver, silver_count = cache.union((settings.silver_class,))
    if silver_count == 0 or not silver.any():
        raise ValueError(f"no {settings.silver_class} mask was detected")
    occlusion, _ = cache.union(settings.occlusion_classes)
    if settings.occlusion_dilation_px:
        diameter = settings.occlusion_dilation_px * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter))
        occlusion = cv2.dilate(occlusion.astype(np.uint8), kernel) > 0

    fast_chips = None if include_masks else _disjoint_chip_components(cache.instances, settings.chip_class)
    use_strip_fast_path = False
    if fast_chips is not None:
        filtered = [(bounds, area) for bounds, area in fast_chips if area >= settings.min_chip_area_px]
        if filtered:
            dist = settings.outward_length_px
            h_img, w_img = shape
            outer_boxes = [
                (max(0, x - dist), max(0, y - dist), min(w_img, x + bw + dist), min(h_img, y + bh + dist))
                for (x, y, bw, bh), _ in filtered
            ]
            use_strip_fast_path = not _outer_boxes_overlap(outer_boxes)

    components: list[dict[str, Any]] = []
    if use_strip_fast_path:
        for (x, y, width, height), area in filtered:
            components.append(
                _measure_chip_ring_strips(
                    chip,
                    silver,
                    occlusion,
                    settings,
                    len(components) + 1,
                    (x, y, width, height),
                    area,
                )
            )
    else:
        count, labels, stats, (label_x, label_y) = cache.components(settings.chip_class)
        for label in range(1, count):
            area = int(stats[label, cv2.CC_STAT_AREA])
            if area < settings.min_chip_area_px:
                continue
            x, y, width, height = map(int, stats[label, :4])
            components.append(
                _measure_chip_component(
                    labels[y-label_y:y-label_y+height, x-label_x:x-label_x+width] == label,
                    chip,
                    silver,
                    occlusion,
                    settings,
                    len(components) + 1,
                    compact_masks=True,
                    include_masks=include_masks,
                    component_origin=(x, y),
                    component_bounds=(x, y, width, height),
                    component_area_px=area,
                )
            )
    if not components:
        raise ValueError("no chip component reached min_chip_area_px")
    x0 = min(item["outer_bbox_xyxy"][0] for item in components)
    y0 = min(item["outer_bbox_xyxy"][1] for item in components)
    x1 = max(item["outer_bbox_xyxy"][2] for item in components)
    y1 = max(item["outer_bbox_xyxy"][3] for item in components)
    if include_masks:
        mask_names = ("chip_mask", "ring_mask", "silver_mask", "occlusion_mask", "missing_mask")
        merged = {name: np.zeros(shape, dtype=bool) for name in mask_names}
        for item in components:
            x, y = item["_mask_origin"]
            height, width = item["ring_mask"].shape
            for name in mask_names:
                merged[name][y:y + height, x:x + width] |= item[name]
        chip_mask, ring_mask, silver_mask, occlusion_mask, missing_mask = (
            merged[name] for name in mask_names
        )
        counted = [merged[name][y0:y1, x0:x1] for name in mask_names[:4]]
        chip_area_px = int(np.count_nonzero(counted[0]))
        ring_area_px = int(np.count_nonzero(counted[1]))
        silver_area_px = int(np.count_nonzero(counted[2]))
        occluded_area_px = int(np.count_nonzero(counted[3]))
        valid_area_px = int(np.count_nonzero(counted[1] & ~counted[3]))
    else:
        chip_mask = ring_mask = silver_mask = occlusion_mask = missing_mask = None
        if use_strip_fast_path or len(components) == 1:
            chip_area_px = sum(item["chip_area_px"] for item in components)
            ring_area_px = sum(item["ring_area_px"] for item in components)
            silver_area_px = sum(item["silver_area_px"] for item in components)
            occluded_area_px = sum(item["occluded_area_px"] for item in components)
            valid_area_px = ring_area_px - occluded_area_px
        else:
            count_names = ("chip_mask", "ring_mask", "silver_mask", "occlusion_mask")
            local_shape = (y1 - y0, x1 - x0)
            merged_local = {name: np.zeros(local_shape, dtype=bool) for name in count_names}
            for item in components:
                x, y = item["_mask_origin"]
                height, width = item["ring_mask"].shape
                for name in count_names:
                    merged_local[name][y - y0:y - y0 + height, x - x0:x - x0 + width] |= item[name]
            chip_area_px = int(np.count_nonzero(merged_local["chip_mask"]))
            ring_area_px = int(np.count_nonzero(merged_local["ring_mask"]))
            silver_area_px = int(np.count_nonzero(merged_local["silver_mask"]))
            occluded_area_px = int(np.count_nonzero(merged_local["occlusion_mask"]))
            valid_area_px = int(np.count_nonzero(
                merged_local["ring_mask"] & ~merged_local["occlusion_mask"]
            ))
    centers = np.asarray([item["center_xy"] for item in components], dtype=float)
    weights = np.asarray([item["chip_area_px"] for item in components], dtype=float)
    center = tuple(map(float, np.average(centers, axis=0, weights=weights)))
    chips = [
        {
            key: value
            for key, value in item.items()
            if key
            not in {"chip_mask", "ring_mask", "silver_mask", "occlusion_mask", "missing_mask", "_mask_origin"}
        }
        for item in components
    ]
    return ContinuityMeasurement(
        chip_area_px,
        ring_area_px,
        silver_area_px,
        occluded_area_px,
        valid_area_px,
        sum(item["covered_sector_count"] for item in components),
        sum(item["valid_sector_count"] for item in components),
        sum(item["ignored_sector_count"] for item in components),
        sum(item["missing_sector_count"] for item in components),
        center,
        [sector for item in components for sector in item["sectors"]],
        chips,
        chip_mask,
        ring_mask,
        silver_mask,
        occlusion_mask,
        missing_mask,
    )


def _points_from_config(
    boundary: Mapping[str, Any],
    *,
    crop_box: Sequence[int],
    circle: Sequence[int] | None,
) -> list[tuple[float, float]]:
    points = boundary.get("points", boundary.get("boundary_points"))
    if not isinstance(points, (list, tuple)) or len(points) < 3:
        raise ValueError("silver boundary.points must contain at least three points")
    raw = np.asarray(points, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != 2:
        raise ValueError("silver boundary.points must be an N x 2 array")
    coordinate_system = str(
        boundary.get("coordinate_system", boundary.get("coordinates", "local"))
    ).strip().casefold()
    x1, y1 = float(crop_box[0]), float(crop_box[1])
    if coordinate_system in {"local", "crop", "roi"}:
        converted = raw
    elif coordinate_system in {"image", "original", "full"}:
        converted = raw - np.asarray([x1, y1])
    elif coordinate_system in {"circle", "circle_relative", "normalized_circle"}:
        if circle is None or len(circle) != 3 or int(circle[2]) <= 0:
            raise ValueError("circle-relative silver boundary requires a detected circle")
        cx, cy, radius = map(float, circle)
        converted = np.column_stack((cx + raw[:, 0] * radius, cy + raw[:, 1] * radius))
        converted -= np.asarray([x1, y1])
    else:
        raise ValueError(
            "silver boundary.coordinate_system must be local, image, or circle"
        )
    return [tuple(map(float, point)) for point in converted]


def _decode_image(data: bytes, path: str | Path) -> np.ndarray:
    encoded = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR) if encoded.size else None
    if image is None:
        raise ValueError(f"unable to read silver boundary template: {path}")
    return image


def _extract_sift_features(
    gray: np.ndarray,
    max_side: int,
    max_features: int,
) -> tuple[np.ndarray, np.ndarray | None]:
    height, width = gray.shape[:2]
    scale = min(1.0, max_side / max(width, height))
    resized = cv2.resize(
        gray,
        (max(1, round(width * scale)), max(1, round(height * scale))),
        interpolation=cv2.INTER_AREA,
    ) if scale < 1 else gray
    detector = cv2.SIFT_create(nfeatures=max_features)
    keypoints, descriptors = detector.detectAndCompute(resized, None)
    coordinates = np.asarray(
        [keypoint.pt for keypoint in keypoints], dtype=np.float64
    ).reshape(-1, 2)
    coordinates *= [width / resized.shape[1], height / resized.shape[0]]
    return coordinates, descriptors


def _validate_template_size(boundary: Mapping[str, Any], width: int, height: int) -> None:
    calibrated_size = boundary.get("template_size")
    if calibrated_size is not None and list(map(int, calibrated_size)) != [width, height]:
        raise ValueError("silver boundary template dimensions changed after calibration")


def _get_template(
    template_path: str | Path,
    boundary: Mapping[str, Any],
) -> _TemplateFeatureCacheEntry:
    """Validate the current bytes and reuse the decoded template for this cache key."""
    path = Path(template_path).expanduser().resolve()
    max_side = int(boundary.get("max_image_side", 2400))
    max_features = int(boundary.get("max_features", 10000))
    expected_digest = boundary.get("template_sha256")

    # Keep hashing on every use so a cached entry never bypasses calibration
    # integrity checks, including edits that preserve the file's timestamp.
    # Do I/O and hashing before the lock so a slow read cannot block all callers.
    encoded = timed_call("silver_template_read_ms", path.read_bytes)
    digest = timed_call(
        "silver_template_hash_ms", lambda: hashlib.sha256(encoded).hexdigest()
    )
    key = (os.path.normcase(str(path)), digest, max_side, max_features)
    with _template_feature_cache_lock:
        cached = timed_call(
            "silver_template_cache_lookup_ms", _template_feature_cache.get, key
        )
        if cached is not None:
            _validate_template_size(boundary, cached.width, cached.height)
            if expected_digest is not None and digest != str(expected_digest):
                raise ValueError("silver boundary template image changed after calibration")
            _template_feature_cache.move_to_end(key)
            return cached

        template = timed_call("silver_template_decode_ms", _decode_image, encoded, path)
        height, width = template.shape[:2]
        _validate_template_size(boundary, width, height)
        if expected_digest is not None and digest != str(expected_digest):
            raise ValueError("silver boundary template image changed after calibration")

        gray = timed_call("silver_template_gray_ms", cv2.cvtColor,
                          template, cv2.COLOR_BGR2GRAY)
        gray.setflags(write=False)
        entry = _TemplateFeatureCacheEntry(
            gray=gray,
            width=width,
            height=height,
            sha256=digest,
            max_side=max_side,
            max_features=max_features,
        )
        _template_feature_cache[key] = entry
        _template_feature_cache.move_to_end(key)
        while len(_template_feature_cache) > _TEMPLATE_FEATURE_CACHE_MAX_ENTRIES:
            _template_feature_cache.popitem(last=False)
        return entry


def _get_template_features(
    template: _TemplateFeatureCacheEntry,
) -> tuple[np.ndarray, np.ndarray | None]:
    # Delaying extraction until matching preserves the existing fallback for
    # SIFT errors without allowing invalid calibration to enter that fallback.
    with _template_feature_cache_lock:
        cache_hit = template.features is not None
        if not cache_hit:
            coordinates, descriptors = timed_call(
                "silver_template_sift_ms", _extract_sift_features,
                template.gray, template.max_side, template.max_features,
            )
            coordinates.setflags(write=False)
            if descriptors is not None:
                descriptors.setflags(write=False)
            template.features = coordinates, descriptors
        note("silver_template_cache", hit=cache_hit,
             max_image_side=template.max_side, max_features=template.max_features,
             template_features=len(template.features[0]))
        return template.features


def _registered_template_points(
    image: np.ndarray,
    boundary: Mapping[str, Any],
    *,
    return_registration: bool = False,
    target_gray: np.ndarray | None = None,
):
    """Map template points per image, optionally using unchanged points on failure."""
    template_path = boundary.get("template_path")
    points = boundary.get("template_points", boundary.get("points"))
    if not template_path or not isinstance(points, (list, tuple)) or len(points) < 3:
        raise CalibrationNotConfiguredError("银浆边界尚未标定：需要模板图和至少三个按顺序标定的边界点")
    template_features = timed_call(
        "silver_template_prepare_ms", _get_template, template_path, boundary
    )
    template_size = [template_features.width, template_features.height]
    template_digest = boundary.get("template_sha256")
    calibrated = Boundary(tuple(tuple(point) for point in points),
                          str(boundary.get("mode", "polygon")))
    calibrated.validate_image(template_features.gray.shape[:2])
    registration = {
        "method": "sift_ransac", "status": "ok", "is_valid": True,
        "fallback_used": False, "matches": 0, "inliers": 0, "inlier_ratio": 0.0,
        "template_name": Path(template_path).name, "template_size": template_size,
        "template_sha256": template_digest,
    }
    try:
        result = _match_template_points(
            image, template_features, boundary, registration,
            target_gray=target_gray,
        )
        Boundary(tuple(result), calibrated.mode).validate_image(image.shape[:2])
    except (ValueError, cv2.error) as exc:
        if not boundary.get("fallback_to_template_points", False):
            raise
        # These are target ORIGINAL-image coordinates, not crop coordinates.
        # Keep calibration integrity errors above outside the fallback path.
        result = _fallback_template_points(boundary, image.shape[:2], registration, str(exc))
        note("silver_fallback", reason=str(exc), matches=registration["matches"], inliers=registration["inliers"])
    return (result, registration) if return_registration else result


def _fallback_template_points(
    calibration: Mapping[str, Any], image_shape: Sequence[int],
    registration: dict[str, Any], reason: str,
) -> list[tuple[float, float]]:
    boundary = Boundary(tuple(tuple(point) for point in calibration.get(
        "template_points", calibration.get("points", []))),
        str(calibration.get("mode", "polygon")))
    boundary.validate_image(image_shape)
    registration.pop("reprojection_error_px", None)
    registration.update({
        "method": "template_points_fallback", "status": "fallback",
        "is_valid": False, "fallback_used": True,
        "message": f"使用模板原始边界点回退，未使用配准结果：{reason}",
        "homography_template_to_image": np.eye(3).tolist(),
    })
    return list(boundary.points)


def _match_template_points(
    image: np.ndarray,
    template_features: _TemplateFeatureCacheEntry,
    boundary: Mapping[str, Any],
    registration: dict[str, Any],
    *,
    target_gray: np.ndarray | None = None,
) -> list[tuple[float, float]]:
    """Estimate a fresh transform and preserve matching statistics on failure."""
    points = boundary.get("template_points", boundary.get("points"))
    template_points_features, template_descriptors = timed_call(
        "silver_template_features_ms", _get_template_features, template_features
    )
    if target_gray is None:
        target_gray = timed_call("silver_target_gray_ms", cv2.cvtColor, image, cv2.COLOR_BGR2GRAY)
    elif target_gray.ndim != 2 or target_gray.shape != image.shape[:2]:
        raise ValueError("precomputed silver target grayscale does not match the source image")
    max_side = int(boundary.get("max_image_side", 2400))
    target_points_features, target_descriptors = timed_call(
        "silver_target_sift_ms", _extract_sift_features,
        target_gray, max_side, int(boundary.get("max_features", 10000)),
    )
    note("silver_features", template_features=len(template_points_features),
         target_features=len(target_points_features), max_image_side=max_side)
    if template_descriptors is None or target_descriptors is None:
        raise ValueError("silver boundary template has insufficient features")
    matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=80))
    pairs = timed_call("silver_flann_match_ms", matcher.knnMatch, template_descriptors, target_descriptors, k=2)
    ratio = float(boundary.get("ratio_threshold", 0.7))
    good = [
        pair[0]
        for pair in pairs
        if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance
    ]
    unique: dict[int, Any] = {}
    for match in sorted(good, key=lambda item: item.distance):
        unique.setdefault(match.trainIdx, match)
    good = list(unique.values())
    registration["matches"] = len(good)
    min_matches = int(boundary.get("min_matches", 11))
    if len(good) < min_matches:
        raise ValueError(f"silver boundary template matches are insufficient: {len(good)} / {min_matches}")
    source = template_points_features[[match.queryIdx for match in good]]
    destination = target_points_features[[match.trainIdx for match in good]]
    matrix, inlier_mask = timed_call("silver_ransac_ms", cv2.findHomography,
        source,
        destination,
        cv2.RANSAC,
        float(boundary.get("ransac_threshold", 5.0)),
    )
    if (matrix is None or inlier_mask is None or not np.isfinite(matrix).all()
            or np.linalg.matrix_rank(matrix) < 3):
        raise ValueError("silver boundary template homography is invalid")
    inliers = int(inlier_mask.ravel().sum())
    min_inliers = int(boundary.get("min_inliers", 8))
    inlier_ratio = inliers / len(good)
    registration.update({"inliers": inliers, "inlier_ratio": float(inlier_ratio)})
    if inliers < min_inliers or inlier_ratio < float(boundary.get("min_inlier_ratio", 0.25)):
        raise ValueError(
            "silver boundary template registration is unreliable: "
            f"inliers={inliers}/{len(good)} (minimum {min_inliers}), "
            f"inlier_ratio={inlier_ratio:.3f} "
            f"(minimum {float(boundary.get('min_inlier_ratio', 0.25)):.3f})"
        )
    source_points = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
    denominators = np.column_stack((source_points[:, 0], np.ones(len(source_points)))) @ matrix[2]
    if (np.any(np.abs(denominators) < 1e-10)
            or np.min(denominators) * np.max(denominators) < 0):
        raise ValueError("silver boundary crosses the projective horizon")
    mapped = timed_call("silver_points_project_ms", cv2.perspectiveTransform, source_points, matrix).reshape(-1, 2)
    if not np.isfinite(mapped).all():
        raise ValueError("silver boundary template points are invalid")
    result = [tuple(map(float, point)) for point in mapped]
    selected = inlier_mask.ravel().astype(bool)
    reprojection = cv2.perspectiveTransform(source.astype(np.float32).reshape(-1, 1, 2), matrix).reshape(-1, 2)
    error = float(np.mean(np.linalg.norm(reprojection[selected] - destination[selected], axis=1)))
    registration.update({
        "reprojection_error_px": error,
        "homography_template_to_image": matrix.tolist(),
    })
    return result


def _roi_inset_boundary(raw: Mapping[str, Any], crop_box: Sequence[int],
                        circle: Sequence[float] | None, image_shape: Sequence[int]) -> Boundary:
    """Reuse the existing detection crop without any image/template processing."""
    box = np.asarray(crop_box, dtype=np.float64)
    if box.shape != (4,) or not np.isfinite(box).all():
        raise ValueError("ROI inset boundary requires a finite crop box")
    x1, y1, x2, y2 = box
    width, height = x2-x1, y2-y1
    if x1 < 0 or y1 < 0 or width <= 0 or height <= 0 or len(image_shape) < 2 or (height, width) != tuple(image_shape[:2]):
        raise ValueError("ROI inset crop box must match the detection image shape")
    unit = str(raw.get("inset_unit", "px")).strip().casefold()
    if unit not in {"px", "radius_ratio"}:
        raise ValueError("silver ROI inset_unit must be px or radius_ratio")
    values = raw.get("insets")
    if not isinstance(values, Mapping) or any(name not in values for name in ("left", "top", "right", "bottom")):
        raise ValueError("silver ROI insets must configure left, top, right and bottom")
    offsets = []
    for name in ("left", "top", "right", "bottom"):
        value = values[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value < 0:
            raise ValueError(f"silver ROI inset {name} must be finite and non-negative")
        offsets.append(float(value))
    if unit == "radius_ratio":
        if circle is None or len(circle) != 3 or not np.isfinite(circle).all() or circle[2] <= 0:
            raise ValueError("radius_ratio silver ROI insets require a valid detected circle")
        offsets = [value * float(circle[2]) for value in offsets]
    left, top, inset_right, inset_bottom = offsets
    right, bottom = width-inset_right, height-inset_bottom
    if right <= left or bottom <= top:
        raise ValueError("silver ROI insets leave no positive boundary width or height")
    return Boundary(((left, top), (right, top), (right, bottom), (left, bottom)), "roi_inset",
                    {"method": "roi_inset", "status": "ok", "is_valid": True,
                     "fallback_used": False})


def build_boundary(
    config: Mapping[str, Any],
    *,
    crop_box: Sequence[int],
    circle: Sequence[int] | None,
    image_shape: Sequence[int],
    image: np.ndarray | None = None,
    target_gray: np.ndarray | None = None,
    base_dir: str | Path | None = None,
) -> Boundary | None:
    raw = config.get("boundary") if isinstance(config, Mapping) else None
    if not isinstance(raw, Mapping):
        return None
    if str(raw.get("mode", "")).strip().casefold() == "roi_inset":
        return _roi_inset_boundary(raw, crop_box, circle, image_shape)
    calibration = raw
    calibration_path = raw.get("calibration_path")
    if calibration_path:
        path = Path(str(calibration_path)).expanduser()
        if not path.is_absolute() and base_dir is not None:
            path = Path(base_dir).expanduser() / path
        if not path.is_file():
            raise CalibrationNotConfiguredError(f"银浆边界标定文件不存在：{path}")
        data = timed_call("silver_calibration_read_ms", lambda: json.loads(path.read_text(encoding="utf-8-sig")))
        if not isinstance(data, dict):
            raise ValueError("silver calibration file must contain an object")
        calibration = {**data, **{key: value for key, value in raw.items() if key != "calibration_path"}}
        if "template_path" in calibration and not Path(str(calibration["template_path"])).is_absolute():
            calibration["template_path"] = str(path.parent / str(calibration["template_path"]))
    if calibration.get("template_path"):
        if base_dir is not None and not Path(str(calibration["template_path"])).is_absolute():
            calibration = {
                **calibration,
                "template_path": str(Path(base_dir).expanduser() / str(calibration["template_path"])),
            }
        if image is None:
            raise ValueError("silver boundary template registration needs the source image")
        mapped, registration = timed_call("silver_template_registration_ms", _registered_template_points,
                                           image, calibration, return_registration=True,
                                           target_gray=target_gray)
        points = [
            (float(point[0]) - float(crop_box[0]), float(point[1]) - float(crop_box[1]))
            for point in mapped
        ]
    else:
        points = _points_from_config(calibration, crop_box=crop_box, circle=circle)
        registration = {"method": "fixed_points", "status": "ok", "is_valid": True}
    boundary = Boundary(
        tuple(points),
        str(calibration.get("mode", calibration.get("boundary_mode", "polygon")))
        .strip()
        .casefold(),
        registration=registration,
    )
    return boundary


def _int_config(config: Mapping[str, Any], key: str, default: int) -> int:
    value = config.get(key, default)
    return int(value)


def _float_config(config: Mapping[str, Any], key: str, default: float) -> float:
    return float(config.get(key, default))


def overflow_settings(config: Mapping[str, Any]) -> OverflowSettings:
    return OverflowSettings(
        silver_class=str(config.get("silver_class", "silver")),
        tolerance_px=_float_config(config, "tolerance_px", 0.0),
        min_area_px=_int_config(config, "min_area_px", 1),
    )


def continuity_settings(config: Mapping[str, Any]) -> ContinuitySettings:
    classes = config.get("occlusion_classes", ("thin", "bond", "wire"))
    if isinstance(classes, str):
        classes = tuple(item.strip() for item in classes.split(",") if item.strip())
    elif isinstance(classes, (list, tuple)):
        classes = tuple(str(item) for item in classes)
    else:
        raise ValueError("silver continuity occlusion_classes must be a list or comma string")
    return ContinuitySettings(
        silver_class=str(config.get("silver_class", "silver")),
        chip_class=str(config.get("chip_class", "chip")),
        occlusion_classes=classes,
        outward_length_px=_int_config(config, "outward_length_px", 20),
        sector_count=_int_config(config, "sector_count", 72),
        min_sector_silver_px=_int_config(config, "min_sector_silver_px", 3),
        min_sector_coverage=_float_config(config, "min_sector_coverage", 0.01),
        min_valid_sector_px=_int_config(config, "min_valid_sector_px", 1),
        occlusion_dilation_px=_int_config(config, "occlusion_dilation_px", 0),
        min_chip_area_px=_int_config(config, "min_chip_area_px", 100),
        min_visible_sector_ratio=_float_config(config, "min_visible_sector_ratio", 0.1),
    )


@dataclass(frozen=True)
class PreparedBoundary:
    """Image-only boundary work, safe to compute before YOLO masks exist."""
    boundary: Boundary | None
    error: str | None = None
    calibration_missing: bool = False


def prepare_boundary(
    config: Mapping[str, Any] | None,
    *,
    crop_box: Sequence[int],
    circle: Sequence[float] | None,
    image_shape: Sequence[int],
    image: np.ndarray | None = None,
    target_gray: np.ndarray | None = None,
    base_dir: str | Path | None = None,
) -> PreparedBoundary:
    settings = dict(config or {})
    overflow = settings.get("overflow")
    if not isinstance(overflow, Mapping) and not isinstance(settings.get("continuity"), Mapping):
        return PreparedBoundary(None)
    overflow = dict(overflow or {})
    raw = overflow.get("boundary")
    if isinstance(raw, Mapping) and str(raw.get("mode", "")).strip().casefold() in {
        "chip_expansion", "chip_expand", "chip"
    }:
        return PreparedBoundary(None)
    try:
        boundary = timed_call("silver_boundary_build_ms", build_boundary,
                              overflow, crop_box=crop_box, circle=circle,
                              image_shape=image_shape, image=image,
                              target_gray=target_gray, base_dir=base_dir)
        return PreparedBoundary(boundary)
    except (OSError, ValueError, TypeError, json.JSONDecodeError, cv2.error) as exc:
        return PreparedBoundary(None, str(exc), isinstance(exc, CalibrationNotConfiguredError))


def inspect_masks(
    instances: Iterable[Mapping[str, Any]],
    image_shape: Sequence[int],
    config: Mapping[str, Any] | None,
    *,
    crop_box: Sequence[int] = (0, 0, 0, 0),
    circle: Sequence[int] | None = None,
    image: np.ndarray | None = None,
    target_gray: np.ndarray | None = None,
    base_dir: str | Path | None = None,
    prepared_boundary: PreparedBoundary | None = None,
) -> dict[str, Any]:
    """Run overflow and continuity checks on one YOLO result.

    A missing boundary or a model without silver/chip masks is represented as
    an explicit ``uncertain``/``not_configured`` status.  It is never silently
    converted into a passing result.
    """
    settings = dict(config or {})
    overflow_config = settings.get("overflow")
    continuity_config = settings.get("continuity")
    overflow_enabled = isinstance(overflow_config, Mapping)
    continuity_enabled = isinstance(continuity_config, Mapping)
    if not overflow_enabled and not continuity_enabled:
        return {
            "enabled": False,
            "silver_overflow": {"status": "disabled", "is_ok": None},
            "disconnection": {"status": "disabled", "is_ok": None},
        }

    shape = (int(image_shape[0]), int(image_shape[1]))
    overflow_config = dict(overflow_config or {})
    continuity_config = dict(continuity_config or {})
    raw_boundary = overflow_config.get("boundary")
    chip_expansion = (
        isinstance(raw_boundary, Mapping)
        and str(raw_boundary.get("mode", "")).strip().casefold()
        in {"chip_expansion", "chip_expand", "chip"}
    )
    if prepared_boundary is None:
        prepared_boundary = prepare_boundary(
            settings, crop_box=crop_box, circle=circle, image_shape=shape,
            image=image, target_gray=target_gray, base_dir=base_dir)
    boundary = prepared_boundary.boundary
    boundary_error = prepared_boundary.error
    calibration_missing = prepared_boundary.calibration_missing
    boundary_within_crop = None
    if boundary is not None:
        try:
            boundary.validate_image(shape)
            boundary_within_crop = True
        except ValueError:
            boundary_within_crop = False
    instances = list(instances)

    mask_cache = _MaskUnionCache(instances, shape)

    overflow: dict[str, Any]
    if not overflow_enabled:
        overflow = {"status": "disabled", "is_ok": None}
    elif chip_expansion:
        try:
            expansion = raw_boundary or {}
            measurement = measure_chip_expansion_overflow(
                instances,
                shape,
                overflow_settings(overflow_config),
                chip_class=str(expansion.get("chip_class", "chip")),
                outward_length_px=int(expansion.get("outward_length_px", 20)),
                min_chip_area_px=int(expansion.get("min_chip_area_px", 100)),
                mask_cache=mask_cache,
                include_masks=False,
            )
            overflow = {
                "status": "overflow" if measurement.defect_area_px else "ok",
                "is_ok": not bool(measurement.defect_area_px),
                "boundary": {
                    "mode": "chip_expansion",
                    "chip_class": str(expansion.get("chip_class", "chip")),
                    "outward_length_px": int(expansion.get("outward_length_px", 20)),
                    "coordinate_system": "crop",
                },
                "measurement": measurement.summary(),
            }
        except ValueError as exc:
            overflow = {
                "status": "no_silver" if str(exc).startswith("no silver") else "uncertain",
                "is_ok": None,
                "message": str(exc),
                "boundary": {
                    "mode": "chip_expansion",
                    "chip_class": str((raw_boundary or {}).get("chip_class", "chip")),
                    "outward_length_px": int((raw_boundary or {}).get("outward_length_px", 20)),
                },
            }
    elif boundary is None:
        overflow = {
            "status": "not_configured" if calibration_missing or not boundary_error else "uncertain",
            "is_ok": None,
            "message": boundary_error or "silver overflow boundary is not configured",
            "registration": {"method": "roi_inset" if str((raw_boundary or {}).get("mode", "")).strip().casefold() == "roi_inset" else "sift_ransac" if (raw_boundary or {}).get("calibration_path") or (raw_boundary or {}).get("template_path") else "fixed_points",
                             "status": "not_configured" if calibration_missing else "failed", "is_valid": False,
                             "message": boundary_error or "silver overflow boundary is not configured"},
        }
        if (boundary_error and isinstance(raw_boundary, Mapping)
                and str(raw_boundary.get("mode", "")).strip().casefold() != "roi_inset"
                and raw_boundary.get("fallback_to_template_points")):
            overflow["registration"].update({"fallback_used": True,
                "method": "template_points_fallback", "status": "fallback"})
    else:
        try:
            silver_mask, silver_count = timed_call("silver_mask_union_ms", mask_cache.union,
                (str(overflow_config.get("silver_class", "silver")),),
            )
            if silver_count == 0 or not silver_mask.any():
                raise ValueError(
                    f"no {overflow_config.get('silver_class', 'silver')} mask was detected"
                )
            measurement = timed_call("silver_overflow_measure_ms", measure_overflow,
                silver_mask,
                boundary,
                overflow_settings(overflow_config),
                include_masks=False,
            )
            overflow = {
                "status": "overflow" if measurement.defect_area_px else "ok",
                "is_ok": not bool(measurement.defect_area_px),
                "boundary": {
                    "mode": boundary.mode,
                    "points": [list(point) for point in boundary.points],
                    "coordinate_system": "crop",
                    "is_within_crop": boundary_within_crop,
                },
                "registration": boundary.registration,
                "measurement": timed_call("silver_overflow_summary_ms", measurement.summary),
            }
        except ValueError as exc:
            overflow = {
                "status": "no_silver" if str(exc).startswith("no ") else "uncertain",
                "is_ok": None,
                "message": str(exc),
                "boundary": {
                    "mode": boundary.mode,
                    "points": [list(point) for point in boundary.points],
                    "coordinate_system": "crop",
                    "is_within_crop": boundary_within_crop,
                },
                "registration": boundary.registration,
            }
        if boundary is not None and overflow.get("boundary") is not None:
            overflow["boundary"]["is_within_crop"] = boundary_within_crop

    if not continuity_enabled:
        continuity = {"status": "disabled", "is_ok": None}
    else:
        try:
            measurement = timed_call("silver_continuity_measure_ms", measure_continuity,
                instances, shape, continuity_settings(continuity_config),
                mask_cache=mask_cache, include_masks=False,
            )
            disconnected = measurement.is_disconnected
            continuity = {
                "status": (
                    "uncertain"
                    if disconnected is None
                    else "disconnected"
                    if disconnected
                    else "ok"
                ),
                "is_ok": None if disconnected is None else not disconnected,
                "measurement": timed_call("silver_continuity_summary_ms", measurement.summary),
            }
        except ValueError as exc:
            continuity = {"status": "uncertain", "is_ok": None, "message": str(exc)}

    return {
        "enabled": True,
        "silver_overflow": overflow,
        "disconnection": continuity,
    }


def offset_geometry(value: Any, offset: Sequence[int]) -> Any:
    """Translate crop-local geometry once; never translate SIFT metadata or matrices."""
    if isinstance(value, dict):
        result = {
            key: item if key == "registration" else offset_geometry(item, offset)
            for key, item in value.items()
            if key not in {"silver_mask", "outside_mask", "defect_mask", "chip_mask", "ring_mask", "occlusion_mask", "missing_mask"}
        }
        if value.get("coordinate_system") == "crop" and "points" in value:
            result["coordinate_system"] = "image"
        return result
    if isinstance(value, (list, tuple)):
        if len(value) == 4 and all(isinstance(item, (int, float)) for item in value):
            return [value[0] + offset[0], value[1] + offset[1], value[2] + offset[0], value[3] + offset[1]]
        if len(value) == 2 and all(isinstance(item, (int, float)) for item in value):
            return [value[0] + offset[0], value[1] + offset[1]]
        return [offset_geometry(item, offset) for item in value]
    return value
