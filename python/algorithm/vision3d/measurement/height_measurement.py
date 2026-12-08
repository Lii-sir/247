"""Height measurements for aligned bond, chip and wire masks."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Dict, Sequence

import numpy as np
import cv2
from algorithm.vision3d.measurement._height_percentile_native import select_depth_samples
from algorithm.vision3d.measurement.height_percentile import pick_height_samples


@dataclass(frozen=True)
class HeightConfig:
    platform_roi_offsets: tuple[tuple[float, float, float, float], ...] = ()
    invalid_values: tuple[int, ...] = (0, 65535)
    gray_offset: float = 32768.0
    vertical_resolution_mm: float = 0.00105
    height_percentile: float = 95.0
    plane_percentile: float = 35.0
    plane_min_valid_points: int = 100
    max_wire_platform_height_mm: float = 0.8
    max_solder_platform_height_mm: float = 0.8
    max_solder_chip_height_mm: float = 0.8
    chip_min_valid_points: int = 100
    thin_solder_end_ratio: float = 0.02
    thin_solder_search_dilation_px: int = 6
    platform_local_ring_px: int = 24
    semantic_exclusion_dilation_px: int = 3
    wire_measurement_erode_px: int = 0
    thin_measurement_erode_px: int = 0
    bond_measurement_erode_px: int = 0
    thin_solder_measurement_erode_px: int = 0
    reference_mode: str = "legacy"

    @classmethod
    def from_dict(cls, values: Dict[str, Any] | None) -> "HeightConfig":
        values = values or {}
        raw_aois = values.get("platform_roi_offsets", cls.platform_roi_offsets)
        if not isinstance(raw_aois, (list, tuple)):
            raise ValueError("height_3d.platform_roi_offsets must be a list")
        aois = tuple(_box(item, "height_3d.platform_roi_offsets") for item in raw_aois)
        raw_invalid = values.get("invalid_values", cls.invalid_values)
        config = cls(
            reference_mode=values.get("reference_mode", cls.reference_mode),
            platform_roi_offsets=aois,
            invalid_values=tuple(int(item) for item in raw_invalid),
            gray_offset=float(values.get("gray_offset", cls.gray_offset)),
            vertical_resolution_mm=float(
                values.get("vertical_resolution_mm", cls.vertical_resolution_mm)
            ),
            height_percentile=float(values.get("height_percentile", cls.height_percentile)),
            plane_percentile=float(values.get("plane_percentile", cls.plane_percentile)),
            plane_min_valid_points=int(
                values.get("plane_min_valid_points", cls.plane_min_valid_points)
            ),
            max_wire_platform_height_mm=float(
                values.get("max_wire_platform_height_mm", cls.max_wire_platform_height_mm)
            ),
            max_solder_platform_height_mm=float(
                values.get("max_solder_platform_height_mm", cls.max_solder_platform_height_mm)
            ),
            max_solder_chip_height_mm=float(
                values.get("max_solder_chip_height_mm", cls.max_solder_chip_height_mm)
            ),
            chip_min_valid_points=int(
                values.get("chip_min_valid_points", cls.chip_min_valid_points)
            ),
            thin_solder_end_ratio=float(
                values.get("thin_solder_end_ratio", cls.thin_solder_end_ratio)
            ),
            thin_solder_search_dilation_px=int(
                values.get("thin_solder_search_dilation_px", cls.thin_solder_search_dilation_px)
            ),
            platform_local_ring_px=int(
                values.get("platform_local_ring_px", cls.platform_local_ring_px)
            ),
            semantic_exclusion_dilation_px=int(
                values.get("semantic_exclusion_dilation_px", cls.semantic_exclusion_dilation_px)
            ),
            wire_measurement_erode_px=values.get(
                "wire_measurement_erode_px", cls.wire_measurement_erode_px),
            thin_measurement_erode_px=values.get(
                "thin_measurement_erode_px", cls.thin_measurement_erode_px),
            bond_measurement_erode_px=values.get(
                "bond_measurement_erode_px", cls.bond_measurement_erode_px),
            thin_solder_measurement_erode_px=values.get(
                "thin_solder_measurement_erode_px", cls.thin_solder_measurement_erode_px),
        )
        config.validate()
        return config

    def validate(self) -> None:
        if self.reference_mode not in ("legacy", "roi_overlap"):
            raise ValueError("height_measurement_3d.reference_mode must be legacy or roi_overlap")
        for name in ("wire_measurement_erode_px", "thin_measurement_erode_px",
                     "bond_measurement_erode_px", "thin_solder_measurement_erode_px"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"height_measurement_3d.{name} must be a non-negative integer")
        if not 0 < self.height_percentile <= 100:
            raise ValueError("height_3d.height_percentile must be in (0, 100]")
        if not 0 < self.plane_percentile <= 100:
            raise ValueError("height_3d.plane_percentile must be in (0, 100]")
        if self.vertical_resolution_mm <= 0 or self.plane_min_valid_points <= 0:
            raise ValueError("invalid height_3d resolution or plane point count")
        if self.chip_min_valid_points <= 0:
            raise ValueError("height_3d.chip_min_valid_points must be positive")
        if not 0 < self.thin_solder_end_ratio < 0.5:
            raise ValueError("height_3d.thin_solder_end_ratio must be in (0, 0.5)")
        if min(self.thin_solder_search_dilation_px, self.platform_local_ring_px,
               self.semantic_exclusion_dilation_px) < 0:
            raise ValueError("height_3d dilation/ring parameters must be non-negative")
        if min(self.max_wire_platform_height_mm, self.max_solder_platform_height_mm,
               self.max_solder_chip_height_mm) <= 0:
            raise ValueError("height_3d maximum height thresholds must be positive")


def platform_samples(depth, config, roi_mask, exclude_mask=None, *, roi_bounds=None, local_only=False):
    """Select reference pixels once for the platform diagnostic and fit."""
    roi_source = np.asarray(roi_mask)
    if roi_source.shape != depth.shape:
        raise ValueError("platform roi_mask must have the same shape as depth")
    roi_bin = roi_source if roi_source.dtype == np.uint8 else (roi_source > 0).astype(np.uint8)
    x, y, width, height = cv2.boundingRect(roi_bin) if roi_bounds is None else roi_bounds
    if exclude_mask is not None:
        excl_arr = np.asarray(exclude_mask)
        if excl_arr.shape != depth.shape and excl_arr.shape != (height, width):
            raise ValueError("exclude_mask must have the same shape as depth")
    else:
        excl_arr = None
    roi_area = (
        int(cv2.countNonZero(roi_bin[y:y + height, x:x + width]))
        if (width and height and roi_source.dtype == np.uint8)
        else (0 if not width or not height and roi_source.dtype == np.uint8 else int(np.count_nonzero(roi_source)))
    )
    if not width or not height:
        empty = np.zeros((0, 0), dtype=bool) if local_only else np.zeros(depth.shape, dtype=bool)
        return empty, roi_area, 0
    window = np.s_[y:y + height, x:x + width]
    valid_local = (roi_bin[window] > 0) & _valid_depth(depth[window], config)
    excluded_count = 0
    if excl_arr is not None:
        excl_local = excl_arr if excl_arr.shape == (height, width) else excl_arr[window]
        excluded_count = int(np.count_nonzero(valid_local & (excl_local > 0)))
        valid_local &= excl_local == 0
    if local_only:
        return valid_local, roi_area, excluded_count
    valid = np.zeros(depth.shape, dtype=bool)
    valid[window] = valid_local
    return valid, roi_area, excluded_count


def fit_platform_plane(
    depth: np.ndarray,
    config: HeightConfig,
    roi_mask: np.ndarray,
    exclude_mask: np.ndarray | None = None,
    *, samples=None, roi_bounds=None,
) -> Dict[str, Any]:
    """Fit only inside perspective-mapped platform ROIs, excluding YOLO masks."""
    if samples is None:
        samples = platform_samples(depth, config, roi_mask, exclude_mask, roi_bounds=roi_bounds)
    valid, roi_area, excluded_count = samples
    if roi_bounds is not None and valid.shape == (roi_bounds[3], roi_bounds[2]):
        rx, ry, rw, rh = roi_bounds
        if rw and rh:
            ys, xs = np.nonzero(valid)
            ys, xs = ys + ry, xs + rx
        else:
            ys = xs = np.empty(0, dtype=np.intp)
    else:
        roi_source = np.asarray(roi_mask)
        if roi_source.dtype == np.uint8 and roi_source.shape == valid.shape:
            rx, ry, rw, rh = cv2.boundingRect(roi_source) if roi_bounds is None else roi_bounds
            if rw and rh:
                ys, xs = np.nonzero(valid[ry:ry + rh, rx:rx + rw])
                ys, xs = ys + ry, xs + rx
            else:
                ys = xs = np.empty(0, dtype=np.intp)
        else:
            ys, xs = np.nonzero(valid)
    plane = _fit_plane_points(depth, xs, ys, config, "wire_platform")
    plane.update(roi_area_px=roi_area,
                 excluded_pixel_count=excluded_count, candidate_points=int(len(xs)))
    return plane


def map_platform_rois(
    circle: Sequence[float],
    offsets: Sequence[Sequence[float]],
    registration: Dict[str, Any],
    depth_shape: tuple[int, int],
) -> tuple[np.ndarray, list[list[int]], list[list[list[float]]]]:
    """Map full-image circle-relative rectangles, including those outside YOLO crop."""
    cx, cy, radius = (float(value) for value in circle)
    if not np.isfinite([cx, cy, radius]).all() or radius <= 0:
        raise ValueError("platform ROI requires a valid detected circle")
    raw = registration.get("homography_2d_to_3d")
    if raw is None:
        raw = [[registration["scale"], 0, registration["tx"]],
               [0, registration["scale"], registration["ty"]], [0, 0, 1]]
    matrix = np.asarray(raw, dtype=np.float64)
    if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
            or np.linalg.matrix_rank(matrix) < 3):
        raise ValueError("platform ROI requires a finite 3x3 homography")
    mask = np.zeros(depth_shape, dtype=np.uint8)
    boxes, polygons = [], []
    for roi in offsets:
        x1, y1, x2, y2 = _box(roi, "platform_roi_offsets")
        box = [round(cx + x1 * radius), round(cy + y1 * radius),
               round(cx + x2 * radius), round(cy + y2 * radius)]
        points = np.array([[[box[0], box[1]], [box[2], box[1]],
                            [box[2], box[3]], [box[0], box[3]]]], dtype=np.float64)
        denominators = np.column_stack((points[0], np.ones(4))) @ matrix[2]
        if (np.any(np.abs(denominators) < 1e-10)
                or np.min(denominators) * np.max(denominators) < 0):
            raise ValueError("platform ROI crosses the projective horizon")
        polygon = cv2.perspectiveTransform(points, matrix)[0]
        if not np.isfinite(polygon).all() or np.max(np.abs(polygon)) > 1e7:
            raise ValueError("platform ROI mapping is invalid")
        cv2.fillPoly(mask, [np.rint(polygon).astype(np.int32)], 255)
        boxes.append(box)
        polygons.append(polygon.tolist())
    return mask, boxes, polygons


def fit_chip_plane(
    depth: np.ndarray,
    chip_mask: np.ndarray,
    config: HeightConfig,
    exclude_mask: np.ndarray | None = None,
    *, bounds=None, mask_offset=None,
) -> Dict[str, Any] | None:
    """Fit the chip top plane from the aligned chip segmentation mask."""
    if mask_offset is None:
        source = np.broadcast_to(chip_mask, depth.shape)
        binary = source if source.dtype == np.uint8 else (source > 0).astype(np.uint8)
        mx, my = 0, 0
        x, y, width, height = cv2.boundingRect(binary) if bounds is None else bounds
    else:
        source = np.asarray(chip_mask)
        binary = source if source.dtype == np.uint8 else (source > 0).astype(np.uint8)
        mx, my = int(mask_offset[0]), int(mask_offset[1])
        if bounds is None:
            rx, ry, width, height = cv2.boundingRect(binary)
            x, y = mx + rx, my + ry
        else:
            x, y, width, height = bounds
    region = np.s_[y:y + height, x:x + width]
    mask_region = np.s_[y - my:y - my + height, x - mx:x - mx + width]
    exclusion = None
    if exclude_mask is not None:
        exclusion = np.asarray(exclude_mask)
        if exclusion.shape == depth.shape:
            exclusion = exclusion[region]
        elif bounds is None or exclusion.shape != (height, width):
            raise ValueError("exclude_mask must have the same shape as depth")
    if width * height < config.chip_min_valid_points:
        return None
    mask = (binary[mask_region] > 0) & _valid_depth(depth[region], config)
    if exclusion is not None:
        mask &= exclusion == 0
    ys, xs = np.nonzero(mask)
    if len(xs) < config.chip_min_valid_points:
        return None
    return _fit_plane_points(depth, xs + x, ys + y, config, "chip", use_low_percentile=False)


def fit_local_platform_plane(
    depth: np.ndarray,
    target_mask: np.ndarray,
    exclude_mask: np.ndarray,
    config: HeightConfig,
    *, mask_offset=None,
) -> Dict[str, Any] | None:
    """Fit the platform in a ring around one solder joint.

    All aligned semantic masks are removed from the ring, so another joint,
    wire or chip on the same platform cannot become the reference surface.
    """
    depth = np.asarray(depth)
    source = np.asarray(target_mask)
    target = source if source.dtype == np.uint8 else (source > 0).astype(np.uint8)
    if mask_offset is None:
        if target.shape != depth.shape:
            raise ValueError("target_mask must have the same shape as depth")
        mx, my = 0, 0
    else:
        mx, my = int(mask_offset[0]), int(mask_offset[1])
    exclusion = np.asarray(exclude_mask)
    if exclusion.shape != depth.shape:
        raise ValueError("exclude_mask must have the same shape as depth")
    rx, ry, width, height = cv2.boundingRect(target)
    x, y = mx + rx, my + ry
    if width == 0 or config.platform_local_ring_px <= 0:
        return None
    radius = int(config.platform_local_ring_px)
    inner_radius = max(1, int(config.semantic_exclusion_dilation_px))
    # Retain the complete morphology halo, including image-edge clipping.
    # Fitting still uses original piece coordinates and original row order.
    margin = max(radius, inner_radius)
    x0, y0 = max(0, x - margin), max(0, y - margin)
    x1, y1 = min(depth.shape[1], x + width + margin), min(depth.shape[0], y + height + margin)
    if mask_offset is None:
        local_target = target[y0:y1, x0:x1]
    else:
        local_target = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        ov_x0, ov_y0 = max(x0, mx), max(y0, my)
        ov_x1 = min(x1, mx + target.shape[1])
        ov_y1 = min(y1, my + target.shape[0])
        if ov_x0 < ov_x1 and ov_y0 < ov_y1:
            local_target[ov_y0 - y0:ov_y1 - y0, ov_x0 - x0:ov_x1 - x0] = target[
                ov_y0 - my:ov_y1 - my, ov_x0 - mx:ov_x1 - mx
            ]
    outer = cv2.dilate(local_target, _ellipse_kernel(radius)) > 0
    inner = cv2.dilate(local_target, _ellipse_kernel(inner_radius)) > 0
    ring = (outer & ~inner & (exclusion[y0:y1, x0:x1] == 0)
            & _valid_depth(depth[y0:y1, x0:x1], config))
    ys, xs = np.nonzero(ring)
    if len(xs) < config.plane_min_valid_points:
        return None
    try:
        return _fit_plane_points(depth, xs + x0, ys + y0, config, "local_wire_platform")
    except ValueError:
        return None


def _principal_axis_2d(xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Closed-form principal eigenvector of a 2D point cloud (2x2 covariance)."""
    xf = xs.astype(np.float64, copy=False)
    yf = ys.astype(np.float64, copy=False)
    mx = float(xf.mean())
    my = float(yf.mean())
    dx = xf - mx
    dy = yf - my
    sxx = float(np.dot(dx, dx))
    syy = float(np.dot(dy, dy))
    sxy = float(np.dot(dx, dy))
    theta = 0.5 * float(np.arctan2(2.0 * sxy, sxx - syy))
    vx, vy = float(np.cos(theta)), float(np.sin(theta))
    return dx * vx + dy * vy, mx, my


def split_thin_mask(
    mask: np.ndarray,
    end_ratio: float,
    *, bounds=None, compact: bool = False,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Split the first/last principal-axis percentage into solder masks."""
    mask = np.asarray(mask)
    if compact:
        ys_local, xs_local = np.nonzero(mask > 0)
        if len(xs_local) < 3:
            return np.zeros(mask.shape, dtype=np.uint8), []
        projection, _, _ = _principal_axis_2d(xs_local, ys_local)
        low_edge, high_edge = float(projection.min()), float(projection.max())
        end_length = (high_edge - low_edge) * end_ratio
        low, high = low_edge + end_length, high_edge - end_length
        middle_pixels = (projection > low) & (projection < high)
        middle = np.zeros(mask.shape, dtype=np.uint8)
        if np.any(middle_pixels):
            middle[ys_local[middle_pixels], xs_local[middle_pixels]] = 255
        solder = []
        for selected in (projection <= low, projection >= high):
            if np.any(selected):
                part = np.zeros(mask.shape, dtype=np.uint8)
                part[ys_local[selected], xs_local[selected]] = 255
                solder.append(part)
        return middle, solder
    x, y, w, h = bounds if bounds is not None else (0, 0, mask.shape[1], mask.shape[0])
    ys, xs = np.nonzero(mask[y:y+h, x:x+w] > 0)
    ys, xs = ys + y, xs + x
    if len(xs) < 3:
        return np.zeros(mask.shape, dtype=np.uint8), []
    projection, _, _ = _principal_axis_2d(xs, ys)
    low_edge, high_edge = float(projection.min()), float(projection.max())
    end_length = (high_edge - low_edge) * end_ratio
    low, high = low_edge + end_length, high_edge - end_length
    middle_pixels = (projection > low) & (projection < high)
    middle = np.zeros(mask.shape, dtype=np.uint8)
    if np.any(middle_pixels):
        middle[ys[middle_pixels], xs[middle_pixels]] = 255
    solder = []
    for selected in (projection <= low, projection >= high):
        if np.any(selected):
            part = np.zeros(mask.shape, dtype=np.uint8)
            part[ys[selected], xs[selected]] = 255
            solder.append(part)
    return middle, solder


def dilate_local_mask(
    mask: np.ndarray,
    offset: tuple[int, int],
    full_shape: tuple[int, int],
    radius_px: int,
) -> tuple[np.ndarray, tuple[int, int]]:
    """Dilate a local mask window in piece coordinates without allocating full_shape."""
    source = np.asarray(mask)
    ox, oy = int(offset[0]), int(offset[1])
    h, w = source.shape[:2]
    if h == 0 or w == 0:
        return np.zeros((0, 0), dtype=np.uint8), (ox, oy)
    binary = (source > 0).astype(np.uint8) * 255 if source.dtype != np.uint8 else source
    if radius_px <= 0:
        return ((binary > 0).astype(np.uint8) * 255), (ox, oy)
    full_h, full_w = int(full_shape[0]), int(full_shape[1])
    dx0, dy0 = max(0, ox - radius_px), max(0, oy - radius_px)
    dx1, dy1 = min(full_w, ox + w + radius_px), min(full_h, oy + h + radius_px)
    if dx0 >= dx1 or dy0 >= dy1:
        return np.zeros((0, 0), dtype=np.uint8), (dx0, dy0)
    padded = np.zeros((dy1 - dy0, dx1 - dx0), dtype=np.uint8)
    ov_x0, ov_y0 = max(dx0, ox), max(dy0, oy)
    ov_x1, ov_y1 = min(dx1, ox + w), min(dy1, oy + h)
    if ov_x0 < ov_x1 and ov_y0 < ov_y1:
        padded[ov_y0 - dy0:ov_y1 - dy0, ov_x0 - dx0:ov_x1 - dx0] = (
            binary[ov_y0 - oy:ov_y1 - oy, ov_x0 - ox:ov_x1 - ox] > 0
        ).astype(np.uint8) * 255
    if not np.any(padded):
        return padded, (dx0, dy0)
    return cv2.dilate(padded, _ellipse_kernel(radius_px)), (dx0, dy0)


def dilate_mask(mask: np.ndarray, radius_px: int, *, bounds=None) -> np.ndarray:
    source = np.asarray(mask)
    if source.dtype == np.uint8 and bounds is not None:
        x, y, width, height = bounds
        out = np.zeros(source.shape, dtype=np.uint8)
        if not width or not height:
            return out
        if radius_px <= 0:
            out[y:y + height, x:x + width] = (source[y:y + height, x:x + width] > 0).astype(np.uint8) * 255
            return out
        x0, y0 = max(0, x - radius_px), max(0, y - radius_px)
        x1 = min(source.shape[1], x + width + radius_px)
        y1 = min(source.shape[0], y + height + radius_px)
        local = (source[y0:y1, x0:x1] > 0).astype(np.uint8) * 255
        if not np.any(local):
            return out
        out[y0:y1, x0:x1] = cv2.dilate(local, _ellipse_kernel(radius_px))
        return out
    binary = (source > 0).astype(np.uint8) * 255
    if radius_px <= 0 or not np.any(binary):
        return binary
    x, y, width, height = cv2.boundingRect(binary)
    if not width or not height:
        return binary
    x0, y0 = max(0, x - radius_px), max(0, y - radius_px)
    x1 = min(binary.shape[1], x + width + radius_px)
    y1 = min(binary.shape[0], y + height + radius_px)
    out = np.zeros_like(binary)
    out[y0:y1, x0:x1] = cv2.dilate(binary[y0:y1, x0:x1], _ellipse_kernel(radius_px))
    return out


def erode_wire_mask_in_place(mask: np.ndarray, radius_px: int) -> np.ndarray:
    """Trim a newly aligned, owned uint8 mask without a full-frame copy.

    Radius is in 3D pixels. Erosion has zero background at every bbox/image
    edge. The aligned source is not shared with semantic-plane masks, so only
    the independently warped wire-height region is changed by this function.
    """
    if radius_px == 0:
        return mask
    if radius_px < 0:
        raise ValueError("wire erosion radius must be non-negative")
    x, y, width, height = cv2.boundingRect(mask)
    if width == 0:
        return mask
    local = mask[y:y+height, x:x+width]
    if min(width, height) <= 2 * radius_px:
        local[:] = 0
    else:
        local[:] = cv2.erode(local, _ellipse_kernel(radius_px),
                             borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return mask


def erode_measurement_mask_crop(mask: np.ndarray, radius_px: int, *, bounds=None) -> tuple[np.ndarray, tuple[int, int]]:
    """Return an eroded uint8 bbox and its piece offset, leaving shared masks intact."""
    if radius_px == 0:
        return mask, (0, 0)
    if radius_px < 0:
        raise ValueError("measurement erosion radius must be non-negative")
    x, y, width, height = cv2.boundingRect(mask) if bounds is None else bounds
    if width == 0 or min(width, height) <= 2 * radius_px:
        return np.zeros((1, 1), dtype=np.uint8), (x, y)
    # cv2.erode returns a fresh local array; no full-depth mask copy or paste.
    eroded = cv2.erode(mask[y:y+height, x:x+width], _ellipse_kernel(radius_px),
                        borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return eroded, (x, y)


def _mask_points(mask, mask_offset, bounds=None):
    source = np.asarray(mask)
    if source.dtype == np.uint8:
        # Warp output is uint8. Find its bounds in OpenCV, then enumerate only
        # the local region instead of allocating/scanning a full-depth boolean
        # mask per wire. Row-major point order is preserved, including ties.
        left, top, width, height = cv2.boundingRect(source) if bounds is None else bounds
        ys, xs = np.nonzero(source[top:top+height, left:left+width])
        ys, xs = ys + top, xs + left
    else:
        ys, xs = np.nonzero(source > 0)
    ox, oy = mask_offset
    if ox or oy:
        xs, ys = xs + ox, ys + oy
    return ys, xs


def _invalid_height(reference):
    return dict(reference=reference, is_valid=False, is_ok=False,
                height_mm=None, height_diff_mm=None, point=None)


def measure_mask_height(
    depth: np.ndarray,
    mask: np.ndarray,
    plane: Dict[str, Any] | None,
    config: HeightConfig,
    reference: str,
    max_height_mm: float | None = None,
    *,
    mask_offset: tuple[int, int] = (0, 0),
    reference_height_mm: float | None = None,
) -> Dict[str, Any]:
    """Measure a percentile relative to a plane or a fixed reference height."""
    ys, xs = _mask_points(mask, mask_offset)
    valid = _valid_depth(depth[ys, xs], config)
    ys, xs = ys[valid], xs[valid]
    if len(xs) == 0 or (plane is None and reference_height_mm is None):
        return _invalid_height(reference)
    values = depth[ys, xs].astype(np.float64)
    index = int(np.argmin(np.abs(values - np.percentile(values, config.height_percentile))))
    x, y, value = int(xs[index]), int(ys[index]), float(values[index])
    height_mm = (value - config.gray_offset) * config.vertical_resolution_mm
    if reference_height_mm is None:
        plane_value = _evaluate_plane(plane, x, y)
        reference_height_mm = (plane_value - config.gray_offset) * config.vertical_resolution_mm
    difference_mm = height_mm - reference_height_mm
    return {
        "reference": reference,
        "is_valid": True,
        "is_ok": None if max_height_mm is None else bool(difference_mm < max_height_mm),
        "height_mm": float(height_mm),
        "height_diff_mm": float(difference_mm),
        "point": {"x": x, "y": y},
    }


def measure_mask_heights(depth, regions, plane, config, reference, max_height_mm, *,
                         reference_height_mm=None, bounds=None):
    """Gather and reduce one sparse set of samples with a separate P95 for each mask."""
    results = [_invalid_height(reference) for _ in regions]
    if not regions or (plane is None and reference_height_mm is None):
        return results

    bounds = [None] * len(regions) if bounds is None else bounds
    points = [_mask_points(mask, offset, box) for (mask, offset), box in zip(regions, bounds, strict=True)]
    rows = np.repeat(np.arange(len(regions)), [len(xs) for _, xs in points])
    ys = np.concatenate([ys for ys, _ in points])
    xs = np.concatenate([xs for _, xs in points])
    raw = depth[ys, xs]
    valid = _valid_depth(raw, config)
    rows, ys, xs, raw = rows[valid], ys[valid], xs[valid], raw[valid]
    counts = np.bincount(rows, minlength=len(regions))
    active = np.flatnonzero(counts)
    if not active.size:
        return results

    selected = select_depth_samples(raw, counts, config.height_percentile)
    if selected is None:
        selected = np.asarray(pick_height_samples(raw, counts, config.height_percentile), dtype=np.intp)
    points = selected[active]
    x, y = xs[points], ys[points]
    heights = (raw[points].astype(np.float64) - config.gray_offset) * config.vertical_resolution_mm
    if reference_height_mm is None:
        a, b, c = plane["coefficients"]
        reference_height_mm = (a * x + b * y + c - config.gray_offset) * config.vertical_resolution_mm
    differences = heights - reference_height_mm
    for row, cx, cy, value, diff in zip(active, x, y, heights, differences):
        results[row] = dict(reference=reference, is_valid=True,
            is_ok=None if max_height_mm is None else bool(diff < max_height_mm),
            height_mm=float(value), height_diff_mm=float(diff), point={"x": int(cx), "y": int(cy)})
    return results


def height_points_to_board(piece: Dict[str, Any]) -> Dict[str, Any]:
    """Serialize measurement points in the submitted depth image coordinates.

    Joint detection slices rows only (depth[start:end, :]), so X is already
    full-image X. Copy nested heights: measurements and instance masks can
    share the same height object and must not receive the offset twice.
    Reference planes and mask_3d_local remain in piece-local coordinates.
    """
    input_spaces = {"board_3d", "pitch_corrected_board_3d", "piece_3d", "pitch_corrected_piece_3d"}
    if piece.get("height_point_coordinate_space") in input_spaces:
        return piece
    space = piece.get("depth_coordinate_space", "board_3d")
    row_offset = int(piece["depth_start_row"])

    def convert(item):
        height = item.get("height_3d")
        if not isinstance(height, dict):
            return item
        converted = dict(height)
        point = height.get("point")
        if isinstance(point, dict) and height.get("point_coordinate_space") not in input_spaces:
            converted["point"] = {**point, "x": int(point["x"]), "y": int(point["y"]) + row_offset}
        converted["point_coordinate_space"] = space
        return {**item, "height_3d": converted}

    result = {**piece, "height_point_coordinate_space": space}
    for field in ("wire_measurements", "solder_measurements", "masks"):
        if isinstance(piece.get(field), list):
            result[field] = [convert(item) for item in piece[field]]
    return result


def _median_1d_inplace(values: np.ndarray) -> float:
    count = values.size
    mid = count >> 1
    if count & 1:
        values.partition(mid)
        return float(values[mid])
    values.partition((mid - 1, mid))
    return float(0.5 * (values[mid - 1] + values[mid]))


def _fit_plane_points(
    depth: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    config: HeightConfig,
    name: str,
    use_low_percentile: bool = True,
) -> Dict[str, Any]:
    if len(xs) < config.plane_min_valid_points:
        raise ValueError(f"{name} plane has too few valid pixels: {len(xs)}")
    stride = max(1, len(xs) // 10000)
    xs_sub = xs[::stride]
    ys_sub = ys[::stride]
    values = depth[np.asarray(ys_sub, dtype=np.intp), np.asarray(xs_sub, dtype=np.intp)].astype(np.float64)
    xs = xs_sub.astype(np.float64)
    ys = ys_sub.astype(np.float64)
    total_points = xs.size
    keep = (
        values <= np.percentile(values, config.plane_percentile)
        if use_low_percentile
        else np.ones(total_points, dtype=bool)
    )
    u_buf = np.empty(total_points, dtype=np.float64)
    v_buf = np.empty(total_points, dtype=np.float64)
    w_buf = np.empty(total_points, dtype=np.float64)
    residual = np.empty(total_points, dtype=np.float64)
    kept_count = int(np.count_nonzero(keep))
    last_mx = last_my = 0.0
    for _ in range(5):
        if kept_count < config.plane_min_valid_points:
            break
        if kept_count == total_points:
            kept_xs, kept_ys, kept_values = xs, ys, values
        else:
            kept_xs = xs[keep]
            kept_ys = ys[keep]
            kept_values = values[keep]
        # Solve centered 2x2 normal equations (mathematically equivalent to 3-column lstsq).
        mx = float(kept_xs.mean())
        my = float(kept_ys.mean())
        mz = float(kept_values.mean())
        last_mx, last_my = mx, my
        u = u_buf[:kept_count]
        v = v_buf[:kept_count]
        w = w_buf[:kept_count]
        np.subtract(kept_xs, mx, out=u)
        np.subtract(kept_ys, my, out=v)
        np.subtract(kept_values, mz, out=w)
        s_xx = float(np.dot(u, u))
        s_yy = float(np.dot(v, v))
        s_xy = float(np.dot(u, v))
        det = s_xx * s_yy - s_xy * s_xy
        scale = s_xx * s_yy
        if scale > 0.0 and det > 1e-12 * scale:
            s_xz = float(np.dot(u, w))
            s_yz = float(np.dot(v, w))
            inv_det = 1.0 / det
            a = (s_yy * s_xz - s_xy * s_yz) * inv_det
            b = (s_xx * s_yz - s_xy * s_xz) * inv_det
            c = mz - a * mx - b * my
            coefficients = (a, b, c)
        else:
            design = np.column_stack((kept_xs, kept_ys, np.ones(kept_count, dtype=np.float64)))
            solved = np.linalg.lstsq(design, kept_values, rcond=None)[0]
            a, b, c = float(solved[0]), float(solved[1]), float(solved[2])
            coefficients = (a, b, c)
        np.multiply(xs, a, out=residual)
        np.multiply(ys, b, out=u_buf)
        residual += u_buf
        residual += c
        np.subtract(values, residual, out=residual)
        kept_residual = residual.copy() if kept_count == total_points else residual[keep]
        median = _median_1d_inplace(kept_residual)
        np.subtract(kept_residual, median, out=kept_residual)
        np.abs(kept_residual, out=kept_residual)
        mad = _median_1d_inplace(kept_residual)
        np.subtract(residual, median, out=u_buf)
        np.abs(u_buf, out=u_buf)
        next_keep = u_buf <= max(50.0, 4.4478 * mad)
        if np.array_equal(next_keep, keep):
            break
        keep = next_keep
        kept_count = int(np.count_nonzero(keep))
    if kept_count < config.plane_min_valid_points:
        raise ValueError(f"{name} plane fit retained too few pixels")
    plane = {
        "name": name,
        "coefficients": [float(value) for value in coefficients],
        "valid_points": kept_count,
    }
    if name == "chip" and config.reference_mode == "roi_overlap":
        # The last kept set produced the returned plane; reuse its exact mean.
        cx, cy = last_mx, last_my
        plane["fit_center_3d_local"] = {"x": cx, "y": cy}
        plane["representative_height_mm"] = (_evaluate_plane(plane, cx, cy) - config.gray_offset) * config.vertical_resolution_mm
    return plane


def _evaluate_plane(plane: Dict[str, Any], x: float, y: float) -> float:
    a, b, c = plane["coefficients"]
    return float(a * x + b * y + c)


def _valid_depth(depth: np.ndarray, config: HeightConfig) -> np.ndarray:
    invalid = np.asarray(config.invalid_values, dtype=depth.dtype).ravel()
    count = invalid.size
    if count == 0:
        return np.ones(depth.shape, dtype=bool)
    if count == 1:
        return depth != invalid[0]
    if count == 2:
        return (depth != invalid[0]) & (depth != invalid[1])
    return ~np.isin(depth, invalid)


def _box(values: Any, name: str) -> tuple[float, float, float, float]:
    if not isinstance(values, (list, tuple)) or len(values) != 4:
        raise ValueError(f"{name} entries must contain four numbers")
    result = tuple(float(value) for value in values)
    x1, y1, x2, y2 = result
    if not np.isfinite(result).all() or x1 >= x2 or y1 >= y2:
        raise ValueError(f"{name} entry is invalid: {result}")
    return result


@lru_cache(maxsize=32)
def _ellipse_kernel(radius: int) -> np.ndarray:
    size = max(1, radius * 2 + 1)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
