"""Frozen pre-reuse functions for exact regression comparison."""

import cv2

from typing import Any, Dict

import numpy as np

from algorithm.vision3d.measurement.height_measurement import HeightConfig, _evaluate_plane



def chip_region(mask, bounds=None):
    binary = np.asarray(mask, dtype=np.uint8)
    x, y, width, height = cv2.boundingRect(binary) if bounds is None else bounds
    region = np.zeros_like(binary)
    if width:
        area = np.s_[y:y + height, x:x + width]
        contours, _ = cv2.findContours(binary[area], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(region[area], contours, -1, 255, cv2.FILLED)
    return region

def reference_chips(mask, platform, regions, bounds=None):
    """Return chip IDs, () for the shared platform, or None for unknown ownership."""
    binary = mask if mask.dtype == np.uint8 else (mask > 0).astype(np.uint8)
    x, y, width, height = cv2.boundingRect(binary) if bounds is None else bounds
    ys, xs = np.nonzero(binary[y:y + height, x:x + width])
    if not xs.size:
        return None
    ys += y
    xs += x
    for left, top, right, bottom in platform:
        if ((left <= xs) & (xs <= right) & (top <= ys) & (ys <= bottom)).any():
            return ()
    overlaps = [(key, int(np.count_nonzero(region[ys, xs]))) for key, region in regions.items()]
    containing = [key for key, count in overlaps if count == xs.size]
    if containing:
        return (min(containing, key=lambda key: np.count_nonzero(regions[key])),)
    intersecting = tuple(key for key, count in overlaps if count)
    return intersecting if len(intersecting) > 1 else None if intersecting else ()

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
    stride = max(1, len(xs) // 30000)
    xs = xs[::stride].astype(np.float64)
    ys = ys[::stride].astype(np.float64)
    values = depth[ys.astype(int), xs.astype(int)].astype(np.float64)
    keep = (
        values <= np.percentile(values, config.plane_percentile)
        if use_low_percentile
        else np.ones(values.shape, dtype=bool)
    )
    for _ in range(5):
        if np.count_nonzero(keep) < config.plane_min_valid_points:
            break
        design = np.column_stack((xs[keep], ys[keep], np.ones(np.count_nonzero(keep))))
        coefficients = np.linalg.lstsq(design, values[keep], rcond=None)[0]
        residual = values - (
            coefficients[0] * xs + coefficients[1] * ys + coefficients[2]
        )
        median = np.median(residual[keep])
        mad = np.median(np.abs(residual[keep] - median))
        keep = np.abs(residual - median) <= max(50.0, 4.4478 * mad)
    if np.count_nonzero(keep) < config.plane_min_valid_points:
        raise ValueError(f"{name} plane fit retained too few pixels")
    plane = {
        "name": name,
        "coefficients": [float(value) for value in coefficients],
        "valid_points": int(np.count_nonzero(keep)),
    }
    if name == "chip" and config.reference_mode == "roi_overlap":
        # The last design matrix contains the points that produced the returned plane.
        cx, cy = map(float, design[:, :2].mean(axis=0))
        plane["fit_center_3d_local"] = {"x": cx, "y": cy}
        plane["representative_height_mm"] = (_evaluate_plane(plane, cx, cy) - config.gray_offset) * config.vertical_resolution_mm
    return plane
