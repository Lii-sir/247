"""Classify measurement regions in 2D before fitting their reference planes."""
from dataclasses import dataclass

import cv2
import numpy as np


def platform_region(crop_box, boxes):
    """Convert the same platform boxes used for fitting to crop coordinates."""
    ox, oy = crop_box[:2]
    return [(left - ox, top - oy, right - ox, bottom - oy) for left, top, right, bottom in boxes]


@dataclass(frozen=True)
class FilledChipRegion:
    pixels: np.ndarray
    bounds: tuple[int, int, int, int]
    area: int


def chip_region(mask, bounds=None, *, compact=False, mask_is_crop=False):
    binary = np.asarray(mask, dtype=np.uint8)
    x, y, width, height = cv2.boundingRect(binary) if bounds is None else bounds
    if compact:
        region = np.zeros((height, width), dtype=np.uint8)
        if width and height:
            patch = binary if mask_is_crop else binary[y:y + height, x:x + width]
            contours, _ = cv2.findContours(patch,
                                           cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(region, contours, -1, 255, cv2.FILLED)
        area = int(cv2.countNonZero(region)) if region.size else 0
        region.setflags(write=False)
        return FilledChipRegion(region, (x, y, width, height), area)
    region = np.zeros_like(binary)
    if width:
        area = np.s_[y:y + height, x:x + width]
        contours, _ = cv2.findContours(binary[area], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(region[area], contours, -1, 255, cv2.FILLED)
    return region


def reference_chips(mask, platform, regions, bounds=None, *, mask_offset=(0, 0)):
    """Return chip IDs, () for the shared platform, or None for unknown ownership."""
    binary = mask if mask.dtype == np.uint8 else (mask > 0).astype(np.uint8)
    mx, my = int(mask_offset[0]), int(mask_offset[1])
    if bounds is None:
        rx, ry, width, height = cv2.boundingRect(binary)
        x, y = mx + rx, my + ry
    else:
        x, y, width, height = (int(v) for v in bounds)
    end_x = min(mx + binary.shape[1], x + width)
    end_y = min(my + binary.shape[0], y + height)
    area = (
        int(cv2.countNonZero(binary[y - my:end_y - my, x - mx:end_x - mx]))
        if width and height and x < end_x and y < end_y
        else 0
    )
    if not area:
        return None
    for left, top, right, bottom in platform:
        # Platform comparisons historically include right/bottom pixels.
        left, top = max(x, int(np.ceil(left))), max(y, int(np.ceil(top)))
        right, bottom = min(end_x, int(np.floor(right)) + 1), min(end_y, int(np.floor(bottom)) + 1)
        if left < right and top < bottom and cv2.countNonZero(binary[top - my:bottom - my, left - mx:right - mx]):
            return ()
    overlaps = []
    for key, region in regions.items():
        if isinstance(region, FilledChipRegion):
            pixels, (rx, ry, rw, rh), pixel_count = region.pixels, region.bounds, region.area
        else:
            # Direct/legacy users may still supply full-size region arrays.
            source = np.asarray(region)
            source = source if source.dtype == np.uint8 else (source != 0).astype(np.uint8)
            rx, ry, rw, rh = cv2.boundingRect(source)
            pixels = source[ry:ry + rh, rx:rx + rw]
            pixel_count = int(cv2.countNonZero(pixels)) if pixels.size else 0
        left, top, right, bottom = max(x, rx), max(y, ry), min(end_x, rx + rw), min(end_y, ry + rh)
        if left >= right or top >= bottom:
            continue
        overlap = int(np.count_nonzero(
            (binary[top - my:bottom - my, left - mx:right - mx] != 0)
            & (pixels[top-ry:bottom-ry, left-rx:right-rx] != 0)))
        if overlap:
            overlaps.append((key, overlap, pixel_count))
    containing = [(key, size) for key, count, size in overlaps if count == area]
    if containing:
        return (min(containing, key=lambda item: item[1])[0],)
    intersecting = tuple(key for key, _, _ in overlaps)
    return intersecting if len(intersecting) > 1 else None if intersecting else ()


@dataclass(frozen=True)
class MeasurementReference:
    name: str
    plane: dict | None = None
    chip_id: int | None = None
    fixed_height_mm: float | None = None


def resolve_references(routes, platform_plane, chip_planes):
    """Resolve each distinct set of candidate chips once for the whole piece."""
    resolved = {None: MeasurementReference("unclassified"),
                (): MeasurementReference("wire_platform", platform_plane)}
    for ids in dict.fromkeys(routes.values()):
        if not ids:
            continue
        if len(ids) == 1:
            chip_id = ids[0]
            resolved[ids] = MeasurementReference("chip", chip_planes[chip_id], chip_id)
            continue
        candidates = [(chip_id, chip_planes[chip_id]) for chip_id in ids]
        if any(plane is None for _, plane in candidates):
            resolved[ids] = MeasurementReference("chip")
            continue
        chip_id, plane = max(candidates, key=lambda item: item[1]["representative_height_mm"])
        resolved[ids] = MeasurementReference("chip", plane, chip_id, plane["representative_height_mm"])
    return {job: resolved[ids] for job, ids in routes.items()}
