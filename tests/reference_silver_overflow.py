"""Frozen full-frame overflow reference from before candidate-region reuse."""
import cv2
import numpy as np
from algorithm.vision2d.silver_inspection import Boundary, OverflowSettings, OverflowMeasurement, EPSILON, rectangle_pixels


def measure_overflow(
    mask: np.ndarray, boundary: Boundary, settings: OverflowSettings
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
    outside = np.zeros(mask.shape, dtype=bool)
    outside[ys, xs] = distances > EPSILON
    candidates = np.zeros(mask.shape, dtype=np.uint8)
    candidates[ys, xs] = distances > settings.tolerance_px + EPSILON
    count, labels, stats, _ = cv2.connectedComponentsWithStats(candidates, 8)
    accepted = np.zeros(count, dtype=bool)
    maximum = np.zeros(count, dtype=np.float64)
    if len(ys):
        np.maximum.at(maximum, labels[ys, xs], np.maximum(distances, 0))
    regions: list[dict[str, Any]] = []
    for label in range(1, count):
        x, y, width, height, area = map(int, stats[label])
        if area >= settings.min_area_px:
            accepted[label] = True
            regions.append(
                {
                    "area_px": area,
                    "box_xyxy": [x, y, x + width, y + height],
                    "max_outside_distance_px": float(maximum[label]),
                }
            )
    defects = accepted[labels]
    return OverflowMeasurement(
        int(silver_area),
        int(outside.sum()),
        int(candidates.sum()),
        int(defects.sum()),
        float(np.maximum(distances, 0).max()) if len(xs) else 0.0,
        regions,
        mask.copy(),
        outside,
        defects,
    )
