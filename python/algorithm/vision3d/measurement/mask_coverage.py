"""Per-piece pixel coverage used by platform and chip reference fitting."""

from collections import defaultdict

import numpy as np

from algorithm.vision3d.measurement.height_measurement import dilate_mask


class MaskCoverage:
    def __init__(self, instances, shape):
        dtype = np.uint8 if len(instances) <= 255 else np.uint32
        self.counts = np.zeros(shape, dtype=dtype)
        self.regions = defaultdict(list)
        for instance in instances:
            mask = np.asarray(instance.get("_mask_3d_array"), dtype=np.uint8)
            if mask.shape != shape:
                continue
            bounds = (instance.get("mask_3d_local") or {}).get("bounding_box")
            if bounds is not None and not len(bounds):
                continue
            left, top, right, bottom = bounds if bounds is not None else (0, 0, shape[1], shape[0])
            region = np.s_[top:bottom, left:right]
            patch = mask[region]
            self.counts[region] += patch > 0
            self.regions[instance.get("instance_id")].append(((left, top, right, bottom), patch))

    def platform_exclusion(self, radius):
        return dilate_mask(self.counts, radius)

    def chip_exclusion(self, instance_id, bounds, radius):
        """Return the exclusion inside the chip bbox, with the full dilation halo."""
        x, y, w, h = bounds
        left, top = max(0, x - radius), max(0, y - radius)
        right = min(self.counts.shape[1], x + w + radius)
        bottom = min(self.counts.shape[0], y + h + radius)
        other = self.counts[top:bottom, left:right].copy()
        for (x0, y0, x1, y1), mask in self.regions.get(instance_id, ()):
            overlap_left, overlap_top = max(x0, left), max(y0, top)
            overlap_right, overlap_bottom = min(x1, right), min(y1, bottom)
            if overlap_left < overlap_right and overlap_top < overlap_bottom:
                other[overlap_top-top:overlap_bottom-top, overlap_left-left:overlap_right-left] -= (
                    mask[overlap_top-y0:overlap_bottom-y0, overlap_left-x0:overlap_right-x0] > 0
                )
        return dilate_mask(other, radius)[y-top:y-top+h, x-left:x-left+w]
