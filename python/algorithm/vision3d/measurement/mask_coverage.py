"""Per-piece pixel coverage used by platform and chip reference fitting."""

from collections import defaultdict

import numpy as np

from algorithm.vision3d.measurement.height_measurement import dilate_mask


class MaskCoverage:
    def __init__(self, instances, shape):
        dtype = np.uint8 if len(instances) <= 255 else np.uint32
        self.counts = np.zeros(shape, dtype=dtype)
        self.regions = defaultdict(list)
        min_left, min_top = shape[1], shape[0]
        max_right, max_bottom = 0, 0
        for instance in instances:
            raw_mask = instance.get("_mask_3d_array")
            if raw_mask is None:
                continue
            mask = np.asarray(raw_mask, dtype=np.uint8)
            if mask.ndim != 2:
                continue
            mask_offset = instance.get("_mask_3d_offset")
            if mask_offset is not None:
                full_shape = instance.get("_mask_3d_shape")
                if full_shape is not None and tuple(full_shape) != shape:
                    continue
                ox, oy = int(mask_offset[0]), int(mask_offset[1])
            else:
                if mask.shape != shape:
                    continue
                ox, oy = 0, 0
            bounds = (instance.get("mask_3d_local") or {}).get("bounding_box")
            if bounds is not None and not len(bounds):
                continue
            if bounds is not None:
                left, top, right, bottom = (int(v) for v in bounds)
            else:
                left, top = ox, oy
                right, bottom = ox + mask.shape[1], oy + mask.shape[0]
            left, top = max(left, ox, 0), max(top, oy, 0)
            right = min(right, ox + mask.shape[1], shape[1])
            bottom = min(bottom, oy + mask.shape[0], shape[0])
            if left >= right or top >= bottom:
                continue
            region = np.s_[top:bottom, left:right]
            patch = mask[top - oy:bottom - oy, left - ox:right - ox]
            self.counts[region] += patch > 0
            self.regions[instance.get("instance_id")].append(((left, top, right, bottom), patch))
            if left < min_left:
                min_left = left
            if top < min_top:
                min_top = top
            if right > max_right:
                max_right = right
            if bottom > max_bottom:
                max_bottom = bottom
        self._union_bounds = (
            (min_left, min_top, max_right - min_left, max_bottom - min_top)
            if min_left < max_right and min_top < max_bottom
            else (0, 0, 0, 0)
        )

    def platform_exclusion(self, radius):
        return dilate_mask(self.counts, radius, bounds=self._union_bounds)

    def platform_exclusion_local(self, bounds, radius):
        """Return the dilated exclusion mask cropped to ``bounds`` (x, y, w, h)."""
        x, y, w, h = bounds
        if w <= 0 or h <= 0:
            return np.zeros((0, 0), dtype=np.uint8)
        r = max(0, int(radius))
        left, top = max(0, x - r), max(0, y - r)
        right = min(self.counts.shape[1], x + w + r)
        bottom = min(self.counts.shape[0], y + h + r)
        local = self.counts[top:bottom, left:right]
        if r == 0:
            return (local[y - top:y - top + h, x - left:x - left + w] > 0).astype(np.uint8) * 255
        return dilate_mask(local, r)[y - top:y - top + h, x - left:x - left + w]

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
