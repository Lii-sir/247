"""Share exact nearest-neighbor sampling across masks in the same 2D crop."""
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from algorithm.vision3d.alignment._affine_native import build_projection_grid


@lru_cache(maxsize=4)
def _encoded_source_grid(height: int, width: int, stride: int) -> np.ndarray:
    grid = np.arange(height, dtype=np.float32)[:, None] * stride + np.arange(width, dtype=np.float32)
    grid.setflags(write=False)
    return grid


@dataclass(frozen=True)
class CropMaskProjection:
    source_shape: tuple[int, int]
    transform: np.ndarray
    source_x: np.ndarray
    source_y: np.ndarray

    @classmethod
    def make(cls, source_shape, crop_box, depth_shape, registration):
        if (cv2.__version__ != "5.0.0" or not cv2.useOptimized()
                or "*AVX2" not in cv2.getCPUFeaturesLine().split()):
            return None
        height, width = source_shape
        if min(*source_shape, *depth_shape) <= 0 or max(*source_shape, *depth_shape) >= 32767:
            return None
        matrix = np.asarray(registration.get("homography_2d_to_3d"), dtype=np.float64)
        if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
                or not np.array_equal(matrix[2], [0., 0., 1.])
                or abs(np.linalg.det(matrix[:2, :2])) < 1e-12):
            return None

        # Fit both integer coordinates in an exactly representable float32 pixel.
        # Warping this one-channel image preserves OpenCV's sampling and rounding.
        shift = (width - 1).bit_length()
        stride = 1 << shift
        if height * stride > 2**24:
            return None
        offset_x, offset_y = crop_box[:2]
        transform = matrix @ np.array([[1., 0., offset_x], [0., 1., offset_y], [0., 0., 1.]])
        native_grid = build_projection_grid(source_shape, depth_shape, transform[:2], stride - 1)
        if native_grid is not None:
            source_x, source_y = native_grid
            return cls(source_shape, transform, source_x, source_y)
        encoded = _encoded_source_grid(height, width, stride)
        sampled = cv2.warpPerspective(encoded, transform, depth_shape[::-1], flags=cv2.INTER_NEAREST,
                                      borderMode=cv2.BORDER_CONSTANT, borderValue=-1).astype(np.int32)
        temp = np.empty(depth_shape, dtype=np.int32)
        np.bitwise_right_shift(sampled, shift, out=temp)
        source_y = np.empty(depth_shape, dtype=np.int16)
        np.copyto(source_y, temp, casting="unsafe")
        np.bitwise_and(sampled, stride - 1, out=sampled)
        source_x = np.empty(depth_shape, dtype=np.int16)
        np.copyto(source_x, sampled, casting="unsafe")
        source_x.setflags(write=False)
        source_y.setflags(write=False)
        return cls(source_shape, transform, source_x, source_y)

    def warp_local(self, mask, bounds, *, compact: bool = False):
        """Return only the projected local window mask and its (x0, y0) offset in depth space."""
        left, top, width, height = bounds
        right, bottom = left + width, top + height
        corners = np.array([[x - .5, y - .5, 1.] for x in (left, right) for y in (top, bottom)])
        projected = corners @ self.transform[:2].T
        # Include the nearest-neighbor half-pixel halo and rounding at its edges.
        target_size = self.source_x.shape[::-1]
        x0, y0 = np.clip(np.floor(projected.min(axis=0)) - 2, 0, target_size).astype(int)
        x1, y1 = np.clip(np.ceil(projected.max(axis=0)) + 3, 0, target_size).astype(int)
        if x0 >= x1 or y0 >= y1:
            return np.zeros((0, 0), dtype=np.uint8), (int(x0), int(y0))
        window = np.s_[y0:y1, x0:x1]
        x, y = self.source_x[window], self.source_y[window]
        inside = (left <= x) & (x < right) & (top <= y) & (y < bottom)
        local = np.zeros((int(y1 - y0), int(x1 - x0)), dtype=np.uint8)
        if compact:
            local[inside] = mask[y[inside] - top, x[inside] - left]
        else:
            local[inside] = mask[y[inside], x[inside]]
        return local, (int(x0), int(y0))

    def warp(self, mask, bounds, *, compact: bool = False):
        """Return the full depth mask and the window containing its projected pixels."""
        local, (x0, y0) = self.warp_local(mask, bounds, compact=compact)
        canvas = np.zeros(self.source_x.shape, dtype=np.uint8)
        y1, x1 = y0 + local.shape[0], x0 + local.shape[1]
        window = np.s_[y0:y1, x0:x1]
        if local.size:
            canvas[window] = local
        return canvas, window, (int(x0), int(y0))
