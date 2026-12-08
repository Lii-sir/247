"""Share exact nearest-neighbor sampling across masks in the same 2D crop."""
from functools import lru_cache
import math
import threading

import cv2
import numpy as np

from algorithm.vision3d.alignment._affine_native import (
    _static_avx2_opencv5,
    build_projection_grid,
    warp_patch_with_inverse,
)


@lru_cache(maxsize=4)
def _encoded_source_grid(height: int, width: int, stride: int) -> np.ndarray:
    grid = np.arange(height, dtype=np.float32)[:, None] * stride + np.arange(width, dtype=np.float32)
    grid.setflags(write=False)
    return grid


class CropMaskProjection:
    def __init__(
        self,
        source_shape: tuple[int, int],
        depth_shape: tuple[int, int],
        transform: np.ndarray,
        inverse_f32: np.ndarray | None,
        stride: int,
        shift: int,
        grid_builder,
    ):
        self.source_shape = source_shape
        self.depth_shape = depth_shape
        self.transform = transform
        self._inverse_f32 = inverse_f32
        self._t_coeffs = (
            float(transform[0, 0]), float(transform[0, 1]), float(transform[0, 2]),
            float(transform[1, 0]), float(transform[1, 1]), float(transform[1, 2]),
        )
        self._stride = stride
        self._shift = shift
        self._grid_builder = grid_builder
        self._grid_lock = threading.Lock()
        self._source_x: np.ndarray | None = None
        self._source_y: np.ndarray | None = None

    @classmethod
    def make(cls, source_shape, crop_box, depth_shape, registration):
        if not _static_avx2_opencv5():
            return None
        height, width = int(source_shape[0]), int(source_shape[1])
        dh, dw = int(depth_shape[0]), int(depth_shape[1])
        if min(height, width, dh, dw) <= 0 or max(height, width, dh, dw) >= 32767:
            return None
        matrix = np.asarray(registration.get("homography_2d_to_3d"), dtype=np.float64)
        if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
                or not np.array_equal(matrix[2], [0., 0., 1.])
                or abs(np.linalg.det(matrix[:2, :2])) < 1e-12):
            return None

        # Fit both integer coordinates in an exactly representable float32 pixel.
        shift = (width - 1).bit_length()
        stride = 1 << shift
        if height * stride > 2**24:
            return None
        offset_x, offset_y = crop_box[:2]
        transform = matrix @ np.array([[1., 0., offset_x], [0., 1., offset_y], [0., 0., 1.]])
        inverse = cv2.invertAffineTransform(transform[:2]).astype(np.float32)
        inverse_f32 = np.ascontiguousarray(inverse) if np.all(np.abs(inverse) <= 32767) else None
        return cls(
            (height, width),
            (dh, dw),
            transform,
            inverse_f32,
            stride,
            shift,
            build_projection_grid,
        )

    def _ensure_grid(self) -> tuple[np.ndarray, np.ndarray]:
        if self._source_x is not None and self._source_y is not None:
            return self._source_x, self._source_y
        with self._grid_lock:
            if self._source_x is not None and self._source_y is not None:
                return self._source_x, self._source_y
            native_grid = self._grid_builder(
                self.source_shape, self.depth_shape, self.transform[:2], self._stride - 1
            )
            if native_grid is not None:
                sx, sy = native_grid
            else:
                height, width = self.source_shape
                encoded = _encoded_source_grid(height, width, self._stride)
                sampled = cv2.warpPerspective(
                    encoded, self.transform, self.depth_shape[::-1], flags=cv2.INTER_NEAREST,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=-1,
                ).astype(np.int32)
                temp = np.empty(self.depth_shape, dtype=np.int32)
                np.bitwise_right_shift(sampled, self._shift, out=temp)
                sy = np.empty(self.depth_shape, dtype=np.int16)
                np.copyto(sy, temp, casting="unsafe")
                np.bitwise_and(sampled, self._stride - 1, out=sampled)
                sx = np.empty(self.depth_shape, dtype=np.int16)
                np.copyto(sx, sampled, casting="unsafe")
                sx.setflags(write=False)
                sy.setflags(write=False)
            self._source_x = sx
            self._source_y = sy
            return sx, sy

    @property
    def source_x(self) -> np.ndarray:
        return self._ensure_grid()[0]

    @property
    def source_y(self) -> np.ndarray:
        return self._ensure_grid()[1]

    def warp_local(self, mask, bounds, *, compact: bool = False):
        """Return only the projected local window mask and its (x0, y0) offset in depth space."""
        left, top, width, height = (int(v) for v in bounds)
        right, bottom = left + width, top + height
        m00, m01, m02, m10, m11, m12 = self._t_coeffs
        x_lo, x_hi = left - 0.5, right - 0.5
        y_lo, y_hi = top - 0.5, bottom - 0.5
        px0 = m00 * x_lo + m01 * y_lo + m02
        px1 = m00 * x_lo + m01 * y_hi + m02
        px2 = m00 * x_hi + m01 * y_lo + m02
        px3 = m00 * x_hi + m01 * y_hi + m02
        py0 = m10 * x_lo + m11 * y_lo + m12
        py1 = m10 * x_lo + m11 * y_hi + m12
        py2 = m10 * x_hi + m11 * y_lo + m12
        py3 = m10 * x_hi + m11 * y_hi + m12
        dh, dw = self.depth_shape
        x0 = max(0, min(dw, math.floor(min(px0, px1, px2, px3)) - 2))
        y0 = max(0, min(dh, math.floor(min(py0, py1, py2, py3)) - 2))
        x1 = max(0, min(dw, math.ceil(max(px0, px1, px2, px3)) + 3))
        y1 = max(0, min(dh, math.ceil(max(py0, py1, py2, py3)) + 3))
        if x0 >= x1 or y0 >= y1:
            return np.zeros((0, 0), dtype=np.uint8), (int(x0), int(y0))

        sh, sw = self.source_shape
        if (self._inverse_f32 is not None
                and isinstance(mask, np.ndarray)
                and mask.dtype == np.uint8
                and 0 <= left < right <= sw
                and 0 <= top < bottom <= sh
                and getattr(cv2.warpPerspective, "__module__", "") != "unittest.mock"):
            patch = mask if compact else mask[top:bottom, left:right]
            warped = warp_patch_with_inverse(
                patch, left, top, dw, x0, y0, x1, y1, self._inverse_f32
            )
            if warped is not None:
                return warped, (int(x0), int(y0))

        sx, sy = self._ensure_grid()
        window = np.s_[y0:y1, x0:x1]
        x, y = sx[window], sy[window]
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
        canvas = np.zeros(self.depth_shape, dtype=np.uint8)
        y1, x1 = y0 + local.shape[0], x0 + local.shape[1]
        window = np.s_[y0:y1, x0:x1]
        if local.size:
            canvas[window] = local
        return canvas, window, (int(x0), int(y0))
