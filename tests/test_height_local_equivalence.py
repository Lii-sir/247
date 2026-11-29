"""Compare localized height operations against the original full-image formulas."""
from dataclasses import replace
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from algorithm.vision3d.measurement import height_measurement as height
from algorithm.vision3d.measurement._height_percentile_native import select_depth_samples
from algorithm.vision3d.measurement.height_percentile import pick_height_samples
from algorithm.vision3d.measurement.mask_coverage import MaskCoverage


def reference_local_plane(depth, target_mask, exclude_mask, config):
    target = (np.asarray(target_mask) > 0).astype(np.uint8)
    if not np.any(target) or config.platform_local_ring_px <= 0:
        return None
    outer = cv2.dilate(target, height._ellipse_kernel(config.platform_local_ring_px)) > 0
    inner = cv2.dilate(target, height._ellipse_kernel(max(1, config.semantic_exclusion_dilation_px))) > 0
    ring = outer & ~inner & (exclude_mask == 0) & height._valid_depth(depth, config)
    ys, xs = np.nonzero(ring)
    if len(xs) < config.plane_min_valid_points:
        return None
    try:
        return height._fit_plane_points(depth, xs, ys, config, "local_wire_platform")
    except ValueError:
        return None


def reference_measure(depth, mask, plane, config, reference, max_height):
    valid = (mask > 0) & height._valid_depth(depth, config)
    ys, xs = np.nonzero(valid)
    result = dict(reference=reference, is_valid=False, is_ok=False,
                  height_mm=None, height_diff_mm=None, point=None)
    if not len(xs) or plane is None:
        return result
    values = depth[ys, xs].astype(np.float64)
    index = int(np.argmin(np.abs(values - np.percentile(values, config.height_percentile))))
    x, y, value = int(xs[index]), int(ys[index]), float(values[index])
    absolute = (value - config.gray_offset) * config.vertical_resolution_mm
    base = (height._evaluate_plane(plane, x, y) - config.gray_offset) * config.vertical_resolution_mm
    return dict(reference=reference, is_valid=True,
                is_ok=None if max_height is None else bool(absolute - base < max_height),
                height_mm=float(absolute), height_diff_mm=float(absolute - base), point=dict(x=x, y=y))


class LocalHeightTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(391)
        yy, xx = np.indices((180, 260))
        self.depth = (33000 + xx + yy * 2 + self.rng.integers(-4, 5, xx.shape)).astype(np.uint16)
        self.depth[self.rng.random(xx.shape) < 0.05] = 0
        self.depth[self.rng.random(xx.shape) < 0.05] = 65535
        self.excluded = (self.rng.random(xx.shape) < 0.08).astype(np.uint8) * 255
        self.config = height.HeightConfig(plane_min_valid_points=10, chip_min_valid_points=10,
                                          platform_local_ring_px=12)

    def test_chip_exclusion_reuses_coverage_with_overlaps_and_neighbors(self):
        shape = (12, 16)
        instances = []
        for instance_id, (left, top, right, bottom) in (
                (7, (0, 2, 7, 9)), (3, (4, 4, 6, 6)), (9, (7, 0, 8, 12)), (7, (9, 4, 14, 7))):
            mask = np.zeros(shape, np.uint8)
            mask[top:bottom, left:right] = 255
            instances.append(dict(instance_id=instance_id, _mask_3d_array=mask,
                                  mask_3d_local={"bounding_box": [left, top, right, bottom]}))
        coverage = MaskCoverage(instances, shape)
        overall = np.maximum.reduce([item["_mask_3d_array"] for item in instances])
        other = np.maximum.reduce([item["_mask_3d_array"] for item in instances if item["instance_id"] != 7])
        for radius in (0, 1, 3, 30):
            np.testing.assert_array_equal(coverage.platform_exclusion(radius), height.dilate_mask(overall, radius))
            for x, y, w, h in ((0, 2, 7, 7), (9, 4, 5, 3)):
                expected = height.dilate_mask(other, radius)[y:y+h, x:x+w]
                np.testing.assert_array_equal(coverage.chip_exclusion(7, (x, y, w, h), radius), expected)

    def test_cached_platform_samples_and_cropped_chip_exclusion_match_full_fit(self):
        roi = np.zeros(self.depth.shape, np.uint8)
        roi[3:110, 19:170] = 255
        samples = height.platform_samples(self.depth, self.config, roi, self.excluded)
        expected_mask = (roi > 0) & (self.excluded == 0) & height._valid_depth(self.depth, self.config)
        np.testing.assert_array_equal(samples[0], expected_mask)
        self.assertEqual(height.fit_platform_plane(self.depth, self.config, roi, self.excluded),
                         height.fit_platform_plane(self.depth, self.config, roi, self.excluded, samples=samples))
        x, y, w, h = cv2.boundingRect(roi)
        self.assertEqual(height.fit_chip_plane(self.depth, roi, self.config, self.excluded),
                         height.fit_chip_plane(self.depth, roi, self.config, self.excluded[y:y+h, x:x+w],
                                               bounds=(x, y, w, h)))

    def test_rust_percentile_matches_numpy_for_ragged_groups_and_ties(self):
        counts = np.array([0, 100, 1, 2, 12000, 0, 128], dtype=np.int64)
        raw = self.rng.integers(33000, 33160, size=counts.sum(), dtype=np.uint16)
        raw[101:103] = [33002, 33000]
        if select_depth_samples(raw, counts, 95.) is None:
            self.skipTest("Rust percentile DLL unavailable")
        for percentile in (0., 5., 25., 50., 66.7, 95., 99.999, 100.):
            with self.subTest(percentile=percentile):
                np.testing.assert_array_equal(select_depth_samples(raw, counts, percentile),
                                              pick_height_samples(raw, counts, percentile))

    def test_chip_representative_height_uses_filtered_fit_points(self):
        ys, xs = np.indices((10, 12))
        depth = (33000 + 3 * xs + 2 * ys).astype(np.uint16)
        mask = np.ones(depth.shape, dtype=np.uint8)
        exclusion = xs < 3
        depth[exclusion] = 41000
        depth[0, 10] = 0
        depth[9, 10] = 65535
        depth[9, 11] = 43000
        used = ~exclusion & height._valid_depth(depth, self.config)
        used[9, 11] = False
        config = replace(self.config, reference_mode="roi_overlap")
        plane = height.fit_chip_plane(depth, mask, config, exclude_mask=exclusion)
        cx, cy = float(xs[used].mean()), float(ys[used].mean())
        self.assertEqual({"x": cx, "y": cy}, plane["fit_center_3d_local"])
        self.assertAlmostEqual((33000 + 3 * cx + 2 * cy - config.gray_offset) * config.vertical_resolution_mm,
                               plane["representative_height_mm"])

    def test_batch_heights_match_scalar_with_offsets_invalid_depth_and_ties(self):
        depth = np.array([[33000, 33002, 65535, 33004], [33002, 33000, 0, 33004],
                          [33010, 33000, 33001, 33001]], dtype=np.uint16)
        regions = [(np.ones((2, 4), np.uint8), (0, 0)), (np.zeros((2, 1), bool), (2, 0)),
                   (np.ones((2, 2), bool), (2, 0)), (np.ones((1, 3), np.uint8), (1, 2))]
        plane = {"coefficients": [1.25, -.4, 32900.5]}
        for percentile in (5., 50., 75., 95., 100.):
            config = replace(self.config, height_percentile=percentile)
            for fixed in (None, 0.0, 0.14):
                with self.subTest(percentile=percentile, fixed=fixed):
                    expected = [height.measure_mask_height(depth, mask, plane, config, "chip", .8,
                        mask_offset=offset, reference_height_mm=fixed) for mask, offset in regions]
                    for bounds in (None, [cv2.boundingRect(mask.astype(np.uint8)) for mask, _ in regions]):
                        self.assertEqual(expected, height.measure_mask_heights(
                            depth, regions, plane, config, "chip", .8, reference_height_mm=fixed, bounds=bounds))

    def test_local_planes_match_full_frame_at_edges_and_for_disjoint_targets(self):
        for radius, inner in [(12, 3), (2, 8), (0, 3)]:
            config = replace(self.config, platform_local_ring_px=radius,
                             semantic_exclusion_dilation_px=inner)
            for x, y in [(0, 0), (250, 0), (0, 170), (250, 170), (110, 60)]:
                mask = np.zeros(self.depth.shape, np.uint8)
                mask[y:y + 10, x:x + 10] = 255
                for disjoint in [False, True]:
                    if disjoint:
                        mask[40:45, 30:35] = 255
                    with self.subTest(radius=radius, inner=inner, x=x, y=y, disjoint=disjoint):
                        self.assertEqual(height.fit_local_platform_plane(
                            self.depth, mask, self.excluded, config), reference_local_plane(
                            self.depth, mask, self.excluded, config))

    def test_local_plane_empty_invalid_excluded_and_wrong_shape(self):
        mask = np.zeros(self.depth.shape, np.uint8)
        self.assertIsNone(height.fit_local_platform_plane(self.depth, mask, self.excluded, self.config))
        mask[50:70, 100:120] = 255
        for depth, excluded in [(self.depth * 0, self.excluded),
                                 (self.depth, np.ones_like(self.excluded))]:
            self.assertEqual(height.fit_local_platform_plane(depth, mask, excluded, self.config),
                             reference_local_plane(depth, mask, excluded, self.config))
        with self.assertRaises(ValueError):
            height.fit_local_platform_plane(self.depth, mask[:10], self.excluded, self.config)
        with self.assertRaises(ValueError):
            height.fit_local_platform_plane(self.depth, mask, self.excluded[:10], self.config)

    def test_sparse_height_preserves_point_order_percentile_and_invalid_result(self):
        plane = dict(coefficients=[1.0, 2.0, 33000.0])
        for density in [0, 0.001, 0.1, 1.0]:
            mask = (self.rng.random(self.depth.shape) < density).astype(np.int16)
            mask[0, 0] = -1  # Negative values are not foreground.
            for percentile in [1, 50, 95, 100]:
                config = replace(self.config, height_percentile=percentile)
                for current_plane in [plane, None]:
                    for limit in [0.0, 0.8, None]:
                        with self.subTest(density=density, percentile=percentile,
                                          plane=current_plane, limit=limit):
                            self.assertEqual(height.measure_mask_height(
                                self.depth, mask, current_plane, config, "platform", limit),
                                reference_measure(self.depth, mask, current_plane, config,
                                                  "platform", limit))

    def test_chip_matching_reuses_regions_and_preserves_smallest_enclosing_chip(self):
        from algorithm.application.board import detect_board
        large = np.zeros((100, 140), np.uint8)
        large[10:90, 10:130] = 255
        large[30:70, 40:100] = 0  # The external-region contract fills holes.
        small = np.zeros_like(large)
        small[35:65, 45:95] = 255
        chips = [{"instance_id": 1, "_mask_2d_array": large},
                 {"instance_id": 2, "_mask_2d_array": small}]
        with patch.object(detect_board, "_filled_external_region",
                          wraps=detect_board._filled_external_region) as filled:
            detect_board.DetectBoard._prepare_chip_regions(chips)
            for _ in range(3):
                for x, y, expected in [(50, 50, 2), (20, 20, 1), (0, 0, None)]:
                    bond = np.zeros_like(large)
                    bond[y, x] = 255
                    chip, inside = detect_board.DetectBoard._matching_chip(
                        {"_mask_2d_array": bond}, chips)
                    self.assertEqual(chip["instance_id"] if chip else None, expected)
                    self.assertEqual(inside, expected is not None)
            self.assertEqual(filled.call_count, len(chips))


if __name__ == "__main__":
    unittest.main()
