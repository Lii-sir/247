"""Exact differential checks for local 2D masks and shared grayscale."""
import importlib
from pathlib import Path
import sys
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock, patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "tests"))
from algorithm.application.board.detect_board import DetectBoard, _mask_geometry
from reference_silver_continuity import measure_continuity as reference_continuity
from reference_silver_overflow import measure_overflow as reference_overflow
from algorithm.vision2d.chip_alignment import measure_chip_alignment
from algorithm.vision2d.instance_geometry import share_instances
from algorithm.vision3d.alignment.registration import platform_mask_2d, RegistrationConfig
silver = importlib.import_module("algorithm.vision2d.silver_inspection")
anomaly = importlib.import_module("algorithm.vision2d.chip_anomaly")


class Local2DTests(unittest.TestCase):
    def test_overflow_candidate_crop_matches_full_frame_reference(self):
        rng = np.random.default_rng(20261129)
        polygons = [((11., 15.), (95., 15.), (95., 79.), (11., 79.)),
                    ((-5., 8.5), (101.25, -4.), (90., 79.), (15., 84.)),
                    ((10., 10.), (90., 10.), (90., 45.), (45., 45.), (45., 80.), (10., 80.))]
        for case in range(70):
            mask = rng.random((98, 112)) < (0.04 if case % 2 else 0.55)
            if case % 7 == 0:
                mask[:] = False
            elif case % 7 == 1:
                mask[:] = False
                mask[81:83, 99:102] = True
                mask[11:15, 22:24] = True
            elif case % 7 == 2:
                mask[:16] = mask[77:] = False
                mask[:, :12] = mask[:, 94:] = False
            elif case % 7 == 3:
                mask[:] = True
            if case % 3 == 0:
                mask = mask[::-1, ::-1]
            mask.setflags(write=False)
            for polygon in polygons:
                with self.subTest(case=case, polygon=polygon):
                    boundary = silver.Boundary(polygon, "polygon")
                    settings = silver.OverflowSettings(tolerance_px=(case % 7) / 2,
                                                        min_area_px=case % 6 + 1)
                    expected = reference_overflow(mask, boundary, settings)
                    actual = silver.measure_overflow(mask, boundary, settings)
                    slim = silver.measure_overflow(mask, boundary, settings, include_masks=False)
                    self.assertEqual(actual.summary(), expected.summary())
                    self.assertEqual(slim.summary(), expected.summary())
                    self.assertIsNone(slim.silver_mask)
                    self.assertIsNone(slim.outside_mask)
                    for name in ("silver_mask", "outside_mask", "defect_mask"):
                        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name))

    def test_empty_overflow_candidates_do_not_run_connected_components(self):
        boundary = silver.Boundary(((0., 0.), (20., 0.), (20., 20.), (0., 20.)), "polygon")
        with patch.object(silver.cv2, "connectedComponentsWithStats", side_effect=AssertionError("no candidates")):
            result = silver.measure_overflow(np.ones((20, 20), bool), boundary, silver.OverflowSettings())
        self.assertEqual(result.candidate_area_px, 0)
        self.assertEqual(result.regions, [])
        self.assertFalse(result.defect_mask.any())

    def test_platform_and_later_registration_share_one_grayscale(self):
        image = np.random.default_rng(19).integers(0, 256, (120, 180, 3), np.uint8)
        detector = DetectBoard(lambda _: None)
        detector.height_order = None
        detector.registration_config = RegistrationConfig()
        detector._stream_board_id = Mock(return_value="gray")
        detector._stream_piece_id = Mock(return_value=1)
        detector._read_2d = Mock(return_value=image)
        detector._stream_crop = Mock(return_value=(image, (0, 0, 180, 120), None, []))
        converter = cv2.cvtColor
        expected = platform_mask_2d(image, detector.registration_config)
        with patch.object(cv2, "cvtColor", wraps=converter) as convert:
            prepared = detector.prepare_2d_piece({})
            gray = detector._prepared_gray_image(prepared)
        self.assertEqual(convert.call_count, 1)
        np.testing.assert_array_equal(prepared["registration_mask"], expected)
        np.testing.assert_array_equal(gray, converter(image, cv2.COLOR_BGR2GRAY))
        self.assertIs(gray, prepared["gray_image"])
        detector.height_order = ()
        with patch.object(cv2, "cvtColor", side_effect=AssertionError("3D disabled")):
            prepared = detector.prepare_2d_piece({})
        self.assertIsNone(prepared["gray_image"])
        self.assertIsNone(prepared["registration_mask"])

    def test_shared_grayscale_rejects_mismatched_shape_or_dtype(self):
        image = np.zeros((20, 30, 3), np.uint8)
        for gray in (np.zeros((19, 30), np.uint8), np.zeros((20, 30), np.float32), image):
            with self.assertRaises(ValueError):
                platform_mask_2d(image, RegistrationConfig(), gray_image=gray)

    def test_chip_stats_reuse_preserves_distinct_contour_rules(self):
        for case in range(8):
            mask = np.zeros((100, 120), np.uint8)
            mask[15:45, 10:40] = 255
            mask[20:23, 20:23] = 0
            if case % 2:
                mask[65:75, 90:105] = 255
            if case % 4 == 2:
                mask[:] = 0
                mask[5:8, 5] = 255
            if case % 4 == 3:
                mask = mask[::-1, ::-1]
            if case > 3:
                mask = mask.astype(bool)
            mask.setflags(write=False)
            binary = mask.astype(np.uint8)
            bounds, area = cv2.boundingRect(binary), cv2.countNonZero(binary)
            instance = dict(instance_id=1, class_name="chip", mask=mask)
            expected = measure_chip_alignment([dict(instance)], {}, (200, -30))
            cached = dict(instance, _mask_bbox=bounds, _mask_area_px=area)
            with patch.object(cv2, "boundingRect", side_effect=AssertionError("bounds cached")), \
                 patch.object(cv2, "countNonZero", side_effect=AssertionError("area cached")):
                self.assertEqual(measure_chip_alignment([cached], {}, (200, -30)), expected)
            # Old/external inputs that only retain bounds still count local pixels.
            self.assertEqual(measure_chip_alignment([dict(instance, _mask_bbox=bounds)], {}, (200, -30)), expected)
            if area > 3:
                points = anomaly._chip_contour_points(mask, (200, -30))
                with patch.object(cv2, "boundingRect", side_effect=AssertionError("bounds cached")):
                    np.testing.assert_array_equal(
                        anomaly._chip_contour_points(mask, (200, -30), bounds=bounds), points)

    def test_instance_area_survives_worker_publication(self):
        instance = dict(class_name="chip", mask=np.ones((3, 4), np.uint8),
                        _mask_bbox=(0, 0, 4, 3), _mask_area_px=12)
        inputs = Mock()
        _, records = share_instances([instance], inputs)
        self.assertEqual(records[0]["fields"]["_mask_area_px"], 12)
        self.assertEqual(records[0]["fields"]["_mask_bbox"], (0, 0, 4, 3))

    def test_continuity_matches_frozen_full_frame_reference(self):
        rng = np.random.default_rng(20261016)
        shape = (140, 180)
        for case in range(30):
            chip = np.zeros(shape, np.uint8)
            for x, y, w, h in [(0, 0, 20, 25), (40, 35, 30, 25),
                                (85, 40, 20, 20), (160, 120, 20, 20)]:
                chip[y:y + h, x:x + w] = 255
            chip[42:46, 49:53] = 0
            instances = [dict(class_name="chip", mask=chip),
                         dict(class_name="silver", mask=(rng.random(shape) < case / 30).astype(np.uint8)),
                         dict(class_name="wire", mask=(rng.random(shape) < 0.15).astype(np.uint8))]
            config = silver.ContinuitySettings(
                min_chip_area_px=20, outward_length_px=1 + case % 25,
                sector_count=[4, 72, 720][case % 3], occlusion_dilation_px=case % 3,
                min_valid_sector_px=1 + case % 4, min_sector_coverage=case / 30)
            with self.subTest(case=case):
                try:
                    expected = reference_continuity(instances, shape, config)
                except ValueError as expected_error:
                    with self.assertRaises(ValueError) as actual_error:
                        silver.measure_continuity(instances, shape, config)
                    self.assertEqual(str(actual_error.exception), str(expected_error))
                    continue
                actual = silver.measure_continuity(instances, shape, config)
                slim = silver.measure_continuity(instances, shape, config, include_masks=False)
                self.assertEqual(actual.summary(), expected.summary())
                self.assertEqual(slim.summary(), expected.summary())
                self.assertEqual(slim.is_disconnected, expected.is_disconnected)
                self.assertIsNone(slim.ring_mask)
                for name in ["chip_mask", "ring_mask", "silver_mask", "occlusion_mask", "missing_mask"]:
                    np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name))

    def test_continuity_preserves_error_messages(self):
        shape = (40, 60)
        mask = np.zeros(shape, np.uint8)
        mask[10:20, 10:20] = 1
        cases = [[], [dict(class_name="chip", mask=mask)],
                 [dict(class_name="chip", mask=mask[:10])]]
        for instances in cases:
            with self.assertRaises(ValueError) as expected:
                reference_continuity(instances, shape, silver.ContinuitySettings())
            with self.assertRaises(ValueError) as actual:
                silver.measure_continuity(instances, shape, silver.ContinuitySettings())
            self.assertEqual(str(actual.exception), str(expected.exception))

    def test_parallel_consumers_convert_target_grayscale_only_once(self):
        image = np.random.default_rng(3).integers(0, 256, (300, 500, 3), np.uint8)
        prepared = dict(image=image, gray_lock=threading.Lock())
        converter = cv2.cvtColor
        with patch("algorithm.application.board.detect_board.cv2.cvtColor", wraps=converter) as convert:
            with ThreadPoolExecutor(max_workers=8) as pool:
                grays = list(pool.map(lambda _: DetectBoard._prepared_gray_image(prepared), range(20)))
        self.assertEqual(convert.call_count, 1)
        self.assertTrue(all(gray is grays[0] for gray in grays))
        np.testing.assert_array_equal(grays[0], converter(image, cv2.COLOR_BGR2GRAY))

    def test_chip_contours_and_geometry_preserve_offsets_and_source(self):
        for x, y in [(0, 0), (20, 30), (100, 60)]:
            mask = np.zeros((80, 140), np.uint8)
            mask[y:y + 20, x:x + 30] = 128
            mask[y + 5:y + 10, x + 5:x + 10] = 0
            original = mask.copy()
            binary = (mask > 0).astype(np.uint8)
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            expected = max((c for c in contours if len(c) >= 3), key=cv2.contourArea).reshape(-1, 2).astype(np.float32)
            expected += [200, -30]
            for view in [mask, mask[::-1, ::-1]]:
                if view is mask:
                    np.testing.assert_array_equal(anomaly._chip_contour_points(view, (200, -30)), expected)
                self.assertEqual(_mask_geometry(view, (200, -30), 1.0),
                                 _mask_geometry(view.astype(bool), (200, -30), 1.0))
            np.testing.assert_array_equal(mask, original)

    def test_efficientad_skips_invalid_chips_and_checks_remaining_chips(self):
        shape = (32, 48)
        pixel = np.zeros(shape, dtype=np.uint8)
        pixel[2, 2] = 255
        line = np.zeros_like(pixel)
        line[5:12, 5] = 255
        valid = np.zeros_like(pixel)
        valid[14:30, 24:40] = 255
        image = np.zeros((*shape, 3), dtype=np.uint8)
        inspector = anomaly.ChipAnomalyInspector({
            "device": "cpu", "aspect_ratio_models": [{"range": [.9, 1.1], "model": "chip"}],
        }, {})
        predictor = Mock(image_size=16)
        predictor.predict.return_value = ({"is_ok": False}, {"boxes": []})
        inspector.predictors["chip"] = predictor
        instances = [dict(instance_id=i, class_name="chip", mask=mask, is_ok=True)
                     for i, mask in enumerate((pixel, line, valid), 1)]

        output = inspector.inspect(image, instances[:2], (0, 0, 48, 32))
        predictor.predict.assert_not_called()
        self.assertEqual("skipped", output["status"])
        self.assertIsNone(output["is_ok"])
        self.assertEqual([], output["chips"])
        self.assertEqual([(1, "insufficient_contour_points"), (2, "degenerate_rectangle")],
                         [(chip["instance_id"], chip["reason"]) for chip in output["skipped_chips"]])

        output = inspector.inspect(image, instances, (0, 0, 48, 32))
        predictor.predict.assert_called_once()
        self.assertEqual([3], [chip["instance_id"] for chip in output["chips"]])
        self.assertEqual("anomaly", output["status"])
        self.assertFalse(output["is_ok"])
        self.assertTrue(all(instance["is_ok"] for instance in instances[:2]))


if __name__ == "__main__":
    unittest.main()
