"""Differential tests against immutable pre-migration sources, including buffers."""
import copy
import importlib
import importlib.util
import os
from pathlib import Path
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from algorithm.vision2d import _inspection_native as native


def reference(name):
    key = "rust_2d_original_" + name
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, ROOT / "tests/rust_2d_reference" / (name + ".py"))
        module = importlib.util.module_from_spec(spec)
        sys.modules[key] = module
        spec.loader.exec_module(module)
    return sys.modules[key]


def current(name):
    return importlib.import_module("algorithm.vision2d." + name)


def compare(test, first, second):
    if isinstance(first, np.ndarray):
        np.testing.assert_array_equal(first, second)
    elif isinstance(first, dict):
        test.assertEqual(list(first), list(second))
        for key in first:
            compare(test, first[key], second[key])
    elif isinstance(first, (list, tuple)):
        test.assertEqual(len(first), len(second))
        for a, b in zip(first, second):
            compare(test, a, b)
    else:
        test.assertEqual(first, second)


class Rust2DTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue(native.available(), "Build native/build_inspection.ps1 before running Rust parity tests")
        self.rng = np.random.default_rng(127203)

    def test_stats_and_geometry_strides_and_types(self):
        for case in range(100):
            mask = self.rng.integers(0, 2, (83, 97), np.uint8)
            if case % 5 == 0:
                mask[:] = 0
            if case % 3 == 0:
                mask = mask[::-2, ::-1]
            if case % 4 == 0:
                mask = mask.astype(bool)
            mask.setflags(write=False)
            stats = native.mask_statistics(mask)
            self.assertEqual(stats, (int(np.count_nonzero(mask)), *cv2.boundingRect(mask.astype(np.uint8))))
            for epsilon in (0., 1., 3.):
                compare(self, reference("instance_geometry").mask_geometry(mask, (130, -20), epsilon),
                        current("instance_geometry").mask_geometry(mask, (130, -20), epsilon))

    def test_instance_masks_labels_order_sources_and_large_rank(self):
        for case in range(100):
            crops, metadata = [], []
            count = 260 if case == 99 else int(self.rng.integers(0, 12))
            for index in range(count):
                crop = self.rng.integers(0, 2, (12, 15), np.uint8)
                if index % 4 == 0:
                    crop[:] = 0
                crops.append((crop, int(self.rng.integers(0, 35)), int(self.rng.integers(0, 35))))
                metadata.append([index % 3, [0.6, 0.9, 0.9][index % 3]])
            transferred = crops, metadata, {0: "wire", 1: "chip", 2: "silver"}
            for compact in (False, True):
                expected = reference("segmentation_instances").build_instances_from_crops(transferred, (60, 60), 3, compact=compact)
                actual = current("segmentation_instances").build_instances_from_crops(transferred, (60, 60), 3, compact=compact)
                compare(self, expected, actual)
        # Force the >255 rank representation on one connected prediction group.
        transferred = ([(np.ones((5, 5), np.uint8), 0, 0)] * 260,
                       [[0, .9]] * 260, {0: "wire"})
        compare(self, reference("segmentation_instances").build_instances_from_crops(transferred, (6, 6), 1),
                current("segmentation_instances").build_instances_from_crops(transferred, (6, 6), 1))

    def test_wire_ports_cyclic_runs_offsets_and_presence(self):
        for case in range(250):
            mask = np.zeros((95, 121), np.uint8)
            for _ in range(case % 5):
                points = self.rng.integers((0, 0), (121, 95), (3, 2), dtype=np.int32)
                cv2.polylines(mask, [points], False, 1, int(self.rng.integers(1, 10)))
            if case % 11 == 0:
                mask[:] = 1
            if case % 3 == 0:
                mask = mask[::-1, ::-1]
            rois = [(10, 10, 100, 80), (-2, 5, 45, 50), (10, 5, 11, 60)] if case % 7 else []
            offset = (case % 9 - 4, case % 7 - 3)
            expected = reference("defect_geometry").measure_wire_bending(mask, rois, .75, offset, (-12, 21))
            actual = current("defect_geometry").measure_wire_bending(mask, rois, .75, offset, (-12, 21))
            compare(self, expected, actual)
            instances = [dict(instance_id=1, class_name="wire", mask=mask)]
            compare(self, reference("wire_roi_presence").check_wire_roi_presence(instances, rois),
                    current("wire_roi_presence").check_wire_roi_presence(instances, rois))

    def test_silver_union_types_crops_and_readonly(self):
        for case in range(120):
            instances = []
            for i in range(case % 9):
                x, y = i * 3, i * 2
                patch_mask = self.rng.integers(0, 2, (20, 30), np.uint8)
                if case % 3 == 0:
                    patch_mask = patch_mask[::-1, ::-1]
                if case % 5 == 0:
                    patch_mask = patch_mask.astype(np.float32) - .5
                patch_mask.setflags(write=False)
                instances.append(dict(class_name="silver", mask=patch_mask, _mask_is_crop=True,
                                      _mask_bbox=(x, y, 30, 20), _mask_full_shape=(80, 100)))
            compare(self, reference("silver_inspection")._union_masks_with_bounds(instances, ["silver"], (80, 100)),
                    current("silver_inspection")._union_masks_with_bounds(instances, ["silver"], (80, 100)))

    def test_chip_rotation_exact_at_angles_and_cached_metadata(self):
        for angle in np.linspace(-90, 90, 181):
            mask = np.zeros((100, 130), np.uint8)
            cv2.fillPoly(mask, [np.rint(cv2.boxPoints(((65, 50), (60, 22), angle))).astype(np.int32)], 255)
            for bounds in (None, cv2.boundingRect(mask)):
                item = dict(instance_id=1, class_name="chip", mask=mask)
                if bounds is not None:
                    item["_mask_bbox"] = bounds
                a, b = copy.deepcopy(item), copy.deepcopy(item)
                compare(self, reference("chip_alignment").measure_chip_alignment([a], {}, (10, -20)),
                        current("chip_alignment").measure_chip_alignment([b], {}, (10, -20)))
                compare(self, a, b)

    def test_disable_missing_dll_and_concurrent_borrowing(self):
        mask = np.eye(100, dtype=np.uint8)[::-1]
        expected = native.mask_statistics(mask)
        with ThreadPoolExecutor(8) as pool:
            self.assertEqual(list(pool.map(lambda _: native.mask_statistics(mask), range(100))), [expected] * 100)
        with patch.dict(os.environ, {"YINXKJ_DISABLE_RUST_2D": "1"}):
            self.assertIsNone(native.mask_statistics(mask))
            compare(self, reference("instance_geometry").mask_geometry(mask, (1, 2), 1.),
                    current("instance_geometry").mask_geometry(mask, (1, 2), 1.))
        with patch.object(native, "_library", return_value=None):
            self.assertFalse(native.available())
            self.assertIsNone(native.mask_statistics(mask))


if __name__ == "__main__":
    unittest.main()
