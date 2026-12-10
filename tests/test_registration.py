"""Registration score equivalence tests; no camera or GPU required."""
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from algorithm.vision3d.alignment import registration


class MaskMappingInputTests(unittest.TestCase):
    def test_shared_projection_preserves_masks_and_geometry(self):
        from algorithm.vision3d.measurement.joint_geometry import JointGeometry

        if (cv2.__version__ != "5.0.0" or not cv2.useOptimized()
                or "*AVX2" not in cv2.getCPUFeaturesLine().split()):
            self.skipTest("shared sampling backend is not enabled")
        geometry = JointGeometry()
        crop = (11, 9, 94, 74)
        target = (42, 61)
        instances = []
        for left, top, right, bottom in ((0, 0, 30, 24), (12, 11, 51, 36), (60, 50, 83, 65)):
            mask = np.zeros((65, 83), np.uint8)
            mask[top:bottom, left:right] = 255
            mask.setflags(write=False)
            instances.append({"mask": mask, "_mask_binary_255": True,
                              "_mask_bbox": (left, top, right-left, bottom-top)})
        for matrix in ([[.5, 0., .25], [0., .5, .25], [0., 0., 1.]],
                       [[.85, -.04, -34.], [.05, .91, -24.], [0., 0., 1.]]):
            registration_data = dict(scale=.5, tx=0., ty=0., homography_2d_to_3d=matrix)
            expected = [geometry._align_instance(item, target, registration_data, crop) for item in instances]
            with patch.object(cv2, "warpPerspective", wraps=cv2.warpPerspective) as warp:
                actual = geometry._align_instances(instances, target, registration_data, crop)
            self.assertEqual(warp.call_count, 1)
            for a, b in zip(expected, actual):
                ox, oy = b.get("_mask_3d_offset", (0, 0))
                local_3d = b["_mask_3d_array"]
                reconstructed = np.zeros(target, dtype=local_3d.dtype)
                if local_3d.size:
                    reconstructed[oy:oy + local_3d.shape[0], ox:ox + local_3d.shape[1]] = local_3d
                np.testing.assert_array_equal(a["_mask_3d_array"], reconstructed)
                self.assertEqual(a["mask_3d_local"], b["mask_3d_local"])
                self.assertEqual(a["mask_2d"], b["mask_2d"])

    def test_normalized_readonly_masks_reuse_source_and_match_legacy_pixels(self):
        base = np.zeros((18, 30), np.uint8)
        base[3:14, 6:25] = 255
        for source in (base, base[:, ::2]):
            original = source.copy()
            source.setflags(write=False)
            for matrix in (None, [[.91, .02, -2.5], [-.01, .95, 1.5], [.0002, -.0001, 1.]]):
                values = dict(scale=.9, tx=-2.5, ty=1.5)
                if matrix is not None:
                    values['homography_2d_to_3d'] = matrix
                expected = registration.align_crop_mask_to_depth(source, (4, 6, 34, 24), (24, 38), values)
                with patch.object(cv2, 'warpPerspective', wraps=cv2.warpPerspective) as warp:
                    actual = registration.align_crop_mask_to_depth(
                        source, (4, 6, 34, 24), (24, 38), values, binary_255=True)
                self.assertIs(warp.call_args.args[0], source)
                np.testing.assert_array_equal(actual, expected)
                np.testing.assert_array_equal(source, original)

    def test_unmarked_uint8_and_other_formats_keep_positive_value_contract(self):
        examples = [np.array([[0, 1, 2], [17, 254, 255]], np.uint8),
                    np.array([[True, False], [False, True]]),
                    np.array([[-3, 0], [1, 256]], np.int16),
                    np.array([[np.nan, -1.], [0., .2]], np.float32)]
        values = dict(scale=1., tx=0., ty=0.)
        for source in examples:
            for trusted in (False, True) if source.dtype != np.uint8 else (False,):
                actual = registration.align_crop_mask_to_depth(
                    source, (0, 0, 3, 2), source.shape, values, binary_255=trusted)
                np.testing.assert_array_equal(actual, (source > 0).astype(np.uint8)*255)

    def test_formal_producer_marks_masks_and_shared_payload_preserves_internal_flag(self):
        from importlib import import_module
        from algorithm.application.board.detect_board import DetectBoard
        from algorithm.execution.processes.registration_process import SharedBoardInputs
        import torch
        detector = DetectBoard.__new__(DetectBoard)
        detector.min_component_area = 1
        result = SimpleNamespace(masks=SimpleNamespace(data=torch.tensor([[[0., .8], [1., .3]]])),
            boxes=SimpleNamespace(cls=torch.tensor([1]), conf=torch.tensor([.9])), names={1: 'wire'})
        instance = detector._extract_instances(result, (2, 2))[0]
        self.assertIs(instance['_mask_binary_255'], True)
        np.testing.assert_array_equal(instance['mask'], np.array([[0, 255], [255, 0]], np.uint8))
        geometry = import_module('algorithm.vision2d.instance_geometry')
        owner = SharedBoardInputs()
        try:
            _, records = geometry.share_instances([instance], owner)
            self.assertIs(records[0]['fields']['_mask_binary_255'], True)
            self.assertNotIn('_mask_binary_255', geometry.public_instance(instance, (0, 0, 2, 2)))
        finally:
            owner.close()

    def test_class_unions_keep_components_separate_and_use_local_confidence(self):
        import torch
        from algorithm.vision2d.segmentation_instances import extract_instances

        masks = np.zeros((4, 24, 30), np.uint8)
        masks[0, 2:6, 2:6] = 1
        masks[0, 2:4, 24:26] = 1
        masks[1, 5:10, 5:10] = 1
        masks[2, 14:19, 20:25] = 1
        masks[2, 22, 0] = 1  # Below min_area after connected-component labeling.
        masks[3, 5:9, 5:9] = 1  # Overlaps wire but belongs to silver.
        result = SimpleNamespace(masks=SimpleNamespace(data=torch.from_numpy(masks)),
            boxes=SimpleNamespace(cls=torch.tensor([1, 1, 1, 2]), conf=torch.tensor([.65, .9, .35, .8])),
            names={1: "wire", 2: "silver"})
        instances = extract_instances(result, masks.shape[1:], 4)
        self.assertEqual([1, 2, 3, 4], [item["instance_id"] for item in instances])
        self.assertEqual(["wire", "wire", "wire", "silver"], [item["class_name"] for item in instances])
        np.testing.assert_allclose([.65, .9, .35, .8], [item["confidence"] for item in instances])
        self.assertEqual([(24, 2, 2, 2), (2, 2, 8, 8), (20, 14, 5, 5), (5, 5, 4, 4)],
                         [item["_mask_bbox"] for item in instances])
        from algorithm.vision2d import mask_access
        self.assertEqual([4, 40, 25, 16], [item["_mask_area_px"] for item in instances])
        self.assertEqual(255, mask_access.full_of(instances[1])[5, 5])
        self.assertEqual(255, mask_access.full_of(instances[3])[5, 5])
        self.assertTrue(all(item.get("_mask_is_crop") is True for item in instances))
        np.testing.assert_array_equal(masks, result.masks.data.numpy())
        result.orig_shape = masks.shape[1:]
        result.boxes.xyxy = torch.tensor([[1.5, 1.5, 26., 6.], [5., 5., 10., 10.],
                                           [0., 14., 25., 23.], [5., 5., 9., 9.]])
        cropped = extract_instances(result, masks.shape[1:], 4)
        self.assertEqual(len(instances), len(cropped))
        for original, packed in zip(instances, cropped):
            np.testing.assert_array_equal(original["mask"], packed["mask"])
            self.assertEqual(original["confidence"], packed["confidence"])

    def test_non_native_masks_exclude_letterbox_padding(self):
        import torch
        from algorithm.vision2d.segmentation_instances import extract_instances

        masks = torch.zeros((1, 8, 8))
        masks[0, :2, :] = 1
        masks[0, 3:5, 4:6] = 1
        result = SimpleNamespace(masks=SimpleNamespace(data=masks),
            boxes=SimpleNamespace(cls=torch.tensor([1]), conf=torch.tensor([.9])), names={1: "wire"})
        instance, = extract_instances(result, (4, 8), 1)
        self.assertEqual((4, 1, 2, 2), instance["_mask_bbox"])
        self.assertEqual(4, instance["_mask_area_px"])

    def test_diagonally_adjacent_crops_are_joined_before_area_filtering(self):
        import torch
        from algorithm.vision2d.segmentation_instances import extract_instances

        masks = torch.zeros((2, 10, 10), dtype=torch.uint8)
        masks[0, 2, 2] = 1
        masks[1, 3, 3] = 1
        result = SimpleNamespace(masks=SimpleNamespace(data=masks), orig_shape=(10, 10),
            boxes=SimpleNamespace(cls=torch.tensor([1, 1]), conf=torch.tensor([.7, .8]),
                                  xyxy=torch.tensor([[2, 2, 3, 3], [3, 3, 4, 4]])), names={1: "wire"})
        instance, = extract_instances(result, (10, 10), 2)
        self.assertEqual((2, 2, 2, 2), instance["_mask_bbox"])
        self.assertEqual(2, instance["_mask_area_px"])
        self.assertAlmostEqual(.8, instance["confidence"])

    def test_single_pixel_region_survives_with_its_own_confidence(self):
        import torch
        from algorithm.vision2d.segmentation_instances import extract_instances

        masks = torch.zeros((2, 8, 8), dtype=torch.uint8)
        masks[0, 1:3, 1:3] = 1
        masks[:, 5, 6] = 1
        result = SimpleNamespace(masks=SimpleNamespace(data=masks),
            boxes=SimpleNamespace(cls=torch.tensor([1, 1]), conf=torch.tensor([.55, .95])),
            names={1: "wire"})
        rectangle, pixel = extract_instances(result, (8, 8), 1)
        self.assertEqual((1, 1, 2, 2), rectangle["_mask_bbox"])
        self.assertEqual((6, 5, 1, 1), pixel["_mask_bbox"])
        self.assertAlmostEqual(.55, rectangle["confidence"])
        self.assertAlmostEqual(.95, pixel["confidence"])
        from algorithm.vision2d import mask_access
        expected = np.zeros((8, 8), dtype=np.uint8)
        expected[5, 6] = 255
        self.assertEqual((1, 1), pixel["mask"].shape)
        np.testing.assert_array_equal(mask_access.full_of(pixel), expected)

    def test_single_pixel_with_more_than_255_confidence_ranks(self):
        import torch
        from algorithm.vision2d import mask_access
        from algorithm.vision2d.segmentation_instances import extract_instances

        masks = torch.zeros((256, 5, 5), dtype=torch.uint8)
        masks[:, 2, 3] = 1
        result = SimpleNamespace(masks=SimpleNamespace(data=masks),
            boxes=SimpleNamespace(cls=torch.ones(256), conf=torch.linspace(.1, .9, 256)), names={1: "wire"})
        instance, = extract_instances(result, (5, 5), 1)
        self.assertEqual((3, 2, 1, 1), instance["_mask_bbox"])
        self.assertEqual((1, 1), instance["mask"].shape)
        self.assertEqual(255, mask_access.full_of(instance)[2, 3])
        self.assertAlmostEqual(.9, instance["confidence"])


class AffineScoreTests(unittest.TestCase):
    def test_only_selected_regions_contribute_to_objective(self):
        gray=np.zeros((20,30),np.uint8)
        depth=np.zeros((20,30),np.uint16)
        depth[:10,10:20]=200  # Only R2 disagrees with the source mask.
        coarse=dict(scale=1.,tx=0.,ty=0.,homography_2d_to_3d=np.eye(3).tolist())
        base=dict(preview_scale=1.,morphology_kernel_size=1,penalty_weight=0.,
                  rois=[[0,0,10,10],[10,0,20,10],[20,0,30,10]])
        for selected,ids,expected in ((None,[1,2,3],1/3),([1],[1],0.),([2],[2],1.),([3,1],[1,3],0.)):
            values=dict(base)
            if selected is not None:values['selected_regions']=selected
            captured=[]
            def optimize(fn,x0,**kwargs):
                captured.append(fn(x0));return SimpleNamespace(x=x0,nit=0)
            with patch.object(registration,'minimize',side_effect=optimize):
                result=registration.refine_affine_registration(gray,depth,coarse,values)
            self.assertEqual(result['affine_scoring_region_ids'],ids)
            self.assertEqual(len(result['affine_zone_losses']),len(ids))
            self.assertAlmostEqual(result['affine_score_before'],expected)
            self.assertAlmostEqual(captured[0],expected)

    def test_invalid_selection_is_rejected_and_ids_survive_clipping(self):
        raw=[[0,0,10,10],[10,0,20,10],[20,0,30,10]]
        for selected in ([],[0],[4],[True],[1,1],'1'):
            with self.assertRaises(ValueError):registration._affine_regions(raw,30,20,selected)
        clipped=[[0,0,0,5],[-5,0,10,12],[20,0,40,12]]
        self.assertEqual(registration._affine_regions(clipped,30,20,[2]),[(2,(0,0,10,12))])

    def test_binary_mismatch_score_matches_int16_absolute_mean(self):
        image = np.zeros((40, 50), dtype=np.uint8)
        image[5:30, 8:42] = 200
        depth = np.zeros((20, 30), dtype=np.uint16)
        depth[2:18, 3:14] = 100
        depth[5:16, 16:27] = 100
        rois = [[2, 1, 13, 10], [14, 4, 29, 19]]
        coarse = {
            "scale": 1.0,
            "tx": 0.0,
            "ty": 0.0,
            "homography_2d_to_3d": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        }
        captured = {}

        def run_objective(objective, x0, **kwargs):
            captured["score"] = objective(x0)
            return SimpleNamespace(x=x0, nit=0)

        with patch.object(registration, "minimize", side_effect=run_objective):
            result = registration.refine_affine_registration(
                image, depth, coarse,
                {"preview_scale": 0.5, "rois": rois, "penalty_weight": 0.0},
            )

        source = cv2.resize((image > 50).astype(np.uint8), None, fx=0.5, fy=0.5,
                            interpolation=cv2.INTER_NEAREST)
        warped = cv2.warpAffine(
            source, registration._scaled_affine(
                registration._affine_parameters_from_matrix(
                    registration._registration_matrix(coarse), 0.5
                )
            ), (30, 20), flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        )
        target = (depth > 0).astype(np.uint8)
        expected_losses = [
            float(np.abs(warped[y0:y1, x0:x1].astype(np.int16)
                         - target[y0:y1, x0:x1].astype(np.int16)).mean())
            for x0, y0, x1, y1 in rois
        ]
        self.assertEqual(result["affine_zone_losses"], expected_losses)
        self.assertAlmostEqual(captured["score"], float(np.mean(expected_losses)))
        self.assertAlmostEqual(result["affine_score_before"], float(np.mean(expected_losses)))

    def test_precomputed_affine_source_mask_matches_full_gray_refinement(self):
        rng = np.random.default_rng(20261201)
        gray = rng.integers(0, 256, (120, 180), dtype=np.uint8)
        depth = (rng.random((60, 90)) > 0.4).astype(np.uint16) * 33000
        coarse = {"scale": 0.5, "tx": 0.0, "ty": 0.0,
                  "homography_2d_to_3d": [[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 1.0]]}
        for kernel_size in (1, 3):
            values = {"preview_scale": 0.5, "threshold_2d": 50, "morphology_kernel_size": kernel_size,
                      "rois": [[5, 5, 45, 55], [45, 5, 85, 55]], "maxiter": 2, "maxfev": 20}
            precomputed = registration.prepare_affine_source_mask(gray, values)
            expected = registration.refine_affine_registration(gray, depth, coarse, values)
            actual = registration.refine_affine_registration(
                precomputed, depth, coarse, values, source_precomputed=True
            )
            for key in ("matrix_2d_to_3d", "homography_2d_to_3d", "affine_score_before",
                        "affine_score_after", "affine_zone_losses", "affine_valid", "is_valid"):
                self.assertEqual(actual[key], expected[key])

    def test_coarse_pyramid_matches_full_match_template_on_large_structured_masks(self):
        search = np.zeros((320, 380), dtype=np.uint8)
        cv2.rectangle(search, (93, 77), (255, 221), 255, -1)
        cv2.circle(search, (170, 145), 35, 0, -1)
        template = search[60:240, 80:270].copy()
        cfg = registration.RegistrationConfig(
            scale=1.0, roi_3d=(0, 0, 190, 180), search_2d_scaled=(0, 0, 380, 320), morphology_kernel_size=1
        )
        padded_depth_mask = np.pad(template, ((0, 25), (0, 0)))
        actual = registration.register_platform_masks(search, padded_depth_mask, cfg)
        resp = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
        _, ref_score, _, (mx, my) = cv2.minMaxLoc(resp)
        self.assertEqual((actual["tx"], actual["ty"]), (-float(mx), -float(my)))
        self.assertAlmostEqual(actual["score"], float(ref_score), places=6)

    def test_native_projection_grid_and_window_warp_match_opencv_exactly(self):
        from unittest.mock import patch
        from algorithm.vision3d.alignment._affine_native import build_projection_grid, warp_mask_window
        from algorithm.vision3d.alignment.mask_projection import CropMaskProjection

        rng = np.random.default_rng(20261202)
        src_shape = (320, 410)
        depth_shape = (260, 310)
        crop_box = (40, 30, 450, 350)
        for _ in range(8):
            mat = [
                [float(rng.uniform(0.55, 0.85)), float(rng.uniform(-0.02, 0.02)), float(rng.uniform(-45.0, 25.0))],
                [float(rng.uniform(-0.02, 0.02)), float(rng.uniform(0.55, 0.85)), float(rng.uniform(-35.0, 20.0))],
                [0.0, 0.0, 1.0],
            ]
            reg_data = {"scale": mat[0][0], "tx": mat[0][2], "ty": mat[1][2], "homography_2d_to_3d": mat}
            native_proj = CropMaskProjection.make(src_shape, crop_box, depth_shape, reg_data)
            with patch("algorithm.vision3d.alignment.mask_projection.build_projection_grid", return_value=None):
                cv_proj = CropMaskProjection.make(src_shape, crop_box, depth_shape, reg_data)
            if native_proj is not None and cv_proj is not None:
                np.testing.assert_array_equal(native_proj.source_x, cv_proj.source_x)
                np.testing.assert_array_equal(native_proj.source_y, cv_proj.source_y)

            wire_patch = (rng.random((48, 130)) > 0.65)
            local_crop = (95, 80, 225, 128)
            warped_win = warp_mask_window(wire_patch, local_crop, depth_shape, reg_data)
            if warped_win is not None:
                patch_3d, (wx0, wy0) = warped_win
                full_expected = registration.align_crop_mask_to_depth(
                    wire_patch.astype(np.uint8) * 255, local_crop, depth_shape, reg_data, binary_255=True
                )
                reconstructed = np.zeros(depth_shape, dtype=np.uint8)
                reconstructed[wy0:wy0 + patch_3d.shape[0], wx0:wx0 + patch_3d.shape[1]] = patch_3d
                np.testing.assert_array_equal(reconstructed, full_expected)

    def test_pattern_optimizer_rust_matches_python_exactly(self):
        import os
        from unittest.mock import patch

        gray = np.zeros((480, 640), dtype=np.uint8)
        cv2.rectangle(gray, (80, 60), (260, 200), 200, -1)
        cv2.rectangle(gray, (320, 120), (560, 380), 200, -1)
        cv2.circle(gray, (220, 340), 55, 200, -1)
        true_m = np.array([[0.502, 0.001, 4.0], [-0.001, 0.498, -3.0]], dtype=np.float64)
        target_bin = cv2.warpAffine((gray > 50).astype(np.uint8), true_m, (320, 240), flags=cv2.INTER_NEAREST)
        depth = target_bin.astype(np.uint16) * 33000
        coarse = {"scale": 0.5, "tx": 0.0, "ty": 0.0,
                  "homography_2d_to_3d": [[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 1.0]]}
        values = {
            "optimizer": "pattern",
            "preview_scale": 0.5,
            "threshold_2d": 50,
            "morphology_kernel_size": 1,
            "rois": [[10, 10, 150, 110], [160, 40, 300, 200], [40, 120, 160, 220]],
            "maxfev": 150,
        }
        rust_res = registration.refine_affine_registration(gray, depth, coarse, values)
        with patch.dict(os.environ, {"YINXKJ_DISABLE_RUST_AFFINE": "1"}):
            py_res = registration.refine_affine_registration(gray, depth, coarse, values)

        self.assertEqual(rust_res["affine_optimizer"], "pattern")
        self.assertEqual(py_res["affine_optimizer"], "pattern")
        self.assertTrue(rust_res["affine_valid"])
        self.assertLess(rust_res["affine_score_after"], rust_res["affine_score_before"])
        self.assertEqual(rust_res["affine_function_evaluations"], py_res["affine_function_evaluations"])
        self.assertAlmostEqual(rust_res["affine_score_after"], py_res["affine_score_after"], places=12)
        np.testing.assert_allclose(rust_res["affine_matrix_2d_to_3d"], py_res["affine_matrix_2d_to_3d"], atol=1e-12)
        if registration._PROCESS_NATIVE_VALIDATED:
            self.assertGreater(rust_res["affine_rust_score_calls"], 0)

    def test_pattern_optimizer_invalid_name_and_budget_cap(self):
        gray = np.zeros((120, 160), dtype=np.uint8)
        cv2.rectangle(gray, (20, 20), (140, 100), 200, -1)
        depth = (cv2.resize((gray > 50).astype(np.uint8), (80, 60), interpolation=cv2.INTER_NEAREST)).astype(np.uint16) * 33000
        coarse = {"scale": 0.5, "tx": 2.0, "ty": -1.0,
                  "homography_2d_to_3d": [[0.5, 0.0, 2.0], [0.0, 0.5, -1.0], [0.0, 0.0, 1.0]]}
        bad = registration.refine_affine_registration(
            gray, depth, coarse, {"optimizer": "unknown", "rois": [[5, 5, 75, 55]]}
        )
        self.assertFalse(bad["affine_valid"])
        self.assertIn("powell or pattern", bad["affine_error"])

        capped = registration.refine_affine_registration(
            gray, depth, coarse, {"optimizer": "pattern", "rois": [[5, 5, 75, 55]], "maxfev": 5}
        )
        self.assertLessEqual(capped["affine_function_evaluations"], 5)

    def test_binary_ccoeff_matches_opencv_match_template(self):
        from algorithm.vision3d.alignment._affine_native import match_binary_ccoeff

        rng = np.random.default_rng(20261208)
        search = (rng.random((110, 145)) > 0.42).astype(np.uint8) * 255
        tmpl = search[18:88, 23:115].copy()
        tmpl[10:20, 15:30] = 255 - tmpl[10:20, 15:30]
        sub = search[12:96, 17:123]
        native = match_binary_ccoeff(sub, tmpl)
        if native is not None:
            score, mx, my = native
            _, ref_score, _, (rx, ry) = cv2.minMaxLoc(cv2.matchTemplate(sub, tmpl, cv2.TM_CCOEFF_NORMED))
            self.assertEqual((mx, my), (rx, ry))
            self.assertAlmostEqual(score, float(ref_score), places=6)

    def test_bitpacked_source_mask_matches_unpacked_refinement_exactly(self):
        from algorithm.vision3d.alignment._affine_native import pack_source_bits

        gray = np.zeros((480, 643), dtype=np.uint8)
        cv2.rectangle(gray, (60, 50), (580, 420), 200, -1)
        cv2.circle(gray, (220, 200), 48, 0, -1)
        cv2.rectangle(gray, (360, 140), (470, 310), 0, -1)
        true_m = np.array([[0.503, 0.002, 5.0], [-0.001, 0.497, -4.0]], dtype=np.float64)
        target_bin = cv2.warpAffine((gray > 50).astype(np.uint8), true_m, (321, 240), flags=cv2.INTER_NEAREST)
        depth = target_bin.astype(np.uint16) * 33000
        coarse = {"scale": 0.5, "tx": 0.0, "ty": 0.0,
                  "homography_2d_to_3d": [[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 1.0]]}
        values = {
            "optimizer": "pattern",
            "preview_scale": 0.5,
            "threshold_2d": 50,
            "morphology_kernel_size": 1,
            "rois": [[10, 10, 150, 110], [160, 40, 305, 200], [40, 120, 160, 220]],
            "maxfev": 150,
        }
        src_mask = registration.prepare_affine_source_mask(gray, values)
        packed = pack_source_bits(src_mask)
        if packed is None:
            self.skipTest("Rust packed affine DLL unavailable on this platform")
        self.assertEqual(packed.shape, (src_mask.shape[0], (src_mask.shape[1] + 7) // 8))
        unpacked_res = registration.refine_affine_registration(
            src_mask, depth, coarse, values, source_precomputed=True,
        )
        packed_res = registration.refine_affine_registration(
            packed, depth, coarse, values,
            source_precomputed=True, source_bitpacked=True, source_bit_shape=src_mask.shape,
        )
        self.assertEqual(unpacked_res["affine_function_evaluations"], packed_res["affine_function_evaluations"])
        self.assertEqual(unpacked_res["affine_stages"][0]["source_size"], packed_res["affine_stages"][0]["source_size"])
        self.assertAlmostEqual(unpacked_res["affine_score_after"], packed_res["affine_score_after"], places=12)
        np.testing.assert_allclose(unpacked_res["affine_matrix_2d_to_3d"], packed_res["affine_matrix_2d_to_3d"], atol=1e-12)


if __name__ == "__main__":
    unittest.main()
