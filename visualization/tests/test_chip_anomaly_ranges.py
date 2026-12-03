"""Regression coverage for touching EfficientAD model-selection intervals."""
from pathlib import Path
import copy
import json
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
from algorithm.runtime.config import feature_parameters
from algorithm.vision2d import chip_anomaly as anomaly


class ChipAnomalyRangeTests(unittest.TestCase):
    def setUp(self):
        config = json.loads((ROOT / "config/products/normal/2D/config.json").read_text(encoding="utf-8-sig"))
        self.config = feature_parameters(config, "chip_anomaly_2d")
        self.config["device"] = "cpu"
        self.inspector = anomaly.ChipAnomalyInspector(self.config, {})

    def test_production_config_has_contiguous_model_ranges(self):
        rules = self.inspector.config["aspect_ratio_models"]
        self.assertEqual(rules[0]["max"], rules[1]["min"])
        self.assertEqual(1.3, rules[1]["min"])

    def test_normalized_disabled_feature_does_not_try_loading_models(self):
        disabled = anomaly.validate_config(None)
        self.assertEqual(disabled, anomaly.validate_config(disabled))
        inspector = anomaly.ChipAnomalyInspector({**disabled, "device": "cpu"}, {})
        self.assertFalse(inspector.enabled)
        self.assertEqual({}, inspector.load())

    def test_former_gap_and_exact_boundaries_choose_expected_model(self):
        for ratio, expected in ((1.0, "chip_short"), (1.299999, "chip_short"),
                                (1.3, "chip_short"), (np.nextafter(1.3, np.inf), "chip_long"),
                                (1.301, "chip_long"), (1.305, "chip_long"),
                                (1.309, "chip_long"), (1.31, "chip_long"), (7., "chip_long")):
            with self.subTest(ratio=ratio):
                self.assertEqual(expected, self.inspector._model_name(ratio))

    def test_touching_ranges_are_sorted_and_validation_is_idempotent(self):
        config = copy.deepcopy(self.config)
        config["aspect_ratio_models"].reverse()
        first = anomaly.validate_config(config)
        self.assertEqual(first, anomaly.validate_config(first))
        inspector = anomaly.ChipAnomalyInspector(first, {})
        self.assertEqual("chip_short", inspector._model_name(1.3))
        self.assertEqual("chip_long", inspector._model_name(1.305))

    def test_actual_internal_overlap_is_still_rejected(self):
        config = copy.deepcopy(self.config)
        config["aspect_ratio_models"][1]["range"][0] = 1.29
        with self.assertRaisesRegex(ValueError, "cannot overlap"):
            anomaly.validate_config(config)

    def test_outside_configured_domain_is_not_silently_routed(self):
        for ratio in (0.09, np.nextafter(7., np.inf), 7.01):
            with self.subTest(ratio=ratio), self.assertRaisesRegex(ValueError, "does not match"):
                self.inspector._model_rule(ratio)

    def test_inspection_in_former_gap_reaches_predictor_and_returns_ok_or_ng(self):
        mask = np.ones((12, 16), np.uint8) * 255
        image = np.zeros((12, 16, 3), np.uint8)
        corners = np.array([[0., 0.], [15., 0.], [15., 11.], [0., 11.]], np.float32)
        predictor = Mock(image_size=16)
        self.inspector.predictors["chip_long"] = predictor
        for passed in (True, False):
            predictor.reset_mock()
            predictor.predict.return_value = ({"is_ok": passed}, {"boxes": []})
            instance = dict(instance_id=1, class_name="chip", mask=mask, is_ok=True)
            # Only geometry and model execution are stubbed: actual production
            # configuration validation, interval routing and result flow run.
            with patch.object(anomaly, "rectified_chip_crop", return_value=(
                    image, 1.305, 0., corners, np.eye(3))):
                result = self.inspector.inspect(image, [instance], (0, 0, 16, 12))
            predictor.predict.assert_called_once()
            self.assertEqual(passed, result["is_ok"])
            self.assertEqual("ok" if passed else "anomaly", result["status"])
            self.assertEqual("chip_long", result["chips"][0]["model"])
            self.assertEqual([1.3, 7.0], result["chips"][0]["model_aspect_ratio_range"])
            self.assertEqual(passed, instance["is_ok"])


if __name__ == "__main__":
    unittest.main()
