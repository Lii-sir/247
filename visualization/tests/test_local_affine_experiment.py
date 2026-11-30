"""Geometry and rejection checks for the independent local-affine experiment."""
import importlib.util
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

SPEC = importlib.util.spec_from_file_location(
    "local_affine_experiment", Path(__file__).resolve().parents[1] / "benchmark_local_affine.py")
experiment = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = experiment
SPEC.loader.exec_module(experiment)


class LocalAffineTests(unittest.TestCase):
    def test_known_affine_on_independent_grid(self):
        cv2.setNumThreads(1)
        result = experiment.synthetic_experiment(12)
        self.assertEqual(result["valid"], 12)
        self.assertLess(result["grid_max_px"]["maximum"], .5)

    def test_heldout_points_are_not_used_to_fit(self):
        source = np.array([(x,y) for y in (20,80,50) for x in (10,40,70,100)])
        target = source + [3.,-2.]
        matches = [dict(index=i,source=p.tolist(),target=q.tolist(),accepted=True,score=1.)
                   for i,(p,q) in enumerate(zip(source,target))]
        for row in matches[8:]:
            row["target"][0] += 5
        result = experiment.solve_tracked(matches)
        self.assertFalse(result["valid"])
        np.testing.assert_allclose(result["matrix"], [[1,0,3],[0,1,-2]], atol=1e-8)
        self.assertGreater(result["heldout_max_px"], 4.9)

    def test_flat_templates_cannot_supply_anchors(self):
        self.assertEqual(experiment.select_anchors(np.full((200,300),60,np.uint8)), [])

    def test_search_boundary_is_rejected(self):
        rng = np.random.default_rng(2)
        patch = rng.integers(0,255,(31,31),dtype=np.uint8)
        image = np.zeros((200,200),np.uint8)
        image[85:116,101:132] = patch
        result = experiment.track_anchors([experiment.Anchor((100,100),patch)],image)
        self.assertFalse(result[0]["accepted"])
        self.assertEqual(result[0]["reason"],"boundary")

    def test_transform_composition_uses_inverse_camera_motion(self):
        calibrated = experiment.homogeneous([[.3,0,-10],[0,.3,8]])
        camera_motion = experiment.homogeneous([[1,0,5],[0,1,-2]])
        depth_motion = experiment.homogeneous([[1,0,-3],[0,1,4]])
        matrix = depth_motion @ calibrated @ np.linalg.inv(camera_motion)
        original = np.array([[100.,200.],[700.,400.]])
        current = experiment.project(original,camera_motion)
        np.testing.assert_allclose(experiment.project(current,matrix),
                                   experiment.project(experiment.project(original,calibrated),depth_motion))

    def test_quality_score_matches_production_full_objective(self):
        rng=np.random.default_rng(19)
        source=rng.integers(0,2,(140,230),dtype=np.uint8)
        target=rng.integers(0,2,(120,190),dtype=np.uint8)
        boxes=[(5,8,80,100),(90,12,180,111)]
        values={'shear_limit':.02,'penalty_weight':.005}
        direct=experiment.LocalQualityScore(source,target,boxes,values)
        production=experiment.reg._AffineScore(source,target,boxes,.005,.02,score_mode='full')
        for matrix in ([[1,0,-3],[0,1,2]],[[.95,.004,1],[-.002,1.03,-4]]):
            parameters=experiment.reg._affine_parameters_from_matrix(np.array(matrix),1.)
            self.assertEqual(direct(parameters,details=True),production(parameters,details=True))


if __name__ == "__main__":
    unittest.main()
