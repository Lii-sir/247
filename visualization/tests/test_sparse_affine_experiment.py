"""Exactness and safe rejection for sparse-affine experiments."""
import importlib.util
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import benchmark_sparse_affine as experiment


class SparseAffineTests(unittest.TestCase):
    def setUp(self):
        cv2.setNumThreads(1)
        rng=np.random.default_rng(400)
        self.source=rng.integers(0,2,(300,360),dtype=np.uint8)
        self.target=rng.integers(0,2,(260,327),dtype=np.uint8)
        # Different region areas and a non-SIMD-aligned right edge.
        self.rois=[(7,9,120,247),(133,25,326,219)]
        self.values={'shear_limit':.02,'penalty_weight':.005}
        self.full=experiment.reg._AffineScore(self.source,self.target,self.rois,.005,.02)

    def test_every_partition_matches_original_exact_score(self):
        for band in (0,17,64,128):
            blocks=experiment.ExactBlocks(self.source,self.target,self.rois,self.values,band)
            for matrix in ([[.98,.005,-3],[.004,1.01,2]],[[1,0,100],[0,1,-80]],[[.9,-.003,1],[.002,1.1,-2]]):
                p=experiment.reg._affine_parameters_from_matrix(np.asarray(matrix),1.)
                actual=blocks.score(p)
                self.assertFalse(actual['pruned'])
                self.assertEqual(actual['score'],self.full(p))
                self.assertEqual(actual['pixels'],blocks.total_pixels)

    def test_bounds_never_prune_a_better_candidate(self):
        blocks=experiment.ExactBlocks(self.source,self.target,self.rois,self.values,32)
        for translation in range(-10,11,2):
            p=experiment.reg._affine_parameters_from_matrix(np.array([[1,0,translation],[0,1,0]]),1.)
            exact=self.full(p)
            for bound in (exact-.005,exact,exact+.005):
                result=blocks.score(p,bound)
                if result['pruned']:self.assertGreater(exact,bound)
                else:self.assertEqual(result['score'],exact)
            self.assertFalse(blocks.score(p,exact)['pruned'])

    def test_sparse_stride_one_matches_exact_sampling(self):
        sparse=experiment.SparseScore(self.source,self.target,self.rois,self.values,stride=1)
        for matrix in ([[1,0,-2],[0,1,4]],[[.98,.003,-3],[.002,1.02,1]]):
            p=experiment.reg._affine_parameters_from_matrix(np.asarray(matrix),1.)
            self.assertEqual(sparse(p),self.full(p))

    def test_sparse_approximation_is_not_a_lower_bound(self):
        source=np.zeros((100,100),np.uint8)
        target=np.ones_like(source)
        target[::8,::8]=0
        rois=[(0,0,100,100)]
        sparse=experiment.SparseScore(source,target,rois,self.values,8)
        p=experiment.reg._affine_parameters_from_matrix(np.array([[1,0,0],[0,1,0]]),1.)
        self.assertEqual(sparse(p),0.)
        exact=experiment.reg._AffineScore(source,target,rois,.005,.02)(p)
        self.assertGreater(exact,.9)

    def test_height_comparison_detects_individual_flip_even_with_same_piece_ng(self):
        import check_sparse_affine_heights as heights
        a={'wire_measurements':[{'instance_id':11,'height_3d':{'is_ok':True,'is_valid':True,
             'height_diff_mm':.71,'point':{'x':526,'y':580}},'mask_3d_local':{}}],
           'solder_measurements':[],'is_ok':False}
        b={'wire_measurements':[{'instance_id':11,'height_3d':{'is_ok':False,'is_valid':True,
             'height_diff_mm':.96,'point':{'x':539,'y':584}},'mask_3d_local':{}}],
           'solder_measurements':[],'is_ok':False}
        actual=heights.compare(a,b)
        self.assertTrue(actual['same_piece_judgment'])
        self.assertEqual(actual['judgment_changes'],1)
        self.assertEqual(actual['point_changes'],1)
        self.assertAlmostEqual(actual['max_height_difference_change_mm'],.25)


if __name__=='__main__':unittest.main()
