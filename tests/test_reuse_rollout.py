"""Exact reuse contracts: routing, robust fitting, wire-cache lifetime and CCL geometry."""
from dataclasses import replace
from importlib import import_module
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'python'),str(ROOT/'tests')]
from algorithm.application.board.detect_board import DetectBoard
from algorithm.vision2d import defect_geometry as geometry
from algorithm.vision2d.wire_preparation import cached_wire_cleaning, remember_wire_cleaning
from algorithm.vision3d.measurement import height_measurement as height, height_references as references
from algorithm.vision3d.measurement.joint_geometry import JointGeometry
from reference_height_reuse import reference_chips as old_route, chip_region as old_chip, _fit_plane_points as old_fit
silver=import_module('algorithm.vision2d.silver_inspection')


class ReuseRolloutTests(unittest.TestCase):
    def test_local_chip_routing_preserves_holes_inclusion_ties_and_platform_edges(self):
        rng=np.random.default_rng(1873)
        shape=(65,91)
        masks=[]
        for box in ((2,2,88,62),(18,12,70,52),(50,16,88,59)):
            chip=np.zeros(shape,np.uint8);x,y,right,bottom=box;chip[y:bottom,x:right]=255
            chip[23:29,29:34]=0;masks.append(chip)
        old={pid:old_chip(mask) for pid,mask in enumerate(masks,1)}
        compact={pid:references.chip_region(mask,compact=True) for pid,mask in enumerate(masks,1)}
        for pid,region in compact.items():
            x,y,w,h=region.bounds
            restored=np.zeros(shape,np.uint8);restored[y:y+h,x:x+w]=region.pixels
            np.testing.assert_array_equal(restored,old[pid])
            self.assertEqual(region.area,np.count_nonzero(old[pid]))
        for case in range(70):
            mask=np.zeros(shape,np.uint8)
            if case<10:mask[[0,12,30,52,64][case%5],[0,18,50,70,90][case%5]]=128
            elif case%2:mask=(rng.random(shape)<.08).astype(np.uint8)*255
            else:
                x,y=map(int,rng.integers((0,0),(79,54)));mask[y:y+10,x:x+12]=255
            for platform in ([],[(0,0,18,12)],[(18.5,12.5,70.5,52.5)],[(-4,-3,0,0)]):
                for bounds in (None,(0,0,shape[1],shape[0]),cv2.boundingRect(mask)):
                    expected=old_route(mask,platform,old,bounds)
                    self.assertEqual(references.reference_chips(mask,platform,compact,bounds),expected)
                    self.assertEqual(references.reference_chips(mask,platform,old,bounds),expected)

    def test_compact_routing_does_not_enumerate_target_pixels(self):
        mask=np.zeros((30,40),np.uint8);mask[6:11,8:13]=255
        regions={1:references.chip_region(mask,compact=True)}
        with patch.object(references.np,'nonzero',side_effect=AssertionError('no coordinate enumeration')):
            self.assertEqual(references.reference_chips(mask,[],regions),(1,))

    def test_plane_early_stop_exactly_matches_five_iterations(self):
        rng=np.random.default_rng(721)
        ys,xs=np.indices((70,90));xs,ys=xs.ravel(),ys.ravel()
        config=replace(height.HeightConfig(),plane_min_valid_points=20,reference_mode='roi_overlap')
        for case in range(15):
            depth=np.rint(33000+.08*xs+.12*ys+rng.normal(0,case*3,len(xs))).astype(np.uint16).reshape(70,90)
            if case%3==0:depth[3:5,10:16]+=400
            for low in (False,True):
                for name in ('chip','wire_platform'):
                    expected=old_fit(depth,xs,ys,config,name,use_low_percentile=low)
                    actual=height._fit_plane_points(depth,xs,ys,config,name,use_low_percentile=low)
                    self.assertEqual(actual['name'],expected['name'])
                    self.assertEqual(actual['valid_points'],expected['valid_points'])
                    np.testing.assert_allclose(actual['coefficients'],expected['coefficients'],rtol=1e-10,atol=1e-10)
                    if 'fit_center_3d_local' in expected:
                        self.assertEqual(actual['fit_center_3d_local'],expected['fit_center_3d_local'])
                        self.assertAlmostEqual(actual['representative_height_mm'],expected['representative_height_mm'],places=10)
        depth=np.full((70,90),33000,np.uint16)
        with patch.object(height,'_median_1d_inplace',wraps=height._median_1d_inplace) as calls:
            actual=height._fit_plane_points(depth,xs,ys,config,'chip',False)
        self.assertEqual(calls.call_count,2)
        expected=old_fit(depth,xs,ys,config,'chip',False)
        self.assertEqual(actual['valid_points'],expected['valid_points'])
        np.testing.assert_allclose(actual['coefficients'],expected['coefficients'],rtol=1e-10,atol=1e-10)

    def wire(self,kind='wire'):
        mask=np.zeros((100,150),np.uint8);mask[40:49,10:140]=255
        item=dict(instance_id=1,class_name=kind,mask=mask,_mask_binary_255=True,_mask_bbox=cv2.boundingRect(mask))
        detector=DetectBoard.__new__(DetectBoard);detector.min_component_area=4;detector.rectangle_ratio_threshold=.75
        detector._measure_2d_wire_instances([item],[(0,0,150,100)],(0,0,150,100))
        item['_mask_2d_array']=item['mask']
        return item

    def test_wire_cache_guards_source_generation_parameters_and_mutability(self):
        item=self.wire();source=item['mask']
        self.assertIsNotNone(cached_wire_cleaning(item,source,parameters=(4,5)))
        self.assertFalse(source.flags.writeable)
        self.assertFalse(item['_wire_cleaned_mask'].flags.writeable)
        self.assertIsNone(cached_wire_cleaning(item,source.copy(),parameters=(4,5)))
        self.assertIsNone(cached_wire_cleaning(item,source,parameters=(5,5)))
        self.assertIsNone(cached_wire_cleaning(item,source,parameters=(4,3)))
        original=item['_mask_bbox'];item['_mask_bbox']=(0,0,150,100)
        self.assertIsNone(cached_wire_cleaning(item,source,parameters=(4,5)))
        item['_mask_bbox']=original;source.setflags(write=True)
        self.assertIsNone(cached_wire_cleaning(item,source,parameters=(4,5)))
        self.assertIsNone(cached_wire_cleaning(self.wire('thin'),source,parameters=(4,5)))

    def test_3d_wire_reuses_2d_cleanup_and_thin_keeps_its_own_cleanup(self):
        runtime=JointGeometry(1);self.addCleanup(runtime._instance_tasks.close)
        runtime.min_component_area=4
        wire=self.wire();depth=np.full(wire['mask'].shape,33000,np.uint16)
        reg=dict(scale=1.,tx=0.,ty=0.,homography_2d_to_3d=np.eye(3).tolist())
        plane=dict(coefficients=[0.,0.,33000.])
        legacy={k:v for k,v in wire.items() if not k.startswith('_wire_clean')}
        expected=runtime._measure_wire_region(depth,legacy,reg,plane,(0,0,150,100))
        with patch.object(geometry,'clean_mask_crop',side_effect=AssertionError('wire already cleaned')):
            actual=runtime._measure_wire_region(depth,wire,reg,plane,(0,0,150,100))
        self.assertEqual(actual,expected)
        thin={**wire,'class_name':'thin','_thin_wire_mask_2d':wire['mask'].copy()}
        with patch.object(geometry,'clean_mask_crop',wraps=geometry.clean_mask_crop) as clean:
            runtime._measure_wire_region(depth,thin,reg,plane,(0,0,150,100))
        self.assertEqual(clean.call_count,1)

    def test_wire_empty_cleaned_result_is_reusable(self):
        source=np.zeros((40,50),np.uint8);source[3,4]=255
        item=dict(class_name='wire',mask=source,_mask_binary_255=True,_mask_bbox=(4,3,1,1))
        cleaned,origin=geometry.clean_mask_crop(source,min_area=100,bounds=item['_mask_bbox'])
        remember_wire_cleaning(item,source,cleaned,origin,100,5)
        cached=cached_wire_cleaning(item,source,parameters=(100,5))
        self.assertIsNotNone(cached);self.assertFalse(cached[0].any());self.assertEqual(cached[1],origin)

    def test_silver_known_ccl_stats_match_generic_helper_with_offsets_and_edges(self):
        rng=np.random.default_rng(822)
        for x,y,w,h in ((0,0,18,17),(21,25,15,18),(70,60,21,20)):
            shape=(80,91);component=np.ones((h,w),bool);component[4:7,4:7]=False
            chip=np.zeros(shape,bool);chip[y:y+h,x:x+w]=component
            smask=rng.random(shape)<.6;occlusion=rng.random(shape)<.1
            settings=silver.ContinuitySettings(outward_length_px=7,min_chip_area_px=1)
            expected=silver._measure_chip_component(component,chip,smask,occlusion,settings,1,
                compact_masks=True,component_origin=(x,y))
            nonzero=np.nonzero
            def guarded(mask):
                if mask is component:raise AssertionError('CCL bounds already known')
                return nonzero(mask)
            with patch.object(silver.np,'nonzero',side_effect=guarded):
                actual=silver._measure_chip_component(component,chip,smask,occlusion,settings,1,
                    compact_masks=True,component_origin=(x,y),component_bounds=(x,y,w,h),
                    component_area_px=int(component.sum()))
            for key in expected:
                if isinstance(expected[key],np.ndarray):np.testing.assert_array_equal(actual[key],expected[key])
                else:self.assertEqual(actual[key],expected[key])


if __name__=='__main__':unittest.main()
