"""Synthetic mapping/height process tests; no real affinity or camera experiments."""
import copy
from dataclasses import replace
from importlib import import_module
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'python'))
sys.path.insert(0, str(ROOT/'tests'))
import cv2
import numpy as np
from algorithm.vision3d.measurement.height_measurement import HeightConfig
from algorithm.vision3d.measurement.height_references import resolve_references
from algorithm.vision3d.measurement.joint_geometry import JointGeometry
from algorithm.execution.processes.joint_process import JointMeasurementProcesses
from algorithm.execution.processes.registration_process import SharedBoardInputs
from algorithm.runtime.defect_plan import CHIP_SOLDER_HEIGHT, PLATFORM_SOLDER_HEIGHT, WIRE_HEIGHT
from transport.bridge_server import AlgorithmServer
from pipeline_fakes import FakeDetector, depth_piece_request


def fixture():
    shape = (180, 240)
    local = np.full(shape, 33000, np.uint16)
    items = []
    for pid, kind in ((1,'thin'),(2,'bond'),(3,'chip'),(4,'chip'),(5,'wire'),(6,'bond')):
        mask = np.zeros(shape, np.uint8)
        if pid == 1: cv2.line(mask, (30,120), (175,85), 255, 7)
        elif pid == 2: mask[80:90,150:166] = 255
        elif pid == 3:
            mask[30:140,100:220] = 255
            mask[70:100,140:180] = 0
        elif pid == 4: mask[65:110,135:185] = 255
        elif pid == 5: cv2.line(mask, (30,155), (210,160), 255, 7)
        else: mask[20:30,20:40] = 255
        if kind == 'chip': local[mask > 0] = 33500
        elif kind in {'bond','thin'}: local[mask > 0] = 33900
        items.append(dict(instance_id=pid, class_id=pid, class_name=kind, confidence=.9,
                          mask=mask, rectangle=None, rectangle_ratio=1., is_ok=True,
                          bending_2d=dict(is_valid=True,is_ok=True) if kind in {'wire','thin'} else None))
    depth = np.pad(local, ((11,0),(0,0)))
    entry = dict(instances=items, image_shape=[240,180], crop_box=(0,0,240,180), circle=(30,70,10),
                 roi_boxes=[(0,0,240,180)], wire_roi_checks=[dict(is_ok=True)],
                 silver_overflow_2d=dict(status='ok',is_ok=True),
                 silver_continuity_2d=dict(status='ok',is_ok=True))
    config = replace(HeightConfig(), plane_min_valid_points=4, chip_min_valid_points=4,
                     platform_roi_offsets=((-2.,-3.,-1.,0.),))
    registration = dict(scale=1.,tx=0.,ty=0.,is_valid=True,affine_valid=True,
                        homography_2d_to_3d=np.eye(3).tolist())
    return depth, entry, config, registration


class JointProcessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.service = JointMeasurementProcesses(1, dict(enabled=False), instance_workers=1)

    @classmethod
    def tearDownClass(cls):
        cls.service.close()

    def setUp(self):
        self.inputs = SharedBoardInputs()
        self.pool = ThreadPoolExecutor(1)
        self.addCleanup(self.inputs.close)
        self.addCleanup(self.pool.shutdown, wait=True)
        self.depth, self.entry, self.config, self.registration = fixture()

    def submit(self, **overrides):
        params = dict(preparation_pool=self.pool, inputs=self.inputs, piece_id=1, entry=self.entry,
                      depth=self.depth, piece=dict(piece_id=1,x1=10,x2=220,y1=11,y2=191),
                      registration=self.registration, correction=dict(applied=True), height_config=self.config,
                      min_component_area=4, crop_roi=(0,0,240,180), wire_rois=[], timings={},
                      metadata=dict(board_id='A',piece_id=1,request_id='joint'), is_current=lambda: True)
        params.update(overrides)
        return self.service.submit_piece(**params)

    def test_wire_cleaned_patch_crosses_process_boundary_and_is_not_cleaned_again(self):
        from algorithm.application.board.detect_board import DetectBoard
        self.config=replace(self.config,reference_mode='roi_overlap')
        for item in self.entry['instances']:
            if item['class_name']=='wire':
                item['_mask_binary_255']=True
                item['_mask_bbox']=cv2.boundingRect(item['mask'])
        detector=DetectBoard.__new__(DetectBoard)
        detector.min_component_area=4;detector.rectangle_ratio_threshold=.75
        detector._measure_2d_wire_instances(self.entry['instances'],self.entry['roi_boxes'],self.entry['crop_box'])
        wire=next(item for item in self.entry['instances'] if item['class_name']=='wire')
        self.assertIn('_wire_cleaned_mask',wire)
        result=self.submit().result(15)
        geometry=JointGeometry(1)
        try:
            geometry.height_config=self.config;geometry.min_component_area=4
            legacy=dict(self.entry,instances=[{k:v for k,v in item.items() if not k.startswith('_wire_clean')}
                                              for item in self.entry['instances']])
            expected=geometry.measure_registered_piece(1,legacy,self.depth,dict(piece_id=1,y1=11,y2=191),
                                                       self.registration,dict(applied=True))
        finally:geometry._instance_tasks.close()
        worker=result.pop('joint_measurement_worker')
        self.assertFalse(worker['torch_loaded'])
        self.assertEqual(result,expected)
        self.assertTrue(any(isinstance(key,tuple) and 'wire_clean' in key for key in self.inputs._blocks))

    def test_height_groups_submit_one_batch_per_class_and_reference(self):
        geometry = JointGeometry(instance_workers=2)
        self.addCleanup(geometry._instance_tasks.close)
        classes = ['bond', 'bond', 'thin', 'bond', 'bond', 'bond']
        jobs = [(dict(instance_id=i, class_name=kind), 'bond') for i, kind in enumerate(classes, 1)]
        routes = {(i, 'bond'): ids for i, ids in enumerate([(), (10,), (), (), (20,), (10, 20)], 1)}
        platform = {'coefficients': [0, 0, 33000]}
        refs = resolve_references(routes, platform, {10: {**platform, 'representative_height_mm': 1.5},
                                                      20: {**platform, 'representative_height_mm': 1.4}})
        original_map = geometry._instance_tasks.map
        batches = []
        def record(fn, groups, **options):
            groups = list(groups)
            batches.append([[job[0]['instance_id'] for _, job in group] for group in groups])
            return original_map(fn, groups, **options)

        def measure(job):
            instance_id = job[0]['instance_id']
            return dict(instance_id=instance_id), np.ones((1, 1), np.uint8), (instance_id - 1, 0)

        depth = np.arange(33000, 33006, dtype=np.uint16)[None, :]
        with patch.object(geometry._instance_tasks, 'map', side_effect=record):
            result = geometry._map_height_jobs(measure, jobs, instance_and_part=lambda job: job,
                                               references=refs, depth=depth, timing_stage='height_solder_work_ms')
        self.assertEqual([[[1, 4], [2], [3], [5], [6]]], batches)
        self.assertEqual(list(range(1, 7)), [row['instance_id'] for row in result])

    def test_overlap_references_use_platform_first_and_highest_chip_center(self):
        shape = (96, 160)
        depth = np.full(shape, 33000, np.uint16)
        instances = []

        def add(kind, box, level):
            left, top, right, bottom = box
            mask = np.zeros(shape, np.uint8)
            mask[top:bottom, left:right] = 255
            depth[mask != 0] = level
            instances.append(dict(instance_id=len(instances) + 1, class_name=kind, mask=mask))

        add('chip', (44, 10, 85, 84), 33300)
        add('chip', (90, 10, 145, 84), 33600)
        # Chip 2 is higher at its own center, but lower if extended to the weld's P95 point.
        depth[10:84, 90:145] = 32000 + 15 * np.arange(90, 145)
        add('bond', (6, 17, 16, 23), 33800)
        depth[18, 7] = 34100  # Platform-contained instances still use P95.
        add('bond', (28, 30, 61, 37), 33800)
        add('bond', (55, 44, 62, 52), 33900)
        add('bond', (77, 56, 102, 62), 34200)
        depth[58, 87] = 34400  # Sparse peak must not replace P95.
        depth[59, 88] = 65535  # Invalid depth must never win.
        add('wire', (100, 69, 133, 75), 34100)
        add('bond', (39, 66, 49, 73), 33800)
        config = replace(self.config, reference_mode='roi_overlap', platform_roi_offsets=((3, 4, 33, 91),))
        entry = dict(instances=instances, crop_box=(0, 0, 160, 96), image_shape=[160, 96], circle=(0, 0, 1))
        piece = dict(piece_id=1, x1=0, x2=160, y1=0, y2=96)
        result = self.submit(depth=depth, piece=piece, entry=entry, height_config=config).result(20)
        solders = {item['source_instance_id']: item for item in result['solder_measurements']}
        for sid in (3, 4):
            self.assertEqual('wire_platform', solders[sid]['location'])
            self.assertEqual(result['reference_planes']['wire_platform'], solders[sid]['reference_plane'])
        self.assertAlmostEqual((33800 - 33000) * config.vertical_resolution_mm,
                               solders[3]['height_3d']['height_diff_mm'])
        self.assertEqual(1, solders[5]['reference_instance_id'])
        self.assertEqual(2, solders[6]['reference_instance_id'])
        self.assertFalse(solders[6]['chip_inside'])
        self.assertEqual({'x': 77, 'y': 56}, solders[6]['height_3d']['point'])
        selected_plane = solders[6]['reference_plane']
        center = selected_plane['fit_center_3d_local']
        expected = (34200 - (32000 + 15 * center['x'])) * config.vertical_resolution_mm
        self.assertAlmostEqual(expected, solders[6]['height_3d']['height_diff_mm'])
        self.assertEqual(2, result['wire_measurements'][0]['height_3d']['reference_instance_id'])
        self.assertEqual('unclassified', solders[8]['height_3d']['reference'])
        self.assertFalse(solders[8]['height_3d']['is_valid'])

    def test_complete_result_matches_direct_and_preserves_input_masks(self):
        from algorithm.application.board.detect_board import DetectBoard
        detector = DetectBoard(lambda _: None)
        self.addCleanup(detector.release)
        detector.height_config, detector.min_component_area = self.config, 4
        expected = detector.measure_registered_piece(1, copy.deepcopy(self.entry), self.depth,
            dict(y1=11,y2=191), self.registration, dict(applied=True))
        before = [item['mask'].copy() for item in self.entry['instances']]
        actual = self.submit().result(20)
        worker = actual.pop('joint_measurement_worker')
        actual = detector.finalize_joint_piece(actual, self.entry)
        self.assertEqual(expected, actual)
        self.assertEqual('joint_measurement', worker['role'])
        self.assertEqual(1, worker['instance_workers'])
        self.assertFalse(worker['torch_loaded'])
        self.assertNotEqual(os.getpid(), worker['pid'])
        self.assertEqual([1,5], [item['instance_id'] for item in actual['wire_measurements']])
        self.assertEqual([(1,'start'),(1,'end'),(2,'bond'),(6,'bond')],
                         [(item['source_instance_id'], item['endpoint']) for item in actual['solder_measurements']])
        for mask, item in zip(before, self.entry['instances']):
            np.testing.assert_array_equal(mask, item['mask'])
        self.assertTrue(all('height_3d' not in item for item in self.entry['instances']))

    def test_depth_is_reused_from_registration_owner_and_worker_is_persistent(self):
        dummy = np.zeros((3,3), np.uint8)
        existing = self.inputs.prepare(1, dummy, dummy, self.depth)['depth']
        first = self.submit().result(20)
        second = self.submit().result(20)
        self.assertEqual(existing, self.inputs._blocks['depth'][1])
        self.assertEqual(4, len(self.inputs._blocks))  # depth+gray+coarse mask+packed source masks
        self.assertEqual(first['joint_measurement_worker']['pid'], second['joint_measurement_worker']['pid'])
        self.assertEqual(first['wire_measurements'], second['wire_measurements'])

    def test_normalized_mask_fast_path_matches_compatible_path_across_process(self):
        expected = self.submit().result(20)
        for item in self.entry['instances']:
            item['_mask_binary_255'] = True
        actual = self.submit().result(20)
        self.assertEqual(expected, actual)
        self.assertTrue(all('_mask_binary_255' not in item for item in actual['masks']))

    def test_invalid_rows_and_released_board_fail_and_release_lease(self):
        with self.assertRaisesRegex(RuntimeError, 'row bounds'):
            self.submit(piece=dict(y1=0,y2=999)).result(20)
        self.assertEqual(0, self.inputs._leases)
        with self.assertRaisesRegex(RuntimeError, 'released'):
            self.submit(is_current=lambda: False).result(20)
        self.assertEqual(0, self.inputs._leases)
        self.assertIn('wire_measurements', self.submit().result(20))

    def test_late_2d_ng_is_merged_in_parent_without_changing_height(self):
        from algorithm.application.board.detect_board import DetectBoard
        relaxed = replace(self.config,max_wire_platform_height_mm=10.,max_solder_platform_height_mm=10.,max_solder_chip_height_mm=10.)
        raw = self.submit(height_config=relaxed).result(20)
        self.assertTrue(raw['is_ok'])
        before = copy.deepcopy(raw['wire_measurements'])
        entry = {**self.entry, 'silver_overflow_2d':dict(status='overflow',is_ok=False)}
        merged = DetectBoard.finalize_joint_piece(raw, entry)
        self.assertFalse(merged['is_ok'])
        self.assertEqual(before, merged['wire_measurements'])

    def test_selected_wire_height_excludes_solder_checks_in_worker(self):
        entry = {**self.entry, "height_order": (WIRE_HEIGHT,)}
        relaxed = replace(self.config, max_wire_platform_height_mm=10.)
        result = self.submit(entry=entry, height_config=relaxed).result(20)
        self.assertTrue(result["is_ok"])
        self.assertEqual([1, 5], [wire["instance_id"] for wire in result["wire_measurements"]])
        self.assertEqual([], result["solder_measurements"])
        checks = result["defect_checks_3d"]
        self.assertEqual(checks[WIRE_HEIGHT]["status"], "ok")
        self.assertEqual(checks[CHIP_SOLDER_HEIGHT]["status"], "disabled")
        self.assertEqual(checks[PLATFORM_SOLDER_HEIGHT]["status"], "disabled")

    def test_3d_solder_ng_preserves_other_selected_measurements(self):
        entry = {**self.entry, "height_order": (CHIP_SOLDER_HEIGHT, WIRE_HEIGHT)}
        invalid_reference = replace(self.config, chip_min_valid_points=1_000_000, max_wire_platform_height_mm=10.)
        result = self.submit(entry=entry, height_config=invalid_reference).result(20)
        self.assertFalse(result["is_ok"])
        self.assertEqual(CHIP_SOLDER_HEIGHT, result["first_ng_check"])
        self.assertTrue(result["solder_measurements"])
        self.assertTrue(all(joint["location"] == "chip" for joint in result["solder_measurements"]))
        self.assertEqual([1, 5], [wire["instance_id"] for wire in result["wire_measurements"]])
        checks = result["defect_checks_3d"]
        self.assertEqual(checks[CHIP_SOLDER_HEIGHT]["status"], "ng")
        self.assertEqual(checks[WIRE_HEIGHT]["status"], "ok")
        self.assertEqual(checks[PLATFORM_SOLDER_HEIGHT]["status"], "disabled")

    def test_formal_pipeline_never_calls_parent_mapping_or_height(self):
        from algorithm.application.board.detect_board import DetectBoard
        from algorithm.application.board.board_pipeline import BoardPipeline
        service, source, depth, height, matrix = self.service, self.entry, self.depth, self.config, self.registration
        class Detector(FakeDetector):
            submit_joint_measurement = DetectBoard.submit_joint_measurement
            finalize_joint_piece = staticmethod(DetectBoard.finalize_joint_piece)

            def __init__(self):
                super().__init__(count=1,delay=0)
                self.joint_measurement_process = service
                self.log = lambda _:None
                self.height_config = replace(height,max_wire_platform_height_mm=10.,max_solder_platform_height_mm=10.,max_solder_chip_height_mm=10.)
                self.min_component_area, self.crop_roi, self.wire_rois = 4, (0,0,240,180), []
                self._align_instances = Mock(side_effect=AssertionError('parent mapping executed'))
                self._measure_piece = Mock(side_effect=AssertionError('parent height executed'))

            def _read_3d(self,req):return depth[11:]
            def register_prepared_piece(self,*args):return matrix
            def prepare_joint_piece(self,prepared):return {**source,'piece_id':1,'board_id':prepared['board_id']}
            def finish_2d_piece(self,prepared,*,publish_cache,on_joint_ready=None):
                response, entry = super().finish_2d_piece(prepared,publish_cache=publish_cache)
                entry.update(source, silver_overflow_2d=dict(status='overflow',is_ok=False))
                return response, entry

        detector = Detector()
        with ThreadPoolExecutor(2) as cpu, ThreadPoolExecutor(1) as gpu, ThreadPoolExecutor(1) as joint:
            pipe = BoardPipeline(detector,cpu,gpu,joint_pool=joint)
            self.assertTrue(pipe.submit_2d(dict(board_id='A',piece_id=1)).result(10)['ok'])
            owner = pipe._boards['A'].mask_inputs[1]
            result = pipe.submit_3d_piece(depth_piece_request('A', image_height=180, image_width=240,
                                                            data_size=180*240*2)).result(20)
            self.assertTrue(result['ok'],result)
            piece = result['results_piece']
            self.assertNotEqual(os.getpid(),piece['joint_measurement_worker']['pid'])
            self.assertFalse(piece['is_ok'])
            self.assertEqual('overflow',piece['silver_overflow_2d']['status'])
            self.assertEqual(0,piece['depth_start_row'])
            self.assertEqual({},owner._blocks)
            self.assertEqual(0,owner._leases)
            detector._align_instances.assert_not_called()
            detector._measure_piece.assert_not_called()
            self.assertGreaterEqual(piece['timings']['joint_measurement_shared_memory_ms'],0)
            pipe.close()


class JointProcessStructureTests(unittest.TestCase):
    def test_model_free_import_does_not_load_torch(self):
        code = "import sys;sys.path.insert(0,'python');from algorithm.vision3d.measurement.joint_geometry import JointGeometry;assert 'torch' not in sys.modules"
        result = subprocess.run([sys.executable,'-B','-c',code],cwd=ROOT,capture_output=True,text=True,timeout=10,
                                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),
                                env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'})
        self.assertEqual(0,result.returncode,result.stderr)

    def test_24_core_partition_reserves_four_fast_main_cores_and_restores_in_reverse(self):
        from algorithm.execution.cpu_partition import choose_partition
        server = AlgorithmServer()
        self.addCleanup(server.close)
        server.board = FakeDetector()
        cores = [dict(logical_cpus=[2*i,2*i+1], efficiency_class=0) for i in range(24)]
        available, starts, stops = list(range(48)), [], []
        def factory(role):
            def create(count, affinity, **kwargs):
                original = list(available)
                plan = choose_partition(cores, available, affinity['physical_cores'],
                                        reserved_cpus=affinity.get('reserved_main_cpus',()))
                available[:] = plan['main_cpus']
                starts.append(role)
                service = Mock()
                service.info = dict(backend='process',workers=[dict(pid=role,cpu_ids=plan['registration_cpus'])])
                def close():
                    stops.append(role)
                    available[:] = original
                service.close.side_effect = close
                return service
            return create
        from algorithm.runtime.config import load_runtime_config
        path = ROOT/'config/config.json'
        settings = server._thread_settings(load_runtime_config(path.read_text(encoding='utf-8'), str(path)))
        with patch('algorithm.execution.processes.registration_process.RegistrationProcesses',side_effect=factory('registration')), \
                patch('algorithm.execution.processes.cpu_2d_process.Cpu2DProcesses',side_effect=factory('cpu_2d')), \
                patch('algorithm.execution.processes.joint_process.JointMeasurementProcesses',side_effect=factory('joint_measurement')), \
                patch('algorithm.execution.cpu_partition.physical_cores',return_value=cores), \
                patch('algorithm.execution.cpu_partition.current_cpus',side_effect=lambda:list(available)):
            server._configure_cpu_processes(settings)
        self.assertEqual('thread', server.threading_info['cpu_2d_execution']['backend'])
        groups = [set(server.threading_info['joint_measurement_execution']['workers'][0]['cpu_ids']),
                  set(server.threading_info['main_cpu_ids'])]
        self.assertEqual([20, 28], [len(group) for group in groups])
        self.assertEqual(set(server.threading_info['registration_execution']['workers'][0]['cpu_ids']), groups[0])
        self.assertTrue(server.threading_info['joint_measurement_execution']['unified_3d_pool'])
        self.assertTrue(set(server.threading_info['main_reserved_cpu_ids']).issubset(groups[-1]))
        self.assertEqual(['joint_measurement'], starts)
        for i, group in enumerate(groups):
            self.assertTrue(all(group.isdisjoint(other) for other in groups[i+1:]))
        server._stop_cpu_processes()
        self.assertEqual(list(reversed(starts)),stops)
        self.assertEqual(list(range(48)),available)

    def test_joint_options_validate_without_starting_processes(self):
        server = AlgorithmServer.__new__(AlgorithmServer)
        for fields in (dict(joint_affinity=None),dict(joint_affinity=dict(enabled=1)),
                       dict(joint_workers=3,joint_affinity=dict(enabled=True,physical_cores=2)),
                       dict(instance_workers=0)):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                server._thread_settings(dict(common_3d=dict(parameters=dict(threading={
                    'worker_budget':50,'cpu_workers':2,'joint_workers':2,**fields}))))

    def test_formal_joint_submit_has_no_parent_execution_fallback(self):
        from algorithm.application.board.detect_board import DetectBoard
        detector = DetectBoard(lambda _:None)
        self.addCleanup(detector.release)
        with self.assertRaisesRegex(RuntimeError,'measurement processes must be initialized'):
            detector.submit_joint_measurement(None,None,1,{},None,{},None,{}, {},{},lambda:True)

    def test_third_pool_failure_closes_earlier_pools_in_reverse(self):
        server = AlgorithmServer()
        self.addCleanup(server.close)
        server.board = FakeDetector()
        order = []
        def created(role):
            instance = Mock()
            instance.info = dict(backend='process')
            instance.close.side_effect = lambda:order.append(role)
            return instance
        with patch('algorithm.execution.processes.registration_process.RegistrationProcesses',return_value=created('registration')), \
                patch('algorithm.execution.processes.cpu_2d_process.Cpu2DProcesses',return_value=created('cpu_2d')), \
                patch('algorithm.execution.processes.joint_process.JointMeasurementProcesses',side_effect=RuntimeError('joint startup failed')):
            with self.assertRaisesRegex(RuntimeError,'joint startup failed'):
                server._configure_cpu_processes(server._thread_settings({}))
        self.assertEqual(['cpu_2d','registration'],order)
        self.assertIsNone(server.joint_measurement_process)
        self.assertFalse(server.threading_info['joint_measurement_execution']['ready'])


if __name__=='__main__':unittest.main()
