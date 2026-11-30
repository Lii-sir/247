"""Terminal-piece cleanup, late requests and shared-memory lifecycle regression."""
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
import sys
import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "tests"))
from algorithm.application.board.board_pipeline import BoardPipeline
from pipeline_fakes import FakeDetector, depth_piece_request


class TerminalDetector(FakeDetector):
    def __init__(self):
        super().__init__(count=10, delay=0)
        self.owners = {}

    def submit_2d_postprocess(self, pool, inputs, prepared, *args):
        self.owners[prepared["board_id"], prepared["piece_id"]] = inputs
        inputs.prepare_named({"mask": np.ones((4, 5), np.uint8)})
        return super().submit_2d_postprocess(pool, inputs, prepared, *args)

    def finish_2d_piece(self, prepared, **kwargs):
        response, entry = super().finish_2d_piece(prepared, **kwargs)
        if prepared.get("skip"):
            entry.update(skip_3d_reason=prepared["skip"], first_ng_check="chip_rotation_2d",
                image_shape=[20, 10], crop_box=[1, 2, 19, 9], roi_boxes=[[1, 1, 4, 4]],
                wire_roi_checks=[], chip_rotation_2d=dict(enabled=True, is_ok=False, status="rotated"),
                silver_overflow_2d=dict(enabled=True, is_ok=True, status="ok"),
                instances=[{"mask": np.ones((10, 20), np.uint8)}],
                gray_image=np.ones((10, 20), np.uint8), registration_mask=np.ones((10, 20), np.uint8))
            response["results_2d"]["is_ok"] = False
        return response, entry


class TerminalCleanupTests(unittest.TestCase):
    def setUp(self):
        self.cpu, self.gpu = ThreadPoolExecutor(4), ThreadPoolExecutor(1)
        self.detector = TerminalDetector()
        self.pipe = BoardPipeline(self.detector, self.cpu, self.gpu,
                                  max_pending_boards=4, timeout_seconds=90)

    def tearDown(self):
        self.detector.gpu_gate.set()
        self.pipe.close()
        self.gpu.shutdown(wait=True)
        self.cpu.shutdown(wait=True)

    def two(self, board="A", piece=1, **options):
        return self.pipe.submit_2d(dict(board_id=board, piece_id=piece, **options)).result(3)

    def three(self, board="A", piece=1, **options):
        return self.pipe.submit_3d_piece(depth_piece_request(board, piece, **options)).result(3)

    def assert_no_pixels(self, value):
        self.assertNotIsInstance(value, np.ndarray)
        if isinstance(value, dict):
            for item in value.values(): self.assert_no_pixels(item)
        elif isinstance(value, (list, tuple)):
            for item in value: self.assert_no_pixels(item)

    def test_skipped_piece_frees_pixels_and_active_slot_before_any_3d(self):
        result = self.two(skip="2d_ng")
        self.assertTrue(result["ok"])
        self.assertFalse(result["results_2d"]["is_ok"])
        self.assertEqual(result["cache_state"]["piece_ids"], [1])
        self.assertFalse(self.pipe.has_pending)
        self.assertNotIn("A", self.pipe._boards)
        state = self.pipe._terminal_boards["A"]
        self.assertEqual({}, state.entries)
        self.assertEqual({}, state.mask_inputs)
        self.assert_no_pixels(state.terminals)
        owner = self.detector.owners["A", 1]
        self.assertTrue(owner._closed)
        self.assertEqual({}, owner._blocks)

    def test_more_than_four_ng_boards_can_finish_without_release_or_3d(self):
        for index in range(12):
            for piece in range(1, 11):
                self.assertTrue(self.two(f"NG{index}", piece, skip="2d_ng")["ok"])
        self.assertFalse(self.pipe.has_pending)
        self.assertTrue(self.two("normal")["ok"])
        self.assertEqual(1, len(self.pipe._boards))

    def test_late_skipped_3d_preserves_reason_and_does_not_read_depth(self):
        self.two(skip="2d_ng")
        self.detector._read_3d = Mock(side_effect=AssertionError("depth must not be read"))
        response = self.three()
        self.assertTrue(response["ok"])
        piece = response["results_piece"]
        self.assertEqual("2d_ng", piece["skip_3d_reason"])
        self.assertEqual("chip_rotation_2d", piece["first_ng_check"])
        self.assertEqual([20, 10], piece["image_2d_size"])
        self.assertFalse(piece["is_ok"])
        self.assertEqual([], piece["wire_measurements"])
        self.detector._read_3d.assert_not_called()
        self.assertFalse(self.pipe.has_pending)

    def test_late_skip_bypasses_four_other_active_boards(self):
        self.two("old", skip="2d_ng")
        for index in range(4): self.two(f"active{index}")
        self.assertFalse(self.two("fifth")["ok"])
        self.assertEqual("2d_ng", self.three("old")["results_piece"]["skip_3d_reason"])
        self.assertEqual(4, len(self.pipe._boards))

    def test_ng_does_not_drop_healthy_sibling_cache(self):
        self.two(piece=2, marker="healthy")
        self.two(piece=1, skip="2d_ng")
        self.assertTrue(self.pipe.has_pending)
        self.assertEqual({2}, set(self.pipe._boards["A"].entries))
        self.assertEqual({2}, set(self.pipe._boards["A"].mask_inputs))
        self.assertEqual("healthy", self.three(piece=2)["results_piece"]["marker"])
        self.assertFalse(self.pipe.has_pending)
        self.assertEqual("2d_ng", self.three(piece=1)["results_piece"]["skip_3d_reason"])

    def test_ng_without_explicit_skip_reason_keeps_2d_for_3d(self):
        finish = self.detector.finish_2d_piece
        def ng(*args, **kwargs):
            response, entry = finish(*args, **kwargs)
            response["results_2d"]["is_ok"] = False
            return response, entry
        with patch.object(self.detector, "finish_2d_piece", ng): self.two()
        self.assertTrue(self.pipe.has_pending)
        self.assertIn(1, self.pipe._boards["A"].entries)
        self.assertTrue(self.three()["ok"])

    def test_waiting_3d_gets_skip_when_2d_finishes_ng(self):
        self.detector.gpu_gate.clear()
        two = self.pipe.submit_2d(dict(board_id="A", piece_id=1, skip="2d_ng"))
        self.assertTrue(self.detector.gpu_started.wait(1))
        three = self.pipe.submit_3d_piece(depth_piece_request("A"))
        self.assertFalse(three.done())
        self.detector.gpu_gate.set()
        self.assertTrue(two.result(3)["ok"])
        self.assertEqual("2d_ng", three.result(3)["results_piece"]["skip_3d_reason"])
        self.assertFalse(self.detector.depth_started.is_set())
        self.assertFalse(self.pipe.has_pending)

    def test_repeated_2d_replaces_terminal_record_before_waiting_3d(self):
        self.two(skip="2d_ng")
        self.detector.gpu_started.clear()
        self.detector.gpu_gate.clear()
        two = self.pipe.submit_2d(dict(board_id="A", piece_id=1, marker="new"))
        self.assertTrue(self.detector.gpu_started.wait(1))
        three = self.pipe.submit_3d_piece(depth_piece_request("A"))
        self.assertFalse(three.done())
        self.detector.gpu_gate.set()
        self.assertTrue(two.result(3)["ok"])
        self.assertEqual("new", three.result(3)["results_piece"]["marker"])

    def test_many_2d_failures_do_not_hold_active_slots(self):
        for index in range(8):
            self.assertFalse(self.two(f"bad{index}", fail_gpu=True)["ok"])
        self.assertFalse(self.pipe.has_pending)
        self.assertTrue(self.two("next")["ok"])

    def test_compute_failure_consumes_piece_and_requires_new_2d_to_retry(self):
        self.two(fail_joint=True)
        owner = self.detector.owners["A", 1]
        response = self.three()
        self.assertEqual("3d_piece_failed", response["error"])
        self.assertFalse(self.pipe.has_pending)
        self.assertTrue(owner._closed)
        self.assertEqual({}, owner._blocks)
        self.detector._read_3d = Mock(side_effect=AssertionError("no retry on stale segmentation"))
        self.assertEqual(response["message"], self.three()["message"])
        self.detector._read_3d.assert_not_called()
        del self.detector._read_3d
        self.two(marker="new segmentation")
        self.assertEqual("new segmentation", self.three()["results_piece"]["marker"])

    def test_bad_depth_input_remains_retriable_without_new_2d(self):
        self.two(marker="retained")
        self.assertFalse(self.three(fail_3d=True)["ok"])
        self.assertTrue(self.pipe.has_pending)
        self.assertFalse(self.detector.owners["A", 1]._closed)
        self.assertEqual("retained", self.three()["results_piece"]["marker"])

    def test_2d_executor_submission_failure_does_not_leave_inflight_board(self):
        with patch.object(self.cpu, "submit", side_effect=RuntimeError("executor unavailable")):
            result = self.two()
        self.assertEqual("2d_piece_failed", result["error"])
        self.assertFalse(self.pipe.has_pending)
        self.assertEqual({}, self.pipe._terminal_boards["A"].mask_inputs)
        self.assertTrue(self.two()["ok"])

    def test_3d_executor_submission_failure_releases_its_2d_cache(self):
        self.two()
        owner = self.detector.owners["A", 1]
        with patch.object(self.cpu, "submit", side_effect=RuntimeError("executor unavailable")):
            result = self.three()
        self.assertEqual("3d_piece_failed", result["error"])
        self.assertFalse(self.pipe.has_pending)
        self.assertTrue(owner._closed)
        self.assertEqual({}, owner._blocks)

    def test_failure_only_removes_its_piece_and_preserves_sibling(self):
        self.two(piece=1, fail_joint=True)
        self.two(piece=2, marker="healthy")
        self.assertFalse(self.three(piece=1)["ok"])
        self.assertEqual({2}, set(self.pipe._boards["A"].entries))
        self.assertEqual("healthy", self.three(piece=2)["results_piece"]["marker"])
        self.assertFalse(self.pipe.has_pending)

    def test_explicit_release_clears_late_diagnostics(self):
        self.two(skip="2d_ng")
        released = self.pipe.release_board("A")
        self.assertEqual(1, released["released"]["released_2d_count"])
        self.assertNotIn("A", self.pipe._terminal_boards)
        self.assertEqual("missing_2d_result", self.three()["results_piece"]["skip_3d_reason"])

    def test_terminal_history_has_ttl_and_bounded_board_count(self):
        for index in range(self.pipe._terminal_board_limit + 3):
            self.two(str(index), skip="2d_ng")
        self.assertEqual(self.pipe._terminal_board_limit, len(self.pipe._terminal_boards))
        self.assertNotIn("0", self.pipe._terminal_boards)
        latest = str(self.pipe._terminal_board_limit + 2)
        self.pipe._terminal_boards[latest].touched -= 91
        self.assertEqual("missing_2d_result", self.three(latest)["results_piece"]["skip_3d_reason"])
        for state in self.pipe._terminal_boards.values(): state.touched -= 91
        self.pipe.expire_pending()
        self.assertEqual({}, self.pipe._terminal_boards)

    def test_close_clears_all_terminal_history(self):
        self.two(skip="2d_ng")
        self.pipe.close()
        self.assertEqual({}, self.pipe._terminal_boards)

    def test_skip_marks_owner_closed_but_keeps_an_actual_consumer_lease_alive(self):
        original = self.detector.submit_2d_postprocess
        held = []
        def publish_with_consumer(pool, inputs, *args):
            inputs.acquire()
            held.append(inputs)
            return original(pool, inputs, *args)
        try:
            with patch.object(self.detector, "submit_2d_postprocess", publish_with_consumer):
                self.two(skip="2d_ng")
            owner = held[0]
            self.assertTrue(owner._closed)
            self.assertEqual(1, owner._leases)
            self.assertTrue(owner._blocks, "actual consumer still owns the shared pixels")
            self.assertFalse(self.pipe.has_pending)
        finally:
            for owner in held: owner.release()
        self.assertEqual({}, held[0]._blocks)

    def test_old_computation_failure_cannot_remove_replacement_scan(self):
        pending, started = Future(), threading.Event()
        def blocked(*args, **kwargs):
            started.set()
            return pending
        self.two(marker="old")
        with patch.object(self.detector, "submit_registration", blocked):
            old_depth = self.pipe.submit_3d_piece(depth_piece_request("A"))
            self.assertTrue(started.wait(1))
            self.pipe.release_board("A")
            self.assertEqual("board_released", old_depth.result(1)["error"])
            self.two(marker="new")
            pending.set_exception(RuntimeError("late old registration failure"))
        self.assertEqual("new", self.three()["results_piece"]["marker"])
        self.assertNotIn("A", self.pipe._terminal_boards)

    def test_reinitialization_clears_terminal_history_even_with_same_thread_budget(self):
        from transport.bridge_server import AlgorithmServer
        server = AlgorithmServer()
        try:
            server.board = self.detector
            self.two(skip="2d_ng")
            server.pipeline = self.pipe
            request = dict(stage="board", config_text="{}")
            with patch.object(server, "_configure_thread_pools"), \
                    patch.object(server, "_configure_cpu_processes"), \
                    patch.object(self.detector, "handle_init", create=True, return_value={"ok": True}):
                self.assertTrue(server.handle_init_algorithm(request)["ok"])
            self.assertEqual({}, self.pipe._terminal_boards)
            self.assertEqual("missing_2d_result", self.three()["results_piece"]["skip_3d_reason"])
        finally:
            server.pipeline = None
            server.board = None
            server.close()


if __name__ == "__main__": unittest.main()
