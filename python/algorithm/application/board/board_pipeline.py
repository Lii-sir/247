"""Event-driven board assembly. Waiting for input never occupies a worker."""
from __future__ import annotations

import threading
import time
from collections import OrderedDict
from copy import deepcopy
from concurrent.futures import Future, wait
from dataclasses import dataclass, field
from algorithm.application.board.board_depth import piece_depth_geometry
from algorithm.application.board.board_results import piece_3d_response, skipped_3d_piece
from algorithm.runtime.timing import timing_context, measure, record_duration, timed_call, note, PipelineTimings
from algorithm.execution.processes.registration_process import SharedBoardInputs, JointSharedInputs, SharedMemoryPool


@dataclass
class _PieceRequest:
    request: dict
    geometry: dict
    correction: dict
    completion: Future = field(default_factory=Future)
    started: float = field(default_factory=time.perf_counter)
    timings: dict = field(default_factory=dict)
    registration_inputs: SharedBoardInputs = field(default_factory=SharedBoardInputs)
    early_started: bool = False
    early_depth: object = None
    early_timings: object = None
    early_reg_future: Future | None = None
    early_depth_error: Exception | None = None
    early_joint_started: float = 0.0


@dataclass
class _Board:
    board_id: str
    touched: float = field(default_factory=time.monotonic)
    entries: dict = field(default_factory=dict)
    inflight: set = field(default_factory=set)
    mask_inputs: dict = field(default_factory=dict)
    reg_ready: dict = field(default_factory=dict)
    piece_requests: dict[int, _PieceRequest] = field(default_factory=dict)
    terminals: dict = field(default_factory=dict)


class BoardPipeline:
    def __init__(self, detector, cpu_pool, gpu_pool, *, timeout_seconds=90.0,
                 max_pending_boards=16, postprocess_pool=None,
                 silver_pool=None, joint_pool=None, registration_pool=None):
        self.detector, self.cpu_pool, self.gpu_pool = detector, cpu_pool, gpu_pool
        self.postprocess_pool = postprocess_pool if postprocess_pool is not None else cpu_pool
        self.silver_pool = silver_pool if silver_pool is not None else self.postprocess_pool
        self.joint_pool = joint_pool if joint_pool is not None else cpu_pool
        self.registration_pool = registration_pool if registration_pool is not None else self.joint_pool
        self.timeout_seconds = timeout_seconds
        self.max_pending_boards = max_pending_boards
        self._lock = threading.RLock()
        self._boards: dict[str, _Board] = {}
        # These states contain only scalar/public diagnostics, never pixel
        # arrays, shared-memory owners, tasks or models. They do not consume
        # active-board capacity. Bound both their lifetime and their count.
        self._terminal_boards: OrderedDict[str, _Board] = OrderedDict()
        self._terminal_board_limit = max(16, max_pending_boards * 4)
        self._joint_jobs = set()
        self._shm_pool = SharedMemoryPool()

    def _track_joint_job(self, future):
        with self._lock:
            self._joint_jobs.add(future)
        def completed(done):
            with self._lock:
                self._joint_jobs.discard(done)
        future.add_done_callback(completed)
        return future

    def drain_joint_jobs(self):
        """After boards are gone, finish old CPU work before model reinitialization."""
        with self._lock:
            if self._boards:
                raise RuntimeError("cannot drain joint jobs while boards are pending")
            jobs = list(self._joint_jobs)
        if jobs:
            wait(jobs)

    @staticmethod
    def _completed(value):
        future = Future()
        future.set_result(value)
        return future

    def _failure(self, board_id, error, message, piece_id=None, *, cmd=None):
        if cmd is None:
            cmd = "release_board" if piece_id is None else "detect_2d_piece"
        result = dict(ok=False, cmd=cmd,
                      stage="board" if piece_id is None else "2d" if cmd == "detect_2d_piece" else "3d",
                      board_id=board_id,
                      error=error, message=message)
        if piece_id is not None:
            result["piece_id"] = piece_id
        return result

    def _board(self, board_id):
        state = self._boards.get(board_id)
        if state is None:
            if len(self._boards) >= self.max_pending_boards:
                raise ValueError("pending board limit reached; release incomplete boards")
            state = self._terminal_state(board_id)
            if state is not None:
                self._terminal_boards.pop(board_id)
            else:
                state = _Board(board_id)
            self._boards[board_id] = state
        state.touched = time.monotonic()
        return state

    def _current(self, state):
        return self._boards.get(state.board_id) is state

    def _terminal_state(self, board_id):
        state = self._boards.get(board_id)
        if state is not None:
            return state
        state = self._terminal_boards.get(board_id)
        if state is not None and time.monotonic() - state.touched >= self.timeout_seconds:
            self._terminal_boards.pop(board_id)
            return None
        return state

    @staticmethod
    def _skip_record(entry):
        # Exactly the public fields consumed by skipped_3d_piece and the final
        # diagnostics join. Do not retain instances, gray pixels, masks, cached
        # wire cleaning or arbitrary private fields from the inference entry.
        fields = ("skip_3d_reason", "first_ng_check", "height_order", "image_shape",
                  "crop_box", "roi_boxes", "wire_roi_checks", "chip_anomaly_2d",
                  "chip_rotation_2d", "silver_overflow_2d", "silver_continuity_2d")
        return dict(entry=deepcopy({key: entry[key] for key in fields if key in entry}))

    def _retire_if_idle(self, state):
        if not self._current(state) or state.entries or state.inflight or state.piece_requests:
            return
        if not state.terminals:
            self._terminate(state, self._failure(state.board_id, "board_complete", "board cache consumed"))
            return
        # All pixel-owning records were removed on their piece's terminal
        # transition; only the bounded late-request diagnostics remain.
        self._boards.pop(state.board_id)
        self._terminal_boards[state.board_id] = state
        self._terminal_boards.move_to_end(state.board_id)
        while len(self._terminal_boards) > self._terminal_board_limit:
            self._terminal_boards.popitem(last=False)

    def _terminal_response(self, board_id, piece_id, record, geometry, correction, started, timings):
        if record.get("error"):
            return self._failure(board_id, record["error"], record["message"], piece_id, cmd="detect_3d_piece")
        entry = record["entry"]
        piece = skipped_3d_piece(geometry, correction, entry["skip_3d_reason"], entry,
                                 height_order=getattr(self.detector, "height_order", None))
        piece = self.detector.finalize_joint_piece(piece, entry)
        return piece_3d_response(board_id, piece, started, timings)

    def _cache_state(self, state):
        # A completed 2D skip still has a public result available for a late
        # 3D request, even though its pixels have already been released.
        skipped = {piece_id for piece_id, record in state.terminals.items()
                   if record.get("entry", {}).get("skip_3d_reason") in
                   {"2d_ng", "no_2d_result", "no_3d_checks"}}
        ids = sorted(state.entries.keys() | skipped)
        return dict(board_id=state.board_id, expected_piece_count=self.detector.expected_piece_count,
                    received_piece_count=len(ids), piece_ids=ids,
                    ready_for_3d=bool(ids))

    @staticmethod
    def _take_piece_cache(state, piece_id):
        state.entries.pop(piece_id, None)
        state.reg_ready.pop(piece_id, None)
        return state.mask_inputs.pop(piece_id, None)

    def _submit_timed(self, pool, phase, timings, board_id, piece_id, request_id, function, *args, state=None):
        queued = time.perf_counter()
        def invoke():
            if state is not None:
                with self._lock:
                    if not self._current(state):
                        raise RuntimeError("board was released before queued 3D work started")
            started = time.perf_counter()
            with timing_context(timings, phase=phase, board_id=board_id, piece_id=piece_id,
                                request_id=request_id, log=getattr(self.detector, "log", None)):
                record_duration(phase + "_queue_ms", (started - queued) * 1000)
                with measure(phase + "_phase_ms"):
                    result = function(*args)
                note("phase_summary", timings_ms=dict(timings))
                if phase in {"cpu_postprocess", "cpu_postprocess_finalize"} and isinstance(result, tuple):
                    response, _ = result
                    response.setdefault("timings", {}).update(timings)
                elif phase in {"joint", "joint_measurement"} and isinstance(result, dict):
                    result.setdefault("timings", {}).update(timings)
                return result
        future = pool.submit(invoke)
        return self._track_joint_job(future) if state is not None else future

    def submit_2d(self, req):
        board_id = str(req.get("board_id") or "")
        piece_id = req.get("piece_id")
        try:
            board_id = self.detector._stream_board_id(req)
            piece_id = self.detector._stream_piece_id(req)
            with self._lock:
                state = self._board(board_id)
                if piece_id in state.inflight or piece_id in state.piece_requests:
                    raise ValueError("piece is already being processed; use a new board_id for a new scan")
                # A completed, unclaimed piece can be replaced. Do not pair a
                # new 3D scan with its previous generation while reprocessing.
                previous_masks = state.mask_inputs.get(piece_id)
                if previous_masks is not None:
                    previous_masks.close()
                mask_inputs = state.mask_inputs[piece_id] = SharedBoardInputs(memory_pool=self._shm_pool)
                state.entries.pop(piece_id, None)
                state.reg_ready.pop(piece_id, None)
                # Re-running 2D explicitly starts a new generation for this
                # piece, superseding its earlier skip/failure diagnostics.
                state.terminals.pop(piece_id, None)
                state.inflight.add(piece_id)
        except (ValueError, TypeError) as exc:
            return self._completed(self._failure(board_id, "invalid_piece", str(exc), piece_id))
        output = Future()
        detail_timings = {}
        accepted_at = time.perf_counter()
        value_post_started = [0.0]
        ordered_checks = (getattr(self.detector, "defect_order", None) is not None
                          and getattr(self.detector, "height_order", None) is None)

        def failed(exc):
            with self._lock:
                if self._current(state):
                    state.inflight.discard(piece_id)
                    masks = self._take_piece_cache(state, piece_id)
                    if masks is not None:
                        try:
                            masks.close(discard=True)
                        except Exception as cleanup_error:
                            exc = RuntimeError(f"{exc}. Shared mask cleanup failed: {cleanup_error}")
                    # Preserve the existing matching-3D skip contract after a
                    # failed 2D request, without keeping an active empty board.
                    state.terminals[piece_id] = dict(entry={"skip_3d_reason": "missing_2d_result"})
                    state.touched = time.monotonic()
                    self._start_piece_if_ready(state, piece_id)
                    self._retire_if_idle(state)
            response = self._failure(board_id, "2d_piece_failed", str(exc), piece_id)
            response["timings"] = dict(detail_timings)
            output.set_result(response)

        def postprocessed(future):
            try:
                response, entry = future.result()
                if "cpu_2d_phase_ms" in detail_timings:
                    detail_timings["cpu_postprocess_phase_ms"] = detail_timings["cpu_2d_phase_ms"]+detail_timings["cpu_postprocess_finalize_phase_ms"]
                    detail_timings["cpu_postprocess_queue_ms"] = detail_timings["cpu_2d_queue_ms"]
                    detail_timings["cpu_postprocess_pipeline_ms"] = (time.perf_counter()-value_post_started[0])*1000
                    response.setdefault("timings", {}).update(detail_timings)
                response.setdefault("timings", {})["request_pipeline_ms"] = (time.perf_counter() - accepted_at) * 1000
                with self._lock:
                    if not self._current(state):
                        raise RuntimeError("board was released or expired during 2D processing")
                    state.inflight.discard(piece_id)
                    if entry.get("skip_3d_reason") in {"2d_ng", "no_2d_result", "no_3d_checks"}:
                        record = self._skip_record(entry)
                        masks = self._take_piece_cache(state, piece_id)
                        if masks is not None:
                            masks.close()
                        state.terminals[piece_id] = record
                    else:
                        state.entries[piece_id] = entry
                    state.touched = time.monotonic()
                    response["cache_state"] = self._cache_state(state)
                    self._start_piece_if_ready(state, piece_id)
                    self._retire_if_idle(state)
                output.set_result(response)
            except Exception as exc:
                failed(exc)

        def prepared(future):
            value = None
            try:
                value = future.result()
            except Exception as exc:
                failed(exc)
                return

            # No executor worker waits on sibling futures. The launch guard
            # keeps an immediately completed branch from releasing the source
            # before its sibling has even been submitted.
            branch_lock = threading.Lock()
            remaining = 1
            errors = []
            branch_timings = {}
            decoupled_2d = (
                not ordered_checks
                and hasattr(type(self.detector), "infer_2d_yolo")
                and hasattr(type(self.detector), "extract_2d_instances")
                and "infer_2d_piece" not in self.detector.__dict__
                and "prepare_joint_piece" not in self.detector.__dict__
            )
            if decoupled_2d:
                value["_async_reg_masks"] = True
                value["_parallel_cpu_2d"] = True
            silver_ready = False
            instances_ready = False
            cpu_2d_started = False

            def is_current():
                with self._lock:
                    return self._current(state)

            def branch_finished():
                nonlocal remaining
                with branch_lock:
                    remaining -= 1
                    ready = remaining == 0
                if not ready:
                    return
                for timings in branch_timings.values():
                    detail_timings.update(timings)
                if errors:
                    try:
                        self.detector.release_prepared_2d(value)
                    finally:
                        failed(errors[0])
                    return

                def finish():
                    try:
                        response, entry = self.detector.finish_2d_piece(value, publish_cache=False)
                        if value.get("cpu_2d_result") is not None:
                            response["cpu_2d_worker"] = value["cpu_2d_result"]["cpu_2d_worker"]
                        return response, entry
                    finally:
                        self.detector.release_prepared_2d(value)

                def finalize():
                    phase = "cpu_postprocess" if ordered_checks else "cpu_postprocess_finalize"
                    finalized = self._submit_timed(self.postprocess_pool, phase, detail_timings,
                        board_id, piece_id, req.get("request_id"), finish)
                    self._track_joint_job(finalized).add_done_callback(postprocessed)

                def computed(result):
                    try:
                        data = result.result()
                        if data is not None:
                            value["cpu_2d_result"] = data
                        finalize()
                    except Exception as exc:
                        self.detector.release_prepared_2d(value)
                        failed(exc)

                try:
                    if ordered_checks or cpu_2d_started:
                        finalize()
                        return
                    value_post_started[0] = time.perf_counter()
                    job = self.detector.submit_2d_postprocess(self.postprocess_pool, mask_inputs, value, detail_timings,
                        dict(board_id=board_id, piece_id=piece_id, request_id=req.get("request_id")), is_current)
                    self._track_joint_job(job).add_done_callback(computed)
                except Exception as exc:
                    self.detector.release_prepared_2d(value)
                    failed(exc)

            def launch_parallel_cpu_2d():
                nonlocal remaining, cpu_2d_started
                with branch_lock:
                    if cpu_2d_started or errors:
                        return
                    cpu_2d_started = True
                    remaining += 1
                    timings = branch_timings["cpu_2d"] = {}
                    silver_ms = branch_timings.get("silver_prepare", {}).get("silver_prepare_phase_ms")
                    if silver_ms is not None:
                        timings["silver_prepare_phase_ms"] = silver_ms
                try:
                    value_post_started[0] = time.perf_counter()
                    job = self.detector.submit_2d_postprocess(
                        self.postprocess_pool, mask_inputs, value, timings,
                        dict(board_id=board_id, piece_id=piece_id, request_id=req.get("request_id")),
                        is_current,
                    )
                    tracked = self._track_joint_job(job)
                except Exception as exc:
                    tracked = Future()
                    tracked.set_exception(exc)

                def cpu_2d_done(result):
                    try:
                        data = result.result()
                        if data is not None:
                            value["cpu_2d_result"] = data
                    except Exception as exc:
                        with branch_lock:
                            errors.append(exc)
                    finally:
                        branch_finished()

                tracked.add_done_callback(cpu_2d_done)

            def completed_branch(phase, result):
                nonlocal silver_ready, instances_ready
                start_cpu_2d = False
                try:
                    data = result.result()
                    if phase == "gpu" and not ordered_checks:
                        if decoupled_2d:
                            launch("extract_instances", self.postprocess_pool, self.detector.extract_2d_instances)
                        else:
                            launch("geometry", self.postprocess_pool, self.detector.prepare_joint_piece)
                    elif phase == "extract_instances":
                        launch("geometry", self.postprocess_pool, self.detector.prepare_joint_piece)
                        with branch_lock:
                            instances_ready = True
                            start_cpu_2d = silver_ready and not cpu_2d_started
                    elif phase == "silver_prepare":
                        value["silver_boundary"] = data
                        if decoupled_2d:
                            with branch_lock:
                                silver_ready = True
                                start_cpu_2d = instances_ready and not cpu_2d_started
                    elif phase == "reg_mask_prepare":
                        reg_mask = value.get("registration_mask")
                        if reg_mask is not None:
                            reg_entry = {
                                "registration_mask": reg_mask,
                                "affine_source_mask": value.get("affine_source_mask"),
                                "gray_image": value.get("gray_image"),
                                "image_shape": list(value["image"].shape[:2]),
                            }
                            with self._lock:
                                if self._current(state) and piece_id in state.inflight:
                                    state.reg_ready[piece_id] = reg_entry
                                    self._maybe_start_early_registration(state, piece_id)
                except Exception as exc:
                    with branch_lock:
                        errors.append(exc)
                finally:
                    if start_cpu_2d:
                        launch_parallel_cpu_2d()
                    branch_finished()

            def launch(phase, pool, function):
                nonlocal remaining
                with branch_lock:
                    remaining += 1
                    timings = branch_timings[phase] = {}
                try:
                    job = self._submit_timed(pool, phase, timings, board_id, piece_id,
                                             req.get("request_id"), function, value)
                except Exception as exc:
                    job = Future()
                    job.set_exception(exc)
                job.add_done_callback(lambda result: completed_branch(phase, result))

            if not ordered_checks:
                launch("silver_prepare", self.silver_pool, self.detector.prepare_silver_boundary)
                if decoupled_2d and getattr(self.detector, "height_order", None) != ():
                    launch("reg_mask_prepare", self.silver_pool, self.detector.prepare_registration_masks)
            gpu_step = (
                self.detector.infer_2d_yolo
                if decoupled_2d
                else self.detector.infer_2d_piece
            )
            launch("gpu", self.gpu_pool, gpu_step)
            branch_finished()

        try:
            defer_reg = (
                not ordered_checks
                and hasattr(type(self.detector), "prepare_registration_masks")
                and "prepare_2d_piece" not in self.detector.__dict__
            )
            prepare_fn = (
                (lambda request: self.detector.prepare_2d_piece(request, defer_registration_masks=True))
                if defer_reg
                else self.detector.prepare_2d_piece
            )
            self._submit_timed(self.cpu_pool, "cpu_prepare", detail_timings, board_id, piece_id,
                               req.get("request_id"), prepare_fn, req).add_done_callback(prepared)
        except Exception as exc:
            # Executor submission itself can fail before any worker callback
            # exists. Complete the request and release its admitted piece too.
            failed(exc)
        return output

    def submit_3d_piece(self, req):
        board_id = str(req.get("board_id") or "")
        piece_id = req.get("piece_id")
        try:
            board_id = self.detector._stream_board_id(req)
            if type(piece_id) is not int:
                raise ValueError("piece_id must be an integer")
            piece_id = self.detector._stream_piece_id(req)
            geometry, correction = piece_depth_geometry(req, piece_id)
            with self._lock:
                state = self._terminal_state(board_id)
                if state is not None and piece_id not in state.inflight and piece_id in state.terminals:
                    # A skipped/failed piece needs no depth mapping or active
                    # board slot, even if four other boards are currently busy.
                    try:
                        response = self._terminal_response(board_id, piece_id,
                            state.terminals[piece_id], geometry, correction, time.perf_counter(), {})
                    except Exception as exc:
                        response = self._failure(board_id, "3d_piece_failed", str(exc), piece_id, cmd="detect_3d_piece")
                    return self._completed(response)
                state = self._board(board_id)
                if piece_id in state.piece_requests:
                    raise ValueError("a 3D submission is already pending for this piece")
                job = state.piece_requests[piece_id] = _PieceRequest(
                    req, geometry, correction,
                    registration_inputs=SharedBoardInputs(memory_pool=self._shm_pool),
                )
                self._start_piece_if_ready(state, piece_id)
                self._maybe_start_early_registration(state, piece_id)
        except (ValueError, TypeError) as exc:
            return self._completed(self._failure(
                board_id, "invalid_piece", str(exc), piece_id, cmd="detect_3d_piece"))
        return job.completion

    def _depth_reader(self, job):
        use_external_depth = (
            getattr(self.detector, "registration_process", None) is not None
            and getattr(self.detector, "joint_measurement_process", None) is not None
            and type(self.detector).__name__ == "DetectBoard"
            and "_read_3d" not in self.detector.__dict__
            and isinstance(job.request.get("shm_name"), str)
        )
        if use_external_depth:
            def read_depth_fn(req):
                from multiprocessing.shared_memory import SharedMemory
                from transport.depth_input import validate_depth_input
                name, size, width, height = validate_depth_input(req)
                handle = SharedMemory(name=name)
                try:
                    if handle.size < size:
                        raise ValueError("shared depth buffer is smaller than data_size")
                finally:
                    handle.close()
                return dict(_external_shm=True, descriptor=dict(name=name, dtype="<u2", shape=[height, width]))
            return read_depth_fn
        return self.detector._read_3d

    def _maybe_start_early_registration(self, state, piece_id):
        """Start 3D registration as soon as 2D threshold masks and 3D depth arrive, overlapping with 2D GPU."""
        if (not self._current(state) or piece_id not in state.inflight
                or piece_id not in state.reg_ready):
            return
        job = state.piece_requests.get(piece_id)
        if job is None or job.early_started:
            return
        if (getattr(self.detector, "registration_process", None) is None
                or not hasattr(self.detector, "submit_registration")):
            return
        reg_entry = state.reg_ready[piece_id]
        job.early_started = True
        read_depth_fn = self._depth_reader(job)

        def is_current():
            with self._lock:
                return self._current(state)

        def early_decoded(future):
            with self._lock:
                if not self._current(state) or state.piece_requests.get(piece_id) is not job:
                    return
                try:
                    depth = future.result()
                except Exception as exc:
                    job.early_depth_error = exc
                    if piece_id not in state.inflight:
                        self._start_piece_if_ready(state, piece_id)
                    return
                try:
                    job.early_joint_started = time.perf_counter()
                    job.early_timings = PipelineTimings({}, origin=job.started, timeline={})
                    if isinstance(depth, dict) and depth.get("_external_shm"):
                        job.registration_inputs.register_external("depth", depth["descriptor"])
                        depth = None
                    job.early_depth = depth
                    metadata = dict(board_id=state.board_id, piece_id=piece_id,
                                    request_id=job.request.get("request_id"))
                    reg_job = self.detector.submit_registration(
                        self.registration_pool, job.registration_inputs,
                        piece_id, reg_entry, depth, job.geometry, job.correction,
                        job.early_timings, metadata, is_current,
                    )
                    job.early_reg_future = self._track_joint_job(reg_job)
                except Exception as exc:
                    failed_future = Future()
                    failed_future.set_exception(exc)
                    job.early_reg_future = failed_future
                if piece_id not in state.inflight:
                    self._start_piece_if_ready(state, piece_id)

        try:
            self._submit_timed(self.cpu_pool, "depth", job.timings, state.board_id, piece_id,
                               job.request.get("request_id"), read_depth_fn,
                               job.request, state=state).add_done_callback(early_decoded)
        except Exception as exc:
            job.early_depth_error = exc

    def _start_piece_if_ready(self, state, piece_id):
        if not self._current(state) or piece_id in state.inflight:
            return
        job = state.piece_requests.get(piece_id)
        if job is None:
            return
        if job.early_started and job.early_reg_future is None and job.early_depth_error is None:
            return
        terminal = state.terminals.get(piece_id)
        if terminal is not None:
            try:
                response = self._terminal_response(state.board_id, piece_id, terminal,
                    job.geometry, job.correction, job.started, job.timings)
            except Exception as exc:
                response = self._failure(state.board_id, "3d_piece_failed", str(exc), piece_id, cmd="detect_3d_piece")
            self._finish_piece_request(state, piece_id, response, consume=True)
            return
        entry = state.entries.get(piece_id)
        reason = "missing_2d_result" if entry is None else entry.get("skip_3d_reason")

        def fail(error, *, terminal=False):
            if terminal:
                state.terminals[piece_id] = dict(error="3d_piece_failed", message=str(error))
            self._finish_piece_request(state, piece_id, self._failure(
                state.board_id, "3d_piece_failed", str(error), piece_id, cmd="detect_3d_piece"), consume=terminal)

        def complete(piece):
            if entry is not None:
                piece = self.detector.finalize_joint_piece(piece, entry)
            self._finish_piece_request(
                state, piece_id, piece_3d_response(state.board_id, piece, job.started, job.timings),
                consume=True)

        if reason:
            try:
                complete(skipped_3d_piece(job.geometry, job.correction, reason, entry,
                                          height_order=getattr(self.detector, "height_order", None)))
            except Exception as exc:
                fail(exc, terminal=True)
            return

        def measured(future, timings, started):
            with self._lock:
                if not self._current(state):
                    return
                try:
                    complete(self._with_joint_timings(future.result(), timings, started))
                except Exception as exc:
                    fail(exc, terminal=True)

        if job.early_started:
            if job.early_depth_error is not None:
                fail(job.early_depth_error)
                return
            try:
                inputs = JointSharedInputs(job.registration_inputs, state.mask_inputs[piece_id])
                pending = self._submit_joint(
                    state, job.geometry, entry, job.early_depth, job.correction,
                    inputs, job.early_timings, job.request.get("request_id"),
                    prestarted_registration=job.early_reg_future,
                )
                pending.add_done_callback(
                    lambda result: measured(result, job.early_timings, job.early_joint_started)
                )
            except Exception as exc:
                fail(exc, terminal=True)
            return

        def decoded(future):
            with self._lock:
                if not self._current(state):
                    return
                try:
                    depth = future.result()
                except Exception as exc:
                    # Bad/unreadable external depth is retriable with a fresh
                    # depth submission. Keep its valid 2D entry as before.
                    fail(exc)
                    return
                try:
                    started = time.perf_counter()
                    timings = PipelineTimings({}, origin=job.started, timeline={})
                    if isinstance(depth, dict) and depth.get("_external_shm"):
                        job.registration_inputs.register_external("depth", depth["descriptor"])
                        depth = None
                    inputs = JointSharedInputs(job.registration_inputs, state.mask_inputs[piece_id])
                    pending = self._submit_joint(state, job.geometry, entry, depth, job.correction,
                                                 inputs, timings, job.request.get("request_id"))
                    pending.add_done_callback(lambda result: measured(result, timings, started))
                except Exception as exc:
                    fail(exc, terminal=True)

        read_depth_fn = self._depth_reader(job)

        try:
            self._submit_timed(self.cpu_pool, "depth", job.timings, state.board_id, piece_id,
                               job.request.get("request_id"), read_depth_fn,
                               job.request, state=state).add_done_callback(decoded)
        except Exception as exc:
            fail(exc, terminal=True)

    def _finish_piece_request(self, state, piece_id, response, *, consume=False):
        job = state.piece_requests.pop(piece_id)
        inputs = [job.registration_inputs]
        if consume:
            masks = self._take_piece_cache(state, piece_id)
            if masks is not None:
                inputs.append(masks)
        for shared_input in inputs:
            try:
                shared_input.close()
            except Exception as exc:
                response = self._failure(state.board_id, "registration_shared_memory_cleanup_failed",
                                         str(exc), piece_id, cmd="detect_3d_piece")
        state.touched = time.monotonic()
        self._retire_if_idle(state)
        if not job.completion.done():
            job.completion.set_result(response)

    def _submit_joint(self, state, piece, entry, depth, correction, inputs, timings, request_id,
                      *, prestarted_registration=None):
        """Chain the per-piece registration and measurement worker pools."""
        output = Future()
        piece_id = int(piece["piece_id"])
        metadata = dict(board_id=state.board_id, piece_id=piece_id, request_id=request_id)

        def is_current():
            with self._lock:
                return self._current(state)

        def measured(future):
            try:
                output.set_result(future.result())
            except Exception as exc:
                output.set_exception(exc)

        def registered(future):
            try:
                registration = future.result()
                with self._lock:
                    if not self._current(state):
                        raise RuntimeError("board was released during 3D registration")
                    timeline = timings.timeline
                    admitted_ms = (time.perf_counter() - timings.origin) * 1000
                    timeline["measurement_admitted_ms"] = admitted_ms
                    timings["registration_to_measurement_handoff_ms"] = max(
                        0., admitted_ms - timeline.get("registration_result_received_ms", admitted_ms))
                    job = self.detector.submit_joint_measurement(self.joint_pool, inputs,
                        piece_id, entry, depth, piece, registration, correction, timings, metadata, is_current)
                    self._track_joint_job(job).add_done_callback(measured)
            except Exception as exc:
                output.set_exception(exc)

        if prestarted_registration is not None:
            prestarted_registration.add_done_callback(registered)
            return output
        if (getattr(self.detector, "unified_3d_process", None) is not None
                and hasattr(self.detector, "submit_combined_3d")
                and "submit_registration" not in self.detector.__dict__
                and "submit_joint_measurement" not in self.detector.__dict__):
            job = self.detector.submit_combined_3d(
                self.joint_pool, inputs, piece_id, entry, depth, piece,
                correction, timings, metadata, is_current,
            )
            self._track_joint_job(job).add_done_callback(measured)
            return output
        job = self.detector.submit_registration(self.registration_pool, inputs.board_inputs,
            piece_id, entry, depth, piece, correction, timings, metadata, is_current)
        self._track_joint_job(job).add_done_callback(registered)
        return output

    @staticmethod
    def _with_joint_timings(piece, timings, started):
        timings["joint_queue_ms"] = timings.get(
            "registration_queue_ms", timings.get("joint_measurement_queue_ms", 0.0)
        )
        timings["joint_phase_ms"] = (
            timings.get("registration_phase_ms", 0.0)
            + timings.get("joint_measurement_phase_ms", 0.0)
        )
        timings["joint_pipeline_ms"] = (time.perf_counter() - started) * 1000
        piece.setdefault("timings", {}).update(timings)
        return piece

    def _terminate(self, state, response):
        if self._current(state):
            self._boards.pop(state.board_id)
        elif self._terminal_boards.get(state.board_id) is state:
            self._terminal_boards.pop(state.board_id)
        else:
            return
        errors = []
        for inputs in (*state.mask_inputs.values(),
                       *(job.registration_inputs for job in state.piece_requests.values())):
            try:
                inputs.close()
            except Exception as error:
                errors.append(error)
        if errors:
            response = self._failure(state.board_id, "registration_shared_memory_cleanup_failed", str(errors[0]))
        for piece_id, job in state.piece_requests.items():
            if not job.completion.done():
                job.completion.set_result(self._failure(
                    state.board_id, response["error"], response["message"], piece_id, cmd="detect_3d_piece"))
        state.piece_requests.clear()
        state.entries.clear()
        state.mask_inputs.clear()
        state.reg_ready.clear()
        state.terminals.clear()

    def release_board(self, board_id):
        with self._lock:
            state = self._boards.get(board_id) or self._terminal_boards.get(board_id)
            count = self._cache_state(state)["received_piece_count"] if state else 0
            released_3d = bool(state and state.piece_requests)
            if state:
                self._terminate(state, self._failure(board_id, "board_released", "board cache released"))
        return dict(ok=True, cmd="release_board", stage="board", board_id=board_id,
                    released=dict(board_id=board_id, released_2d_count=count, released_3d=released_3d))

    def expire_pending(self):
        with self._lock:
            now = time.monotonic()
            for state in list(self._boards.values()):
                active = bool(state.inflight or state.piece_requests)
                if not active and now - state.touched >= self.timeout_seconds:
                    result = self._failure(state.board_id, "board_timeout", "waiting for matching 2D/3D input timed out")
                    self._terminate(state, result)
            for state in list(self._terminal_boards.values()):
                if now - state.touched >= self.timeout_seconds:
                    self._terminal_boards.pop(state.board_id, None)

    def close(self):
        with self._lock:
            for state in [*self._boards.values(), *self._terminal_boards.values()]:
                self._terminate(state, self._failure(state.board_id, "server_closed", "detector is shutting down"))
        self._shm_pool.close()

    @property
    def has_pending(self):
        with self._lock:
            return bool(self._boards)
