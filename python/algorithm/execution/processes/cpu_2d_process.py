"""Prepare per-piece shared masks for isolated or in-process 2D CPU postprocessing."""
import os
import time
from algorithm.execution.processes.registration_process import RegistrationProcesses, SharedBoardInputs
from algorithm.execution.workers import cpu_2d_worker


class InProcessCpu2D:
    """In-process thread-pool backend for 2D silver & public geometry (zero IPC).

    Because silver inspection (Rust ``silver_scan.dll``) and public contour extraction
    (OpenCV C++) release the GIL and take ~9ms total, running directly on the
    preparation thread pool eliminates SharedMemory packing, Pipe IPC, and 2 extra
    worker processes while freeing 2 physical P-cores for the unified 3D pool.
    """

    def __init__(self, workers=None):
        self._closed = False
        self.info = dict(
            backend="thread",
            role="cpu_2d",
            pid=os.getpid(),
            workers=workers,
            shared_inputs="direct_in_process_memory",
        )

    def submit_piece(self, preparation_pool, prepared, settings, base_dir, timings, metadata, is_current, log=None,
                     *, shared_inputs=None):
        submitted = time.perf_counter()

        def run():
            if self._closed or not is_current():
                raise RuntimeError("board was released before 2D CPU thread task started")
            boundary = prepared.get("silver_boundary")
            if boundary is None:
                raise RuntimeError("2D boundary preparation must finish before CPU process dispatch")
            from algorithm.runtime.timing import timing_context, measure
            started = time.perf_counter()
            instances = (
                prepared["_cpu_2d_instances"]
                if "_cpu_2d_instances" in prepared
                else prepared["joint_entry"]["instances"]
            )
            local_timings = {}
            with timing_context(local_timings, phase="cpu_2d", **metadata, log=log):
                with measure("cpu_2d_phase_ms"):
                    result = cpu_2d_worker.compute(
                        instances,
                        list(prepared["crop"].shape[:2]),
                        settings,
                        tuple(prepared["crop_box"]),
                        prepared["circle"],
                        boundary,
                        str(base_dir) if base_dir else None,
                        timings.get("silver_prepare_phase_ms", 0.0),
                    )
            finished = time.perf_counter()
            timings.update(local_timings)
            timings["cpu_2d_queue_ms"] = (started - submitted) * 1000.0
            timings["cpu_2d_shared_memory_ms"] = 0.0
            timings["cpu_2d_result_transfer_ms"] = 0.0
            timings["cpu_2d_process_roundtrip_ms"] = (finished - submitted) * 1000.0
            result["cpu_2d_worker"] = dict(
                role="cpu_2d",
                backend="thread",
                pid=os.getpid(),
            )
            return result

        return preparation_pool.submit(run)

    def close(self):
        self._closed = True


class Cpu2DProcesses(RegistrationProcesses):
    def __init__(self, workers, affinity):
        super().__init__(workers, affinity, worker_module=cpu_2d_worker, role="cpu_2d")
        self.info["shared_inputs"] = "one_readonly_mask_per_instance_no_image_copy"

    def submit_piece(self, preparation_pool, prepared, settings, base_dir, timings, metadata, is_current, log=None,
                     *, shared_inputs=None):
        inputs = shared_inputs if shared_inputs is not None else SharedBoardInputs()
        def payload():
            from algorithm.vision2d.instance_geometry import share_instances
            boundary = prepared.get("silver_boundary")
            if boundary is None:
                raise RuntimeError("2D boundary preparation must finish before CPU process dispatch")
            instances = (
                prepared["_cpu_2d_instances"]
                if "_cpu_2d_instances" in prepared
                else prepared["joint_entry"]["instances"]
            )
            arrays, records = share_instances(
                instances, inputs,
                cache_prefix=("instance_mask", metadata["piece_id"]))
            return dict(arrays=arrays, instances=records,
                shape=list(prepared["crop"].shape[:2]), settings=settings,
                crop_box=tuple(prepared["crop_box"]), circle=prepared["circle"], boundary=boundary,
                base_dir=str(base_dir) if base_dir else None,
                silver_prepare_ms=timings.get("silver_prepare_phase_ms", 0.), metadata=metadata)
        return self.submit_task(preparation_pool, inputs, payload, timings, metadata, is_current,
                                log, close_inputs=shared_inputs is None)
