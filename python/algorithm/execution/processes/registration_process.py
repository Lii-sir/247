"""Persistent model-free registration processes and leased per-board shared inputs."""
from __future__ import annotations

from concurrent.futures import Future, InvalidStateError, ProcessPoolExecutor, wait
from dataclasses import asdict
import multiprocessing as mp
from multiprocessing.shared_memory import SharedMemory
import os
from pathlib import Path
import queue
import sys
import threading
import time

from algorithm.execution.workers import registration_worker

_spawn_lock = threading.Lock()


class SharedMemoryPool:
    """Bounded pool of pre-faulted SharedMemory blocks reused across boards.

    On Windows, allocating and zero-faulting fresh SharedMemory blocks (64MB depth
    + 10x 5MB/1.8MB registration masks) costs ~58ms per board. Returning released
    blocks (>= min_bytes) to a bounded bucketed pool avoids CreateFileMapping and
    OS zero-page faults on subsequent boards while keeping cleanup deterministic.
    """

    def __init__(self, *, max_blocks=64, max_bytes=320 * 1024 * 1024, min_bytes=65536):
        self._lock = threading.Lock()
        self._max_blocks = int(max_blocks)
        self._max_bytes = int(max_bytes)
        self._min_bytes = int(min_bytes)
        self._buckets: dict[int, list[SharedMemory]] = {}
        self._total_blocks = 0
        self._total_bytes = 0
        self._hits = 0
        self._misses = 0
        self._closed = False

    @staticmethod
    def _bucket_size(needed: int) -> int:
        if needed <= 1024 * 1024:
            return (needed + 65535) & ~65535
        return (needed + 4095) & ~4095

    @staticmethod
    def _destroy(handle: SharedMemory) -> None:
        try:
            handle.close()
        finally:
            try:
                handle.unlink()
            except FileNotFoundError:
                pass

    def acquire(self, needed: int) -> SharedMemory:
        needed = max(1, int(needed))
        if needed < self._min_bytes:
            return SharedMemory(create=True, size=needed)
        alloc = self._bucket_size(needed)
        with self._lock:
            if not self._closed:
                bucket = self._buckets.get(alloc)
                if bucket:
                    handle = bucket.pop()
                    self._total_blocks -= 1
                    self._total_bytes -= handle.size
                    self._hits += 1
                    return handle
            self._misses += 1
        return SharedMemory(create=True, size=alloc)

    def release(self, handle: SharedMemory) -> None:
        size = handle.size
        if size >= self._min_bytes:
            with self._lock:
                if (not self._closed
                        and self._total_blocks < self._max_blocks
                        and self._total_bytes + size <= self._max_bytes):
                    self._buckets.setdefault(size, []).append(handle)
                    self._total_blocks += 1
                    self._total_bytes += size
                    return
        self._destroy(handle)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            handles = [h for bucket in self._buckets.values() for h in bucket]
            self._buckets.clear()
            self._total_blocks = 0
            self._total_bytes = 0
        errors = []
        for handle in handles:
            try:
                self._destroy(handle)
            except Exception as error:
                errors.append(error)
        if errors:
            raise RuntimeError("shared-memory pool cleanup failed: " + str(errors[0]))

    def stats(self) -> dict:
        with self._lock:
            return dict(
                pooled_blocks=self._total_blocks,
                pooled_bytes=self._total_bytes,
                hits=self._hits,
                misses=self._misses,
            )


class SharedBoardInputs:
    """One owner plus in-flight leases. Unlink only after actual child completion."""
    def __init__(self, *, memory_pool: SharedMemoryPool | None = None):
        self._lock = threading.RLock()
        self._blocks = {}
        self._key_locks = {}
        self._closed = False
        self._discard = False
        self._leases = 0
        self._memory_pool = memory_pool

    def _alloc(self, size: int) -> SharedMemory:
        if self._memory_pool is not None:
            return self._memory_pool.acquire(size)
        return SharedMemory(create=True, size=size)

    def _free(self, handle: SharedMemory, *, discard: bool = False) -> None:
        if self._memory_pool is not None and not discard and not self._discard:
            self._memory_pool.release(handle)
            return
        try:
            handle.close()
        finally:
            try:
                handle.unlink()
            except FileNotFoundError:
                pass

    def acquire(self):
        with self._lock:
            if self._closed:
                raise RuntimeError("board shared inputs have been released")
            self._leases += 1

    def release(self):
        with self._lock:
            if self._leases < 1:
                raise RuntimeError("unbalanced registration input lease")
            self._leases -= 1
            self._cleanup()

    def close(self, *, discard: bool = False):
        with self._lock:
            self._closed = True
            if discard:
                self._discard = True
            self._cleanup()

    def _cleanup(self):
        if not self._closed or self._leases:
            return
        blocks, self._blocks = self._blocks, {}
        self._key_locks = {}
        errors = []
        for handle, descriptor, identity in blocks.values():
            if handle is None:
                continue
            try:
                self._free(handle)
            except Exception as error:
                errors.append(error)
        if errors:
            raise RuntimeError("registration shared-memory cleanup failed: "+str(errors[0]))

    def register_external(self, key, descriptor):
        """Register a caller-owned SharedMemory descriptor (never unlinked on cleanup)."""
        with self._lock:
            if self._closed:
                raise RuntimeError("board shared inputs have been released")
            self._blocks[key] = (None, dict(descriptor), None)

    def prepare(self, piece_id, gray, mask, depth):
        return self.prepare_named(dict(depth=depth, gray=gray, mask=mask),
                                  dict(depth="depth", gray=(piece_id, "gray"), mask=(piece_id, "mask")), kinds="ui")

    def prepare_named(self, arrays, cache_keys=None, *, kinds="buif"):
        """Publish CPU arrays without pickling their pixel buffers."""
        import numpy as np
        result = {}
        for name, source in arrays.items():
            key = (cache_keys or {}).get(name, name)
            with self._lock:
                if self._closed:
                    raise RuntimeError("board shared inputs have been released")
                key_lock = self._key_locks.get(key)
                if key_lock is None:
                    key_lock = self._key_locks[key] = threading.Lock()
            # Serialize publishers of the same buffer only. Do not hold the
            # lifetime lock during allocation/copy: acquire() is called under
            # BoardPipeline's state lock and must not block on pixel copying.
            with key_lock:
                with self._lock:
                    if self._closed:
                        raise RuntimeError("board shared inputs have been released")
                    existing = self._blocks.get(key)
                if existing is None:
                    if not isinstance(source, np.ndarray) or source.ndim != 2 or not source.size or source.dtype.kind not in kinds:
                        raise ValueError(f"registration {name} must be a nonempty 2D integer array")
                    # Allocate 4 trailing zero bytes so native AVX2 4-byte gathers can read source in-place.
                    handle = self._alloc(source.nbytes + 4)
                    try:
                        target = np.ndarray(source.shape, dtype=source.dtype, buffer=handle.buf)
                        try:
                            np.copyto(target, source)
                            np.ndarray(4, dtype=np.uint8, buffer=handle.buf, offset=source.nbytes)[:] = 0
                        finally:
                            del target
                        descriptor = dict(name=handle.name, dtype=source.dtype.str, shape=list(source.shape))
                        with self._lock:
                            if self._closed:
                                raise RuntimeError("board shared inputs have been released")
                            existing = self._blocks[key] = (handle, descriptor, id(source))
                    except BaseException:
                        self._free(handle, discard=True)
                        raise
                handle, descriptor, identity = existing
                if handle is not None and identity != id(source):
                    raise ValueError("registration shared inputs changed within a board generation")
                result[name] = descriptor
        return result

    def prepare_packed(self, name, patches, *, cache_key=None, kinds="buif"):
        """Pack multiple tight 2D sub-patches into one shared-memory block."""
        import numpy as np
        if not patches:
            return {}
        key = name if cache_key is None else cache_key
        with self._lock:
            if self._closed:
                raise RuntimeError("board shared inputs have been released")
            key_lock = self._key_locks.get(key)
            if key_lock is None:
                key_lock = self._key_locks[key] = threading.Lock()
        with key_lock:
            with self._lock:
                if self._closed:
                    raise RuntimeError("board shared inputs have been released")
                existing = self._blocks.get(key)
            signature = tuple((id(source), tuple(int(v) for v in bounds)) for source, bounds in patches)
            if existing is None:
                offset = 0
                slices = []
                views = []
                for source, bounds in patches:
                    if (not isinstance(source, np.ndarray) or source.ndim != 2
                            or not source.size or source.dtype.kind not in kinds):
                        raise ValueError(f"registration {name} patch must be a nonempty 2D array")
                    x, y, width, height = (int(v) for v in bounds)
                    if not (0 <= x < x + width <= source.shape[1] and 0 <= y < y + height <= source.shape[0]):
                        raise ValueError(f"registration {name} patch bounds exceed source shape")
                    itemsize = source.dtype.itemsize
                    offset = (offset + itemsize - 1) // itemsize * itemsize
                    slices.append([offset, height, width, source.dtype.str,
                                   int(source.shape[0]), int(source.shape[1]), x, y])
                    views.append((offset, height, width, source.dtype, source[y:y + height, x:x + width]))
                    offset += height * width * itemsize
                total_bytes = max(1, offset)
                handle = self._alloc(total_bytes)
                try:
                    for byte_offset, height, width, dtype, patch in views:
                        target = np.ndarray((height, width), dtype=dtype, buffer=handle.buf, offset=byte_offset)
                        try:
                            np.copyto(target, patch)
                        finally:
                            del target
                    descriptor = dict(name=handle.name, kind="packed", size=total_bytes, slices=slices)
                    with self._lock:
                        if self._closed:
                            raise RuntimeError("board shared inputs have been released")
                        existing = self._blocks[key] = (handle, descriptor, signature)
                except BaseException:
                    self._free(handle, discard=True)
                    raise
            handle, descriptor, identity = existing
            if identity != signature:
                raise ValueError("registration shared inputs changed within a board generation")
            return {name: descriptor}


class JointSharedInputs:
    """Lease board depth and per-piece masks together without copying masks again."""
    def __init__(self, board_inputs, mask_inputs):
        self.board_inputs, self.mask_inputs = board_inputs, mask_inputs

    def acquire(self):
        self.board_inputs.acquire()
        try:
            self.mask_inputs.acquire()
        except BaseException:
            self.board_inputs.release()
            raise

    def release(self):
        try:
            self.mask_inputs.release()
        finally:
            self.board_inputs.release()

    def prepare_named(self, arrays, cache_keys=None, *, kinds="buif"):
        depth = {name: value for name, value in arrays.items() if name == "depth"}
        masks = {name: value for name, value in arrays.items() if name != "depth"}
        return {**self.board_inputs.prepare_named(depth, cache_keys, kinds=kinds),
                **self.mask_inputs.prepare_named(masks, cache_keys, kinds=kinds)}

    def prepare_packed(self, name, patches, *, cache_key=None, kinds="buif"):
        owner = self.board_inputs if name == "depth" else self.mask_inputs
        return owner.prepare_packed(name, patches, cache_key=cache_key, kinds=kinds)


class RegistrationProcesses:
    """Parent preparation threads never wait for computation in child processes."""
    def __init__(self, workers, affinity, *, startup_timeout=60, worker_module=registration_worker,
                 role="registration", worker_options=None):
        self._lock = threading.RLock()
        self._pending = set()
        self._closed = False
        self._executor = None
        self._restore_cpus = None
        self._queues = []
        self.role, self.worker_module = role, worker_module
        started = time.perf_counter()
        partition = None
        if affinity.get("enabled", False):
            from algorithm.execution.cpu_partition import current_cpus, physical_cores, choose_partition
            partition = choose_partition(physical_cores(), current_cpus(), affinity["physical_cores"],
                                         reserved_cpus=affinity.get("reserved_main_cpus", ()))
            if workers > len(partition["registration_cores"]):
                raise ValueError("registration_workers cannot exceed registration_affinity.physical_cores")
        ctx = mp.get_context("spawn")
        assignments, ready, gate = [], ctx.Queue(), ctx.Event()
        assignment_index = ctx.Value("i", 0)
        self._queues = [ready]
        for index in range(workers):
            cpus = sorted(cpu for core in partition["registration_cores"][index::workers]
                          for cpu in core["logical_cpus"]) if partition else None
            assignments.append(cpus)
        try:
            # Spawn every process while using pythonw, then restore the global
            # executable setting. Subsequent jobs reuse these already-running workers.
            from multiprocessing.spawn import get_executable
            with _spawn_lock:
                original_executable = get_executable()
                original_launcher = os.environ.get("__PYVENV_LAUNCHER__")
                try:
                    executable = Path(sys.executable)
                    if sys.platform == "win32":
                        # Bypass the venv redirector exactly as multiprocessing's
                        # Windows Popen does for python.exe. Handles duplicated
                        # into a redirector do not belong to the real worker.
                        executable = Path(sys._base_executable).with_name("pythonw.exe")
                        if not executable.is_file():
                            raise RuntimeError("pythonw.exe is required for hidden registration workers")
                        os.environ["__PYVENV_LAUNCHER__"] = str(Path(sys.executable).with_name("pythonw.exe"))
                    mp.set_executable(str(executable))
                    initargs = (assignments, assignment_index, ready, gate, role)
                    if worker_options is not None:
                        initargs += (worker_options,)
                    self._executor = ProcessPoolExecutor(max_workers=workers, mp_context=ctx,
                        initializer=worker_module.initialize, initargs=initargs)
                    warmups = [self._executor.submit(worker_module.warmup) for _ in range(workers)]
                    deadline, metadata = time.monotonic()+startup_timeout, []
                    for _ in range(workers):
                        try:
                            worker = ready.get(timeout=max(.01, deadline-time.monotonic()))
                        except queue.Empty as error:
                            raise RuntimeError(role+" worker startup timed out") from error
                        if not worker["ok"]:
                            raise RuntimeError(role+" worker startup failed: "+worker["error"])
                        metadata.append(worker)
                    if len({worker["pid"] for worker in metadata}) != workers:
                        raise RuntimeError(role+" worker warmup did not start every process")
                    gate.set()
                    for future in warmups:
                        future.result(timeout=max(.01, deadline-time.monotonic()))
                finally:
                    mp.set_executable(original_executable)
                    if original_launcher is None:
                        os.environ.pop("__PYVENV_LAUNCHER__", None)
                    else:
                        os.environ["__PYVENV_LAUNCHER__"] = original_launcher
            if partition:
                from algorithm.execution.cpu_partition import set_cpus
                self._restore_cpus = partition["original_cpus"]
                set_cpus(partition["main_cpus"])
            self.info = dict(backend="process", role=role, process_workers=workers, workers=metadata,
                             affinity=partition, startup_ms=(time.perf_counter()-started)*1000,
                             shared_inputs="one_depth_per_board_and_one_gray_mask_per_piece")
        except BaseException:
            gate.set()
            # Python 3.10 has no public terminate_workers(). On startup failure
            # terminate only this executor's children so shutdown cannot hang
            # on a worker that never completed its initializer.
            processes = (getattr(self._executor, "_processes", None) or {}).copy()
            for process in processes.values():
                if process.is_alive():
                    process.terminate()
            self.close()
            raise

    def submit(self, preparation_pool, inputs, piece_id, entry, depth, piece, correction,
               registration_config, affine_config, timings, metadata, is_current, log=None):
        def make_payload():
            from algorithm.vision3d.alignment._affine_native import pack_source_bits
            precomputed = "affine_source_mask" in entry and "gray_image" not in entry
            source_bitpacked = False
            source_bit_shape = None
            if precomputed:
                raw_source = entry["affine_source_mask"]
                packed = entry.get("_affine_source_bits")
                if packed is None:
                    packed = pack_source_bits(raw_source)
                    if packed is not None:
                        entry["_affine_source_bits"] = packed
                if packed is not None:
                    source_2d = packed
                    source_bitpacked = True
                    source_bit_shape = [int(raw_source.shape[0]), int(raw_source.shape[1])]
                else:
                    source_2d = raw_source
            else:
                source_2d = entry["gray_image"]
            arrays = inputs.prepare(piece_id, source_2d, entry["registration_mask"], depth)
            image_shape = entry.get("image_shape")
            shape_hw = [int(image_shape[1]), int(image_shape[0])] if precomputed and image_shape else None
            return dict(arrays=arrays, rows=[int(piece["y1"]), int(piece["y2"])],
                        registration_config=asdict(registration_config), affine_config=affine_config,
                        correction=correction, metadata=metadata,
                        source_precomputed=precomputed, source_bitpacked=source_bitpacked,
                        source_bit_shape=source_bit_shape, image_2d_shape=shape_hw)
        return self.submit_task(preparation_pool, inputs, make_payload, timings, metadata, is_current, log)

    def submit_task(self, preparation_pool, inputs, make_payload, timings, metadata, is_current,
                    log=None, *, close_inputs=False):
        submitted, output, completion = time.perf_counter(), Future(), Future()
        role = self.role
        timeline = getattr(timings, "timeline", None)
        origin = getattr(timings, "origin", None)
        dispatched_at = [None]

        def trace(event, at):
            if timeline is not None:
                timeline[role+"_"+event+"_ms"] = (at-origin)*1000

        trace("submitted", submitted)
        with self._lock:
            if self._closed:
                raise RuntimeError(role+" process service is closed")
            inputs.acquire()
            self._pending.add(completion)

        def finish(result=None, error=None):
            # A cancelled public Future must not free memory while the actual
            # process Future is still running. This runs only after it finishes.
            try:
                try:
                    inputs.release()
                except Exception as cleanup_error:
                    error = cleanup_error
                try:
                    if error is not None:
                        output.set_exception(error)
                    else:
                        output.set_result(result)
                except InvalidStateError:
                    pass  # Caller cancellation does not cancel the underlying lease.
            finally:
                completion.set_result(None)
                with self._lock:
                    self._pending.discard(completion)

        def received(future):
            try:
                packet = future.result()
                received_at = time.perf_counter()
                timings.update(packet["timings"])
                timings[role+"_queue_ms"] = (packet["started"]-submitted)*1000
                timings[role+"_result_transfer_ms"] = (received_at-packet["finished"])*1000
                timings[role+"_process_roundtrip_ms"] = (received_at-submitted)*1000
                timings[role+"_process_wait_ms"] = max(0., (packet["started"]-dispatched_at[0])*1000)
                trace("worker_started", packet["started"])
                trace("worker_finished", packet["finished"])
                trace("result_received", received_at)
                relay_started = time.perf_counter()
                if log is not None and packet["logs"]:
                    from algorithm.runtime.timing import flush_log_lines
                    flush_log_lines(log, packet["logs"])
                timings[role+"_log_relay_ms"] = (time.perf_counter()-relay_started)*1000
                if not packet["ok"]:
                    raise RuntimeError(packet["error"]+"\n"+packet["traceback"])
                result = packet["result"]
                result[role+"_worker"] = packet["worker"]
            except Exception as error:
                finish(error=error)
            else:
                finish(result=result)

        def prepare():
            prepare_started = time.perf_counter()
            timings[role+"_dispatch_queue_ms"] = (prepare_started-submitted)*1000
            trace("prepare_started", prepare_started)
            if not is_current():
                raise RuntimeError("board was released before process registration preparation")
            started = time.perf_counter()
            try:
                return make_payload()
            finally:
                timings[role+"_shared_memory_ms"] = (time.perf_counter()-started)*1000
                if close_inputs:
                    inputs.close()

        def prepared(future):
            try:
                payload = future.result()
                if not is_current():
                    raise RuntimeError("board was released before process registration dispatch")
                with self._lock:
                    if self._closed:
                        raise RuntimeError(role+" process service closed before dispatch")
                    dispatched_at[0] = time.perf_counter()
                    trace("dispatched", dispatched_at[0])
                    work = self._executor.submit(self.worker_module.run, payload)
                work.add_done_callback(received)
            except Exception as error:
                if close_inputs:
                    inputs.close()
                finish(error=error)

        try:
            preparation_pool.submit(prepare).add_done_callback(prepared)
        except Exception as error:
            if close_inputs:
                inputs.close()
            finish(error=error)
        return output

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            pending = list(self._pending)
        try:
            if self._executor is not None:
                self._executor.shutdown(wait=True, cancel_futures=True)
            if pending:
                wait(pending)
        finally:
            try:
                if self._restore_cpus is not None:
                    from algorithm.execution.cpu_partition import set_cpus
                    set_cpus(self._restore_cpus)
                    self._restore_cpus = None
            finally:
                for channel in self._queues:
                    channel.close()
                    channel.join_thread()
