"""Thread-local wall-clock profiling; diagnostic logs never use protocol stdout."""
from contextlib import contextmanager
from contextvars import ContextVar
import json
import os
import threading
import time

_context = ContextVar("bridge_timing", default=None)
_log_lock = threading.RLock()
_METADATA_KEYS = ("phase", "board_id", "piece_id", "request_id", "log")


class PipelineTimings(dict):
    """Duration fields plus parent-only trace context, never sent to workers."""
    def __init__(self, values, *, origin, timeline):
        super().__init__(values)
        self.origin = origin
        self.timeline = timeline


def _enabled(name, default="0"):
    return os.environ.get(name, default).strip().lower() in {"1", "true", "yes", "on"}


def cuda_sync_enabled():
    """Additional EfficientAD barriers are opt-in, because they affect scheduling."""
    return _enabled("BRIDGE_TIMING_CUDA_SYNC") and _context.get() is not None


def flush_log_lines(log, lines):
    """Emit buffered timing lines atomically without interleaving across threads."""
    if log is None or not lines:
        return
    batch = getattr(getattr(log, "__self__", None), "_log_lines", None)
    with _log_lock:
        if batch is not None:
            try:
                batch(lines)
            except Exception:
                pass
        else:
            for line in lines:
                try:
                    log(line)
                except Exception:
                    # A diagnostic sink must not change an inspection outcome.
                    pass


@contextmanager
def timing_context(timings, *, phase, board_id=None, piece_id=None, request_id=None, log=None):
    log_enabled = log is not None and _enabled("BRIDGE_TIMING_LOG", "1")
    buffer = [] if log_enabled else None
    token = _context.set(dict(
        timings=timings, phase=phase, board_id=board_id,
        piece_id=piece_id, request_id=request_id, log=log,
        log_enabled=log_enabled, buffer=buffer,
        pid=os.getpid() if log_enabled else 0,
        thread=threading.current_thread().name if log_enabled else "",
    ))
    try:
        yield
    finally:
        _context.reset(token)
        if buffer:
            flush_log_lines(log, buffer)


def current_timings():
    context = _context.get()
    return context["timings"] if context is not None else {}


def timing_metadata():
    """Copy request metadata for children, excluding the mutable timing totals."""
    context = _context.get()
    return {key: context[key] for key in _METADATA_KEYS} if context else None


def note(event, **values):
    context = _context.get()
    if context is None or not context["log_enabled"]:
        return
    record = {
        "phase": context["phase"],
        "board_id": context["board_id"],
        "piece_id": context["piece_id"],
        "request_id": context["request_id"],
        "event": event,
        "pid": context["pid"],
        "thread": context["thread"],
        "clock_ms": round(time.perf_counter() * 1000, 3),
        **values,
    }
    try:
        context["buffer"].append("[TIMING] " + json.dumps(record, ensure_ascii=True, allow_nan=False))
    except Exception:
        # A diagnostic sink must not change an inspection outcome.
        pass


def record_duration(stage, elapsed_ms):
    context = _context.get()
    if context is not None:
        context["timings"][stage] = context["timings"].get(stage, 0.0) + elapsed_ms
        note("duration", stage=stage, elapsed_ms=round(elapsed_ms, 3))


@contextmanager
def measure(stage):
    if _context.get() is None:
        yield
        return
    note("begin", stage=stage)
    started = time.perf_counter()
    error = None
    try:
        yield
    except BaseException as exc:
        error = type(exc).__name__
        raise
    finally:
        elapsed = (time.perf_counter() - started) * 1000
        context = _context.get()
        context["timings"][stage] = context["timings"].get(stage, 0.0) + elapsed
        note("end", stage=stage, elapsed_ms=round(elapsed, 3), error=error)


def timed_call(stage, function, *args, **kwargs):
    with measure(stage):
        return function(*args, **kwargs)
