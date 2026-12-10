"""Caller-side preparation of one depth board, with independent futures for its pieces."""
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
import threading
import time
from typing import Callable

import cv2
import numpy as np

from algorithm.vision3d.depth.depth_preprocessing import DepthPreprocessor
from algorithm.vision3d.depth.segment import SegmentationConfig, segment_depth_image


@dataclass(frozen=True)
class PreparedPiece:
    pixels: np.ndarray
    correction: dict
    ready_at: float
    profile: tuple
    depth_decode_ms: float = 0.0
    pitch_piece_ms: float = 0.0
    pitch_board_elapsed_ms: float = 0.0


@dataclass
class PitchTrigger:
    board_id: str
    piece_id: int
    image_path: str
    depth_key: tuple
    depth: Future | None
    ready: Callable[[float], None]
    dispatch: Callable[[PreparedPiece], None]
    fail: Callable[[str], None]
    timer: threading.Timer
    two_d_sent: bool = False


@dataclass
class _Board:
    key: tuple
    pieces: dict
    cancelled: threading.Event
    touched: float


class PitchPreparations:
    def __init__(self):
        self._boards = {}
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(2, thread_name_prefix="pitch-board")
        self._processor_key = None
        self._processor = None
        self._closed = False

    @staticmethod
    def profile(segmentation, settings):
        return segmentation, json.dumps(settings, sort_keys=True)

    def key(self, path, segmentation, settings):
        path = Path(path)
        stat = path.stat()
        return path, stat.st_size, stat.st_mtime_ns, *self.profile(segmentation, settings)

    def start(self, board_id, key, segmentation, settings):
        now = time.monotonic()
        with self._lock:
            if self._closed:
                raise RuntimeError("验证台正在停止")
            self._expire_locked(now)
            scan = self._boards.get(board_id)
            if scan is not None and scan.key == key and any(not future.done() for future in scan.pieces.values()):
                scan.touched = now
                return scan.pieces, True
            if scan is None and len(self._boards) >= 4:
                idle = [(item.touched, board) for board, item in self._boards.items()
                        if all(future.done() for future in item.pieces.values())]
                if not idle:
                    raise RuntimeError("已有四块板正在准备深度")
                self._boards.pop(min(idle)[1])
            if scan is not None:
                scan.cancelled.set()
            scan = _Board(key, {pid: Future() for pid in range(1, segmentation.expected_piece_count + 1)},
                          threading.Event(), now)
            self._boards[board_id] = scan
            self._pool.submit(self._prepare, scan, key[0], segmentation, settings)
            return scan.pieces, False

    def piece(self, board_id, key, piece_id):
        with self._lock:
            scan = self._boards.get(board_id)
            if scan is None or scan.key != key:
                return None
            now = time.monotonic()
            if now - scan.touched > 90 and all(future.done() for future in scan.pieces.values()):
                self._boards.pop(board_id)
                return None
            scan.touched = now
            return scan.pieces[piece_id]

    def expire_pending(self):
        with self._lock:
            self._expire_locked(time.monotonic())

    def _expire_locked(self, now):
        expired = [board for board, scan in self._boards.items()
                   if now - scan.touched > 90 and all(future.done() for future in scan.pieces.values())]
        for board in expired:
            self._boards.pop(board)

    @staticmethod
    def _close_processor(processor):
        if processor is None:
            return
        if hasattr(processor, "close"):
            processor.close()
        elif hasattr(processor, "__exit__"):
            processor.__exit__(None, None, None)

    def _get_processor(self, settings):
        key = (DepthPreprocessor, json.dumps(settings, sort_keys=True))
        with self._lock:
            if self._closed:
                raise RuntimeError("验证台正在停止")
            if self._processor is not None and self._processor_key == key:
                return self._processor
            old = self._processor
            self._processor = DepthPreprocessor(settings)
            self._processor_key = key
        self._close_processor(old)
        return self._processor

    def _prepare(self, scan, path, segmentation, settings):
        try:
            decode_started = time.perf_counter()
            raw_bytes = Path(path).read_bytes()
            if not raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
                raise ValueError("3D须为原始16位单通道深度PNG")
            raw = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            if raw is None or raw.ndim != 2 or raw.dtype != np.uint16:
                raise ValueError("3D须为原始16位单通道深度PNG")
            depth_decode_ms = (time.perf_counter() - decode_started) * 1000.0
            pitch_board_started = time.perf_counter()
            pieces = segment_depth_image(raw, segmentation)
            processor = self._get_processor(settings)
            for piece in pieces:
                if scan.cancelled.is_set():
                    raise RuntimeError("整板深度准备已停止")
                # Match the DLL's full-width, piece-local projection.
                piece_started = time.perf_counter()
                source = raw[piece["y1"]:piece["y2"], :]
                pixels, correction = processor.prepare(source)
                if pixels is source:
                    pixels = pixels.copy()
                now_perf = time.perf_counter()
                pitch_piece_ms = (now_perf - piece_started) * 1000.0
                pitch_board_elapsed_ms = (now_perf - pitch_board_started) * 1000.0
                scan.pieces[piece["piece_id"]].set_result(
                    PreparedPiece(
                        pixels, correction, time.time(), scan.key[-2:],
                        depth_decode_ms=depth_decode_ms,
                        pitch_piece_ms=pitch_piece_ms,
                        pitch_board_elapsed_ms=pitch_board_elapsed_ms,
                    ))
        except Exception as error:
            for future in scan.pieces.values():
                if not future.done():
                    future.set_exception(error)

    def release(self, board_id):
        with self._lock:
            scan = self._boards.pop(board_id, None)
            if scan is not None:
                scan.cancelled.set()

    def reset(self):
        with self._lock:
            self._cancel_boards()

    def _cancel_boards(self):
        for scan in self._boards.values():
            scan.cancelled.set()
        self._boards.clear()

    def close(self):
        with self._lock:
            self._closed = True
            self._cancel_boards()
            processor, self._processor = self._processor, None
            self._processor_key = None
        self._pool.shutdown(wait=True)
        self._close_processor(processor)
