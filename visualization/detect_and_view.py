"""Optional standalone detection client; leaves the Bridge and algorithms untouched."""
from __future__ import annotations

import argparse
import csv
import json
import math
import mmap
import os
import queue
import subprocess
import sys
import threading
import time
import uuid
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from PIL import Image

from generate_report import image_files, render_report

ROOT = Path(__file__).resolve().parents[1]


class ProtocolClient:
    def __init__(self, python: Path, server: Path, log_path: Path, *, env_overrides=None):
        python = Path(python)
        if python.name.casefold() == "pythonw.exe":
            # The UI can run without a console; the protocol worker still
            # needs Python's standard streams, redirected to our private pipes.
            python = python.with_name("python.exe")
        self.log = log_path.open("w", encoding="utf-8")
        env = {**os.environ, **(env_overrides or {}), "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1"}
        try:
            self.process = subprocess.Popen(
                [str(python), "-u", str(server)], cwd=str(server.parent),
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
                text=True, encoding="utf-8", bufsize=1, env=env,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except BaseException:
            self.log.close()
            raise
        self.pending: dict[str, queue.Queue[dict | BaseException]] = {}
        self.pending_lock = threading.Lock()
        self.write_lock = threading.Lock()
        self._closed = threading.Event()
        self._reader_done = threading.Event()
        self._close_lock = threading.Lock()
        self.timeline: list[dict] = []
        self.started_at = time.perf_counter()
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    def _read(self):
        try:
            for line in self.process.stdout:
                try:
                    response = json.loads(line)
                except json.JSONDecodeError:
                    self.log.write(line)
                    continue
                request_id = response.get("request_id") if isinstance(response, dict) else None
                if request_id:
                    with self.pending_lock:
                        waiter = self.pending.get(str(request_id))
                    if waiter is not None:
                        try:
                            waiter.put_nowait(response)
                        except queue.Full:
                            pass  # Shutdown may have already notified this waiter.
                        continue
        finally:
            self._reader_done.set()
            self._fail_pending("Detection process exited before replying")

    def _fail_pending(self, message):
        with self.pending_lock:
            waiters = list(self.pending.values())
        for waiter in waiters:
            try:
                waiter.put_nowait(RuntimeError(message))
            except queue.Full:
                pass

    def request(self, value: dict, timeout: float, *, on_sent=None) -> dict:
        request_id = uuid.uuid4().hex
        request = {**value, "request_id": request_id}
        waiter: queue.Queue[dict | BaseException] = queue.Queue(maxsize=1)
        with self.pending_lock:
            if self._closed.is_set() or self._reader_done.is_set() or self.process.poll() is not None:
                raise RuntimeError("Detection process is closed")
            self.pending[request_id] = waiter
        try:
            with self.write_lock:
                sent = time.perf_counter()
                self.process.stdin.write(json.dumps(request, ensure_ascii=True) + "\n")
                self.process.stdin.flush()
                if on_sent is not None:
                    on_sent(request_id, sent)
        except BaseException:
            with self.pending_lock:
                self.pending.pop(request_id, None)
            raise
        try:
            response = waiter.get(timeout=timeout)
        except queue.Empty as exc:
            self.process.kill()  # A late response must not become the next request's reply.
            raise TimeoutError(f"Request timed out after {timeout:g}s: {value.get('cmd')}") from exc
        finally:
            with self.pending_lock:
                self.pending.pop(request_id, None)
        if isinstance(response, BaseException):
            raise response
        received = time.perf_counter()
        if value.get("cmd") in {"detect", "detect_2d_piece", "detect_3d_piece"}:
            row = {
                "cmd": value.get("cmd"), "stage": value.get("stage"),
                "piece_id": value.get("piece_id"), "request_id": request_id,
                "sent_ms": round((sent - self.started_at) * 1000, 2),
                "received_ms": round((received - self.started_at) * 1000, 2),
                "duration_ms": round((received - sent) * 1000, 2),
                "ok": bool(response.get("ok")),
            }
            with self.pending_lock:
                self.timeline.append(row)
        return response

    def take_timings(self, request_ids):
        """Transfer timing rows to their report and release them from the live client."""
        ids = set(request_ids)
        with self.pending_lock:
            selected = [row for row in self.timeline if row["request_id"] in ids]
            self.timeline[:] = [row for row in self.timeline if row["request_id"] not in ids]
        return selected

    def close(self, *, force=False):
        with self._close_lock:
            if self._closed.is_set():
                return
            self._close_process(force)

    def _close_process(self, force):
        try:
            if self.process.poll() is None:
                if force:
                    self._closed.set()
                    self._fail_pending("Detection service is stopping")
                    self.process.kill()
                else:
                    try:
                        self.request({"cmd": "release"}, 3)
                        self.process.wait(timeout=2)
                    except (OSError, RuntimeError, TimeoutError, subprocess.TimeoutExpired):
                        if self.process.poll() is None:
                            self.process.kill()
            self.process.wait(timeout=5)
        finally:
            self._closed.set()
            self._fail_pending("Detection process is closed")
            if self.process.stdin:
                self.process.stdin.close()
            self.reader.join(timeout=2)
            if self.process.stdout:
                self.process.stdout.close()
            self.log.close()


def parse_threshold(value: str) -> float | dict[str, float]:
    """--threshold chip_short=0.4,chip_long=2.0; scalar retained for explicit global overrides."""
    def numeric(text: str) -> float:
        try:
            number = float(text)
        except ValueError as exc:
            raise argparse.ArgumentTypeError("threshold must contain numeric values") from exc
        if not math.isfinite(number) or number < 0:
            raise argparse.ArgumentTypeError("threshold must be finite and non-negative")
        return number
    if "=" not in value:
        return numeric(value)
    result = {}
    for item in value.split(","):
        if item.count("=") != 1:
            raise argparse.ArgumentTypeError("Use chip_short=0.4,chip_long=2.0")
        name, number = (part.strip() for part in item.split("=", 1))
        if not name or name in result:
            raise argparse.ArgumentTypeError("threshold model names must be non-empty and unique")
        result[name] = numeric(number)
    return result


def algorithm_request(score_mode: str | None, score_pool_kernel: int | None,
                      silver_calibration: Path | None = None, *, config_path: Path | None = None) -> dict:
    manifest_path = (config_path or ROOT / "config/config.json").resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    first_path = (manifest_path.parent / manifest["config_2d"]).resolve()
    second_path = (manifest_path.parent / manifest["config_3d"]).resolve()
    first = json.loads(first_path.read_text(encoding="utf-8-sig"))
    second = json.loads(second_path.read_text(encoding="utf-8-sig"))
    combined = {**first, **{k: v for k, v in second.items() if k != "model_path"}}
    if "config_inspection" in manifest:
        settings_path = (manifest_path.parent / manifest["config_inspection"]).resolve()
        combined["inspection"] = json.loads(settings_path.read_text(encoding="utf-8-sig"))
    chip_config = combined.get("chip_anomaly_2d", {}).get("parameters", {})
    if silver_calibration is not None:
        calibration_path = silver_calibration.resolve()
        if not calibration_path.is_file():
            raise FileNotFoundError(calibration_path)
        calibration = json.loads(calibration_path.read_text(encoding="utf-8-sig"))
        if calibration.get("mode") != "polygon" or len(calibration.get("template_points", [])) < 3:
            raise ValueError("银浆标定文件没有有效的多边形顶点；请先完成并应用可视化标定")
        combined["silver_overflow_2d"]["parameters"]["boundary"] = {
            "mode": "polygon", "calibration_path": str(calibration_path)
        }
    if score_mode is not None:
        chip_config["score_mode"] = score_mode
    if score_pool_kernel is not None:
        chip_config["score_pool_kernel"] = score_pool_kernel
    models = {name: str((first_path.parent / path).resolve()) for name, path in first["model_path"].items()}
    for path in models.values():
        if not Path(path).is_file():
            raise FileNotFoundError(path)
    return {"cmd": "init_algorithm", "stage": "board", "config_path": str(first_path),
            "config_3d_path": str(second_path), "config_text": json.dumps(combined, ensure_ascii=True),
            "model_path": models}


def threshold_request(threshold: float | dict[str, float] | None) -> dict:
    return {"threshold": threshold} if threshold is not None else {}


def mapped_file(stack: ExitStack, path: Path, kind: str, piece_id: int | None = None, *,
                pitch_settings=None, pitch_preprocessor=None) -> dict:
    if kind == "3d":
        import cv2
        import numpy as np
        depth = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if depth is None or depth.ndim != 2 or depth.dtype != np.uint16:
            raise ValueError(f"3D sample must be an original single-channel uint16 image: {path}")
        height, width = depth.shape
        correction = None
        if pitch_preprocessor is not None:
            raw, correction = pitch_preprocessor.encode(depth)
        elif pitch_settings is not None:
            from algorithm.vision3d.depth.depth_preprocessing import prepare_depth_for_detection
            depth, correction = prepare_depth_for_detection(depth, pitch_settings)
            raw = depth.astype("<u2", copy=False).tobytes(order="C")
        else:
            raw = depth.astype("<u2", copy=False).tobytes(order="C")
    else:
        raw = path.read_bytes()
    name = _map_bytes(stack, raw)
    if kind == "2d":
        return {"piece_id": piece_id, "shm_name": name, "image_size": len(raw), "image_format": "encoded"}
    descriptor = {"shm_name": name, "data_size": len(raw), "data_format": "uint16",
                  "image_width": width, "image_height": height}
    if correction is not None:
        descriptor['pitch_correction'] = correction
    return descriptor


def _map_bytes(stack, raw):
    if not raw:
        raise ValueError("Empty input image")
    name = "result_viewer_" + uuid.uuid4().hex
    mapping = mmap.mmap(-1, len(raw), tagname=name, access=mmap.ACCESS_WRITE)
    stack.callback(mapping.close)
    mapping.write(raw)
    return name


def mapped_depth_piece(stack, depth, piece_id, correction):
    height, width = depth.shape
    raw = depth.astype("<u2", copy=False).tobytes(order="C")
    return dict(piece_id=piece_id, shm_name=_map_bytes(stack, raw), data_format="uint16",
                data_size=len(raw), image_width=width, image_height=height, pitch_correction=correction)


def split_depth_sample(path, config, preprocessor, *, timings=None):
    """Prepare a sample scan on the calling side before sending per-piece requests."""
    import cv2
    import numpy as np
    from algorithm.runtime.config import feature_parameters
    from algorithm.vision3d.depth.segment import SegmentationConfig, segment_depth_image

    decode_started = time.perf_counter()
    raw_bytes = Path(path).read_bytes()
    if not raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("3D须为原始16位单通道深度PNG")
    pixels = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if pixels is None or pixels.ndim != 2 or pixels.dtype != np.uint16:
        raise ValueError("3D须为原始16位单通道深度PNG")
    decode_ms = (time.perf_counter() - decode_started) * 1000.0
    pitch_started = time.perf_counter()
    corrected, metadata = preprocessor.prepare(pixels)
    pitch_ms = (time.perf_counter() - pitch_started) * 1000.0
    pieces = segment_depth_image(corrected, SegmentationConfig.from_dict(
        feature_parameters(config, "segmentation_3d")))
    if timings is not None:
        timings["depth_png_decode_ms"] = round(decode_ms, 3)
        timings["pitch_correct_ms"] = round(pitch_ms, 3)
    return corrected, {piece["piece_id"]: piece for piece in pieces}, metadata


def summarize_2d_latency(timeline, *, expected_count=None, target_ms=1000.):
    """Observe real request RTTs; never change detection quality or discard work."""
    rows = [row for row in timeline if row.get('cmd') == 'detect_2d_piece'
            and type(row.get('duration_ms')) in (int, float)
            and math.isfinite(row['duration_ms']) and row['duration_ms'] >= 0]
    values = sorted(row['duration_ms'] for row in rows)
    complete = expected_count is None or len(rows) == expected_count
    successful = all(row.get('ok') is True for row in rows)
    return dict(target_ms=target_ms, request_count=len(rows), expected_count=expected_count,
        max_ms=max(values) if values else None,
        p95_ms=values[max(0, math.ceil(.95*len(values))-1)] if values else None,
        over_target_piece_ids=sorted({row['piece_id'] for row in rows
            if row['duration_ms'] > target_ms and type(row.get('piece_id')) is int}),
        complete=complete, all_requests_successful=successful,
        meets_target=bool(complete and successful and max(values) <= target_ms) if values else None,
        criterion='request_sent_to_response_received')


def save_timing_csv(envelope: dict, path: Path) -> None:
    """Flatten existing measurements only; do not infer or add overlapping stages."""
    rows = []
    def collect(phase, piece_id, timings):
        for stage, value in (timings or {}).items():
            if isinstance(value, (float, int)) and not isinstance(value, bool):
                rows.append(dict(board_id=envelope["board_id"], phase=phase,
                                 piece_id=piece_id, stage=stage, elapsed_ms=round(value, 3)))
    for reply in envelope.get("responses_2d", []):
        collect("2d", reply.get("piece_id"), reply.get("timings"))
    response = envelope.get("response", {})
    piece = response.get("results_piece")
    if envelope.get("pitch_timings"):
        collect("pitch_prepare", response.get("piece_id", ""), envelope.get("pitch_timings"))
    collect("2d" if response.get("results_2d") else "3d_piece" if piece else "board",
            response.get("piece_id", ""), response.get("timings"))
    for piece in ([piece] if piece else response.get("results_board", {}).get("pieces", [])):
        collect("joint_3d", piece.get("piece_id"), piece.get("timings"))
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=["board_id", "phase", "piece_id", "stage", "elapsed_ms"])
        writer.writeheader()
        writer.writerows(rows)


def detect_batch(client: ProtocolClient, args, paths: list[Path], depth: Path,
                 envelope: dict, *, config, pitch_preprocessor) -> None:
    """Prepare one sample scan locally and send only per-piece requests."""
    board_id = envelope["board_id"]
    timeline_index = len(client.timeline)
    started = None
    prepared_at = time.perf_counter()

    prepare_timings = {}
    try:
        corrected, geometry, correction = split_depth_sample(
            depth, config, pitch_preprocessor, timings=prepare_timings,
        )
        elapsed_prepare = (time.perf_counter() - prepared_at) * 1000

        def inspect_one(item):
            piece_id, path = item
            with ExitStack() as stack:
                image = mapped_file(stack, path, "2d", piece_id)
                two_d = client.request({"cmd": "detect_2d_piece", "board_id": board_id,
                                        **threshold_request(args.threshold), **image}, args.timeout)
            if not two_d.get("ok"):
                return two_d, None

            piece = geometry[piece_id]
            start, end = piece["y1"], piece["y2"]
            pixels = corrected[start:end, :]
            with ExitStack() as stack:
                descriptor = mapped_depth_piece(stack, pixels, piece_id, correction)
                three_d = client.request(dict(cmd="detect_3d_piece", board_id=board_id, **descriptor), args.timeout)
            return two_d, three_d

        started = time.perf_counter()
        items = list(enumerate(paths, 1))
        if args.parallel:
            with ThreadPoolExecutor(max_workers=min(len(items), 13)) as pool:
                replies = list(pool.map(inspect_one, items))
        else:
            replies = [inspect_one(item) for item in items]
        envelope["responses_2d"] = [two_d for two_d, _ in replies]
        envelope["responses_3d"] = [three_d for _, three_d in replies if three_d is not None]
        errors = [reply for pair in replies for reply in pair if reply is not None and not reply.get("ok")]
        display_pieces = []
        for piece_id, (_, reply) in enumerate(replies, 1):
            if reply and reply.get("ok") and reply.get("results_piece"):
                piece = geometry[piece_id]
                # Preview slices use the source-scan rows; measured points stay piece-local.
                display_pieces.append({**reply["results_piece"], "depth_start_row": piece["y1"],
                                       "depth_end_row": piece["y2"]})
        registration_ok = all(piece.get("registration", {}).get("is_valid") or
                              piece.get("skip_3d_reason") == "no_3d_checks" for piece in display_pieces)
        envelope["response"] = dict(ok=not errors, board_id=board_id, cmd="validate_pieces",
            results_board=dict(pieces=display_pieces, pitch_correction=correction, registration_ok=registration_ok,
                               is_ok=not errors and all(piece.get("is_ok") is True for piece in display_pieces)))
        if errors:
            envelope["response"]["error"] = errors[0].get("message") or errors[0].get("error")
    except (KeyError, OSError, ValueError, RuntimeError, TimeoutError) as exc:
        envelope["response"] = {"ok": False, "board_id": board_id, "error": str(exc)}
        print(f"Detection did not complete: {exc}", file=sys.stderr)
    finally:
        elapsed = (time.perf_counter() - started) * 1000 if started is not None else 0.
        envelope["timeline"] = [dict(item) for item in client.timeline[timeline_index:]
                                if item["cmd"] in {"detect_2d_piece", "detect_3d_piece"}]
        entries = envelope["timeline"]
        envelope["benchmark"] = {
            "batch_wall_ms": elapsed,
            "input_prepare_ms": elapsed_prepare if started is not None else 0.,
            **prepare_timings,
            "request_window_ms": (max(item["received_ms"] for item in entries)
                                  - min(item["sent_ms"] for item in entries)) if entries else None,
            "two_d_latency": summarize_2d_latency(entries, expected_count=len(paths)),
        }
        try:
            client.request({"cmd": "release_board", "board_id": board_id}, args.timeout)
        except (OSError, RuntimeError, TimeoutError) as exc:
            envelope.setdefault("warnings", []).append(f"板缓存释放失败：{exc}")

def main() -> int:
    parser = argparse.ArgumentParser(description="Run the existing Bridge Python service independently, save JSON, and generate an offline report.")
    parser.add_argument("--images-2d", type=Path, default=ROOT / "demodatasets/2D")
    parser.add_argument("--depth", type=Path)
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--board-id", default="")
    parser.add_argument("--mode", choices=("stream",), default="stream")
    parser.add_argument("--parallel", action="store_true",
                        help="inspect different pieces concurrently")
    parser.add_argument("--repeat", type=int, default=1,
                        help="Run N batches using the same images and ONE initialized service; N=2 compares first/reused inference")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--timeout", type=float, default=600, help="Per-request timeout in seconds")
    parser.add_argument("--score-mode", choices=("pool+top",), default=None)
    parser.add_argument("--score-pool-kernel", type=int, default=None)
    parser.add_argument("--silver-calibration", type=Path,
                        help="Use this calibrated silver boundary JSON for this run without modifying production config")
    parser.add_argument("--threshold", type=parse_threshold, default=None,
                        help="Per-model overrides, e.g. chip_short=0.4,chip_long=2.0; a single number explicitly overrides both")
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    if os.name != "nt":
        parser.error("The existing algorithm transport uses Windows named shared memory.")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    try:
        paths = image_files(args.images_2d.resolve())
        if len(paths) != 10:
            raise ValueError(f"Expected 10 2D images, found {len(paths)}")
        if args.depth:
            depth = args.depth.resolve()
        else:
            candidates = image_files(ROOT / "demodatasets/3D")
            if len(candidates) != 1:
                raise ValueError("Use --depth to select exactly one integer depth PNG")
            depth = candidates[0]
        if not depth.is_file():
            raise FileNotFoundError(depth)
        if args.score_pool_kernel is not None and (args.score_pool_kernel < 1 or args.score_pool_kernel % 2 == 0):
            raise ValueError("--score-pool-kernel must be a positive odd integer")
        if args.silver_calibration is not None and not args.silver_calibration.is_file():
            raise FileNotFoundError(args.silver_calibration)
        if isinstance(args.threshold, dict):
            allowed = {"chip_short", "chip_long"}
            unknown = set(args.threshold) - allowed
            if unknown:
                raise ValueError(f"Unknown threshold model names: {', '.join(sorted(unknown))}")
        init_req = algorithm_request(args.score_mode, args.score_pool_kernel,
                                     args.silver_calibration)
        sys.path.insert(0, str(ROOT / 'python'))
        from algorithm.vision3d.depth.depth_preprocessing import preprocessing_parameters, DepthPreprocessor
        client_config = json.loads(init_req['config_text'])
        pitch_settings = preprocessing_parameters(client_config)
        client_config.pop('smartray_pitch_3d', None)
        init_req['config_text'] = json.dumps(client_config, ensure_ascii=True)
        board_id = args.board_id or "board-" + datetime.now().strftime("%Y%m%d-%H%M%S")
        folder = args.output_dir or Path(__file__).parent / "output" / (datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6])
        folder = folder.resolve()
        folder.mkdir(parents=True, exist_ok=False)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Input validation failed: {exc}", file=sys.stderr)
        return 1

    envelope = {"viewer_version": 1, "mode": args.mode, "board_id": board_id,
                "images_2d": [{"piece_id": i + 1, "path": str(p)} for i, p in enumerate(paths)],
                "image_3d": str(depth), "responses_2d": [], "response": {}}
    client = None
    depth_preprocessor = None
    startup = {"process_pid": None, "initialization_count": 0,
               "profiling": {"log_enabled": os.environ.get("BRIDGE_TIMING_LOG", "1").lower() in {"1", "true", "yes", "on"},
                             "cuda_sync_debug": os.environ.get("BRIDGE_TIMING_CUDA_SYNC", "0").lower() in {"1", "true", "yes", "on"}}}
    batches = []
    summary = {"requested_batches": args.repeat, "same_images": True,
               "startup": startup, "batches": []}
    startup_started = time.perf_counter()
    try:
        client = ProtocolClient(args.python.resolve(), ROOT / "python/transport/bridge_server.py", folder / "python.log")
        startup["process_pid"] = client.process.pid
        phase_start = time.perf_counter()
        response = client.request({"cmd": "init"}, args.timeout)
        startup["protocol_response"] = response
        startup["protocol_init_wall_ms"] = (time.perf_counter() - phase_start) * 1000
        if not response.get("ok"):
            envelope["response"] = response
            raise RuntimeError(response.get("error") or "Protocol init failed")
        print("Loading existing models (CUDA required)...", flush=True)
        phase_start = time.perf_counter()
        startup["initialization_count"] += 1
        response = client.request(init_req, args.timeout)
        startup["algorithm_response"] = response
        startup["algorithm_init_wall_ms"] = (time.perf_counter() - phase_start) * 1000
        startup["startup_wall_ms"] = (time.perf_counter() - startup_started) * 1000
        envelope["response"] = response
        if args.silver_calibration is not None:
            envelope["calibration"] = {
                "silver_boundary": str(args.silver_calibration.resolve()),
                "method": "sift_ransac",
            }
        if not response.get("ok"):
            raise RuntimeError(response.get("error") or "Algorithm initialization failed")
        print(f"Service PID={client.process.pid}; initialized once in "
              f"{startup['startup_wall_ms'] / 1000:.3f}s. Running {args.repeat} batch(es).", flush=True)
        (folder / "startup.json").write_text(json.dumps(startup, ensure_ascii=False, indent=2), encoding="utf-8")
        depth_preprocessor = DepthPreprocessor(pitch_settings)
        for index in range(1, args.repeat + 1):
            current_id = board_id if args.repeat == 1 else f"{board_id}-run-{index:02d}"
            batch_folder = folder if args.repeat == 1 else folder / f"batch-{index:02d}"
            if args.repeat > 1:
                batch_folder.mkdir(exist_ok=False)
            envelope = {"viewer_version": 1, "mode": args.mode, "board_id": current_id,
                        "images_2d": [{"piece_id": i + 1, "path": str(p)} for i, p in enumerate(paths)],
                        "image_3d": str(depth), "responses_2d": [], "response": {}}
            if args.silver_calibration is not None:
                envelope["calibration"] = {"silver_boundary": str(args.silver_calibration.resolve()),
                                           "method": "sift_ransac"}
            print(f"\nBatch {index}/{args.repeat}: {current_id} | "
                  f"{'first inference' if index == 1 else 'reuse loaded models, NO initialization'}", flush=True)
            detect_batch(client, args, paths, depth, envelope, config=client_config,
                         pitch_preprocessor=depth_preprocessor)
            benchmark = envelope["benchmark"]
            benchmark.update(batch_index=index, process_pid=client.process.pid,
                             model_reused=index > 1,
                             startup_charged_ms=startup["startup_wall_ms"] if index == 1 else 0.0)
            benchmark["total_with_startup_ms"] = benchmark["batch_wall_ms"] + benchmark["startup_charged_ms"]
            if args.repeat > 1:
                envelope["title"] = f"连续检测第 {index}/{args.repeat} 批 · {'首次推理' if index == 1 else '复用模型推理'}"
                envelope["warnings"] = [
                    f"同一服务 PID={client.process.pid}；模型初始化仅一次。本批检测（不含3D提交前预处理）"
                    f" {benchmark['batch_wall_ms'] / 1000:.3f} 秒；"
                    f"本批计入初始化 {benchmark['startup_charged_ms'] / 1000:.3f} 秒；"
                    f"合计 {benchmark['total_with_startup_ms'] / 1000:.3f} 秒。"
                    "顶部算法整板耗时不含服务初始化或报告生成。"]
            summary["batches"].append({**benchmark, "board_id": current_id,
                "request_ok": bool(envelope["response"].get("ok")),
                "product_is_ok": envelope["response"].get("results_board", {}).get("is_ok"),
                "result_path": str(batch_folder / "result.json"),
                "report_path": str(batch_folder / "report.html")})
            batches.append((batch_folder, envelope))
            (batch_folder / "result.json").write_text(json.dumps(envelope, ensure_ascii=False, indent=2), encoding="utf-8")
            save_timing_csv(envelope, batch_folder / "timings.csv")
            print(f"Batch {index}: detection incl. input preparation={benchmark['batch_wall_ms'] / 1000:.3f}s; "
                  f"incl. charged startup={benchmark['total_with_startup_ms'] / 1000:.3f}s", flush=True)
            if not envelope["response"].get("ok"):
                print("Stopping remaining batches after a request failure; saved partial results.", file=sys.stderr)
                break
    except (OSError, ValueError, RuntimeError, TimeoutError) as exc:
        print(f"Detection did not complete: {exc}", file=sys.stderr)
        summary["error"] = str(exc)
        if envelope["response"].get("ok") or not envelope["response"]:
            envelope["response"] = {"ok": False, "board_id": board_id, "error": str(exc)}
    finally:
        if depth_preprocessor is not None:
            try:
                depth_preprocessor.close()
            except RuntimeError as exc:
                summary['cleanup_error'] = str(exc)
        if client is not None:
            try:
                client.close()  # Release models only AFTER all requested batches.
            except (OSError, RuntimeError, TimeoutError, subprocess.TimeoutExpired) as exc:
                summary["cleanup_error"] = str(exc)
                print(f"Service cleanup failed: {exc}", file=sys.stderr)
    if not batches:
        batches.append((folder, envelope))
        (folder / "result.json").write_text(json.dumps(envelope, ensure_ascii=False, indent=2), encoding="utf-8")
        save_timing_csv(envelope, folder / "timings.csv")
    (folder / "startup.json").write_text(json.dumps(startup, ensure_ascii=False, indent=2), encoding="utf-8")
    summary["completed_batches"] = len(summary["batches"])
    summary["success"] = (len(summary["batches"]) == args.repeat
                          and all(item["request_ok"] for item in summary["batches"])
                          and "error" not in summary
                          and "cleanup_error" not in summary)
    (folder / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nTiming summary: {folder / 'summary.json'}\nService log: {folder / 'python.log'}", flush=True)
    reports_ok = True
    # Generate previews after inference, so report CPU/IO never pollutes the next batch.
    for batch_folder, envelope in batches:
        try:
            report = render_report(envelope, batch_folder / "report.html", base_dir=batch_folder)
            print(f"Report: {report}", flush=True)
            if args.open:
                webbrowser.open(report.as_uri())
        except (OSError, ValueError, TypeError, KeyError) as exc:
            reports_ok = False
            print(f"Saved JSON, but report generation failed: {exc}", file=sys.stderr)
    return 0 if summary["success"] and reports_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
