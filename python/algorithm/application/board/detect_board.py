"""Circle-relative 2D and joint 3D inspection of individual pieces."""
from __future__ import annotations

import io
import queue
import sys
import threading
import time
from contextlib import contextmanager, nullcontext, redirect_stdout
from pathlib import Path
from typing import Any, Dict, Sequence

import cv2
import numpy as np
import torch

from algorithm.runtime.cuda_cleanup import release_cuda_resources
from algorithm.runtime.config import (
    DEFAULT_ALGORITHM_PARAMETERS,
    feature_parameters,
    inspection_parameters,
    load_runtime_config,
    parse_config_text,
)
from algorithm.vision3d.measurement.height_measurement import (
    HeightConfig,
    dilate_mask,
    erode_wire_mask_in_place,
    erode_measurement_mask_crop,
    fit_chip_plane,
    fit_local_platform_plane,
    fit_platform_plane,
    height_points_to_board,
    map_platform_rois,
    measure_mask_height,
    split_thin_mask,
)
from algorithm.vision3d.alignment.registration import (
    RegistrationConfig,
    align_crop_mask_to_depth,
    platform_mask_2d,
    platform_mask_3d,
    prepare_affine_source_mask,
    refine_affine_registration,
    register_arrays,
    register_platform_masks,
)
from algorithm.vision2d import (
    chip_alignment as _chip_alignment,
    chip_anomaly as _chip_anomaly,
    circle_roi as _circle_roi,
    defect_geometry as _geometry,
    instance_geometry as _instance_geometry,
    silver_inspection as _silver_inspection,
    wire_roi_presence as _wire_roi_presence,
)
from transport.depth_input import depth_coordinate_space
from transport.shared_memory import read_shared_memory, SharedImage
from algorithm.runtime.timing import timed_call, measure, note, record_duration, current_timings
from algorithm.execution.instance_tasks import InstanceTasks
from algorithm.vision3d.measurement.joint_geometry import JointGeometry
from algorithm.application.board.board_results import join_piece_diagnostics
from algorithm.application.defect_checks import silver_check, wire_bending_result
from algorithm.vision2d.segmentation_instances import (
    build_instances_from_crops,
    extract_instances,
    transfer_instance_crops,
)
from algorithm.vision2d.wire_preparation import remember_wire_cleaning
from algorithm.runtime.defect_plan import (
    CHECKS_2D, defect_orders, evaluate_in_order, failed_check, require_configured_checks, unrun_checks,
)


class DetectBoard(JointGeometry):
    def __init__(self, log):
        self.log = log
        self._joint_ops = sys.modules[__name__]
        self.model = None
        self.model_path = None
        self.model_paths: Dict[str, str] = {}
        self.gpu_worker_count = 1
        self._gpu_worker_resources = []
        self._gpu_worker_slots = queue.Queue()
        self.config_path: str | None = None
        self._stage_2d_dir: Path | None = None
        self.config: Dict[str, Any] = {}
        self.expected_piece_count = 10
        self.crop_roi = (1700, 0, 3900, 2700)
        self.min_component_area = 100
        # Store per-instance masks cropped to their _mask_bbox by default; set
        # common_2d.parameters.mask.compact_instance_masks=false to fall back to full crop masks.
        self.compact_instance_masks = True
        self.wire_rois = [(280, 350, 1120, 520), (380, 1400, 1230, 2460)]
        self.rectangle_ratio_threshold = 0.75
        self.yolo_parameters = dict(DEFAULT_ALGORITHM_PARAMETERS)
        self.registration_config = RegistrationConfig()
        self.height_config = HeightConfig()
        self.dynamic_affine_config: Dict[str, Any] = {}
        # The streaming 2D path uses the same circle-relative crop as the
        # standalone 2D detector.  ``crop_roi`` remains the explicit fallback
        # for callers that do not provide the circle configuration.
        self.circle_crop_config: Dict[str, Any] | None = None
        self.silver_config: Dict[str, Any] = {}
        self.chip_alignment_config: Dict[str, Any] = {}
        self.chip_anomaly_config: Dict[str, Any] = {"configured": False}
        self.chip_anomaly_inspector = None
        self.defect_order = self.height_order = None
        self.skip_3d_on_2d_ng = False
        # Streaming mode stores only decoded/preprocessed 2D data and YOLO
        # masks.  The source shared-memory block is read synchronously and is
        # never retained by Python.
        self._piece_cache: Dict[str, Dict[int, Dict[str, Any]]] = {}
        self._piece_cache_lock = threading.RLock()
        self._inference_lock = threading.RLock()
        self._instance_tasks = InstanceTasks()

    def handle_init(self, req: Dict[str, Any]) -> Dict[str, Any]:
        start = time.perf_counter()
        if (self.model is not None or self.chip_anomaly_inspector is not None
                or self._instance_tasks.workers > 1):
            self.release()
        self.config_path = str(req.get("config_path") or "") or None
        raw_model_paths = req.get("model_path")
        model_paths = raw_model_paths if isinstance(raw_model_paths, dict) else {}
        self.model_paths = {str(name): str(path) for name, path in model_paths.items()}
        self.model_path = str(model_paths.get("YOLO") or "") or None
        try:
            timed_call("init_config_ms", self._load_config, str(req.get("config_text") or ""),
                       config_3d_path=str(req.get("config_3d_path") or "") or None)
            if not self.model_path:
                raise ValueError("model_path.YOLO is empty")
            timed_call("init_cuda_check_ms", self._validate_gpu_requirement)
            load_start = time.perf_counter()
            with measure("init_yolo_load_ms"):
                with redirect_stdout(io.StringIO()):
                    from ultralytics import YOLO
                    self.model = YOLO(self.model_path)
            model_load_ms = self.elapsed_ms(load_start)
            self.chip_anomaly_inspector = _chip_anomaly.ChipAnomalyInspector(
                self.chip_anomaly_config,
                self.model_paths,
            )
            anomaly_load_timings = timed_call("init_efficientad_load_ms", self.chip_anomaly_inspector.load)
            gpu_worker_load_timings = timed_call(
                "init_gpu_worker_replicas_ms", self._load_gpu_worker_replicas
            )
            gpu_warmup_timings = timed_call(
                "init_gpu_warmup_ms", self._warmup_gpu_worker_resources
            )
        except Exception as exc:
            self.release()
            return {
                "ok": False,
                "cmd": "init_algorithm",
                "stage": "board",
                "error": str(exc),
                "timings": {"total_init_ms": self.elapsed_ms(start)},
                "model_load_timings": {},
            }
        return {
            "ok": True,
            "cmd": "init_algorithm",
            "stage": "board",
            "message": "unified board detector ready",
            "timings": {"total_init_ms": self.elapsed_ms(start)},
            "model_load_timings": {
                "YOLO": model_load_ms,
                **anomaly_load_timings,
                **gpu_worker_load_timings,
                **gpu_warmup_timings,
            },
        }

    def configure_gpu_worker_count(self, count: int) -> None:
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError("gpu_workers must be a positive integer")
        self.gpu_worker_count = count

    def _gpu_worker_resource(self, model, inspector, lock) -> Dict[str, Any]:
        stream = None
        # YOLO chooses its prediction device lazily, so its model can still be
        # on CPU here. Prefer the configured inference device, then either
        # loaded model's device (EfficientAD may run on GPU independently).
        device = None
        candidates = (
            self.yolo_parameters.get("device"),
            getattr(model, "device", None),
            getattr(inspector, "device", None),
        )
        for candidate in candidates:
            if isinstance(candidate, torch.device):
                candidate_device = candidate
            elif candidate is not None and str(candidate).strip().lower() not in {"", "auto"}:
                device_text = str(candidate).strip().lower().split(",", 1)[0].strip()
                if device_text.isdecimal():
                    device_text = f"cuda:{device_text}"
                try:
                    candidate_device = torch.device(device_text)
                except (RuntimeError, ValueError):
                    continue
            else:
                continue
            if candidate_device.type == "cuda":
                device = candidate_device
                break
        if (
            device is None
            and self.gpu_worker_count > 1
            and torch.cuda.is_available()
        ):
            device = torch.device("cuda", torch.cuda.current_device())
        if self.gpu_worker_count > 1 and isinstance(device, torch.device) and device.type == "cuda":
            stream = torch.cuda.Stream(device=device)
            # Inspector weights were loaded on the initializing thread's stream.
            stream.wait_stream(torch.cuda.current_stream(device))
        return {"model": model, "inspector": inspector, "lock": lock, "stream": stream}

    def _load_gpu_worker_replicas(self) -> Dict[str, float]:
        if self.model is None or self.chip_anomaly_inspector is None:
            raise RuntimeError("load the primary GPU models before creating worker replicas")
        from ultralytics import YOLO

        resources = [self._gpu_worker_resource(
            self.model, self.chip_anomaly_inspector, self._inference_lock
        )]
        timings: Dict[str, float] = {}
        try:
            for worker_index in range(2, self.gpu_worker_count + 1):
                started = time.perf_counter()
                with redirect_stdout(io.StringIO()):
                    model = YOLO(self.model_path)
                timings[f"YOLO_worker_{worker_index}"] = self.elapsed_ms(started)

                inspector = _chip_anomaly.ChipAnomalyInspector(
                    self.chip_anomaly_config, self.model_paths
                )
                try:
                    loaded = timed_call(
                        f"init_efficientad_worker_{worker_index}_ms", inspector.load
                    )
                except Exception:
                    inspector.release()
                    raise
                timings.update({f"{name}_worker_{worker_index}": value
                                for name, value in loaded.items()})
                try:
                    resource = self._gpu_worker_resource(
                        model, inspector, threading.RLock()
                    )
                except Exception:
                    inspector.release()
                    raise
                resources.append(resource)
        except Exception:
            for resource in resources[1:]:
                resource["inspector"].release()
            raise

        slots = queue.Queue()
        for resource in resources:
            slots.put(resource)
        self._gpu_worker_resources = resources
        self._gpu_worker_slots = slots
        return timings

    def _warmup_crop_shape(self) -> tuple[int, int]:
        if self.circle_crop_config is not None:
            offsets = self.circle_crop_config["detection_roi_offsets"]
            radius = float(self.circle_crop_config["circle_radius"])
            width = max(32, int(round((offsets[2] - offsets[0]) * radius)))
            height = max(32, int(round((offsets[3] - offsets[1]) * radius)))
            return height, width
        x1, y1, x2, y2 = self.crop_roi
        return max(32, int(y2 - y1)), max(32, int(x2 - x1))

    def _warmup_gpu_worker_resources(self) -> Dict[str, float]:
        if not self._gpu_worker_resources:
            return {}
        crop_h, crop_w = self._warmup_crop_shape()
        dummy_crop = np.zeros((crop_h, crop_w, 3), dtype=np.uint8)
        timings: Dict[str, float] = {}
        for index, resource in enumerate(self._gpu_worker_resources, 1):
            model = resource["model"]
            inspector = resource["inspector"]
            lock = resource["lock"]
            stream = resource.get("stream")
            suffix = "" if index == 1 else f"_worker_{index}"
            with lock, (torch.cuda.stream(stream) if stream is not None else nullcontext()):
                if callable(getattr(model, "predict", None)):
                    started = time.perf_counter()
                    with redirect_stdout(io.StringIO()):
                        self._predict_batch([dummy_crop], model, lock)
                    self._synchronize_model(model, stream)
                    timings[f"YOLO_warmup{suffix}"] = self.elapsed_ms(started)
                warmup_inspector = getattr(inspector, "warmup", None)
                if callable(warmup_inspector):
                    for name, value in warmup_inspector().items():
                        timings[f"{name}_warmup{suffix}"] = value
                    self._synchronize_model(model, stream)
        return timings

    def _load_config(self, text: str, *, config_3d_path: str | None = None) -> None:
        config = load_runtime_config(text, self.config_path, config_3d_path=config_3d_path)
        self._stage_2d_dir = None
        if self.config_path:
            source = Path(self.config_path).resolve().parent
            if config_3d_path:
                self._stage_2d_dir = source
            elif source.name.casefold() not in {"2d", "3d"}:
                stage_2d = parse_config_text(text).get("config_2d")
                if isinstance(stage_2d, str) and stage_2d:
                    self._stage_2d_dir = (source / stage_2d).resolve().parent
        if not isinstance(config, dict):
            raise ValueError("board config must be an object")
        self.config = config

        common_2d = feature_parameters(config, "common_2d")
        policy = inspection_parameters(config, common_2d)
        self.defect_order, self.height_order = defect_orders(policy)
        self.skip_3d_on_2d_ng = policy.get("skip_3d_on_2d_ng", False)
        if type(self.skip_3d_on_2d_ng) is not bool:
            raise ValueError("inspection.skip_3d_on_2d_ng must be a boolean")
        common_3d = feature_parameters(config, "common_3d")
        input_config = _dict(common_3d.get("input"), "common_3d.parameters.input")
        self.expected_piece_count = int(input_config.get("piece_count", 10))
        if self.expected_piece_count <= 0:
            raise ValueError("input.piece_count must be positive")

        crop_config = _dict(common_2d.get("crop_2d"), "common_2d.parameters.crop_2d")
        self.crop_roi = _box(crop_config.get("roi"), "crop_2d.roi")

        mask_config = _dict(common_2d.get("mask", {}), "common_2d.parameters.mask")
        self.min_component_area = int(mask_config.get("min_component_area", 100))
        if self.min_component_area <= 0:
            raise ValueError("mask.min_component_area must be positive")
        raw_compact = mask_config.get("compact_instance_masks", True)
        if not isinstance(raw_compact, bool):
            raise ValueError("mask.compact_instance_masks must be a boolean")
        self.compact_instance_masks = raw_compact
        mode_label = "包围盒紧凑" if self.compact_instance_masks else "整幅"
        print(
            f"[2D] 实例掩码存储={mode_label}（compact_instance_masks={self.compact_instance_masks}）",
            file=sys.stderr,
            flush=True,
        )

        wire_config = feature_parameters(config, "wire_bending_2d")
        raw_rois = crop_config.get("wire_rois")
        if not isinstance(raw_rois, list) or not raw_rois:
            raise ValueError("common_2d.parameters.crop_2d.wire_rois must be a non-empty list")
        self.wire_rois = [
            _box(value, "common_2d.parameters.crop_2d.wire_rois item") for value in raw_rois
        ]
        self.rectangle_ratio_threshold = float(
            wire_config.get("rectangle_ratio_threshold", 0.75)
        )
        if not 0 <= self.rectangle_ratio_threshold <= 1:
            raise ValueError("wire rectangle ratio threshold must be in [0, 1]")

        raw_parameters = _dict(common_2d.get("yolo", {}), "common_2d.parameters.yolo")
        allowed = {"imgsz", "conf", "iou", "max_det", "device", "half", "end2end"}
        self.yolo_parameters = {
            key: value
            for key, value in {**DEFAULT_ALGORITHM_PARAMETERS, **raw_parameters}.items()
            if key in allowed
        }

        self.registration_config = RegistrationConfig.from_dict(
            _dict(
                feature_parameters(config, "registration_3d"),
                "registration_3d.parameters",
            )
        )
        self.height_config = HeightConfig.from_dict(
            _dict(
                feature_parameters(config, "height_measurement_3d"),
                "height_measurement_3d.parameters",
            )
        )
        circle_crop = dict(
            _dict(common_2d.get("crop"), "common_2d.parameters.crop")
        )
        circle_crop["rectangle_roi_offsets"] = wire_config.get("roi_offsets", [])
        self.circle_crop_config = self._parse_circle_crop_config(circle_crop)
        raw_overflow = feature_parameters(config, "silver_overflow_2d", required=False)
        raw_continuity = feature_parameters(config, "silver_continuity_2d", required=False)
        self.silver_config = {
            "overflow": raw_overflow,
            "continuity": raw_continuity,
        }
        if raw_overflow is not None:
            _silver_inspection.overflow_settings(raw_overflow)
        if raw_continuity is not None:
            _silver_inspection.continuity_settings(raw_continuity)
        raw_chip_alignment = feature_parameters(
            config, "chip_rotation_2d", required=False
        )
        self.chip_alignment_config = raw_chip_alignment
        if raw_chip_alignment is not None:
            threshold = float(raw_chip_alignment.get("max_angle_deg", 3.0))
            if not 0.0 <= threshold <= 45.0:
                raise ValueError("chip_alignment_2d.max_angle_deg must be in [0, 45]")
        raw_chip_anomaly = feature_parameters(
            config, "chip_anomaly_2d", required=False
        )
        if self.height_order is not None and "chip_anomaly_2d" not in self.defect_order:
            raw_chip_anomaly = None
        self.chip_anomaly_config = _chip_anomaly.validate_config(raw_chip_anomaly)
        if self.height_order is not None:
            require_configured_checks(self.defect_order, {
                "chip_rotation_2d": raw_chip_alignment is not None,
                "chip_anomaly_2d": self.chip_anomaly_config.get("configured"),
                "silver_overflow_2d": raw_overflow is not None,
                "silver_continuity_2d": raw_continuity is not None,
            })
            self.silver_config = {
                "overflow": raw_overflow if "silver_overflow_2d" in self.defect_order else None,
                "continuity": raw_continuity if "silver_continuity_2d" in self.defect_order else None,
            }
        self.dynamic_affine_config = dict(
            feature_parameters(config, "dynamic_affine_3d") or {}
        )
        threading_values = _dict(common_3d.get("threading", {}), "common_3d.parameters.threading")
        self._instance_tasks.configure(threading_values.get("instance_workers", 16))

    def _validate_gpu_requirement(self) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("board detection requires an available CUDA GPU")
        if str(self.yolo_parameters.get("device", "")).lower() == "cpu":
            raise ValueError("yolo.parameters.device must select a CUDA device")

    # ------------------------------------------------------------------
    # Streaming board protocol
    # ------------------------------------------------------------------
    def handle_detect_2d_piece(self, req: Dict[str, Any]) -> Dict[str, Any]:
        """Synchronous compatibility entry; the server schedules the phases separately."""
        prepared = None
        try:
            prepared = self.prepare_2d_piece(req)
            self.infer_2d_piece(prepared)
            return self.finish_2d_piece(prepared)
        except (ValueError, OSError, RuntimeError) as exc:
            return self._stream_failure(
                "2d_piece_failed", str(exc),
                board_id=str(req.get("board_id") or ""),
                piece_id=self._optional_piece_id(req),
            )
        finally:
            if prepared is not None:
                self.release_prepared_2d(prepared)

    def prepare_2d_piece(self, req: Dict[str, Any], *, defer_registration_masks: bool = False) -> Dict[str, Any]:
        """CPU-only read/decode, circle ROI and registration-mask preparation."""
        start = time.perf_counter()
        board_id = self._stream_board_id(req)
        piece_id = self._stream_piece_id(req)
        read_start = time.perf_counter()
        owner = None
        image_format = str(req.get("image_format", "encoded")).lower()
        if image_format == "bgr8" or (image_format == "raw" and int(req.get("image_channels", 3)) == 3):
            owner = timed_call("input_shared_view_ms", SharedImage, req)
            image = owner.image
        else:
            image = timed_call("input_read_decode_ms", self._read_2d, req)
        read_decode_ms = self.elapsed_ms(read_start)
        circle_start = time.perf_counter()
        try:
            gray_image = None
            if self.height_order != () and not defer_registration_masks:
                gray_image = timed_call("cache_gray_image_ms", cv2.cvtColor, image, cv2.COLOR_BGR2GRAY)
            if gray_image is not None and "_stream_crop" not in self.__dict__:
                crop, crop_box, circle, roi_boxes = timed_call(
                    "roi_prepare_ms", self._stream_crop, image, gray_image=gray_image
                )
            else:
                crop, crop_box, circle, roi_boxes = timed_call("roi_prepare_ms", self._stream_crop, image)
            circle_crop_ms = self.elapsed_ms(circle_start)
            registration_mask = affine_source_mask = None
            if self.height_order != () and not defer_registration_masks:
                registration_mask = timed_call(
                    "platform_mask_2d_ms", platform_mask_2d,
                    image, self.registration_config, gray_image=gray_image,
                )
                affine_source_mask = timed_call(
                    "affine_source_mask_2d_ms", prepare_affine_source_mask,
                    gray_image, self.dynamic_affine_config,
                )
        except Exception:
            image = None
            if owner is not None:
                owner.close()
            raise
        return dict(start=start, board_id=board_id, piece_id=piece_id,
                    image=image, crop=crop, crop_box=crop_box, circle=circle,
                    roi_boxes=roi_boxes, registration_mask=registration_mask, gray_image=gray_image,
                    affine_source_mask=affine_source_mask,
                    read_decode_ms=read_decode_ms, circle_crop_ms=circle_crop_ms, image_owner=owner,
                    threshold=req.get("threshold"), gray_lock=threading.Lock(),
                    reg_mask_lock=threading.Lock())

    @staticmethod
    def release_prepared_2d(prepared):
        owner = prepared.pop("image_owner", None)
        prepared.pop("crop", None)
        prepared.pop("image", None)
        prepared.pop("gray_image", None)
        if owner is not None:
            owner.close()

    @contextmanager
    def _gpu_piece_resource(self):
        return_resource = bool(self._gpu_worker_resources)
        slot_started = time.perf_counter()
        if return_resource:
            resource = self._gpu_worker_slots.get()
        else:
            # Keep the direct/synchronous compatibility path usable in CPU-only
            # tests and legacy callers that set the primary model directly.
            if (self.model is None or self.chip_anomaly_inspector is None
                    or self.gpu_worker_count != 1):
                raise RuntimeError("GPU model resources are not initialized")
            resource = {
                "model": self.model,
                "inspector": self.chip_anomaly_inspector,
                "lock": self._inference_lock,
            }
        record_duration("gpu_model_slot_wait_ms", self.elapsed_ms(slot_started))
        model, inspector, model_lock = (
            resource["model"], resource["inspector"], resource["lock"]
        )
        stream = resource.get("stream")
        try:
            lock_start = time.perf_counter()
            with model_lock, (torch.cuda.stream(stream) if stream is not None else nullcontext()):
                record_duration("model_lock_wait_ms", self.elapsed_ms(lock_start))
                if model is None or inspector is None:
                    raise RuntimeError("GPU model resources are not initialized")
                yield model, inspector, model_lock, stream
        finally:
            try:
                if stream is not None:
                    sync_started = time.perf_counter()
                    stream.synchronize()
                    record_duration("gpu_worker_stream_sync_ms", self.elapsed_ms(sync_started))
            finally:
                if return_resource:
                    self._gpu_worker_slots.put(resource)

    def infer_2d_yolo(self, prepared: Dict[str, Any]) -> None:
        """Run YOLO forward and GPU-to-CPU crop transfer, then free the GPU slot."""
        crop = prepared["crop"]
        image = prepared["image"]
        note("input_shape", image_shape=list(image.shape), roi_shape=list(crop.shape),
             imgsz=self.yolo_parameters.get("imgsz"))
        with self._gpu_piece_resource() as (model, _, model_lock, stream):
            inference_start = time.perf_counter()
            timed_call("cuda_before_yolo_ms", self._synchronize_model, model, stream)
            predictions = timed_call(
                "yolo_predict_wall_ms", self._predict_batch,
                [crop], model, model_lock,
            )
            timed_call("cuda_after_yolo_ms", self._synchronize_model, model, stream)
            inference_ms = self.elapsed_ms(inference_start)
            if len(predictions) != 1:
                raise RuntimeError(
                    f"YOLO returned {len(predictions)} results for one 2D image"
                )
            speed = getattr(predictions[0], "speed", None)
            if isinstance(speed, dict):
                for stage in ("preprocess", "inference", "postprocess"):
                    value = speed.get(stage)
                    if isinstance(value, (int, float)) and np.isfinite(value):
                        record_duration(f"yolo_reported_{stage}_ms", float(value))
            if "_extract_instances" in self.__dict__:
                instances = timed_call(
                    "mask_extract_to_cpu_ms", self._extract_instances,
                    predictions[0], crop.shape[:2],
                )
                prepared["instances"] = instances
            else:
                prepared["_transferred_crops"] = timed_call(
                    "mask_extract_to_cpu_ms", transfer_instance_crops,
                    predictions[0], crop.shape[:2],
                )
            device = getattr(model, "device", None)
            if isinstance(device, torch.device) and device.type == "cuda":
                note("gpu_memory", allocated_mb=round(torch.cuda.memory_allocated(device) / 1048576, 2),
                     reserved_mb=round(torch.cuda.memory_reserved(device) / 1048576, 2),
                     gpu_worker_count=self.gpu_worker_count)
            prepared["inference_ms"] = inference_ms

    def prepare_registration_masks(self, prepared: Dict[str, Any]) -> None:
        """Build 3D coarse/affine source masks off the 2D critical path."""
        if self.height_order == () or prepared.get("registration_mask") is not None:
            return
        lock = prepared.get("reg_mask_lock")
        with (lock if lock is not None else nullcontext()):
            if prepared.get("registration_mask") is not None:
                return
            preview_scale = float((self.dynamic_affine_config or {}).get("preview_scale", 0.5))
            if (prepared.get("gray_image") is None and preview_scale == 0.5
                    and prepared["image"].ndim == 3 and prepared["image"].shape[2] == 3):
                # Subsample 2x2 before BGR->Gray: 4x fewer pixels, exact match for INTER_NEAREST 0.5x.
                gray_half = timed_call(
                    "cache_gray_image_ms", cv2.cvtColor,
                    prepared["image"][::2, ::2], cv2.COLOR_BGR2GRAY,
                )
                prepared["registration_mask"] = timed_call(
                    "platform_mask_2d_ms", platform_mask_2d,
                    prepared["image"], self.registration_config,
                    gray_image=gray_half, gray_scale=0.5,
                )
                prepared["affine_source_mask"] = timed_call(
                    "affine_source_mask_2d_ms", prepare_affine_source_mask,
                    gray_half, self.dynamic_affine_config, already_scaled=True,
                )
                return
            gray = self._prepared_gray_image(prepared)
            prepared["registration_mask"] = timed_call(
                "platform_mask_2d_ms", platform_mask_2d,
                prepared["image"], self.registration_config, gray_image=gray,
            )
            prepared["affine_source_mask"] = timed_call(
                "affine_source_mask_2d_ms", prepare_affine_source_mask,
                gray, self.dynamic_affine_config,
            )

    def extract_2d_instances(self, prepared: Dict[str, Any]) -> None:
        """Run CPU connected components and snapshot immutable dicts for parallel silver checks."""
        if "instances" not in prepared:
            transferred = prepared.pop("_transferred_crops", None)
            compact = bool(getattr(self, "compact_instance_masks", True))
            prepared["instances"] = timed_call(
                "mask_extract_to_cpu_ms", build_instances_from_crops,
                transferred, prepared["crop"].shape[:2], self.min_component_area,
                compact=compact,
            )
        prepared["_cpu_2d_instances"] = [dict(item) for item in prepared["instances"]]

    def _complete_2d_inference(self, prepared: Dict[str, Any]) -> None:
        """Finish CPU mask CCL and decoupled EfficientAD inspection."""
        image, crop_box = prepared["image"], prepared["crop_box"]
        if "instances" not in prepared:
            self.extract_2d_instances(prepared)
        instances = prepared["instances"]
        if "chip_anomaly_diagnostics" not in prepared and (
            self.defect_order is None
            or (self.height_order is not None and instances and "chip_anomaly_2d" in self.defect_order)
        ):
            if isinstance(self.chip_anomaly_inspector, _chip_anomaly.ChipAnomalyInspector):
                with measure("efficientad_total_ms"):
                    plan = self.chip_anomaly_inspector.prepare_inspection(
                        image, instances, crop_box, threshold=prepared.get("threshold")
                    )
                    if "ready_output" not in plan:
                        with self._gpu_piece_resource() as (_, inspector, _, _):
                            inspector.infer_prepared(plan)
                    prepared["chip_anomaly_diagnostics"] = self.chip_anomaly_inspector.finalize_inspection(plan)
            else:
                with self._gpu_piece_resource() as (_, inspector, _, _):
                    prepared["chip_anomaly_diagnostics"] = timed_call(
                        "efficientad_total_ms", inspector.inspect,
                        image, instances, crop_box, threshold=prepared.get("threshold"),
                    )
        prepared["_inference_completed"] = True

    def infer_2d_piece(self, prepared: Dict[str, Any]) -> None:
        """Run one piece end-to-end for direct or ordered-check callers."""
        self.infer_2d_yolo(prepared)
        self._complete_2d_inference(prepared)

    def prepare_silver_boundary(self, prepared: Dict[str, Any]):
        """Build the silver boundary from the existing ROI or template."""
        raw_boundary = (self.silver_config.get("overflow") or {}).get("boundary") or {}
        roi_inset = str(raw_boundary.get("mode", "")).strip().casefold() == "roi_inset"
        return _silver_inspection.prepare_boundary(
            self.silver_config, crop_box=prepared["crop_box"], circle=prepared["circle"],
            image_shape=prepared["crop"].shape[:2], image=prepared["image"],
            target_gray=None if roi_inset else self._prepared_gray_image(prepared),
            base_dir=self._silver_config_base_dir())

    @staticmethod
    def _prepared_gray_image(prepared: Dict[str, Any]) -> np.ndarray:
        # Silver SIFT and later 3D registration consume the same source gray.
        # Compute it once regardless of which parallel branch reaches it first.
        image = prepared.get("gray_image")
        if image is not None:
            return image
        lock = prepared.get("gray_lock")
        if lock is None:
            image = prepared["gray_image"] = cv2.cvtColor(prepared["image"], cv2.COLOR_BGR2GRAY)
            return image
        with lock:
            image = prepared.get("gray_image")
            if image is None:
                image = timed_call("cache_gray_image_ms", cv2.cvtColor,
                                   prepared["image"], cv2.COLOR_BGR2GRAY)
                prepared["gray_image"] = image
            return image

    def prepare_joint_piece(self, prepared: Dict[str, Any]) -> Dict[str, Any]:
        """Build immutable joint inputs after inference, before heavy diagnostics."""
        if not prepared.get("_inference_completed") and ("instances" not in prepared or "_transferred_crops" in prepared or "chip_anomaly_diagnostics" not in prepared):
            self._complete_2d_inference(prepared)
        crop_box, instances = prepared["crop_box"], prepared["instances"]
        selection = self.defect_order if getattr(self, "height_order", None) is not None else None
        checks = unrun_checks(selection, CHECKS_2D) if selection is not None else {}
        wire_measurements, wire_roi_checks = [], []
        if selection is None or (instances and "wire_bending_2d" in selection):
            wire_measurements, wire_roi_checks = self._check_wires(prepared)
            if selection is not None:
                checks["wire_bending_2d"] = wire_bending_result(wire_measurements, wire_roi_checks)
        chip_diagnostics = checks.get("chip_rotation_2d")
        if selection is None or (instances and "chip_rotation_2d" in selection):
            chip_diagnostics = timed_call("chip_rotation_ms", _chip_alignment.measure_chip_alignment,
                instances, self.chip_alignment_config, crop_box[:2])
        appearance = prepared.get("chip_anomaly_diagnostics", checks.get("chip_anomaly_2d"))
        if selection is not None:
            checks.update(chip_rotation_2d=chip_diagnostics, chip_anomaly_2d=appearance)
            prepared["selected_checks"] = checks
        entry = self._build_2d_entry(prepared, wire_measurements, wire_roi_checks,
                                      chip_diagnostics, appearance)
        prepared["joint_entry"] = entry
        return entry

    def _check_wires(self, prepared):
        instances, roi_boxes, crop_box = (prepared[key] for key in ("instances", "roi_boxes", "crop_box"))
        wire_measurements = timed_call("wire_bending_ms", self._measure_2d_wire_instances,
            instances, roi_boxes, crop_box
        )
        wire_roi_checks = timed_call("wire_roi_presence_ms", _wire_roi_presence.check_wire_roi_presence,
            instances, roi_boxes, crop_box[:2]
        )
        return wire_measurements, wire_roi_checks

    def _build_2d_entry(self, prepared, wire_measurements, wire_roi_checks,
                        chip_diagnostics, chip_anomaly_diagnostics, *, first_ng=None):
        image, crop_box, instances = (prepared[key] for key in ("image", "crop_box", "instances"))
        entry = {
            "piece_id": prepared["piece_id"],
            "image_shape": [int(image.shape[1]), int(image.shape[0])],
            "crop_box": tuple(int(value) for value in crop_box),
            "circle": prepared["circle"],
            "roi_boxes": [tuple(int(value) for value in item) for item in prepared["roi_boxes"]],
            "instances": instances,
            "wire_measurements": wire_measurements,
            "wire_roi_checks": wire_roi_checks,
            "chip_rotation_2d": chip_diagnostics,
            "chip_anomaly_2d": chip_anomaly_diagnostics,
            "received_at": time.time(),
        }
        height_order = getattr(self, "height_order", None)
        if height_order is not None:
            entry["height_order"] = height_order
        if first_ng is not None:
            entry["first_ng_check"] = first_ng
        if not instances:
            entry["skip_3d_reason"] = "no_2d_result"
        elif first_ng is not None and (height_order is None or self.skip_3d_on_2d_ng):
            entry["skip_3d_reason"] = "2d_ng"
        elif height_order == ():
            entry["skip_3d_reason"] = "no_3d_checks"
        elif not prepared.get("_async_reg_masks"):
            self.prepare_registration_masks(prepared)
            entry["registration_mask"] = prepared["registration_mask"]
            affine_mask = prepared.get("affine_source_mask")
            if affine_mask is None:
                gray = self._prepared_gray_image(prepared)
                affine_mask = prepare_affine_source_mask(gray, self.dynamic_affine_config)
            if affine_mask is not None:
                entry["affine_source_mask"] = affine_mask
            else:
                entry["gray_image"] = self._prepared_gray_image(prepared)
        return entry

    def _2d_check_functions(self, prepared):
        image, instances, crop_box = (prepared[key] for key in ("image", "instances", "crop_box"))

        def anomaly():
            with self._gpu_piece_resource() as (_, inspector, _, _):
                return timed_call("efficientad_total_ms", inspector.inspect, image, instances,
                                  crop_box, threshold=prepared.get("threshold"))

        def silver(name, settings):
            return silver_check(name, settings, instances, prepared["crop"].shape[:2],
                                crop_box=crop_box, circle=prepared["circle"], image=image,
                                base_dir=self._silver_config_base_dir())

        overflow, continuity = self.silver_config.get("overflow"), self.silver_config.get("continuity")
        return {
            "wire_bending_2d": lambda: wire_bending_result(*self._check_wires(prepared)),
            "chip_rotation_2d": (lambda: timed_call("chip_rotation_ms", _chip_alignment.measure_chip_alignment,
                instances, self.chip_alignment_config, crop_box[:2])) if self.chip_alignment_config is not None else None,
            "chip_anomaly_2d": anomaly if self.chip_anomaly_config.get("configured") else None,
            "silver_overflow_2d": (lambda: silver("silver_overflow_2d", overflow)) if overflow is not None else None,
            "silver_continuity_2d": (lambda: silver("silver_continuity_2d", continuity)) if continuity is not None else None,
        }

    def _ordered_2d_entry(self, prepared):
        if self.skip_3d_on_2d_ng and not prepared["instances"]:
            diagnostics, first_ng = unrun_checks(self.defect_order, CHECKS_2D), None
        else:
            diagnostics, first_ng = evaluate_in_order(
                self.defect_order, self._2d_check_functions(prepared))
        wire = diagnostics["wire_bending_2d"]
        entry = self._build_2d_entry(
            prepared, wire.get("measurements", []), wire.get("roi_checks", []),
            diagnostics["chip_rotation_2d"], diagnostics["chip_anomaly_2d"], first_ng=first_ng,
        )
        entry.update(silver_overflow_2d=diagnostics["silver_overflow_2d"],
                     silver_continuity_2d=diagnostics["silver_continuity_2d"])
        return entry, diagnostics

    def finish_2d_piece(self, prepared: Dict[str, Any], *, publish_cache: bool = True):
        """Publish full 2D results only after all independent branches finish."""
        start, board_id, piece_id = (prepared[key] for key in ("start", "board_id", "piece_id"))
        image, crop, crop_box, circle, roi_boxes = (
            prepared[key] for key in ("image", "crop", "crop_box", "circle", "roi_boxes"))
        read_decode_ms, circle_crop_ms, inference_ms = (
            prepared[key] for key in ("read_decode_ms", "circle_crop_ms", "inference_ms"))
        postprocess_start = time.perf_counter()
        ordered = None
        if getattr(self, "defect_order", None) is not None and getattr(self, "height_order", None) is None:
            prepared["joint_entry"], ordered = self._ordered_2d_entry(prepared)
        if "joint_entry" not in prepared:
            self.prepare_joint_piece(prepared)
        entry = prepared["joint_entry"]
        instances = entry["instances"]
        wire_measurements, wire_roi_checks = entry["wire_measurements"], entry["wire_roi_checks"]
        chip_diagnostics, chip_anomaly_diagnostics = entry["chip_rotation_2d"], entry["chip_anomaly_2d"]
        gate_3d = getattr(self, "skip_3d_on_2d_ng", False)
        computed = prepared.get("cpu_2d_result")
        if ordered is not None:
            diagnostics = dict(enabled=True, silver_overflow=ordered["silver_overflow_2d"],
                               disconnection=ordered["silver_continuity_2d"])
            postprocess_ms = self.elapsed_ms(postprocess_start)
        elif computed is None:
            # Direct synchronous entry; formal streaming receives this work
            # from the dedicated model-free CPU process pool below.
            diagnostics = timed_call("silver_mask_checks_ms", _silver_inspection.inspect_masks,
                instances, crop.shape[:2], self.silver_config, crop_box=crop_box, circle=circle,
                image=image, base_dir=self._silver_config_base_dir(),
                prepared_boundary=prepared.get("silver_boundary"))
            silver_timings = current_timings()
            record_duration("silver_total_ms", silver_timings.get("silver_mask_checks_ms", 0.0)
                            + silver_timings.get("silver_prepare_phase_ms", 0.0))
            diagnostics = timed_call("silver_geometry_offset_ms", _silver_inspection.offset_geometry, diagnostics, crop_box[:2])
            postprocess_ms = self.elapsed_ms(postprocess_start)
        else:
            diagnostics = computed["diagnostics"]
            postprocess_ms = computed["mask_postprocess_ms"]

        selected = prepared.get("selected_checks")
        if selected is not None:
            diagnostics = dict(diagnostics)
            for output, name in (("silver_overflow", "silver_overflow_2d"), ("disconnection", "silver_continuity_2d")):
                if instances and name in self.defect_order:
                    selected[name] = {"enabled": True, **diagnostics[output]}
                diagnostics[output] = selected[name]
            first_ng = next((name for name in self.defect_order if failed_check(selected[name])), None)
            if first_ng is not None:
                entry["first_ng_check"] = first_ng
        entry.update(silver_overflow_2d=diagnostics["silver_overflow"],
                     silver_continuity_2d=diagnostics["disconnection"])
        if (prepared.get("_async_reg_masks") and "skip_3d_reason" not in entry
                and "registration_mask" not in entry and getattr(self, "height_order", None) != ()):
            self.prepare_registration_masks(prepared)
            entry["registration_mask"] = prepared["registration_mask"]
            affine_mask = prepared.get("affine_source_mask")
            if affine_mask is None:
                gray = self._prepared_gray_image(prepared)
                affine_mask = prepare_affine_source_mask(gray, self.dynamic_affine_config)
            if affine_mask is not None:
                entry["affine_source_mask"] = affine_mask
            else:
                entry["gray_image"] = self._prepared_gray_image(prepared)
        public_instances = (computed["public_instances"] if computed is not None else
                            timed_call("public_2d_geometry_ms", self._public_2d_instances, instances, crop_box))
        if computed is not None and prepared.get("_parallel_cpu_2d"):
            by_id = {int(item.get("instance_id", 0)): item for item in instances}
            for pub in public_instances:
                src = by_id.get(int(pub.get("instance_id", 0)))
                if src is not None:
                    pub["rectangle"] = src.get("rectangle")
                    pub["rectangle_ratio"] = float(src.get("rectangle_ratio", 0.0))
                    pub["bending_2d"] = src.get("bending_2d")
                    pub["chip_rotation_2d"] = src.get("chip_alignment")
                    pub["chip_anomaly_2d"] = src.get("chip_anomaly_2d")
                    pub["is_ok"] = bool(src.get("is_ok", True))
                    if isinstance(pub.get("mask_2d"), dict):
                        src["_mask_2d_geometry"] = pub["mask_2d"]
        total_ms = self.elapsed_ms(start)
        checks = [bool(item.get("is_ok")) for item in instances]
        checks.extend(bool(item.get("is_ok")) for item in wire_roi_checks)
        if chip_diagnostics.get("enabled") and chip_diagnostics.get("is_ok") is not True:
            checks.append(False)
        if (chip_anomaly_diagnostics.get("enabled")
                and failed_check(chip_anomaly_diagnostics)):
            checks.append(False)
        for check in (diagnostics.get("silver_overflow"), diagnostics.get("disconnection")):
            if (
                diagnostics.get("enabled")
                and check
                and check.get("status") not in {None, "disabled", "skipped"}
                and check.get("is_ok") is not True
            ):
                checks.append(False)
        has_explicit_checks = ordered is not None or selected is not None
        is_ok = bool(instances) and ("first_ng_check" not in entry if has_explicit_checks else all(checks))
        if gate_3d:
            if instances and not is_ok:
                entry["skip_3d_reason"] = "2d_ng"
                entry.pop("gray_image", None)
                entry.pop("registration_mask", None)
                entry.pop("affine_source_mask", None)
        replaced = False
        cache_state = {}
        if publish_cache:
            with self._piece_cache_lock:
                board_cache = self._piece_cache.setdefault(board_id, {})
                replaced = piece_id in board_cache
                board_cache[piece_id] = entry
                cache_state = self._cache_state_locked(board_id)
        wire_diagnostics = ordered if ordered is not None else selected
        response = {
            "ok": True,
            "cmd": "detect_2d_piece",
            "stage": "2d",
            "board_id": board_id,
            "piece_id": piece_id,
            "results_2d": {
                "is_ok": is_ok,
                "circle": ({"x": circle[0], "y": circle[1], "radius": circle[2]}
                           if circle is not None else None),
                "crop_box": list(crop_box),
                "wire_rois_2d": [list(roi) for roi in roi_boxes],
                "rectangles": [
                    {"points": item.get("rectangle"),
                     "mask_ratio": item.get("rectangle_ratio", 0.0),
                     "is_ok": item.get("is_ok", False)}
                    for item in instances if item.get("rectangle") is not None
                ],
                "instances": public_instances,
                "wire_measurements": wire_measurements,
                "wire_roi_checks": wire_roi_checks,
                "wire_bending_2d": wire_diagnostics["wire_bending_2d"] if wire_diagnostics is not None else {
                    "enabled": True,
                    "is_ok": bool(wire_roi_checks) and all(
                        item["is_ok"] for item in wire_roi_checks
                    ),
                    "roi_checks": wire_roi_checks,
                    "measurements": wire_measurements,
                },
                "chip_rotation_2d": chip_diagnostics,
                "chip_anomaly_2d": chip_anomaly_diagnostics,
                "silver_overflow_2d": diagnostics["silver_overflow"],
                "silver_continuity_2d": diagnostics["disconnection"],
            },
            "cache_state": cache_state,
            "timings": {
                "shared_memory_read_decode_ms": read_decode_ms,
                "circle_crop_ms": circle_crop_ms,
                "yolo_inference_ms": inference_ms,
                "mask_postprocess_ms": postprocess_ms,
                "total_detect_ms": total_ms,
            },
            "elapsed_ms": total_ms,
            "message": (
                "2D piece segmented and cached"
                + (" (replaced previous piece)" if replaced else "")
            ),
        }
        if "first_ng_check" in entry:
            response["results_2d"]["first_ng_check"] = entry["first_ng_check"]
        return response if publish_cache else (response, entry)

    def measure_prepared_piece(self, piece_id: int, entry: Dict[str, Any],
                               depth: np.ndarray, piece: Dict[str, Any],
                               pitch_correction: Dict[str, Any] | None = None) -> Dict[str, Any]:
        """Synchronous compatibility entry; streaming schedules these stages separately."""
        registration = self.register_prepared_piece(piece_id, entry, depth, piece, pitch_correction)
        return self.measure_registered_piece(piece_id, entry, depth, piece, registration, pitch_correction)

    def register_prepared_piece(self, piece_id: int, entry: Dict[str, Any],
                               depth: np.ndarray, piece: Dict[str, Any],
                               pitch_correction: Dict[str, Any] | None = None) -> Dict[str, Any]:
        """Fit one piece's matrix without waiting for mapping or height work."""
        if "affine_source_mask" in entry and "gray_image" not in entry:
            image_shape = entry.get("image_shape")
            shape_hw = (int(image_shape[1]), int(image_shape[0])) if image_shape else None
            return register_arrays(
                entry["affine_source_mask"], entry["registration_mask"],
                depth[int(piece["y1"]):int(piece["y2"])], self.registration_config,
                self.dynamic_affine_config, pitch_correction,
                operations=(platform_mask_3d, register_platform_masks, refine_affine_registration),
                source_precomputed=True, image_2d_shape=shape_hw,
            )
        return register_arrays(entry["gray_image"], entry["registration_mask"],
            depth[int(piece["y1"]):int(piece["y2"])], self.registration_config,
            self.dynamic_affine_config, pitch_correction,
            operations=(platform_mask_3d, register_platform_masks, refine_affine_registration))

    def submit_registration(self, preparation_pool, inputs, piece_id, entry, depth, piece,
                            correction, timings, metadata, is_current):
        """Formal streaming registration always executes in model-free processes."""
        service = getattr(self, "registration_process", None)
        if service is None:
            raise RuntimeError("registration processes must be initialized before board detection")
        return service.submit(preparation_pool, inputs, piece_id, entry, depth, piece,
            correction, self.registration_config, self.dynamic_affine_config, timings,
            metadata, is_current, log=self.log)

    def submit_2d_postprocess(self, preparation_pool, inputs, prepared, timings, metadata, is_current):
        service = getattr(self, "cpu_2d_process", None)
        if service is None:
            raise RuntimeError("2D CPU processes must be initialized before streaming detection")
        return service.submit_piece(preparation_pool, prepared, self.silver_config,
            self._silver_config_base_dir(), timings, metadata, is_current, self.log, shared_inputs=inputs)

    def submit_joint_measurement(self, preparation_pool, inputs, piece_id, entry, depth,
                                 piece, registration, correction, timings, metadata, is_current):
        service = getattr(self, "joint_measurement_process", None)
        if service is None:
            raise RuntimeError("3D measurement processes must be initialized before streaming detection")
        return service.submit_piece(preparation_pool, inputs, piece_id, entry, depth, piece,
            registration, correction, self.height_config, self.min_component_area,
            self.crop_roi, self.wire_rois, timings, metadata, is_current, self.log)

    def submit_combined_3d(self, preparation_pool, inputs, piece_id, entry, depth,
                           piece, correction, timings, metadata, is_current):
        service = getattr(self, "unified_3d_process", None) or getattr(self, "joint_measurement_process", None)
        if service is None or not hasattr(service, "submit_combined"):
            raise RuntimeError("unified 3D processes must be initialized before single-hop 3D detection")
        return service.submit_combined(
            preparation_pool, inputs, piece_id, entry, depth, piece, correction,
            self.registration_config, self.dynamic_affine_config,
            self.height_config, self.min_component_area,
            self.crop_roi, self.wire_rois, timings, metadata, is_current, self.log,
        )


    @staticmethod
    def finalize_joint_piece(piece: Dict[str, Any], entry: Dict[str, Any]) -> Dict[str, Any]:
        return join_piece_diagnostics(piece, entry)

    def handle_release_board(self, req: Dict[str, Any]) -> Dict[str, Any]:
        try:
            board_id = self._stream_board_id(req)
        except ValueError as exc:
            return {
                "ok": False,
                "cmd": "release_board",
                "stage": "board",
                "error": "invalid_board_id",
                "message": str(exc),
            }
        with self._piece_cache_lock:
            removed = self._piece_cache.pop(board_id, {})
        return {
            "ok": True,
            "cmd": "release_board",
            "stage": "board",
            "board_id": board_id,
            "released": {
                "board_id": board_id,
                "released_2d_count": len(removed),
                "released_3d": False,
            },
            "message": "board cache released",
        }

    def _cache_state_locked(self, board_id: str) -> Dict[str, Any]:
        pieces = sorted(self._piece_cache.get(board_id, {}))
        return {
            "board_id": board_id,
            "expected_piece_count": self.expected_piece_count,
            "received_piece_count": len(pieces),
            "piece_ids": pieces,
            "ready_for_3d": len(pieces) == self.expected_piece_count,
        }

    def _stream_board_id(self, req: Dict[str, Any]) -> str:
        value = str(req.get("board_id") or req.get("batch_id") or "").strip()
        if not value:
            raise ValueError("board_id is required for streaming detection")
        return value

    def _silver_config_base_dir(self) -> Path | None:
        if self._stage_2d_dir is not None:
            return self._stage_2d_dir
        if not self.config_path:
            return None
        parent = Path(self.config_path).resolve().parent
        if parent.name == "2D":
            return parent
        if parent.name == "3D":
            return parent.parent / "2D"
        return parent / "2D"

    def _stream_piece_id(self, req: Dict[str, Any]) -> int:
        value = int(req.get("piece_id", 0))
        if not 1 <= value <= self.expected_piece_count:
            raise ValueError(
                f"piece_id must be in 1..{self.expected_piece_count}, received {value}"
            )
        return value

    @staticmethod
    def _optional_piece_id(req: Dict[str, Any]) -> int | None:
        try:
            value = int(req.get("piece_id", 0))
        except (TypeError, ValueError):
            return None
        return value if value > 0 else None

    def _stream_failure(
        self,
        error: str,
        message: str,
        *,
        board_id: str,
        piece_id: int | None = None,
        missing_piece_ids: list[int] | None = None,
    ) -> Dict[str, Any]:
        with self._piece_cache_lock:
            state = self._cache_state_locked(board_id)
        response: Dict[str, Any] = {
            "ok": False,
            "cmd": "detect_2d_piece" if piece_id is not None else "release_board",
            "stage": "2d" if piece_id is not None else "board",
            "error": error,
            "message": message,
            "board_id": board_id,
            "cache_state": state,
        }
        if piece_id is not None:
            response["piece_id"] = piece_id
        if missing_piece_ids is not None:
            response["missing_piece_ids"] = missing_piece_ids
        return response

    def _read_2d(self, descriptor: Dict[str, Any]) -> np.ndarray:
        size = int(descriptor.get("image_size", 0))
        name = str(descriptor.get("shm_name", ""))
        if not name or size <= 0:
            raise ValueError("each 2D image requires shm_name and image_size")
        data = timed_call("input_shared_memory_read_ms", read_shared_memory, name, size)
        image_format = str(descriptor.get("image_format", "encoded")).lower()
        if image_format in {"rgb8", "bgr8", "gray8", "raw"}:
            width = int(descriptor.get("image_width", 0))
            height = int(descriptor.get("image_height", 0))
            channels = int(descriptor.get("image_channels", 3) or 3)
            required = width * height * channels
            if width <= 0 or height <= 0 or channels not in (1, 3) or len(data) < required:
                raise ValueError("raw 2D image requires valid dimensions and byte length")
            image = np.frombuffer(data[:required], dtype=np.uint8).reshape(
                height, width, channels
            )
            if channels == 1:
                return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            return cv2.cvtColor(image, cv2.COLOR_RGB2BGR) if image_format == "rgb8" else image.copy()
        image = timed_call("input_image_decode_ms", cv2.imdecode,
                           np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"unable to decode 2D image for piece {descriptor.get('piece_id')}")
        return image

    @staticmethod
    def _read_3d(descriptor: Dict[str, Any]) -> np.ndarray:
        from transport.depth_input import validate_depth_input, depth_from_uint16
        name, size, width, height = validate_depth_input(descriptor)
        data = timed_call("depth_shared_memory_read_ms", read_shared_memory, name, size)
        return timed_call("depth_array_view_ms", depth_from_uint16, data, width, height)

    def _fixed_crop(self, image: np.ndarray) -> np.ndarray:
        x1, y1, x2, y2 = self.crop_roi
        height, width = image.shape[:2]
        if x2 > width or y2 > height:
            raise ValueError(
                f"crop_2d.roi {self.crop_roi} exceeds image shape {(height, width)}"
            )
        return image[y1:y2, x1:x2]

    @staticmethod
    def _parse_circle_crop_config(value: Any) -> Dict[str, Any]:
        if not isinstance(value, dict):
            raise ValueError("crop must be an object")
        offsets = value.get("detection_roi_offsets", value.get("roi_offsets"))
        if not isinstance(offsets, (list, tuple)) or len(offsets) != 4:
            raise ValueError("crop.detection_roi_offsets must contain four numbers")
        search = value.get("circle_search_roi")
        if not isinstance(search, (list, tuple)) or len(search) != 4:
            raise ValueError("crop.circle_search_roi must contain four integers")
        search = tuple(int(item) for item in search)
        if search[2] <= search[0] or search[3] <= search[1]:
            raise ValueError("crop.circle_search_roi coordinates are invalid")
        raw_rois = value.get("rectangle_roi_offsets", value.get("roi_offsets_list", []))
        if not raw_rois:
            raw_rois = [offsets]
        if not isinstance(raw_rois, list):
            raise ValueError("crop.rectangle_roi_offsets must be a list")
        rois = []
        for item in raw_rois:
            if not isinstance(item, (list, tuple)) or len(item) != 4:
                raise ValueError("each rectangle ROI must contain four numbers")
            rois.append(tuple(float(number) for number in item))
        radius = int(value.get("circle_radius", 560))
        tolerance = float(value.get("radius_tolerance_pixels", 10))
        if radius <= 0 or tolerance < 0 or tolerance >= radius:
            raise ValueError("invalid circle radius/tolerance")
        return {
            "circle_search_roi": search,
            "detection_roi_offsets": tuple(float(number) for number in offsets),
            "rectangle_roi_offsets": rois,
            "circle_radius": radius,
            "radius_tolerance_pixels": tolerance,
        }

    def _stream_crop(self, image: np.ndarray, *, gray_image: np.ndarray | None = None):
        """Crop one streaming image using its runtime circle when configured."""
        if self.circle_crop_config is None:
            crop = self._fixed_crop(image)
            return crop, tuple(self.crop_roi), None, [tuple(item) for item in self.wire_rois]
        config = self.circle_crop_config
        find_kwargs = {"gray_image": gray_image} if gray_image is not None else {}
        circle = timed_call("circle_find_ms", _circle_roi.find_circle,
            image,
            fixed_radius=config["circle_radius"],
            radius_tolerance=config["radius_tolerance_pixels"] / config["circle_radius"],
            search_roi=config["circle_search_roi"],
            **find_kwargs,
        )
        crop, box = timed_call("circle_detection_crop_ms", _circle_roi.crop_from_config,
            image, circle, {"roi_offsets": config["detection_roi_offsets"]}
        )
        roi_boxes = []
        for offsets in config["rectangle_roi_offsets"]:
            _, full = timed_call("circle_wire_roi_ms", _circle_roi.crop_from_config,
                                 image, circle, {"roi_offsets": offsets})
            roi_boxes.append(
                (full[0] - box[0], full[1] - box[1], full[2] - box[0], full[3] - box[1])
            )
        return crop, box, circle, roi_boxes

    def _predict_batch(self, crops: Sequence[np.ndarray], model=None, lock=None):
        parameters = {**self.yolo_parameters, "verbose": False, "retina_masks": True}
        model = model if model is not None else self.model
        lock = lock if lock is not None else self._inference_lock
        with lock:
            return list(model.predict(source=list(crops), **parameters))

    def _synchronize_model(self, model=None, stream=None) -> None:
        if stream is not None:
            stream.synchronize()
            return
        model = model if model is not None else self.model
        device = getattr(model, "device", None)
        if isinstance(device, torch.device) and device.type == "cuda":
            torch.cuda.synchronize(device)

    def _extract_instances(self, result: Any, crop_shape: tuple[int, int]):
        compact = bool(getattr(self, "compact_instance_masks", True))
        return extract_instances(result, crop_shape, self.min_component_area, compact=compact)

    def _measure_2d_wire_instances(self, instances, roi_boxes, crop_box):
        """Check each connected wire or thin component for bending."""
        output = []
        offset = np.asarray(crop_box[:2], dtype=np.int32)
        for instance in instances:
            class_name = str(instance.get("class_name", "")).casefold()
            if class_name not in {"wire", "thin"}:
                continue
            mask = np.asarray(instance.get("mask"), dtype=np.uint8)
            bounds = instance.get("_mask_bbox")
            if instance.get("_mask_is_crop"):
                cleaned, mask_offset = _geometry.clean_mask_crop(
                    mask, min_area=self.min_component_area, kernel_size=5,
                    bounds=bounds, full_shape=instance.get("_mask_full_shape"),
                )
            else:
                cleaned, mask_offset = _geometry.clean_mask_crop(
                    mask, min_area=self.min_component_area, kernel_size=5, bounds=bounds,
                )
            full_wire_offset = offset + mask_offset
            geom_2d = _mask_geometry(cleaned, offset=full_wire_offset, epsilon=2.0)
            remember_wire_cleaning(
                instance, mask, cleaned, mask_offset, self.min_component_area, 5,
                geometry_2d=((int(full_wire_offset[0]), int(full_wire_offset[1])), geom_2d),
            )
            bending = _geometry.measure_wire_bending(
                cleaned, roi_boxes, min_ratio=self.rectangle_ratio_threshold,
                mask_offset=mask_offset, output_offset=offset,
            )
            instance["bending_2d"] = bending
            instance["is_ok"] = bool(bending["is_ok"])
            instance["rectangle_ratio"] = float(bending["mask_ratio"])
            instance["rectangle"] = bending["rectangle"] or None
            output.append(
                {
                    "region_id": len(output) + 1,
                    "instance_id": int(instance["instance_id"]),
                    "class_name": str(instance["class_name"]),
                    "mask_2d": geom_2d,
                    "bending_2d": bending,
                }
            )
        return output


    @staticmethod
    def _prepare_chip_regions(chips):
        return JointGeometry._prepare_chip_regions(chips, fill=_filled_external_region)


    @staticmethod
    def _matching_chip(bond, chips):
        return JointGeometry._matching_chip(bond, chips, fill=_filled_external_region)


    def _public_2d_instances(self, instances, crop_box):
        snapshots = [dict(item) for item in instances]
        return self._instance_tasks.map(
            lambda item: self._public_2d_instance(item, crop_box), snapshots,
            timing_stage="public_2d_geometry_work_ms")

    def _public_2d_instance(
        self, instance: Dict[str, Any], crop_box: Sequence[int] | None = None
    ) -> Dict[str, Any]:
        """Serialize a cached pre-alignment YOLO instance for the 2D reply."""
        return _instance_geometry.public_instance(instance, crop_box or self.crop_roi, geometry=_mask_geometry)

    def release(self) -> None:
        self._instance_tasks.close()
        for resource in self._gpu_worker_resources[1:]:
            resource["inspector"].release()
        resource = None
        self._gpu_worker_resources = []
        self._gpu_worker_slots = queue.Queue()
        self.model = None
        self.model_path = None
        self.model_paths = {}
        self.config_path = None
        self._stage_2d_dir = None
        self.config = {}
        self.circle_crop_config = None
        self.silver_config = {}
        self.chip_alignment_config = {}
        self.chip_anomaly_config = {"configured": False}
        self.dynamic_affine_config = {}
        if self.chip_anomaly_inspector is not None:
            self.chip_anomaly_inspector.release()
        self.chip_anomaly_inspector = None
        with self._piece_cache_lock:
            self._piece_cache.clear()
        release_cuda_resources()

    @staticmethod
    def elapsed_ms(start: float) -> float:
        return (time.perf_counter() - start) * 1000.0


def _mask_geometry(
    mask: np.ndarray,
    offset: Sequence[int],
    epsilon: float,
) -> Dict[str, Any]:
    return _instance_geometry.mask_geometry(mask, offset, epsilon)


def _filled_external_region(mask: np.ndarray) -> np.ndarray:
    from algorithm.vision3d.measurement.joint_geometry import _filled_external_region as fill
    return fill(mask)


def _dict(value: Any, name: str) -> Dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object")
    return value


def _box(value: Any, name: str) -> tuple[int, int, int, int]:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError(f"{name} must contain four integers")
    box = tuple(int(item) for item in value)
    x1, y1, x2, y2 = box
    if x1 < 0 or y1 < 0 or x2 <= x1 or y2 <= y1:
        raise ValueError(f"{name} is invalid: {box}")
    return box

