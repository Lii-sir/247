"""Rectify YOLO chip masks and inspect the resulting crops with EfficientAD."""
from __future__ import annotations
from algorithm.runtime.timing import timed_call, note, cuda_sync_enabled

import math
import threading
import time
from pathlib import Path
from typing import Any, Dict, Sequence

import cv2
import numpy as np
import torch
import torch.nn.functional as torch_functional
from PIL import Image

from algorithm.vision2d.efficientad_models import EfficientAdModel


MULTISCALE_SCORE_METHOD = "masked_multiscale_normalized_topk_max"
SINGLE_SCALE_SCORE_METHOD = "masked_local_average_topk_mean"
TOP_SCORE_METHOD = "masked_pixel_max"


def validate_threshold(value: Any, model_names: set[str] | None = None):
    """Validate a scalar override or independently named model overrides."""
    if value is None:
        return None
    if isinstance(value, dict):
        result = {}
        for name, threshold in value.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("EfficientAD threshold model names must be non-empty strings")
            if model_names is not None and name not in model_names:
                raise ValueError(f"Unknown EfficientAD threshold model: {name}")
            if threshold is None or isinstance(threshold, dict):
                raise ValueError(f"EfficientAD threshold for {name} must be a finite non-negative number")
            result[name] = validate_threshold(threshold)
        return result
    if isinstance(value, bool):
        raise ValueError("EfficientAD threshold must be a finite non-negative number")
    try:
        threshold = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("EfficientAD threshold must be a finite non-negative number") from exc
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError("EfficientAD threshold must be a finite non-negative number")
    return threshold


def model_threshold(value: Any, name: str) -> float | None:
    """A missing named override falls back to this model's own calibration."""
    validated = validate_threshold(value)
    return validated.get(name) if isinstance(validated, dict) else validated


def validate_config(config: Dict[str, Any] | None) -> Dict[str, Any]:
    """Return the compact, validated production configuration."""
    if config is None or (isinstance(config, dict) and config.get("configured") is False):
        return {
            "configured": False,
            "chip_class": "chip",
            "device": "auto",
            "aspect_ratio_models": [],
            "padding_ratio": 0.02,
            "max_rotation_deg": 5.0,
            "score_mode": None,
            "score_pool_kernel": None,
            "threshold": None,
        }
    raw = dict(config)
    selection = raw.get("aspect_ratio_models")
    if not isinstance(selection, list) or not selection:
        raise ValueError(
            "chip_anomaly_2d.aspect_ratio_models must be a non-empty list of "
            "{range: [min, max], model: name} objects"
        )
    ranges = []
    for index, item in enumerate(selection):
        if not isinstance(item, dict):
            raise ValueError(
                f"chip_anomaly_2d.aspect_ratio_models[{index}] must be an object"
            )
        raw_range = item.get("range")
        # ``Detect2D`` and ``DetectBoard`` retain the validated form so it can
        # be exposed in diagnostics.  Keep validation idempotent when that
        # normalized object is handed to ``ChipAnomalyInspector``.
        if raw_range is None and "min" in item and "max" in item:
            raw_range = [item["min"], item["max"]]
        if not isinstance(raw_range, list) or len(raw_range) != 2:
            raise ValueError(
                f"chip_anomaly_2d.aspect_ratio_models[{index}].range must be [min, max]"
            )
        minimum, maximum = (float(value) for value in raw_range)
        model = str(item.get("model", "")).strip()
        if not model:
            raise ValueError(f"chip anomaly model is empty at index {index}")
        if not (math.isfinite(minimum) and math.isfinite(maximum)):
            raise ValueError(f"chip anomaly range is not finite at index {index}")
        if minimum <= 0 or maximum < minimum:
            raise ValueError(f"chip anomaly range is invalid at index {index}")
        ranges.append({"min": minimum, "max": maximum, "model": model})
    ranges.sort(key=lambda item: (item["min"], item["max"]))
    for previous, current in zip(ranges, ranges[1:]):
        if current["min"] < previous["max"]:
            raise ValueError(
                "chip_anomaly_2d aspect ratio ranges cannot overlap: "
                f"[{previous['min']}-{previous['max']}] and "
                f"[{current['min']}-{current['max']}]"
            )
    padding = float(raw.get("padding_ratio", 0.02))
    max_rotation = float(raw.get("max_rotation_deg", 5.0))
    if not math.isfinite(padding) or padding < 0 or padding > 0.5:
        raise ValueError("chip_anomaly_2d.padding_ratio must be in [0, 0.5]")
    if not math.isfinite(max_rotation) or not 0 <= max_rotation <= 45:
        raise ValueError("chip_anomaly_2d.max_rotation_deg must be in [0, 45]")
    score_mode = raw.get("score_mode")
    if score_mode is not None:
        score_mode = str(score_mode).strip().casefold().replace("_", "-")
        if score_mode not in {"pool+top", "pool-top", "pooltop"}:
            raise ValueError("chip_anomaly_2d.score_mode must be pool+top")
        score_mode = "pool+top"
    score_pool_kernel = raw.get("score_pool_kernel")
    if score_pool_kernel is not None:
        if isinstance(score_pool_kernel, bool) or int(score_pool_kernel) < 1 or int(score_pool_kernel) % 2 == 0:
            raise ValueError("chip_anomaly_2d.score_pool_kernel must be a positive odd integer")
        score_pool_kernel = int(score_pool_kernel)
    threshold = validate_threshold(raw.get("threshold"), {rule["model"] for rule in ranges})
    return {
        "configured": True,
        "chip_class": str(raw.get("chip_class", "chip")),
        "device": str(raw.get("device", "auto")),
        "padding_ratio": padding,
        "max_rotation_deg": max_rotation,
        "score_mode": score_mode,
        "score_pool_kernel": score_pool_kernel,
        "threshold": threshold,
        "aspect_ratio_models": ranges,
    }


class _InvalidChipGeometry(ValueError):
    def __init__(self, reason, message):
        super().__init__(message)
        self.reason = reason


def _rectified_chip_geometry(
    points: np.ndarray,
    padding: float,
    max_rotation_deg: float,
) -> tuple[np.ndarray, int, int, float, float, np.ndarray, np.ndarray]:
    """Compute chip rectification geometry without warping pixels yet."""
    rect = cv2.minAreaRect(points.astype(np.float32))
    (cx, cy), (rw, rh), angle = rect
    if rw <= 1 or rh <= 1:
        raise _InvalidChipGeometry("degenerate_rectangle", "degenerate chip rectangle")
    corners = cv2.boxPoints(rect).astype(np.float32)
    raw_angle = float((angle + 45.0) % 90.0 - 45.0)
    correction = float(np.clip(raw_angle, -max_rotation_deg, max_rotation_deg))
    ratio = float(max(rw, rh) / max(1.0, min(rw, rh)))
    scale = 1.0 + max(0.0, padding) * 2.0

    order = np.argsort(corners[:, 1] * 10000 + corners[:, 0])
    top = corners[order[:2]][np.argsort(corners[order[:2], 0])]
    bottom = corners[order[2:]][np.argsort(corners[order[2:], 0])[::-1]]
    source = np.array([top[0], top[1], bottom[0], bottom[1]], dtype=np.float32)
    center = np.array([cx, cy], dtype=np.float32)
    source = (source - center) * scale + center
    edge_width = float(np.linalg.norm(source[1] - source[0]))
    edge_height = float(np.linalg.norm(source[3] - source[0]))
    out_w, out_h = max(2, round(edge_width)), max(2, round(edge_height))
    destination = np.array(
        [[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(source, destination)
    return source, out_w, out_h, ratio, correction, corners, matrix


def rectified_chip_crop(
    image: np.ndarray,
    points: np.ndarray,
    padding: float,
    max_rotation_deg: float,
) -> tuple[np.ndarray, float, float, np.ndarray, np.ndarray]:
    """Perspective-rectify one chip using the same geometry as test_chip_crops.py."""
    _, out_w, out_h, ratio, correction, corners, matrix = _rectified_chip_geometry(
        points, padding, max_rotation_deg
    )
    crop = cv2.warpPerspective(
        image, matrix, (out_w, out_h), borderMode=cv2.BORDER_REPLICATE
    )
    return crop, ratio, correction, corners, matrix


def _chip_contour_points(
    mask: np.ndarray,
    offset: Sequence[int],
    *,
    bounds=None,
    compact: bool = False,
) -> np.ndarray:
    source = np.asarray(mask)
    binary = source if source.dtype == np.uint8 else (source > 0).astype(np.uint8)
    if compact:
        if bounds is None:
            raise _InvalidChipGeometry("insufficient_contour_points", "compact chip mask requires bounds")
        x, y, width, height = bounds
        patch = binary
    else:
        x, y, width, height = cv2.boundingRect(binary) if bounds is None else bounds
        patch = binary[y:y + height, x:x + width]
    if not width or not height:
        raise _InvalidChipGeometry("insufficient_contour_points", "chip mask has fewer than three contour points")
    contours, _ = cv2.findContours(
        patch, cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE, offset=(int(x), int(y)))
    contours = [contour for contour in contours if len(contour) >= 3]
    if not contours:
        raise _InvalidChipGeometry("insufficient_contour_points", "chip mask has fewer than three contour points")
    contour = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)
    contour += np.asarray(offset[:2], dtype=np.float32)
    return contour


def _resolve_device(requested: str) -> torch.device:
    text = requested.strip().lower()
    if text == "auto":
        text = "cuda:0" if torch.cuda.is_available() else "cpu"
    elif text.isdigit():
        text = f"cuda:{text}"
    device = torch.device(text)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("chip anomaly detection requires CUDA, but CUDA is unavailable")
    return device


_UINT8_TO_FLOAT32 = np.arange(256, dtype=np.float32) / 255.0


def _resize_chip_rgb(image_bgr: np.ndarray, image_size: int) -> np.ndarray:
    h, w = image_bgr.shape[:2]
    interp = cv2.INTER_AREA if (h > image_size or w > image_size) else cv2.INTER_LINEAR
    resized = cv2.resize(image_bgr, (image_size, image_size), interpolation=interp)
    return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)


def _tensor_from_resized_rgb(
    resized_rgb: np.ndarray, device: torch.device, cuda_lut: torch.Tensor | None = None
) -> torch.Tensor:
    if device.type == "cuda" and cuda_lut is not None:
        u8 = torch.from_numpy(np.ascontiguousarray(resized_rgb)).to(device)
        return cuda_lut[u8.to(torch.int32)].permute(2, 0, 1).unsqueeze(0).contiguous()
    chw = np.ascontiguousarray(np.transpose(_UINT8_TO_FLOAT32[resized_rgb], (2, 0, 1)))
    return torch.from_numpy(chw).unsqueeze(0).to(device)


def _preprocess(image_bgr: np.ndarray, image_size: int, device: torch.device) -> torch.Tensor:
    resized = _resize_chip_rgb(image_bgr, image_size)
    return _tensor_from_resized_rgb(resized, device)


def _pooled_topk(
    anomaly_map: torch.Tensor,
    kernel: int,
    topk_ratio: float,
    *,
    denom_cache: Dict[tuple[int, int, int], torch.Tensor] | None = None,
) -> tuple[float, torch.Tensor]:
    if kernel < 1 or kernel % 2 == 0:
        raise ValueError("EfficientAD pool kernels must be positive odd integers")
    padding = kernel // 2
    pooled_sum = torch_functional.avg_pool2d(
        anomaly_map, kernel_size=kernel, stride=1, padding=padding,
        divisor_override=1,
    )
    cache_key = (int(anomaly_map.shape[-2]), int(anomaly_map.shape[-1]), kernel)
    denom = denom_cache.get(cache_key) if denom_cache is not None else None
    if denom is None:
        valid = torch.ones_like(anomaly_map)
        denom = torch_functional.avg_pool2d(
            valid, kernel_size=kernel, stride=1, padding=padding,
            divisor_override=1,
        ).clamp_min(1)
        if denom_cache is not None:
            denom_cache[cache_key] = denom
    pooled = pooled_sum / denom
    values = pooled.reshape(-1)
    count = max(1, int(math.ceil(values.numel() * topk_ratio)))
    score = float(torch.topk(values, count, largest=True, sorted=False).values.mean())
    return score, pooled


def _scores_and_response(
    anomaly_map: torch.Tensor,
    calibration: Dict[str, Any],
    model_config: Dict[str, Any],
    score_mode: str | None = None,
    score_pool_kernel: int | None = None,
    threshold: float | None = None,
    *,
    denom_cache: Dict[tuple[int, int, int], torch.Tensor] | None = None,
) -> tuple[Dict[str, float], np.ndarray, np.ndarray, list[int]]:
    method = calibration.get("score_method") or {}
    method_name = method.get("name")
    runtime_mode = str(score_mode or model_config.get("score_mode") or "").strip().casefold()
    runtime_kernel = score_pool_kernel or model_config.get("score_pool_kernel")
    force_pool_top = runtime_mode in {"pool+top", "pool-top", "pooltop"}
    if force_pool_top:
        method_name = SINGLE_SCALE_SCORE_METHOD
        method = dict(method)
        method["pool_kernel"] = int(runtime_kernel or 7)
    threshold = _effective_threshold(calibration, force_pool_top, threshold)
    topk_ratio = float(method.get("topk_ratio", model_config.get("score_topk_ratio", 0.001)))

    if method_name == MULTISCALE_SCORE_METHOD:
        normalized_maps = []
        active_maps = []
        active_scales = []
        scores: Dict[str, float] = {"score_max": float(anomaly_map.max())}
        for value in method.get("pool_kernels", []):
            kernel = int(value)
            raw_score, pooled = _pooled_topk(
                anomaly_map, kernel, topk_ratio, denom_cache=denom_cache
            )
            reference = method["normalization"][str(kernel)]
            median = float(reference["median"])
            denominator = float(reference["denominator"])
            if denominator <= 0 or not math.isfinite(denominator):
                raise ValueError(f"invalid EfficientAD normalization for kernel {kernel}")
            normalized_score = max(0.0, (raw_score - median) / denominator)
            normalized_map = np.maximum(
                0.0,
                (pooled[0, 0].detach().cpu().numpy() - median) / denominator,
            ).astype(np.float32)
            scores[f"score_kernel_{kernel}"] = raw_score
            scores[f"score_normalized_kernel_{kernel}"] = normalized_score
            normalized_maps.append(normalized_map)
            if normalized_score > threshold:
                active_maps.append(normalized_map)
                active_scales.append(kernel)
        if not normalized_maps:
            raise ValueError("EfficientAD multiscale checkpoint has no pool kernels")
        score = max(scores[key] for key in scores if key.startswith("score_normalized_kernel_"))
        response = (
            np.maximum.reduce(active_maps) if active_maps
            else np.maximum.reduce(normalized_maps)
        )
        scores.update(score=score, score_topk=score)
        binary = response > max(0.0, threshold) if score > threshold else np.zeros_like(response, bool)
        return scores, response, binary, active_scales

    if method_name == SINGLE_SCALE_SCORE_METHOD:
        kernel = int(method.get("pool_kernel", model_config.get("score_pool_kernel", 21)))
        score, pooled = _pooled_topk(
            anomaly_map, kernel, topk_ratio, denom_cache=denom_cache
        )
        response = pooled[0, 0].detach().cpu().numpy().astype(np.float32)
        normalizations = method.get("normalization") or {}
        normalization = normalizations if "median" in normalizations else normalizations.get(str(kernel))
        if normalization:
            median = float(normalization["median"])
            denominator = float(normalization["denominator"])
            if denominator <= 0 or not math.isfinite(denominator):
                raise ValueError(f"invalid EfficientAD normalization for pool kernel {kernel}")
            score = max(0.0, (score - median) / denominator)
            response = np.maximum(0.0, (response - median) / denominator).astype(np.float32)
        scores = {"score": score, "score_topk": score, "score_max": float(anomaly_map.max())}
        binary = response > max(0.0, threshold) if score > threshold else np.zeros_like(response, bool)
        return scores, response, binary, [kernel] if score > threshold else []

    if method_name not in (None, TOP_SCORE_METHOD):
        raise ValueError(f"unsupported EfficientAD score method: {method_name}")
    raw_map = anomaly_map[0, 0].detach().cpu().numpy().astype(np.float32, copy=True)
    score = float(anomaly_map.max())
    binary = raw_map > max(0.0, threshold) if score > threshold else np.zeros_like(raw_map, bool)
    return {"score": score, "score_topk": score, "score_max": score}, raw_map, binary, [1] if score > threshold else []


def _effective_threshold(
    calibration: Dict[str, Any], pool_top: bool, override: float | None
) -> float:
    value = override if override is not None else (
        calibration.get("pool_top_threshold", calibration["threshold"])
        if pool_top else calibration["threshold"]
    )
    if isinstance(value, bool):
        raise ValueError("EfficientAD threshold must be a finite non-negative number")
    threshold = float(value)
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError("EfficientAD threshold must be a finite non-negative number")
    return threshold


def _component_boxes(binary: np.ndarray, params: Dict[str, Any]) -> list[list[int]]:
    if not np.any(binary):
        return []
    kernel_size = int(params.get("morph_kernel", 3))
    if kernel_size < 1 or kernel_size % 2 == 0:
        kernel_size = 3
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    cleaned = binary.astype(np.uint8) * 255
    opened = int(params.get("open_iterations", 1))
    closed = int(params.get("close_iterations", 1))
    if opened:
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel, iterations=opened)
    if closed:
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel, iterations=closed)
    count, _, stats, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    min_area = max(1, int(math.ceil(binary.size * float(params.get("min_area_ratio", 0.00002)))))
    boxes = []
    for index in range(1, count):
        if int(stats[index, cv2.CC_STAT_AREA]) < min_area:
            continue
        x, y = int(stats[index, cv2.CC_STAT_LEFT]), int(stats[index, cv2.CC_STAT_TOP])
        w, h = int(stats[index, cv2.CC_STAT_WIDTH]), int(stats[index, cv2.CC_STAT_HEIGHT])
        boxes.append([x, y, x + w, y + h])
    return boxes


def _map_box_to_image(
    box: Sequence[int],
    response_shape: Sequence[int],
    crop_shape: Sequence[int],
    inverse: np.ndarray,
) -> tuple[list[int], list[list[int]]]:
    rh, rw = int(response_shape[0]), int(response_shape[1])
    ch, cw = int(crop_shape[0]), int(crop_shape[1])
    x1, y1, x2, y2 = (int(value) for value in box)
    crop_box = [
        int(round(x1 * cw / rw)), int(round(y1 * ch / rh)),
        int(round(x2 * cw / rw)), int(round(y2 * ch / rh)),
    ]
    points = np.array([[
        [crop_box[0], crop_box[1]], [crop_box[2], crop_box[1]],
        [crop_box[2], crop_box[3]], [crop_box[0], crop_box[3]],
    ]], dtype=np.float32)
    mapped = cv2.perspectiveTransform(points, inverse)[0]
    return crop_box, np.rint(mapped).astype(int).tolist()


class _LoadedPredictor:
    def __init__(self, name: str, checkpoint: str, device: torch.device):
        self.name = name
        self.checkpoint = str(Path(checkpoint).resolve())
        saved = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
        if saved.get("format_version") != 1 or not saved.get("calibration"):
            raise ValueError(f"{name} is not a calibrated EfficientAD model.pt")
        config = dict(saved["config"])
        config.setdefault("model_size", "small")
        config.setdefault("backbone", f"pdn_{config['model_size']}")
        config.setdefault("resnet_architecture_version", 1)
        config.setdefault("resnet_feature_mode", "native")
        config.setdefault("resnet_teacher_output_activation", "relu")
        image_size = config.get("image_size")
        if isinstance(image_size, bool) or not isinstance(image_size, int) or image_size < 1:
            raise ValueError(f"{name} checkpoint has invalid image_size")
        self.config = config
        self.calibration = dict(saved["calibration"])
        self.category = str(saved.get("manifest", {}).get("category", name))
        self.image_size = image_size
        self.device = device
        self.model = EfficientAdModel(
            model_size=config["model_size"],
            backbone=config["backbone"],
            hard_loss_mode=config.get("hard_loss_mode", "global"),
            resnet_architecture_version=int(config.get("resnet_architecture_version", 1)),
            resnet_feature_mode=config.get("resnet_feature_mode"),
            resnet_teacher_output_activation=config.get("resnet_teacher_output_activation"),
        )
        self.model.load_state_dict(saved["model_state"], strict=True)
        self.model.to(device).eval()
        self._lock = threading.RLock()
        self._cuda_lut = torch.from_numpy(_UINT8_TO_FLOAT32).to(device) if device.type == "cuda" else None
        self._denom_cache: Dict[tuple[int, int, int], torch.Tensor] = {}

    def warmup(self) -> None:
        dummy = np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8)
        tensor = _tensor_from_resized_rgb(dummy, self.device, self._cuda_lut)
        with self._lock, torch.inference_mode():
            prediction = self.model(tensor)
            _scores_and_response(
                prediction.anomaly_map, self.calibration, self.config,
                denom_cache=self._denom_cache,
            )
        if self.device.type == "cuda":
            torch.cuda.current_stream(self.device).synchronize()

    def forward_resized(
        self,
        resized_rgb: np.ndarray,
        *,
        score_mode: str | None = None,
        score_pool_kernel: int | None = None,
        threshold: float | Dict[str, float] | None = None,
    ) -> Dict[str, Any]:
        active_mode = score_mode or self.config.get("score_mode")
        pool_top = str(active_mode or "").strip().casefold() in {"pool+top", "pool-top", "pooltop"}
        runtime_threshold = model_threshold(threshold, self.name)
        if runtime_threshold is None:
            runtime_threshold = model_threshold(self.config.get("threshold"), self.name)
        effective_threshold = _effective_threshold(
            self.calibration, pool_top, runtime_threshold
        )
        with self._lock, torch.inference_mode():
            tensor = timed_call(
                "efficientad_h2d_ms", _tensor_from_resized_rgb,
                resized_rgb, self.device, self._cuda_lut,
            )
            if cuda_sync_enabled() and self.device.type == "cuda":
                timed_call("efficientad_cuda_before_ms", torch.cuda.synchronize, self.device)
            prediction = timed_call("efficientad_forward_enqueue_ms", self.model, tensor)
            if cuda_sync_enabled() and self.device.type == "cuda":
                timed_call("efficientad_cuda_after_ms", torch.cuda.synchronize, self.device)
            scores, response, binary, active_scales = timed_call(
                "efficientad_score_and_response_ms", _scores_and_response,
                prediction.anomaly_map, self.calibration, self.config,
                score_mode, score_pool_kernel, runtime_threshold,
                denom_cache=self._denom_cache,
            )
        return {
            "scores": scores,
            "response": response,
            "binary": binary,
            "active_scales": active_scales,
            "effective_threshold": effective_threshold,
            "runtime_threshold": runtime_threshold,
            "pool_top": pool_top,
            "score_mode": score_mode,
            "score_pool_kernel": score_pool_kernel,
        }

    def forward_resized_batch(
        self,
        resized_rgbs: list[np.ndarray],
        thresholds: list[float | Dict[str, float] | None],
        *,
        score_mode: str | None = None,
        score_pool_kernel: int | None = None,
    ) -> list[Dict[str, Any]]:
        if len(resized_rgbs) == 1:
            return [self.forward_resized(
                resized_rgbs[0], score_mode=score_mode,
                score_pool_kernel=score_pool_kernel, threshold=thresholds[0],
            )]
        active_mode = score_mode or self.config.get("score_mode")
        pool_top = str(active_mode or "").strip().casefold() in {"pool+top", "pool-top", "pooltop"}
        resolved_thresholds = []
        for thr in thresholds:
            runtime_threshold = model_threshold(thr, self.name)
            if runtime_threshold is None:
                runtime_threshold = model_threshold(self.config.get("threshold"), self.name)
            effective_threshold = _effective_threshold(self.calibration, pool_top, runtime_threshold)
            resolved_thresholds.append((runtime_threshold, effective_threshold))
        with self._lock, torch.inference_mode():
            def _to_batch():
                stacked = np.stack([np.ascontiguousarray(img) for img in resized_rgbs], axis=0)
                if self.device.type == "cuda" and self._cuda_lut is not None:
                    u8 = torch.from_numpy(stacked).to(self.device)
                    return self._cuda_lut[u8.to(torch.int32)].permute(0, 3, 1, 2).contiguous()
                chw = np.ascontiguousarray(np.transpose(_UINT8_TO_FLOAT32[stacked], (0, 3, 1, 2)))
                return torch.from_numpy(chw).to(self.device)
            tensor = timed_call("efficientad_h2d_ms", _to_batch)
            if cuda_sync_enabled() and self.device.type == "cuda":
                timed_call("efficientad_cuda_before_ms", torch.cuda.synchronize, self.device)
            prediction = timed_call("efficientad_forward_enqueue_ms", self.model, tensor)
            if cuda_sync_enabled() and self.device.type == "cuda":
                timed_call("efficientad_cuda_after_ms", torch.cuda.synchronize, self.device)
            outputs = []
            for idx, (runtime_threshold, effective_threshold) in enumerate(resolved_thresholds):
                amap = prediction.anomaly_map[idx:idx + 1]
                scores, response, binary, active_scales = timed_call(
                    "efficientad_score_and_response_ms", _scores_and_response,
                    amap, self.calibration, self.config,
                    score_mode, score_pool_kernel, runtime_threshold,
                    denom_cache=self._denom_cache,
                )
                outputs.append({
                    "scores": scores,
                    "response": response,
                    "binary": binary,
                    "active_scales": active_scales,
                    "effective_threshold": effective_threshold,
                    "runtime_threshold": runtime_threshold,
                    "pool_top": pool_top,
                    "score_mode": score_mode,
                    "score_pool_kernel": score_pool_kernel,
                })
        return outputs

    def finalize_forward(self, forward_result: Dict[str, Any]) -> tuple[Dict[str, Any], Dict[str, Any]]:
        scores = forward_result["scores"]
        binary = forward_result["binary"]
        effective_threshold = forward_result["effective_threshold"]
        runtime_threshold = forward_result["runtime_threshold"]
        pool_top = forward_result["pool_top"]
        score_mode = forward_result["score_mode"]
        score_pool_kernel = forward_result["score_pool_kernel"]
        score = float(scores["score"])
        boxes = timed_call("efficientad_component_boxes_ms", _component_boxes, binary, self.config.get("localization", {}))
        return ({
            "model": self.name,
            "category": self.category,
            "score": score,
            "score_topk": float(scores["score_topk"]),
            "score_max": float(scores["score_max"]),
            "threshold": effective_threshold,
            "prediction": "NG" if score > effective_threshold else "OK",
            "decision_rule": "score > threshold",
            "is_ok": bool(score <= effective_threshold),
            "active_scales": forward_result["active_scales"],
            "score_mode": score_mode or self.config.get("score_mode") or self.calibration.get("score_method", {}).get("name"),
            "score_pool_kernel": score_pool_kernel or self.config.get("score_pool_kernel") or self.calibration.get("score_method", {}).get("pool_kernel"),
            "threshold_source": (
                "runtime_threshold" if runtime_threshold is not None else
                "pool_top_threshold" if pool_top and "pool_top_threshold" in self.calibration else
                "checkpoint_threshold"
            ),
        }, {
            "response": forward_result["response"],
            "binary": binary,
            "boxes": boxes,
            "display_max": float(self.calibration.get("display_max", max(1.0, effective_threshold))),
        })

    def predict(self, crop: np.ndarray, *, score_mode: str | None = None,
                score_pool_kernel: int | None = None,
                threshold: float | Dict[str, float] | None = None) -> tuple[Dict[str, Any], Dict[str, Any]]:
        resized = timed_call("efficientad_preprocess_ms", _resize_chip_rgb, crop, self.image_size)
        forward_result = self.forward_resized(
            resized, score_mode=score_mode,
            score_pool_kernel=score_pool_kernel, threshold=threshold,
        )
        return self.finalize_forward(forward_result)


class ChipAnomalyInspector:
    """Own both aspect-ratio-selected models and inspect all YOLO chip instances."""

    def __init__(self, config: Dict[str, Any] | None, model_paths: Dict[str, str]):
        self.config = validate_config(config)
        self.model_paths = dict(model_paths)
        self.device = _resolve_device(self.config["device"])
        self.predictors: Dict[str, _LoadedPredictor] = {}

    @property
    def enabled(self) -> bool:
        return bool(self.config.get("configured"))

    def load(self) -> Dict[str, float]:
        if not self.enabled:
            return {}
        timings = {}
        names = dict.fromkeys(rule["model"] for rule in self.config["aspect_ratio_models"])
        for name in names:
            path = self.model_paths.get(name)
            if not path:
                raise ValueError(f"model_path.{name} is required by chip_anomaly_2d")
            started = time.perf_counter()
            self.predictors[name] = _LoadedPredictor(name, path, self.device)
            timings[name] = (time.perf_counter() - started) * 1000.0
        return timings

    def warmup(self) -> Dict[str, float]:
        if not self.enabled:
            return {}
        timings = {}
        for name, predictor in self.predictors.items():
            started = time.perf_counter()
            predictor.warmup()
            timings[name] = (time.perf_counter() - started) * 1000.0
        return timings

    def _model_rule(self, aspect_ratio: float) -> Dict[str, Any]:
        # Ranges are sorted by their lower endpoint during validation. Shared
        # endpoints belong to the first matching range, preserving the short
        # model's existing selection at the 1.3 boundary.
        for rule in self.config["aspect_ratio_models"]:
            if rule["min"] <= aspect_ratio <= rule["max"]:
                return rule
        configured = ", ".join(
            f"[{rule['min']}-{rule['max']}]={rule['model']}"
            for rule in self.config["aspect_ratio_models"]
        )
        raise ValueError(
            f"chip aspect ratio {aspect_ratio:.4f} does not match a configured "
            f"EfficientAD model range ({configured})"
        )

    def _model_name(self, aspect_ratio: float) -> str:
        return str(self._model_rule(aspect_ratio)["model"])

    def prepare_inspection(
        self,
        image: np.ndarray,
        instances: list[Dict[str, Any]],
        crop_box: Sequence[int],
        *,
        threshold: float | Dict[str, float] | None = None,
        include_visualization: bool = False,
    ) -> Dict[str, Any]:
        """Run CPU-only contour, perspective rectification, and resize outside GPU locks."""
        if not self.enabled:
            return {"ready_output": {"enabled": False, "status": "disabled", "is_ok": None, "chips": []}}
        thresholds = validate_threshold(threshold, {rule["model"] for rule in self.config["aspect_ratio_models"]})
        chips = [
            item for item in instances
            if str(item.get("class_name", "")).casefold() == self.config["chip_class"].casefold()
            and isinstance(item.get("mask"), np.ndarray)
        ]
        if not chips:
            return {"ready_output": {"enabled": True, "status": "no_chip", "is_ok": False, "chips": []}}

        items, skipped = [], []
        for instance in chips:
            note("efficientad_chip_begin", instance_id=instance.get("instance_id"), cuda_sync=cuda_sync_enabled())
            try:
                points = timed_call("efficientad_chip_contour_ms", _chip_contour_points,
                    instance["mask"], crop_box[:2], bounds=instance.get("_mask_bbox"),
                    compact=bool(instance.get("_mask_is_crop")))
                source, out_w, out_h, ratio, correction, corners, matrix = _rectified_chip_geometry(
                    points, self.config["padding_ratio"], self.config["max_rotation_deg"],
                )
            except _InvalidChipGeometry as error:
                instance_id = int(instance.get("instance_id", 0))
                skipped.append(dict(instance_id=instance_id, reason=error.reason, message=str(error)))
                note("efficientad_chip_skipped", instance_id=instance_id, reason=error.reason)
                continue
            model_rule = self._model_rule(ratio)
            model_name = str(model_rule["model"])
            predictor = self.predictors.get(model_name)
            if predictor is None:
                raise RuntimeError(f"EfficientAD model {model_name!r} is not loaded")
            runtime_threshold = model_threshold(thresholds, model_name)
            if runtime_threshold is None:
                runtime_threshold = model_threshold(self.config.get("threshold"), model_name)
            image_size = int(predictor.image_size)
            crop = None
            resized = None
            # When visualization is not needed and downscale factor is modest (<=1.5x),
            # warp directly to (image_size, image_size) in one pass; otherwise warp + INTER_AREA resize.
            if (not include_visualization and isinstance(predictor, _LoadedPredictor)
                    and out_w <= image_size * 1.5 and out_h <= image_size * 1.5):
                def _direct_warp_rgb():
                    dst_sz = np.array(
                        [[0, 0], [image_size - 1, 0], [image_size - 1, image_size - 1], [0, image_size - 1]],
                        dtype=np.float32,
                    )
                    m_sz = cv2.getPerspectiveTransform(source, dst_sz)
                    warped_bgr = cv2.warpPerspective(
                        image, m_sz, (image_size, image_size),
                        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
                    )
                    return cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2RGB)
                resized = timed_call("efficientad_preprocess_ms", _direct_warp_rgb)
            else:
                crop = timed_call(
                    "efficientad_chip_rectify_ms", cv2.warpPerspective,
                    image, matrix, (out_w, out_h), borderMode=cv2.BORDER_REPLICATE,
                )
                if isinstance(predictor, _LoadedPredictor):
                    resized = timed_call("efficientad_preprocess_ms", _resize_chip_rgb, crop, image_size)
            items.append({
                "instance": instance,
                "crop": crop,
                "crop_shape": (out_h, out_w),
                "resized": resized,
                "ratio": ratio,
                "correction": correction,
                "corners": corners,
                "matrix": matrix,
                "model_rule": model_rule,
                "model_name": model_name,
                "image_size": image_size,
                "runtime_threshold": runtime_threshold,
            })
        if not items:
            output: Dict[str, Any] = {
                "enabled": True,
                "status": "skipped",
                "is_ok": None,
                "ratio_definition": "long_side / short_side",
                "aspect_ratio_models": [
                    {"range": [float(rule["min"]), float(rule["max"])], "model": str(rule["model"])}
                    for rule in self.config["aspect_ratio_models"]
                ],
                "chips": [],
            }
            if skipped:
                output["skipped_chips"] = skipped
            return {"ready_output": output}
        return {"items": items, "skipped": skipped}

    def infer_prepared(self, plan: Dict[str, Any]) -> None:
        """Execute only the GPU forward/scoring pass for prepared chips, batching same-model chips."""
        if "ready_output" in plan:
            return
        batched: Dict[str, list[Dict[str, Any]]] = {}
        legacy_items: list[Dict[str, Any]] = []
        for item in plan["items"]:
            model_name = item["model_name"]
            predictor = self.predictors.get(model_name)
            if predictor is None:
                raise RuntimeError(f"EfficientAD model {model_name!r} is not loaded")
            if isinstance(predictor, _LoadedPredictor) and item["resized"] is not None:
                batched.setdefault(model_name, []).append(item)
            else:
                legacy_items.append(item)
        for model_name, group in batched.items():
            predictor = self.predictors[model_name]
            results = timed_call(
                "efficientad_chip_predict_ms", predictor.forward_resized_batch,
                [it["resized"] for it in group],
                [it["runtime_threshold"] for it in group],
                score_mode=self.config.get("score_mode"),
                score_pool_kernel=self.config.get("score_pool_kernel"),
            )
            for item, forward_result in zip(group, results):
                item["forward_result"] = forward_result
        for item in legacy_items:
            predictor = self.predictors[item["model_name"]]
            item["legacy_result"] = timed_call(
                "efficientad_chip_predict_ms", predictor.predict,
                item["crop"],
                score_mode=self.config.get("score_mode"),
                score_pool_kernel=self.config.get("score_pool_kernel"),
                threshold=item["runtime_threshold"],
            )

    def finalize_inspection(
        self,
        plan: Dict[str, Any],
        *,
        include_visualization: bool = False,
    ) -> Dict[str, Any]:
        """Run CPU box extraction and coordinate inverse-mapping outside GPU locks."""
        if "ready_output" in plan:
            output = dict(plan["ready_output"])
            if include_visualization and output.get("enabled"):
                output["_visualizations"] = []
            return output
        results, visualizations = [], []
        for item in plan["items"]:
            instance = item["instance"]
            crop = item["crop"]
            crop_h, crop_w = item["crop_shape"] if "crop_shape" in item else crop.shape[:2]
            model_name = item["model_name"]
            model_rule = item["model_rule"]
            if "forward_result" in item:
                predictor = self.predictors[model_name]
                prediction, artifacts = predictor.finalize_forward(item["forward_result"])
            else:
                prediction, artifacts = item["legacy_result"]
            inverse = np.linalg.inv(item["matrix"])
            anomaly_boxes = []
            for box in artifacts["boxes"]:
                crop_xyxy, polygon = _map_box_to_image(
                    box, artifacts["response"].shape, (crop_h, crop_w), inverse
                )
                anomaly_boxes.append({
                    "crop_xyxy": crop_xyxy,
                    "image_polygon": polygon,
                })
            result = {
                "instance_id": int(instance.get("instance_id", 0)),
                "class_name": str(instance.get("class_name", "")),
                "model": model_name,
                "aspect_ratio": float(item["ratio"]),
                "model_aspect_ratio_range": [
                    float(model_rule["min"]), float(model_rule["max"])
                ],
                "rectification_angle_deg": float(item["correction"]),
                "rectangle": np.rint(item["corners"]).astype(int).tolist(),
                "rectified_size": [int(crop_w), int(crop_h)],
                "model_input_size": [item["image_size"], item["image_size"]],
                "anomaly_boxes": anomaly_boxes,
                **prediction,
            }
            instance["chip_anomaly_2d"] = result
            instance["is_ok"] = bool(instance.get("is_ok", True) and result["is_ok"])
            results.append(result)
            note("efficientad_chip_end", instance_id=instance.get("instance_id"), model=model_name)
            if include_visualization:
                visualizations.append({
                    "instance_id": result["instance_id"],
                    "crop": crop,
                    "response": artifacts["response"],
                    "binary": artifacts["binary"],
                    "boxes": artifacts["boxes"],
                    "display_max": artifacts["display_max"],
                    "result": result,
                })
        is_ok = all(entry["is_ok"] for entry in results) if results else None
        output = {
            "enabled": True,
            "status": "skipped" if is_ok is None else "ok" if is_ok else "anomaly",
            "is_ok": is_ok,
            "ratio_definition": "long_side / short_side",
            "aspect_ratio_models": [
                {
                    "range": [float(rule["min"]), float(rule["max"])],
                    "model": str(rule["model"]),
                }
                for rule in self.config["aspect_ratio_models"]
            ],
            "chips": results,
        }
        if plan["skipped"]:
            output["skipped_chips"] = plan["skipped"]
        if include_visualization:
            output["_visualizations"] = visualizations
        return output

    def inspect(
        self,
        image: np.ndarray,
        instances: list[Dict[str, Any]],
        crop_box: Sequence[int],
        *,
        include_visualization: bool = False,
        threshold: float | Dict[str, float] | None = None,
    ) -> Dict[str, Any]:
        plan = self.prepare_inspection(
            image, instances, crop_box, threshold=threshold, include_visualization=include_visualization
        )
        self.infer_prepared(plan)
        return self.finalize_inspection(plan, include_visualization=include_visualization)

    def release(self) -> None:
        self.predictors.clear()
