"""Model-free 3D mapping and height pipeline shared with the board detector."""
from __future__ import annotations
import sys
from functools import cache
from typing import Any, Dict, Sequence
import cv2
import numpy as np
from algorithm.vision3d.measurement.height_measurement import (HeightConfig, dilate_local_mask, dilate_mask,
    erode_wire_mask_in_place, erode_measurement_mask_crop, fit_chip_plane, fit_local_platform_plane,
    fit_platform_plane, height_points_to_board, map_platform_rois, measure_mask_height, measure_mask_heights,
    platform_samples, split_thin_mask)
from algorithm.vision3d.measurement.mask_coverage import MaskCoverage
from algorithm.vision3d.measurement.height_references import (chip_region, platform_region, reference_chips,
                                                            resolve_references)
from algorithm.vision3d.alignment.registration import align_crop_mask_to_depth
from algorithm.vision3d.alignment._affine_native import warp_mask_window
from algorithm.vision3d.alignment.mask_projection import CropMaskProjection
from transport.depth_input import depth_coordinate_space
from algorithm.execution.instance_tasks import InstanceTasks
from algorithm.runtime.defect_plan import (
    CHECKS_3D, CHIP_SOLDER_HEIGHT, PLATFORM_SOLDER_HEIGHT, WIRE_HEIGHT, evaluate_in_order,
)
from algorithm.runtime.timing import timed_call
from algorithm.vision2d import defect_geometry as _geometry
from algorithm.vision2d import mask_access as _mask_access
from algorithm.vision2d.instance_geometry import component_geometry, mask_geometry as _mask_geometry
from algorithm.vision2d.wire_preparation import cached_wire_cleaning


class JointGeometry:
    def __init__(self, instance_workers=1):
        self._joint_ops = sys.modules[__name__]
        self._instance_tasks = InstanceTasks(instance_workers, thread_name_prefix="joint-instance")
        self.height_config = HeightConfig()
        self.min_component_area = 100
        self.crop_roi = (0, 0, 1, 1)
        self.wire_rois = []

    @staticmethod
    def finalize_joint_piece(piece, entry):
        # Full 2D diagnostics are joined by the parent after both branches end.
        return piece

    def measure_registered_piece(self, piece_id: int, entry: Dict[str, Any],
                                 depth: np.ndarray, piece: Dict[str, Any],
                                 registration: Dict[str, Any],
                                 pitch_correction: Dict[str, Any] | None = None) -> Dict[str, Any]:
        """Consume the fitted matrix; own all mapped masks and measurement outputs."""
        y1, y2 = int(piece["y1"]), int(piece["y2"])
        local_depth = depth[y1:y2]
        if "_align_instances" in self.__dict__:
            aligned_masks = timed_call("mask_alignment_ms", self._align_instances,
                entry["instances"], local_depth.shape, registration, entry.get("crop_box", self.crop_roi))
            projection = None
        else:
            aligned_masks, projection = timed_call("mask_alignment_ms", self._align_instances_with_projection,
                entry["instances"], local_depth.shape, registration, entry.get("crop_box", self.crop_roi))
        options = {"height_order": entry["height_order"]} if "height_order" in entry else {}
        measurement = timed_call("height_measurement_ms", self._measure_piece,
            local_depth,
            aligned_masks,
            registration,
            crop_box=entry.get("crop_box", self.crop_roi),
            circle=entry.get("circle"),
            projection=projection,
            **options,
        )
        public_masks = timed_call("public_3d_geometry_ms", lambda: [self._public_instance(item) for item in aligned_masks])
        result = timed_call("height_points_to_board_ms", self._joint_ops.height_points_to_board, {
            "piece_id": piece_id,
            "image_2d_size": entry["image_shape"],
            "crop_2d": list(entry.get("crop_box", self.crop_roi)),
            "wire_rois_2d": [list(roi) for roi in entry.get("roi_boxes", self.wire_rois)],
            "wire_roi_checks": entry.get("wire_roi_checks", []),
            "depth_start_row": y1,
            "depth_end_row": y2,
            "pitch_correction": pitch_correction or {},
            "depth_coordinate_space": (piece.get("depth_coordinate_space")
                                       or self._joint_ops.depth_coordinate_space(pitch_correction or {})),
            "registration": registration,
            "is_ok": bool(
                measurement["is_ok"]
                and all(item.get("is_ok") is True for item in entry.get("wire_roi_checks", []))
            ),
            "reference_planes": measurement["reference_planes"],
            "wire_measurements": measurement["wire_measurements"],
            "solder_measurements": measurement["solder_measurements"],
            "masks": public_masks,
            **{key: measurement[key] for key in ("defect_checks_3d", "first_ng_check") if key in measurement},
        })
        return self.finalize_joint_piece(result, entry)

    def _align_instances_with_projection(self, instances, depth_shape, registration, crop_box=None):
        instances = list(instances)
        crop = tuple(crop_box or self.crop_roi)
        supported_shapes = [_mask_access.full_shape_of(item) for item in instances if self._projection_bounds(item) is not None]
        projection = None
        if len(supported_shapes) >= 2 and supported_shapes.count(supported_shapes[0]) >= 2:
            projection = timed_call("mask_projection_table_ms", CropMaskProjection.make,
                                    supported_shapes[0], crop, depth_shape, registration)
        aligned = self._instance_tasks.map(
            lambda item: self._align_instance(item, depth_shape, registration, crop, projection),
            instances, timing_stage="instance_alignment_work_ms",
        )
        return aligned, projection

    def _align_instances(self, instances, depth_shape, registration, crop_box=None):
        aligned, _ = self._align_instances_with_projection(instances, depth_shape, registration, crop_box)
        return aligned

    @staticmethod
    def _projection_bounds(instance):
        mask = instance.get("mask")
        bounds = instance.get("_mask_bbox")
        if (instance.get("_mask_binary_255") is not True or bounds is None
                or not isinstance(mask, np.ndarray) or mask.ndim != 2 or mask.dtype != np.uint8):
            return None
        left, top, width, height = bounds
        if instance.get("_mask_is_crop"):
            if mask.shape != (height, width):
                return None
            full_h, full_w = _mask_access.full_shape_of(instance)
        else:
            full_h, full_w = mask.shape
        if 0 <= left < left + width <= full_w and 0 <= top < top + height <= full_h:
            return bounds
        return None

    def _align_instance(
        self,
        instance: Dict[str, Any],
        depth_shape: tuple[int, int],
        registration: Dict[str, Any],
        crop_box: Sequence[int] | None = None,
        projection: CropMaskProjection | None = None,
    ) -> Dict[str, Any]:
        is_compact = bool(instance.get("_mask_is_crop"))
        raw_mask = instance["mask"]
        crop_box = tuple(crop_box or self.crop_roi)
        bounds = self._projection_bounds(instance) if projection is not None else None
        full_shape = _mask_access.full_shape_of(instance) if is_compact else raw_mask.shape
        if bounds is not None and full_shape == projection.source_shape:
            aligned, offset = projection.warp_local(raw_mask, bounds, compact=is_compact)
            mask_3d = aligned
            mask_2d_store = raw_mask
            mask_2d_is_crop = is_compact
        else:
            crop_mask = _mask_access.full_of(instance) if is_compact else raw_mask
            aligned = self._joint_ops.align_crop_mask_to_depth(
                crop_mask, crop_box, depth_shape, registration,
                binary_255=instance.get("_mask_binary_255") is True,
            )
            mask_3d, offset = aligned, (0, 0)
            mask_2d_store = crop_mask
            mask_2d_is_crop = False
        mask_3d_local = (
            {"area_px": 0, "bounding_box": [], "contours": []}
            if not mask_3d.size
            else self._joint_ops._mask_geometry(mask_3d, offset=offset, epsilon=1.0)
        )
        return {
            **instance,
            "mask_2d": (
                instance["_mask_2d_geometry"]
                if isinstance(instance.get("_mask_2d_geometry"), dict)
                else component_geometry(instance, crop_box[:2], epsilon=2.0, geometry=self._joint_ops._mask_geometry)
            ),
            "mask_3d_local": mask_3d_local,
            "_mask_2d_array": mask_2d_store,
            "_mask_2d_is_crop": mask_2d_is_crop,
            "_mask_3d_array": aligned,
            "_mask_3d_offset": offset,
            "_mask_3d_shape": depth_shape,
        }

    def _measure_piece(
        self,
        depth: np.ndarray,
        instances: list[Dict[str, Any]],
        registration: Dict[str, Any],
        crop_box: Sequence[int] | None = None,
        circle: Sequence[float] | None = None,
        *, height_order: tuple[str, ...] | None = None,
        projection: CropMaskProjection | None = None,
    ) -> Dict[str, Any]:
        """Measure every detected wire/thin/bond, without a target-selection ROI.

        ``thin`` is both a wire and two solder joints: its first and last
        principal-axis 2 percent are measured as solder and the middle 96
        percent is measured as a wire.  Every reference plane is fitted after
        removing the complete aligned semantic mask union.  The chip itself
        is kept in the input region while fitting its own plane, but all
        other semantic masks are excluded.
        """
        crop_box = tuple(crop_box or self.crop_roi)
        chips = [item for item in instances if item["class_name"].lower() == "chip"]
        coverage = timed_call("height_mask_coverage_ms", MaskCoverage, instances, depth.shape) if chips else None
        need_full_exclusion = self.height_config.reference_mode != "roi_overlap"
        if need_full_exclusion:
            if coverage is None:
                semantic_exclusion = timed_call("height_semantic_exclusion_ms", self._semantic_exclusion_mask,
                                                instances, depth.shape)
            else:
                semantic_exclusion = timed_call("height_semantic_exclusion_ms", coverage.platform_exclusion,
                                                self.height_config.semantic_exclusion_dilation_px)
        else:
            semantic_exclusion = None
        platform_plane = None
        roi_mask = None
        roi_bounds = None
        samples = None
        platform_diagnostics: Dict[str, Any] = {
            "status": "not_configured", "error": "platform_roi_offsets is empty",
            "boxes_2d": [], "polygons_3d_local": [],
            "sampling_mask_3d_local": {"area_px": 0, "bounding_box": [], "contours": []},
        }
        try:
            if self.height_config.platform_roi_offsets:
                if circle is None:
                    raise ValueError("detected 2D circle is unavailable")
                if registration.get("is_valid") is False:
                    raise ValueError("2D/3D registration is invalid")
                if registration.get("is_valid") is not True:
                    raise ValueError("piece affine registration is invalid")
                roi_mask, boxes, polygons = self._joint_ops.map_platform_rois(
                    circle, self.height_config.platform_roi_offsets,
                    registration, depth.shape,
                )
                dh, dw = depth.shape
                if polygons:
                    pts = np.rint(np.concatenate(polygons, axis=0)).astype(np.int32)
                    px0 = max(0, int(pts[:, 0].min()))
                    py0 = max(0, int(pts[:, 1].min()))
                    px1 = min(dw, int(pts[:, 0].max()) + 1)
                    py1 = min(dh, int(pts[:, 1].max()) + 1)
                    roi_bounds = (px0, py0, max(0, px1 - px0), max(0, py1 - py0))
                else:
                    roi_bounds = (0, 0, 0, 0)
                if semantic_exclusion is not None:
                    platform_excl = semantic_exclusion
                elif coverage is not None:
                    platform_excl = timed_call(
                        "height_semantic_exclusion_ms", coverage.platform_exclusion_local,
                        roi_bounds, self.height_config.semantic_exclusion_dilation_px,
                    )
                else:
                    platform_excl = timed_call(
                        "height_semantic_exclusion_ms", self._semantic_exclusion_mask,
                        instances, depth.shape,
                    )
                samples = timed_call("height_platform_samples_ms", platform_samples,
                                     depth, self.height_config, roi_mask, platform_excl,
                                     roi_bounds=roi_bounds, local_only=True)
                local_sampling, roi_area, _ = samples
                rx, ry, rw, rh = roi_bounds
                if rw and rh:
                    candidate_points = int(np.count_nonzero(local_sampling))
                    sampling_geometry = (
                        {"area_px": 0, "bounding_box": [], "contours": []}
                        if candidate_points == 0
                        else self._joint_ops._mask_geometry(
                            local_sampling, offset=(rx, ry), epsilon=1.0
                        )
                    )
                else:
                    candidate_points = 0
                    sampling_geometry = {"area_px": 0, "bounding_box": [], "contours": []}
                platform_diagnostics.update(
                    boxes_2d=boxes, polygons_3d_local=polygons,
                    roi_area_px=roi_area,
                    candidate_points=candidate_points,
                    sampling_mask_3d_local=sampling_geometry,
                )
        except ValueError as exc:
            platform_diagnostics.update(status="invalid", error=str(exc))
        chip_planes = {}

        @cache
        def prepare_thin():
            timed_call("height_prepare_thin_ms", self._prepare_thin_parts, instances)

        routes = None
        if self.height_config.reference_mode == "roi_overlap" and instances:
            prepare_thin()
            region = platform_region(crop_box, platform_diagnostics["boxes_2d"])
            chip_regions = {
                chip["instance_id"]: chip_region(
                    chip["_mask_2d_array"], chip.get("_mask_bbox"),
                    compact=True, mask_is_crop=bool(chip.get("_mask_2d_is_crop")),
                )
                for chip in chips
            }
            routes = {}
            if height_order is None or WIRE_HEIGHT in height_order:
                for item in instances:
                    kind = item["class_name"].lower()
                    if kind in {"wire", "thin"}:
                        key = "_thin_wire_mask_2d" if kind == "thin" else "_mask_2d_array"
                        bounds_2d = item.get("_thin_wire_bbox") if kind == "thin" else item.get("_mask_bbox")
                        is_crop = bool(item.get("_thin_is_crop") if kind == "thin" else item.get("_mask_2d_is_crop"))
                        outer = item.get("_mask_bbox")
                        mask_offset = (int(outer[0]), int(outer[1])) if is_crop and outer is not None else (0, 0)
                        routes[item["instance_id"], "wire"] = reference_chips(
                            item[key], region, chip_regions, bounds_2d or outer, mask_offset=mask_offset
                        )
            if height_order is None or any(check in height_order for check in (CHIP_SOLDER_HEIGHT, PLATFORM_SOLDER_HEIGHT)):
                for item, endpoint, mask in self._solder_jobs(instances):
                    solder_bounds = self._solder_2d_bounds(item, endpoint, mask)
                    solder_offset = self._solder_2d_offset(item, endpoint)
                    ids = reference_chips(mask, region, chip_regions, solder_bounds, mask_offset=solder_offset)
                    check = CHIP_SOLDER_HEIGHT if ids else PLATFORM_SOLDER_HEIGHT
                    if height_order is None or check in height_order:
                        routes[item["instance_id"], endpoint] = ids
            needed = {chip_id for ids in routes.values() for chip_id in (ids or ())}
            chip_planes.update(self._fit_chip_planes(depth, [c for c in chips if c["instance_id"] in needed], coverage))

        if roi_mask is not None:
            if routes is not None and () not in routes.values():
                platform_diagnostics.update(status="not_required", error=None)
            else:
                try:
                    platform_plane = timed_call("height_fit_platform_plane_ms", self._joint_ops.fit_platform_plane,
                        depth, self.height_config, roi_mask, exclude_mask=semantic_exclusion,
                        samples=samples, roi_bounds=roi_bounds)
                    platform_diagnostics.update(status="ok", error=None)
                except ValueError as exc:
                    platform_diagnostics.update(status="invalid", error=str(exc))

        references = None if routes is None else resolve_references(routes, platform_plane, chip_planes)

        def measure_wires():
            prepare_thin()
            options = {} if references is None else {"references": references}
            return timed_call("height_wire_regions_ms", self._measure_wire_regions,
                depth, instances, registration, platform_plane, crop_box=crop_box, prepare_thin=False, **options)

        def measure_solders(jobs):
            options = {} if references is None else {"references": references}
            if projection is not None and "_measure_solder_task" not in self.__dict__:
                options["projection"] = projection
            return timed_call("height_solder_wall_ms", self._map_height_jobs,
                lambda job: self._measure_solder_task(job, depth, registration, chips, chip_planes,
                    platform_plane, semantic_exclusion, crop_box, **options),
                jobs, depth=depth, instance_and_part=lambda job: job[:2], references=references,
                timing_stage="height_solder_work_ms")

        @cache
        def solder_groups():
            prepare_thin()
            if routes is None:
                timed_call("height_prepare_chip_regions_ms", self._prepare_chip_regions, chips)
            groups = {CHIP_SOLDER_HEIGHT: [], PLATFORM_SOLDER_HEIGHT: []}
            for job in self._solder_jobs(instances):
                if routes is None:
                    _, inside = self._matching_chip({"_mask_2d_array": job[2]}, chips)
                else:
                    key = (job[0]["instance_id"], job[1])
                    if key not in routes:
                        continue
                    inside = bool(routes[key])
                groups[CHIP_SOLDER_HEIGHT if inside else PLATFORM_SOLDER_HEIGHT].append(job)
            return groups

        summary = {}
        if height_order is None:
            if routes is None:
                timed_call("height_prepare_chip_regions_ms", self._prepare_chip_regions, chips)
                chip_planes.update(self._fit_chip_planes(depth, chips, coverage))
            wire_measurements = measure_wires()
            solder_measurements = measure_solders(self._solder_jobs(instances))
            measurements = wire_measurements + solder_measurements
            is_ok = bool(measurements) and all(item["height_3d"].get("is_ok") for item in measurements)
        else:
            wire_measurements, solder_measurements = [], []

            def run_check(name):
                if name == WIRE_HEIGHT:
                    measured = measure_wires()
                else:
                    jobs = solder_groups()[name]
                    if routes is None and name == CHIP_SOLDER_HEIGHT and jobs:
                        chip_planes.update(self._fit_chip_planes(depth, chips, coverage))
                    measured = measure_solders(jobs)
                if name == WIRE_HEIGHT:
                    wire_measurements.extend(measured)
                else:
                    solder_measurements.extend(measured)
                passed = bool(measured) and all(item["height_3d"].get("is_ok") is True for item in measured)
                return {"enabled": True, "status": "ok" if passed else "ng", "is_ok": passed}

            checks = {name: (lambda name=name: run_check(name)) for name in CHECKS_3D}
            summary["defect_checks_3d"], first_ng = evaluate_in_order(
                height_order, checks, short_circuit=False)
            is_ok = first_ng is None
            if first_ng is not None:
                summary["first_ng_check"] = first_ng

        wire_by_instance = {int(item["instance_id"]): item for item in wire_measurements}
        bond_by_instance = {item["source_instance_id"]: item for item in solder_measurements
                            if item["endpoint"] == "bond"}
        # All child tasks have finished. Only this parent updates instances.
        for instance in instances:
            class_name = instance["class_name"].lower()
            if class_name in {"thin", "wire"}:
                wire_result = wire_by_instance.get(int(instance["instance_id"]))
                instance["height_3d"] = wire_result["height_3d"] if wire_result is not None else None
            elif class_name == "bond":
                solder_result = bond_by_instance.get(instance["instance_id"])
                instance["height_3d"] = solder_result["height_3d"] if solder_result is not None else None
                if solder_result is not None:
                    instance["bond_location"] = solder_result["location"]
                    instance["reference_instance_id"] = solder_result["reference_instance_id"]
                    instance["chip_inside"] = solder_result["chip_inside"]
            elif class_name == "chip":
                instance["height_3d"] = None
                instance["plane_3d"] = chip_planes.get(instance["instance_id"])
            else:
                instance["height_3d"] = None

        return {
            "is_ok": is_ok,
            **summary,
            "wire_measurements": wire_measurements,
            "solder_measurements": solder_measurements,
            "reference_planes": {
                "wire_platform": platform_plane,
                "platform_roi": platform_diagnostics,
                "chips": [
                    {
                        "instance_id": chip["instance_id"],
                        "plane": chip_planes.get(chip["instance_id"]),
                    }
                    for chip in chips
                ],
            },
        }

    def _fit_single_chip_plane(self, depth, chip, coverage):
        chip_id = chip["instance_id"]
        mask = chip["_mask_3d_array"]
        mask_offset = chip.get("_mask_3d_offset")
        bounds = self._measurement_bounds(chip.get("mask_3d_local"))
        if bounds is None:
            rx, ry, rw, rh = cv2.boundingRect(mask) if mask.size else (0, 0, 0, 0)
            ox, oy = (int(mask_offset[0]), int(mask_offset[1])) if mask_offset is not None else (0, 0)
            bounds = (ox + rx, oy + ry, rw, rh)
        if not bounds[2] or not bounds[3]:
            return chip_id, None
        try:
            exclusion = timed_call("height_chip_exclusion_ms", coverage.chip_exclusion,
                chip_id, bounds, self.height_config.semantic_exclusion_dilation_px)
            extra = (
                {"mask_offset": mask_offset}
                if mask_offset is not None and (mask_offset != (0, 0) or mask.shape != depth.shape)
                else {}
            )
            plane = timed_call("height_fit_chip_plane_ms", self._joint_ops.fit_chip_plane,
                depth, mask, self.height_config, exclude_mask=exclusion, bounds=bounds, **extra)
            return chip_id, plane
        except ValueError:
            return chip_id, None

    def _fit_chip_planes(self, depth, chips, coverage):
        if not chips:
            return {}
        if len(chips) == 1 or self._instance_tasks.workers <= 1:
            return dict(self._fit_single_chip_plane(depth, chip, coverage) for chip in chips)
        pairs = self._instance_tasks.map(
            lambda chip: self._fit_single_chip_plane(depth, chip, coverage),
            chips,
            timing_stage="height_fit_chip_planes_work_ms",
        )
        return dict(pairs)

    @staticmethod
    def _solder_jobs(instances):
        for instance in instances:
            class_name = instance["class_name"].lower()
            if class_name == "thin":
                for endpoint, mask in zip(("start", "end"), instance["_thin_solder_masks_2d"]):
                    yield instance, endpoint, mask
            elif class_name == "bond":
                yield instance, "bond", instance["_mask_2d_array"]

    def _semantic_exclusion_mask(
        self,
        instances: Sequence[Dict[str, Any]],
        shape: tuple[int, int],
        skip_instance_id: int | None = None,
    ) -> np.ndarray:
        """Return a dilated union of all aligned YOLO masks."""
        union = np.zeros(shape, dtype=np.uint8)
        for item in instances:
            if skip_instance_id is not None and item.get("instance_id") == skip_instance_id:
                continue
            raw_mask = item.get("_mask_3d_array")
            if raw_mask is None:
                continue
            mask = np.asarray(raw_mask, dtype=np.uint8)
            if mask.ndim != 2:
                continue
            mask_offset = item.get("_mask_3d_offset")
            if mask_offset is not None:
                full_shape = item.get("_mask_3d_shape")
                if full_shape is not None and tuple(full_shape) != shape:
                    continue
                ox, oy = int(mask_offset[0]), int(mask_offset[1])
                bounds = (item.get("mask_3d_local") or {}).get("bounding_box")
                if bounds is not None and not len(bounds):
                    continue
                if bounds is not None:
                    left, top, right, bottom = (int(v) for v in bounds)
                else:
                    left, top, right, bottom = ox, oy, ox + mask.shape[1], oy + mask.shape[0]
                left, top = max(left, ox, 0), max(top, oy, 0)
                right = min(right, ox + mask.shape[1], shape[1])
                bottom = min(bottom, oy + mask.shape[0], shape[0])
                if left < right and top < bottom:
                    region = np.s_[top:bottom, left:right]
                    np.maximum(union[region], mask[top - oy:bottom - oy, left - ox:right - ox], out=union[region])
            elif mask.shape == shape:
                # Reuse bounds computed from this aligned mask for the response.
                bounds = (item.get("mask_3d_local") or {}).get("bounding_box")
                if bounds is None:
                    np.maximum(union, mask, out=union)
                elif bounds:
                    left, top, right, bottom = bounds
                    region = np.s_[top:bottom, left:right]
                    np.maximum(union[region], mask[region], out=union[region])
        return self._joint_ops.dilate_mask(union, self.height_config.semantic_exclusion_dilation_px)

    @staticmethod
    def _prepare_chip_regions(chips, *, fill=None):
        # Refresh once per piece; ownership workers never populate caches.
        for chip in chips:
            mask = _mask_access.full_of(chip) if chip.get("_mask_2d_is_crop") else chip["_mask_2d_array"]
            region = (fill or _filled_external_region)(mask)
            chip["_filled_chip_region_2d"] = region
            chip["_filled_chip_area_2d"] = int(np.count_nonzero(region))

    @staticmethod
    def _solder_2d_offset(instance, endpoint):
        is_crop = bool(instance.get("_mask_2d_is_crop") if endpoint == "bond" else instance.get("_thin_is_crop"))
        if is_crop:
            outer = instance.get("_mask_bbox")
            if outer is not None:
                return (int(outer[0]), int(outer[1]))
        return (0, 0)

    @staticmethod
    def _solder_2d_bounds(instance, endpoint, mask_2d):
        if endpoint == "bond":
            return instance.get("_mask_bbox")
        bboxes = instance.get("_thin_solder_bboxes")
        masks = instance.get("_thin_solder_masks_2d")
        if bboxes and masks:
            for candidate, box in zip(masks, bboxes):
                if candidate is mask_2d:
                    return box
        return instance.get("_mask_bbox")

    def _measure_solder_task(self, job, depth, registration, chips, chip_planes,
                             platform_plane, semantic_exclusion, crop_box, *,
                             references=None, projection: CropMaskProjection | None = None):
        instance, endpoint, mask_2d = job
        bounds_2d = self._solder_2d_bounds(instance, endpoint, mask_2d)
        bounds_3d_hint = None
        mask_3d_offset = (0, 0)
        if endpoint == "bond":
            mask_3d = instance["_mask_3d_array"]
            mask_3d_offset = instance.get("_mask_3d_offset", (0, 0))
        else:
            # split_thin_mask creates its own uint8 0/255 endpoint masks.
            radius = self.height_config.thin_solder_search_dilation_px
            is_thin_crop = bool(instance.get("_thin_is_crop"))
            source_shape = _mask_access.full_shape_of(instance) if is_thin_crop else mask_2d.shape
            if (projection is not None and bounds_2d is not None
                    and bounds_2d[2] > 0 and bounds_2d[3] > 0
                    and source_shape == projection.source_shape):
                if is_thin_crop:
                    ox_2d, oy_2d = self._solder_2d_offset(instance, endpoint)
                    bx, by, bw, bh = bounds_2d
                    src_patch = mask_2d[by - oy_2d:by - oy_2d + bh, bx - ox_2d:bx - ox_2d + bw]
                    warped_local, warped_offset = projection.warp_local(src_patch, bounds_2d, compact=True)
                else:
                    warped_local, warped_offset = projection.warp_local(mask_2d, bounds_2d, compact=False)
                if self._joint_ops.dilate_mask is dilate_mask:
                    mask_3d, mask_3d_offset = dilate_local_mask(warped_local, warped_offset, depth.shape, radius)
                    if mask_3d.size:
                        rx, ry, rw, rh = cv2.boundingRect(mask_3d)
                        bounds_3d_hint = (
                            (mask_3d_offset[0] + rx, mask_3d_offset[1] + ry, rw, rh)
                            if rw and rh else (0, 0, 0, 0)
                        )
                    else:
                        bounds_3d_hint = (0, 0, 0, 0)
                else:
                    full_warped = np.zeros(depth.shape, dtype=np.uint8)
                    wx0, wy0 = warped_offset
                    if warped_local.size:
                        full_warped[wy0:wy0 + warped_local.shape[0], wx0:wx0 + warped_local.shape[1]] = warped_local
                    mask_3d = self._joint_ops.dilate_mask(
                        full_warped, radius, bounds=(wx0, wy0, warped_local.shape[1], warped_local.shape[0])
                    )
                    mask_3d_offset = (0, 0)
                    wx1, wy1 = wx0 + warped_local.shape[1], wy0 + warped_local.shape[0]
                    if wx0 < wx1 and wy0 < wy1:
                        dx0, dy0 = max(0, wx0 - radius), max(0, wy0 - radius)
                        dx1 = min(depth.shape[1], wx1 + radius)
                        dy1 = min(depth.shape[0], wy1 + radius)
                        rx, ry, rw, rh = cv2.boundingRect(mask_3d[dy0:dy1, dx0:dx1])
                        bounds_3d_hint = (dx0 + rx, dy0 + ry, rw, rh) if rw and rh else (0, 0, 0, 0)
                    else:
                        bounds_3d_hint = (0, 0, 0, 0)
            else:
                if is_thin_crop:
                    ox_2d, oy_2d = self._solder_2d_offset(instance, endpoint)
                    full_2d = np.zeros(source_shape, dtype=np.uint8)
                    full_2d[oy_2d:oy_2d + mask_2d.shape[0], ox_2d:ox_2d + mask_2d.shape[1]] = mask_2d
                    align_src = full_2d
                else:
                    align_src = mask_2d
                mask_3d = self._joint_ops.align_crop_mask_to_depth(
                    align_src, crop_box, depth.shape, registration, binary_255=True)
                # Expand after mapping: this radius is measured in depth pixels.
                mask_3d = self._joint_ops.dilate_mask(mask_3d, radius)
                mask_3d_offset = (0, 0)
        options = {} if references is None else {"references": references}
        if "_measure_solder" not in self.__dict__:
            if bounds_3d_hint is not None:
                options["bounds_3d"] = bounds_3d_hint
            if mask_3d_offset != (0, 0) or mask_3d.shape != depth.shape:
                options["mask_3d_offset"] = mask_3d_offset
        return timed_call("height_solder_ms", self._measure_solder,
            depth, mask_2d, mask_3d, instance, endpoint, chips, chip_planes,
            platform_plane, semantic_exclusion, crop_box, **options)

    def _measure_solder(
        self,
        depth: np.ndarray,
        mask_2d: np.ndarray,
        mask_3d: np.ndarray,
        instance: Dict[str, Any],
        endpoint: str,
        chips: list[Dict[str, Any]],
        chip_planes: Dict[int, Dict[str, Any] | None],
        platform_plane: Dict[str, Any] | None,
        semantic_exclusion: np.ndarray,
        crop_box: Sequence[int],
        *, references=None, bounds_3d=None, mask_3d_offset=(0, 0),
    ) -> Dict[str, Any]:
        # Solder masks may alias instance masks: erode only an independent bbox.
        mask_2d_bounds = self._solder_2d_bounds(instance, endpoint, mask_2d)
        mask_2d_offset = self._solder_2d_offset(instance, endpoint)
        erode_px = (self.height_config.bond_measurement_erode_px
                    if endpoint == "bond" else self.height_config.thin_solder_measurement_erode_px)
        ox3, oy3 = int(mask_3d_offset[0]), int(mask_3d_offset[1])
        bounds = (
            self._measurement_bounds(instance.get("mask_3d_local"), (ox3, oy3))
            if endpoint == "bond"
            else (
                None if bounds_3d is None
                else (bounds_3d[0] - ox3, bounds_3d[1] - oy3, bounds_3d[2], bounds_3d[3])
            )
        )
        if not mask_3d.size or (bounds is not None and (bounds[2] <= 0 or bounds[3] <= 0)):
            measurement_mask = np.zeros((1, 1), dtype=np.uint8)
            measurement_offset = (ox3, oy3)
        else:
            measurement_mask, local_erode_offset = self._joint_ops.erode_measurement_mask_crop(
                mask_3d, erode_px, bounds=bounds)
            measurement_offset = (local_erode_offset[0] + ox3, local_erode_offset[1] + oy3)
        if references is None:
            if mask_2d_offset != (0, 0):
                full_h, full_w = _mask_access.full_shape_of(instance)
                full_2d = np.zeros((full_h, full_w), dtype=mask_2d.dtype)
                full_2d[mask_2d_offset[1]:mask_2d_offset[1] + mask_2d.shape[0],
                        mask_2d_offset[0]:mask_2d_offset[0] + mask_2d.shape[1]] = mask_2d
                match_mask_2d = full_2d
            else:
                match_mask_2d = mask_2d
            chip, inside = self._matching_chip({"_mask_2d_array": match_mask_2d}, chips)
            if chip is not None and inside:
                reference_instance_id = chip["instance_id"]
                plane = chip_planes.get(reference_instance_id)
                reference = location = "chip"
                max_height = self.height_config.max_solder_chip_height_mm
            else:
                try:
                    plane_extra = (
                        {"mask_offset": (ox3, oy3)}
                        if (ox3 or oy3 or mask_3d.shape != depth.shape)
                        and self._joint_ops.fit_local_platform_plane is fit_local_platform_plane
                        else {}
                    )
                    plane = self._joint_ops.fit_local_platform_plane(
                        depth, mask_3d, semantic_exclusion, self.height_config, **plane_extra)
                except ValueError:
                    plane = None
                location, reference_instance_id = "wire_platform", None
                reference = "local_wire_platform" if plane is not None else "wire_platform"
                if plane is None:
                    plane = platform_plane
                max_height = self.height_config.max_solder_platform_height_mm
            height = self._joint_ops.measure_mask_height(depth, measurement_mask, plane, self.height_config,
                reference=reference, max_height_mm=max_height, mask_offset=measurement_offset)
        else:
            selected = references[instance["instance_id"], endpoint]
            location, reference_instance_id, plane = selected.name, selected.chip_id, selected.plane
            inside = selected.chip_id is not None and selected.fixed_height_mm is None
            height = None
        if mask_2d_bounds is not None and mask_2d_bounds[2] >= 0 and mask_2d_bounds[3] >= 0:
            bx, by, bw, bh = mask_2d_bounds
            mx2, my2 = mask_2d_offset
            if bw and bh:
                geom_2d = self._joint_ops._mask_geometry(
                    mask_2d[by - my2:by - my2 + bh, bx - mx2:bx - mx2 + bw],
                    offset=(int(crop_box[0]) + bx, int(crop_box[1]) + by),
                    epsilon=1.0,
                )
            else:
                geom_2d = {"area_px": 0, "bounding_box": [], "contours": []}
        else:
            geom_2d = self._joint_ops._mask_geometry(
                mask_2d, offset=(int(crop_box[0]) + mask_2d_offset[0], int(crop_box[1]) + mask_2d_offset[1]),
                epsilon=1.0,
            )
        result = {
            "measurement_id": int(instance.get("instance_id", 0)) * 3 + {
                "bond": 0,
                "start": 1,
                "end": 2,
            }.get(endpoint, 0),
            "source_instance_id": int(instance.get("instance_id", 0)),
            "class_name": str(instance.get("class_name", "")),
            "endpoint": endpoint,
            "location": location,
            "reference_instance_id": reference_instance_id,
            "chip_inside": bool(inside),
            "reference_plane": plane,
            "mask_2d": geom_2d,
            "mask_3d_local": self._joint_ops._mask_geometry(measurement_mask, offset=measurement_offset, epsilon=1.0),
            "height_3d": height,
        }
        return result if references is None else (result, measurement_mask, measurement_offset)

    @staticmethod
    def _tight_sub_bbox(mask, outer_bounds):
        if outer_bounds is None:
            x, y, width, height = cv2.boundingRect(mask)
            return (x, y, width, height) if width and height else (0, 0, 0, 0)
        bx, by, bw, bh = outer_bounds
        if not bw or not bh:
            return (0, 0, 0, 0)
        rx, ry, width, height = cv2.boundingRect(mask[by:by + bh, bx:bx + bw])
        return (bx + rx, by + ry, width, height) if width and height else (0, 0, 0, 0)

    def _prepare_thin_parts(self, wires):
        # Owned by this piece; children only read these arrays. Rebuild once
        # per measurement so a later run cannot reuse a previous split ratio.
        for wire in wires:
            if wire["class_name"].lower() == "thin":
                outer = wire.get("_mask_bbox")
                is_crop = bool(wire.get("_mask_2d_is_crop")) and outer is not None
                if is_crop and self._joint_ops.split_thin_mask is split_thin_mask:
                    middle, endpoints = split_thin_mask(
                        wire["_mask_2d_array"], self.height_config.thin_solder_end_ratio,
                        bounds=outer, compact=True)
                    ox, oy = int(outer[0]), int(outer[1])
                    def _compact_bbox(m):
                        rx, ry, rw, rh = cv2.boundingRect(m) if m.size else (0, 0, 0, 0)
                        return (ox + rx, oy + ry, rw, rh) if rw and rh else (0, 0, 0, 0)
                    wire["_thin_is_crop"] = True
                    wire["_thin_wire_mask_2d"] = middle
                    wire["_thin_solder_masks_2d"] = endpoints
                    wire["_thin_wire_bbox"] = _compact_bbox(middle)
                    wire["_thin_solder_bboxes"] = [_compact_bbox(ep) for ep in endpoints]
                else:
                    src = _mask_access.full_of(wire) if wire.get("_mask_2d_is_crop") else wire["_mask_2d_array"]
                    middle, endpoints = self._joint_ops.split_thin_mask(
                        src, self.height_config.thin_solder_end_ratio,
                        bounds=outer)
                    wire["_thin_is_crop"] = False
                    wire["_thin_wire_mask_2d"] = middle
                    wire["_thin_solder_masks_2d"] = endpoints
                    wire["_thin_wire_bbox"] = self._tight_sub_bbox(middle, outer)
                    wire["_thin_solder_bboxes"] = [self._tight_sub_bbox(ep, outer) for ep in endpoints]

    def _measure_wire_regions(
        self,
        depth: np.ndarray,
        instances: list[Dict[str, Any]],
        registration: Dict[str, Any],
        platform_plane: Dict[str, Any] | None,
        crop_box: Sequence[int] | None = None,
        *, prepare_thin: bool = True, references=None,
    ) -> list[Dict[str, Any]]:
        crop_box = tuple(crop_box or self.crop_roi)
        wires = [item for item in instances if item["class_name"].lower() in {"wire", "thin"}]
        if not wires:
            return []
        if prepare_thin:
            timed_call("height_prepare_thin_ms", self._prepare_thin_parts, wires)
        options = {} if references is None else {"references": references}
        results = self._map_height_jobs(
            lambda wire: self._measure_wire_region(depth, wire, registration,
                                                   platform_plane, crop_box, **options),
            wires, depth=depth, instance_and_part=lambda wire: (wire, "wire"), references=references,
            timing_stage="height_wire_work_ms",
        )
        for region_id, item in enumerate(results, 1):
            item["region_id"] = region_id
        return results

    def _map_height_jobs(self, function, jobs, *, depth, instance_and_part, references, timing_stage):
        if references is None:
            return self._instance_tasks.map(function, jobs, timing_stage=timing_stage)
        groups = {}
        for index, job in enumerate(jobs):
            instance, part = instance_and_part(job)
            reference = references[instance["instance_id"], part]
            key = (reference.name, reference.chip_id, reference.fixed_height_mm, instance["class_name"].lower())
            groups.setdefault(key, []).append((index, job))

        def measure_group(group):
            indices, batch = zip(*group)
            instance, part = instance_and_part(batch[0])
            reference = references[instance["instance_id"], part]
            prepared = [function(job) for job in batch]
            regions = [(mask, offset) for _, mask, offset in prepared]
            bounds = [self._measurement_bounds(result.get("mask_3d_local"), offset)
                      for result, _, offset in prepared]
            settings = self.height_config
            if part == "wire":
                limit = settings.max_wire_platform_height_mm
            else:
                limit = settings.max_solder_chip_height_mm if reference.name == "chip" else settings.max_solder_platform_height_mm
            heights = timed_call("height_batch_ms", measure_mask_heights,
                depth, regions, reference.plane, settings, reference.name, limit,
                reference_height_mm=reference.fixed_height_mm, bounds=bounds)
            for (result, _, _), height in zip(prepared, heights):
                if reference.chip_id is not None:
                    height["reference_instance_id"] = reference.chip_id
                result["height_3d"] = height
            return indices, [result for result, _, _ in prepared]

        results = [None] * sum(map(len, groups.values()))
        measured = self._instance_tasks.map(measure_group, groups.values(), timing_stage=timing_stage)
        for indices, batch in measured:
            for index, result in zip(indices, batch):
                results[index] = result
        return results

    @staticmethod
    def _measurement_bounds(geometry, offset=(0, 0)):
        box = (geometry or {}).get("bounding_box")
        if box is None:
            return None
        if not len(box):
            return 0, 0, 0, 0
        left, top, right, bottom = box
        return left - offset[0], top - offset[1], right - left, bottom - top

    def _measure_wire_region(self, depth, wire, registration, platform_plane, crop_box, *, references=None):
        class_name = wire["class_name"].lower()
        source_mask = np.asarray(wire["_thin_wire_mask_2d"] if class_name == "thin"
                                 else wire["_mask_2d_array"], dtype=np.uint8)
        # Clean the complete instance within its bbox, preserving morphology
        # halo. The 2D bending/presence ROIs never filter or clip height pixels.
        cache_source = wire.get("mask") if class_name == "wire" else source_mask
        cached = cached_wire_cleaning(wire, cache_source, parameters=(self.min_component_area, 5))
        if cached is None and cache_source is not source_mask:
            cached = cached_wire_cleaning(wire, source_mask, parameters=(self.min_component_area, 5))
        if cached is None:
            clean_bounds = (
                wire.get("_thin_wire_bbox") if class_name == "thin" else wire.get("_mask_bbox")
            )
            is_crop = bool(wire.get("_thin_is_crop") if class_name == "thin" else wire.get("_mask_2d_is_crop"))
            if is_crop and clean_bounds is not None:
                full_shape = _mask_access.full_shape_of(wire)
                if class_name == "thin":
                    ox, oy = int(wire["_mask_bbox"][0]), int(wire["_mask_bbox"][1])
                    tx, ty, tw, th = clean_bounds
                    clean_input = source_mask[ty - oy:ty - oy + th, tx - ox:tx - ox + tw]
                else:
                    clean_input = source_mask
                cleaned, local_offset = self._joint_ops._geometry.clean_mask_crop(
                    clean_input, min_area=self.min_component_area, kernel_size=5,
                    bounds=clean_bounds, full_shape=full_shape)
            else:
                cleaned, local_offset = self._joint_ops._geometry.clean_mask_crop(
                    source_mask, min_area=self.min_component_area, kernel_size=5,
                    bounds=clean_bounds)
        else:
            cleaned, local_offset = cached
        full_offset = np.asarray(crop_box[:2], dtype=np.int32) + local_offset
        bending = wire.get("bending_2d")
        if not isinstance(bending, dict):
            bending = {"is_valid": False, "is_ok": False, "status": "not_evaluated"}
        if not np.any(cleaned):
            empty = np.zeros((1, 1), dtype=np.uint8)
            result = dict(instance_id=int(wire.get("instance_id", 0)),
                class_name=str(wire.get("class_name", "")),
                mask_2d=self._joint_ops._mask_geometry(cleaned, offset=full_offset, epsilon=1.0),
                mask_3d_local=self._joint_ops._mask_geometry(empty, offset=(0, 0), epsilon=1.0),
                bending_2d=bending,
                height_3d=None)
            if references is not None:
                return result, empty, (0, 0)
            result["height_3d"] = self._joint_ops.measure_mask_height(depth, empty, platform_plane, self.height_config,
                reference="wire_platform", max_height_mm=self.height_config.max_wire_platform_height_mm)
            return result
        local_crop = (int(full_offset[0]), int(full_offset[1]),
                      int(full_offset[0] + cleaned.shape[1]), int(full_offset[1] + cleaned.shape[0]))
        local_warped = (
            warp_mask_window(cleaned, local_crop, depth.shape, registration)
            if self._joint_ops.align_crop_mask_to_depth is align_crop_mask_to_depth
            else None
        )
        if local_warped is not None:
            aligned, aligned_offset = local_warped
        else:
            aligned = self._joint_ops.align_crop_mask_to_depth(
                cleaned.astype(np.uint8) * 255,
                local_crop, depth.shape, registration, binary_255=True,
            )
            aligned_offset = (0, 0)
        erode_px = (self.height_config.thin_measurement_erode_px if class_name == "thin"
                    else self.height_config.wire_measurement_erode_px)
        if erode_px:
            self._joint_ops.erode_wire_mask_in_place(aligned, erode_px)
        cached_geom_2d = None
        if cached is not None and self._joint_ops._mask_geometry is _mask_geometry:
            saved_geom = wire.get("_wire_clean_geometry_2d")
            if (isinstance(saved_geom, (tuple, list)) and len(saved_geom) == 2
                    and tuple(saved_geom[0]) == (int(full_offset[0]), int(full_offset[1]))):
                cached_geom_2d = saved_geom[1]
        result = dict(instance_id=int(wire.get("instance_id", 0)),
            class_name=str(wire.get("class_name", "")),
            mask_2d=(cached_geom_2d if cached_geom_2d is not None
                     else self._joint_ops._mask_geometry(cleaned, offset=full_offset, epsilon=2.0)),
            mask_3d_local=self._joint_ops._mask_geometry(aligned, offset=aligned_offset, epsilon=1.0),
            bending_2d=bending, height_3d=None)
        if references is not None:
            box = result["mask_3d_local"]["bounding_box"]
            if box:
                left, top, right, bottom = box
                ox, oy = aligned_offset
                return result, aligned[top - oy:bottom - oy, left - ox:right - ox].copy(), (left, top)
            return result, np.zeros((1, 1), dtype=np.uint8), (0, 0)
        if aligned_offset != (0, 0) and self._joint_ops.measure_mask_height is not measure_mask_height:
            full_aligned = np.zeros(depth.shape, dtype=np.uint8)
            ox, oy = aligned_offset
            full_aligned[oy:oy + aligned.shape[0], ox:ox + aligned.shape[1]] = aligned
            aligned, aligned_offset = full_aligned, (0, 0)
        height_kwargs = {} if aligned_offset == (0, 0) else {"mask_offset": aligned_offset}
        result["height_3d"] = self._joint_ops.measure_mask_height(
            depth, aligned, platform_plane, self.height_config,
            reference="wire_platform", max_height_mm=self.height_config.max_wire_platform_height_mm,
            **height_kwargs,
        )
        return result

    @staticmethod
    def _matching_chip(
        bond: Dict[str, Any],
        chips: list[Dict[str, Any]],
        *, fill=None,
    ) -> tuple[Dict[str, Any] | None, bool]:
        if not chips:
            return None, False
        source = np.asarray(bond["_mask_2d_array"])
        bond_mask = source if source.dtype == np.uint8 else (source > 0).astype(np.uint8)
        x, y, width, height = cv2.boundingRect(bond_mask)
        if width == 0:
            return None, False
        moments = cv2.moments(bond_mask[y:y + height, x:x + width], binaryImage=True)
        area = moments["m00"]
        center_x = round((moments["m10"] + x * area) / area)
        center_y = round((moments["m01"] + y * area) / area)
        best_chip = None
        best_area = None
        for chip in chips:
            # Normal piece execution precomputes these caches in the parent.
            # Direct callers without preparation get a read-only fallback.
            chip_region = chip.get("_filled_chip_region_2d")
            if chip_region is None:
                chip_mask = _mask_access.full_of(chip) if chip.get("_mask_2d_is_crop") else chip["_mask_2d_array"]
                chip_region = (fill or _filled_external_region)(chip_mask)
            if chip_region[center_y, center_x]:
                area = chip.get("_filled_chip_area_2d")
                if area is None:
                    area = int(np.count_nonzero(chip_region))
                if best_area is None or area < best_area:
                    best_chip, best_area = chip, area
        return best_chip, best_chip is not None

    @staticmethod
    def _public_instance(instance: Dict[str, Any]) -> Dict[str, Any]:
        return {
            ("chip_rotation_2d" if key == "chip_alignment" else key): value
            for key, value in instance.items()
            if key != "mask" and not key.startswith("_")
        }


def _filled_external_region(mask: np.ndarray) -> np.ndarray:
    source = np.asarray(mask)
    binary = source if source.dtype == np.uint8 else (source > 0).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(binary)
    if contours:
        points = np.concatenate(contours, axis=0)
        cv2.fillConvexPoly(filled, cv2.convexHull(points), 255)
    return filled > 0
