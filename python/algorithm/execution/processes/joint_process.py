"""Isolated 3D mapping/height (and optional single-hop unified registration+height) submission."""
from dataclasses import asdict
from algorithm.execution.processes.registration_process import RegistrationProcesses
from algorithm.execution.workers import joint_worker


class JointMeasurementProcesses(RegistrationProcesses):
    def __init__(self, workers, affinity, instance_workers=1, *, role="joint_measurement"):
        super().__init__(workers, affinity, worker_module=joint_worker, role=role,
                         worker_options=dict(instance_workers=instance_workers))
        self.info["instance_workers_per_process"] = instance_workers
        self.info["shared_inputs"] = "reuse_board_depth_plus_readonly_source_instance_masks"

    def submit(self, preparation_pool, inputs, piece_id, entry, depth, piece, correction,
               registration_config, affine_config, timings, metadata, is_current, log=None):
        """Support registration-only dispatch on a unified 3D worker pool (early registration)."""
        def payload():
            source_precomputed = entry.get("affine_source_mask") is not None
            source_array = entry["affine_source_mask"] if source_precomputed else entry["gray_image"]
            arrays = inputs.prepare_named(
                dict(depth=depth, gray=source_array, mask=entry["registration_mask"]),
                dict(depth="depth",
                     gray=(piece_id, "affine_source" if source_precomputed else "gray"),
                     mask=(piece_id, "mask")),
            )
            return dict(
                mode="register",
                arrays=arrays,
                rows=(int(piece["y1"]), int(piece["y2"])),
                registration_config=asdict(registration_config),
                affine_config=affine_config,
                correction=correction,
                source_precomputed=source_precomputed,
                image_2d_shape=tuple(entry["image_shape"]) if "image_shape" in entry else None,
                metadata=metadata,
            )
        return self.submit_task(preparation_pool, inputs, payload, timings, metadata, is_current, log)

    def submit_piece(self, preparation_pool, inputs, piece_id, entry, depth, piece, registration,
                     correction, height_config, min_component_area, crop_roi, wire_rois,
                     timings, metadata, is_current, log=None):
        def payload():
            from algorithm.vision2d.instance_geometry import share_instances
            arrays, instances = share_instances(
                entry["instances"], inputs, arrays=dict(depth=depth), cache_keys=dict(depth="depth"),
                cache_prefix=("instance_mask", piece_id), include_wire_cleaned=True)
            return dict(mode="measure", arrays=arrays, instances=instances, piece_id=piece_id, piece=dict(piece),
                registration=registration, correction=correction, height_config=asdict(height_config),
                min_component_area=min_component_area, crop_roi=tuple(crop_roi), wire_rois=list(wire_rois),
                entry={key: entry[key] for key in ("crop_box", "circle", "roi_boxes", "image_shape",
                                                  "wire_roi_checks", "height_order")
                       if key in entry}, metadata=metadata)
        return self.submit_task(preparation_pool, inputs, payload, timings, metadata, is_current, log)

    def submit_combined(self, preparation_pool, inputs, piece_id, entry, depth, piece,
                        correction, registration_config, affine_config,
                        height_config, min_component_area, crop_roi, wire_rois,
                        timings, metadata, is_current, log=None):
        """Single-hop 3D execution: run registration and height measurement inside one worker task."""
        def payload():
            from algorithm.vision2d.instance_geometry import share_instances
            from algorithm.vision3d.alignment._affine_native import pack_source_bits
            source_precomputed = entry.get("affine_source_mask") is not None
            source_bitpacked = False
            source_bit_shape = None
            if source_precomputed:
                raw_source = entry["affine_source_mask"]
                packed = entry.get("_affine_source_bits")
                if packed is None:
                    packed = pack_source_bits(raw_source)
                    if packed is not None:
                        entry["_affine_source_bits"] = packed
                if packed is not None:
                    source_array = packed
                    source_bitpacked = True
                    source_bit_shape = [int(raw_source.shape[0]), int(raw_source.shape[1])]
                else:
                    source_array = raw_source
            else:
                source_array = entry["gray_image"]
            arrays, instances = share_instances(
                entry["instances"], inputs,
                arrays=dict(depth=depth, reg_gray=source_array, reg_mask=entry["registration_mask"]),
                cache_keys=dict(
                    depth="depth",
                    reg_gray=(piece_id, "affine_bits" if source_bitpacked else ("affine_source" if source_precomputed else "gray")),
                    reg_mask=(piece_id, "mask"),
                ),
                cache_prefix=("instance_mask", piece_id), include_wire_cleaned=True)
            return dict(
                mode="combined",
                arrays=arrays,
                instances=instances,
                piece_id=piece_id,
                piece=dict(piece),
                correction=correction,
                registration_config=asdict(registration_config),
                affine_config=affine_config,
                source_precomputed=source_precomputed,
                source_bitpacked=source_bitpacked,
                source_bit_shape=source_bit_shape,
                image_2d_shape=tuple(entry["image_shape"]) if "image_shape" in entry else None,
                height_config=asdict(height_config),
                min_component_area=min_component_area,
                crop_roi=tuple(crop_roi),
                wire_rois=list(wire_rois),
                entry={key: entry[key] for key in ("crop_box", "circle", "roi_boxes", "image_shape",
                                                  "wire_roi_checks", "height_order")
                       if key in entry},
                metadata=metadata,
            )
        return self.submit_task(preparation_pool, inputs, payload, timings, metadata, is_current, log)
