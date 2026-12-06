"""Model-free public instance geometry shared by direct calls and CPU workers."""
from collections.abc import Mapping
import math
from multiprocessing.shared_memory import SharedMemory

import cv2
import numpy as np
from algorithm.vision2d.wire_preparation import WIRE_CLEAN_FIELDS, cached_wire_cleaning
from algorithm.vision2d import _inspection_native as native

PUBLIC_INSTANCE_FIELDS = ("instance_id", "class_id", "class_name", "confidence", "rectangle", "rectangle_ratio",
                          "bending_2d", "chip_alignment", "chip_anomaly_2d", "is_ok")


def _pack_bounds(instance, mask):
    if instance.get("_mask_is_crop"):
        bounds = instance.get("_mask_bbox")
        if isinstance(bounds, (tuple, list)) and len(bounds) == 4:
            _, _, width, height = (int(v) for v in bounds)
            if width == 0 or height == 0:
                return None
        return (0, 0, int(mask.shape[1]), int(mask.shape[0]))
    bounds = instance.get("_mask_bbox")
    if instance.get("_mask_binary_255") is True and isinstance(bounds, (tuple, list)) and len(bounds) == 4:
        x, y, width, height = (int(v) for v in bounds)
        if width == 0 and height == 0 and x == 0 and y == 0:
            return None
        if 0 <= x < x + width <= mask.shape[1] and 0 <= y < y + height <= mask.shape[0]:
            return (x, y, width, height)
    return (0, 0, int(mask.shape[1]), int(mask.shape[0]))


def share_instances(instances, inputs, *, arrays=None, cache_keys=None, cache_prefix=None,
                    include_wire_cleaned=False):
    """Whitelist public metadata and pack piece masks into a single shared-memory slab."""
    arrays, records = dict(arrays or {}), []
    cache_keys = dict(cache_keys or {})
    mask_patches = []
    wire_patches = []
    for instance in instances:
        record = dict(fields={key: instance[key] for key in PUBLIC_INSTANCE_FIELDS if key in instance})
        if instance.get("_mask_binary_255") is True:
            record["fields"]["_mask_binary_255"] = True
        for key in ("_mask_bbox", "_mask_area_px", "_mask_is_crop", "_mask_full_shape", "_mask_2d_geometry"):
            if key in instance:
                record["fields"][key] = instance[key]
        mask = instance.get("mask")
        if isinstance(mask, np.ndarray):
            if mask.size:
                if mask.ndim != 2:
                    raise ValueError("instance mask must be a 2D array")
                bounds = _pack_bounds(instance, mask)
                if bounds is None:
                    record["zero_mask"] = [list(mask.shape), mask.dtype.str]
                else:
                    record["mask_index"] = len(mask_patches)
                    mask_patches.append((mask, bounds))
            else:
                record["empty_mask"] = [list(mask.shape), mask.dtype.str]
        else:
            record["mask_value"] = mask
        cleaned = cached_wire_cleaning(instance, mask) if include_wire_cleaned else None
        if cleaned is not None:
            patch = cleaned[0]
            if patch.size:
                record["wire_clean_index"] = len(wire_patches)
                wire_patches.append((patch, (0, 0, int(patch.shape[1]), int(patch.shape[0]))))
            else:
                record["wire_clean_empty"] = [list(patch.shape), patch.dtype.str]
            record["fields"].update((key, instance[key]) for key in WIRE_CLEAN_FIELDS)
        records.append(record)

    published = inputs.prepare_named(arrays, cache_keys) if arrays else {}
    if mask_patches:
        mask_key = (*cache_prefix, "mask_pack") if cache_prefix is not None else "mask_pack"
        packed = inputs.prepare_packed("mask_pack", mask_patches, cache_key=mask_key)
        published = {**published, **packed} if isinstance(published, Mapping) and isinstance(packed, Mapping) else packed
    if wire_patches:
        wire_key = (*cache_prefix, "wire_clean") if cache_prefix is not None else "wire_clean_pack"
        packed = inputs.prepare_packed("wire_clean_pack", wire_patches, cache_key=wire_key)
        published = {**published, **packed} if isinstance(published, Mapping) and isinstance(packed, Mapping) else packed
    return published, records


def _unpack_packed_views(descriptor, handle, label):
    slices = descriptor.get("slices")
    if not isinstance(slices, list) or not slices:
        raise ValueError(f"invalid {label} packed shared-array descriptor")
    views = []
    for entry in slices:
        if not isinstance(entry, (list, tuple)) or len(entry) != 8:
            raise ValueError(f"invalid {label} packed slice descriptor")
        offset, height, width, dtype_str, full_h, full_w, x, y = entry
        ints = (offset, height, width, full_h, full_w, x, y)
        if any(type(v) is not int for v in ints) or offset < 0 or height < 1 or width < 1 or full_h < 1 or full_w < 1:
            raise ValueError(f"invalid {label} packed slice dimensions")
        if not (0 <= x < x + width <= full_w and 0 <= y < y + height <= full_h):
            raise ValueError(f"invalid {label} packed slice bounds")
        dtype = np.dtype(dtype_str)
        if dtype.kind not in "buif" or offset + height * width * dtype.itemsize > handle.size:
            raise ValueError(f"invalid {label} packed slice buffer bounds")
        view = np.ndarray((height, width), dtype=dtype, buffer=handle.buf, offset=offset)
        view.setflags(write=False)
        views.append((view, (full_h, full_w, x, y, width, height)))
    return views


def unpack_shared_payload(payload, handles, *, compact_masks=False, label="shared-array"):
    """Open shared buffers and rebuild worker instance dictionaries."""
    arrays = {}
    packed = {}
    for name, descriptor in payload["arrays"].items():
        handle = SharedMemory(name=descriptor["name"])
        handles.append(handle)
        if descriptor.get("kind") == "packed":
            packed[name] = _unpack_packed_views(descriptor, handle, label)
            continue
        shape, dtype = tuple(descriptor["shape"]), np.dtype(descriptor["dtype"])
        if (len(shape) != 2 or any(type(n) is not int or n < 1 for n in shape)
                or dtype.kind not in "buif" or math.prod(shape) * dtype.itemsize > handle.size):
            raise ValueError(f"invalid {label} descriptor")
        view = np.ndarray(shape, dtype=dtype, buffer=handle.buf)
        view.setflags(write=False)
        arrays[name] = view

    mask_slices = packed.get("mask_pack", ())
    wire_slices = packed.get("wire_clean_pack", ())
    instances = []
    for record in payload["instances"]:
        item = dict(record["fields"])
        if "mask_index" in record:
            patch, (full_h, full_w, x, y, width, height) = mask_slices[record["mask_index"]]
            if (x, y, width, height) == (0, 0, full_w, full_h):
                item["mask"] = patch
            elif compact_masks:
                item["mask"] = patch
                item.setdefault("_mask_is_crop", True)
                item.setdefault("_mask_full_shape", (full_h, full_w))
            else:
                full = np.zeros((full_h, full_w), dtype=patch.dtype)
                full[y:y + height, x:x + width] = patch
                full.setflags(write=False)
                item["mask"] = full
        elif "mask_key" in record:
            item["mask"] = arrays[record["mask_key"]]
        elif "zero_mask" in record:
            shape, dtype = record["zero_mask"]
            zero = np.zeros(tuple(shape), dtype=np.dtype(dtype))
            zero.setflags(write=False)
            item["mask"] = zero
        elif "empty_mask" in record:
            shape, dtype = record["empty_mask"]
            item["mask"] = np.empty(tuple(shape), dtype=np.dtype(dtype))
        else:
            item["mask"] = record.get("mask_value")
        if "wire_clean_index" in record:
            item["_wire_cleaned_mask"] = wire_slices[record["wire_clean_index"]][0]
            item["_wire_clean_source"] = item["mask"]
        elif "wire_clean_empty" in record:
            shape, dtype = record["wire_clean_empty"]
            empty = np.empty(tuple(shape), dtype=np.dtype(dtype))
            empty.setflags(write=False)
            item["_wire_cleaned_mask"] = empty
            item["_wire_clean_source"] = item["mask"]
        elif "wire_clean_key" in record:
            item["_wire_cleaned_mask"] = arrays[record["wire_clean_key"]]
            item["_wire_clean_source"] = item["mask"]
        instances.append(item)
    return arrays, instances


def mask_geometry(mask, offset, epsilon):
    source = np.asarray(mask)
    binary = source if source.dtype == np.uint8 else (source > 0).astype(np.uint8)
    statistics = native.mask_statistics(binary)
    area = statistics[0] if statistics is not None else int(cv2.countNonZero(binary))
    if area == 0:
        return {"area_px": 0, "bounding_box": [], "contours": []}
    x, y, width, height = statistics[1:] if statistics is not None else cv2.boundingRect(binary)
    ox, oy = int(offset[0]), int(offset[1])
    contours, _ = cv2.findContours(binary[y:y+height, x:x+width], cv2.RETR_EXTERNAL,
                                  cv2.CHAIN_APPROX_SIMPLE, offset=(x, y))
    serialized = []
    for contour in contours:
        approximate = cv2.approxPolyDP(contour, epsilon, closed=True).reshape(-1, 2)
        if len(approximate) >= 3:
            points = native.offset_points(approximate, (ox, oy))
            serialized.append(points if points is not None else
                              [[int(point[0])+ox, int(point[1])+oy] for point in approximate])
    return dict(area_px=area, bounding_box=[x+ox, y+oy, x+width+ox, y+height+oy], contours=serialized)


def public_instance(instance, crop_box, *, geometry=mask_geometry):
    offset = tuple(crop_box)[:2]
    return {
        "instance_id": int(instance.get("instance_id", 0)),
        "class_id": int(instance.get("class_id", -1)),
        "class_name": str(instance.get("class_name", "")),
        "confidence": float(instance.get("confidence", 0.0)),
        "mask_2d": component_geometry(instance, offset, epsilon=1.0, geometry=geometry),
        "rectangle": instance.get("rectangle"),
        "rectangle_ratio": float(instance.get("rectangle_ratio", 0.0)),
        "bending_2d": instance.get("bending_2d"),
        "chip_rotation_2d": instance.get("chip_alignment"),
        "chip_anomaly_2d": instance.get("chip_anomaly_2d"),
        "is_ok": bool(instance.get("is_ok", True)),
    }


def component_geometry(instance, offset, *, epsilon, geometry=mask_geometry):
    mask = instance.get("mask")
    if not isinstance(mask, np.ndarray):
        mask, offset = np.zeros((1, 1), dtype=np.uint8), (0, 0)
    bounds = instance.get("_mask_bbox")
    if bounds is not None:
        x, y, width, height = bounds
        if not instance.get("_mask_is_crop"):
            mask = mask[y:y+height, x:x+width]
        offset = (int(offset[0])+x, int(offset[1])+y)
    return geometry(mask, offset=offset, epsilon=epsilon)
