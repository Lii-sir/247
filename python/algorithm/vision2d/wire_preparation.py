"""Request-owned wire cleanup reused by 2D diagnostics and 3D workers."""
import numpy as np


WIRE_CLEAN_FIELDS = ("_wire_clean_parameters", "_wire_clean_offset",
                     "_wire_clean_shape", "_wire_clean_bounds", "_wire_clean_geometry_2d")


def remember_wire_cleaning(instance, source, cleaned, offset, min_area, kernel_size, *, geometry_2d=None):
    """Cache only producer-owned wire masks; thin's 3D middle is a new input."""
    instance.pop("_wire_clean_source", None)
    instance.pop("_wire_cleaned_mask", None)
    for key in WIRE_CLEAN_FIELDS:
        instance.pop(key, None)
    if (str(instance.get("class_name", "")).casefold() != "wire"
            or instance.get("_mask_binary_255") is not True
            or source is not instance.get("mask") or source.dtype != np.uint8):
        return
    # Both arrays belong to this input generation. Readers never mutate them;
    # cleaned measurement masks are mapped/eroded in independent buffers.
    source.setflags(write=False)
    cleaned.setflags(write=False)
    bounds = instance.get("_mask_bbox")
    instance.update(_wire_clean_source=source, _wire_cleaned_mask=cleaned,
        _wire_clean_parameters=(min_area, kernel_size), _wire_clean_offset=tuple(offset),
        _wire_clean_shape=tuple(source.shape),
        _wire_clean_bounds=None if bounds is None else tuple(bounds),
        _wire_clean_geometry_2d=geometry_2d)


def cached_wire_cleaning(instance, source, *, parameters=None):
    """Identity and immutable-source guards also handle legacy/missing caches."""
    if (str(instance.get("class_name", "")).casefold() != "wire"
            or not isinstance(source, np.ndarray) or source.dtype != np.uint8
            or source is not instance.get("_wire_clean_source") or source.flags.writeable
            or any(key not in instance for key in WIRE_CLEAN_FIELDS)
            or tuple(source.shape) != tuple(instance["_wire_clean_shape"])):
        return None
    bounds = instance.get("_mask_bbox")
    bounds = None if bounds is None else tuple(bounds)
    saved_bounds = instance["_wire_clean_bounds"]
    if bounds != (None if saved_bounds is None else tuple(saved_bounds)):
        return None
    if parameters is not None and tuple(instance["_wire_clean_parameters"]) != tuple(parameters):
        return None
    cleaned = instance.get("_wire_cleaned_mask")
    if (not isinstance(cleaned, np.ndarray) or cleaned.ndim != 2
            or cleaned.dtype != np.bool_ or cleaned.flags.writeable):
        return None
    return cleaned, tuple(instance["_wire_clean_offset"])
