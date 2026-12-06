"""Reproducible CPU-only differential benchmark; no model/board speed claims.

Uses sources captured before migration in tests/rust_2d_reference. Run with
the project venv. The report includes source/input hashes and bridge overhead.
"""
import argparse
import cProfile
import hashlib
import json
from pathlib import Path
import platform
import pstats
import statistics
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "tests"))
from test_rust_2d import reference, current
from algorithm.vision2d import _inspection_native as native


def workloads():
    shape = (1000, 1200)
    mask = np.zeros(shape, np.uint8)
    cv2.fillPoly(mask, [np.array([[200, 200], [850, 250], [900, 700], [250, 800]], np.int32)], 255)
    mask[400:450, 350:500] = 0
    small = mask[150:850, 150:1000]
    crops = [(mask[200:800, 200:950], 200, 200), (mask[220:810, 250:1000], 250, 220)]
    transferred = (crops * 3, [[i % 3, .8 + i * .01] for i in range(6)], {0: "wire", 1: "chip", 2: "silver"})
    instances = [dict(class_name="silver", mask=small, _mask_is_crop=True,
                      _mask_bbox=(150, 150, 850, 700), _mask_full_shape=shape)] * 4
    wire = np.zeros(shape, np.uint8)
    cv2.line(wire, (0, 400), (1199, 600), 1, 30)
    roi = [(100, 200, 1100, 800)]
    chip = dict(instance_id=1, class_name="chip", mask=mask)
    return [
        ("instance_masks", "segmentation_instances", "build_instances_from_crops", (transferred, shape, 50)),
        ("silver_mask_union", "silver_inspection", "_union_masks_with_bounds", (instances, ["silver"], shape)),
        ("wire_bending", "defect_geometry", "measure_wire_bending", (wire, roi)),
        ("wire_presence", "wire_roi_presence", "check_wire_roi_presence", ([dict(instance_id=1, class_name="wire", mask=wire)], roi)),
        ("public_geometry", "instance_geometry", "mask_geometry", (mask, (100, 200), 1.)),
        ("chip_rotation", "chip_alignment", "measure_chip_alignment", ([chip], {})),
    ], hashlib.sha256(mask.tobytes() + wire.tobytes()).hexdigest()


def run(repeats=40):
    if not native.available():
        raise RuntimeError("Build inspection_2d.dll and enable Rust before benchmarking")
    cv2.setNumThreads(1)
    tasks, digest = workloads()
    rows = []
    profile = cProfile.Profile()
    for name, module, function, args in tasks:
        original, port = getattr(reference(module), function), getattr(current(module), function)
        for _ in range(5):
            original(*args)
            port(*args)
        profile.runcall(original, *args)
        measurements = {"original": [], "rust": []}
        for repeat in range(repeats):
            calls = [("original", original), ("rust", port)]
            if repeat % 2:
                calls.reverse()
            for key, call in calls:
                started = time.perf_counter()
                call(*args)
                measurements[key].append((time.perf_counter() - started) * 1000)
        row = dict(workload=name, module=module, repetitions=repeats)
        for key, values in measurements.items():
            row[key + "_median_ms"] = statistics.median(values)
            row[key + "_p95_ms"] = float(np.percentile(values, 95))
        row["speedup"] = row["original_median_ms"] / row["rust_median_ms"]
        rows.append(row)
        print(f"{name}: {row['original_median_ms']:.3f} -> {row['rust_median_ms']:.3f} ms ({row['speedup']:.2f}x)", flush=True)
    stats = pstats.Stats(profile)
    hotspots = sorted([dict(file=f, line=line, function=fn, calls=values[1],
                            self_ms=values[2]*1000, cumulative_ms=values[3]*1000)
                       for (f, line, fn), values in stats.stats.items()], key=lambda x: -x["cumulative_ms"])[:30]
    return dict(scope="Synthetic CPU workloads only; excludes GPU, IPC, acquisition and full-board scheduling",
                platform=platform.platform(), python=sys.version, opencv=cv2.__version__, numpy=np.__version__,
                input_sha256=digest, rows=rows, original_profile_hotspots=hotspots,
                source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in [*Path(ROOT / "tests/rust_2d_reference").glob("*.py"),
                                         *[ROOT / "python/algorithm/vision2d" / (module + ".py")
                                           for _, module, _, _ in tasks],
                                         ROOT / "python/algorithm/vision2d/_inspection_native.py",
                                         ROOT / "python/algorithm/vision2d/native/inspection_2d.rs",
                                         ROOT / "python/algorithm/vision2d/native/inspection_2d.dll"]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=40)
    parser.add_argument("--output", type=Path, default=ROOT / "visualization/output/rust-2d/benchmark.json")
    args = parser.parse_args()
    report = run(args.repeats)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
