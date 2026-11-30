"""Local template matching experiments on production-coordinate 2D/depth pairs.

No production configuration is changed. Reference calibration, image preparation,
local solving, quality checks, and fallback are timed separately.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
import hashlib
import html
import json
import math
import os
from pathlib import Path
import platform
import statistics
import sys
import time

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

import cv2
import numpy as np

from algorithm.runtime.config import feature_parameters, load_runtime_config
from algorithm.vision3d.alignment import registration as reg
from algorithm.vision3d.depth.depth_preprocessing import DepthPreprocessor, preprocessing_parameters
from algorithm.vision3d.depth.segment import SegmentationConfig, segment_depth_image


def clock_ms(start):
    return (time.perf_counter() - start) * 1000


def homogeneous(matrix):
    array = np.asarray(matrix, np.float64)
    return array if array.shape == (3, 3) else np.vstack((array, [0., 0., 1.]))


def project(points, matrix):
    return np.asarray(points) @ np.asarray(matrix)[:2, :2].T + np.asarray(matrix)[:2, 2]


def describe(values):
    values = [float(x) for x in values if x is not None and np.isfinite(x)]
    return dict(n=len(values), p50=float(np.median(values)) if values else None,
                p95=float(np.percentile(values, 95)) if values else None,
                maximum=max(values) if values else None)


def fingerprint(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass
class Anchor:
    point: tuple[int, int]
    patch: np.ndarray


def select_anchors(image, *, count=12, patch_size=31, allowed=None):
    """Spread corners over the occupied bounding rectangle; reject flat patches."""
    radius = patch_size // 2
    mask = np.zeros(image.shape, np.uint8)
    mask[radius + 2:-radius - 2, radius + 2:-radius - 2] = 255
    if allowed is not None:
        mask &= allowed
    corners = cv2.goodFeaturesToTrack(image, 300, .005, 12, mask=mask, blockSize=5)
    if corners is None:
        return []
    points = np.rint(corners[:, 0]).astype(int)
    left, top = points.min(axis=0)
    right, bottom = points.max(axis=0)
    targets = [(left + (right-left)*x, top + (bottom-top)*y)
               for y in (.08, .92, .5) for x in (.05, .35, .65, .95)]
    chosen = []
    used = set()
    for target in targets:
        for index in np.argsort(np.linalg.norm(points - target, axis=1)):
            if int(index) in used:
                continue
            x, y = points[index]
            if any(math.hypot(x-a.point[0], y-a.point[1]) < 20 for a in chosen):
                continue
            patch = image[y-radius:y+radius+1, x-radius:x+radius+1]
            if patch.shape != (patch_size, patch_size) or float(patch.std()) < 3:
                continue
            chosen.append(Anchor((int(x), int(y)), patch.copy()))
            used.add(int(index))
            break
        if len(chosen) == count:
            break
    return chosen


def parabolic_offset(before, center, after):
    denominator = float(before) - 2 * float(center) + float(after)
    if denominator >= -1e-8:
        return 0.
    return float(np.clip(.5 * (float(before)-float(after)) / denominator, -.5, .5))


def track_anchors(anchors, image, *, search_radius=16, min_score=.75):
    matches = []
    for index, anchor in enumerate(anchors):
        x, y = anchor.point
        radius = anchor.patch.shape[0] // 2
        x0, y0 = max(0, x-radius-search_radius), max(0, y-radius-search_radius)
        x1, y1 = min(image.shape[1], x+radius+search_radius+1), min(image.shape[0], y+radius+search_radius+1)
        search = image[y0:y1, x0:x1]
        if min(search.shape) < anchor.patch.shape[0]:
            continue
        response = cv2.matchTemplate(search, anchor.patch, cv2.TM_CCOEFF_NORMED)
        _, score, _, peak = cv2.minMaxLoc(response)
        px, py = peak
        boundary = px in (0, response.shape[1]-1) or py in (0, response.shape[0]-1)
        if not np.isfinite(score) or score < min_score or boundary:
            matches.append(dict(index=index, source=list(anchor.point), score=float(score),
                                accepted=False, reason="boundary" if boundary else "low_score"))
            continue
        dx = parabolic_offset(response[py, px-1], response[py, px], response[py, px+1])
        dy = parabolic_offset(response[py-1, px], response[py, px], response[py+1, px])
        matches.append(dict(index=index, source=list(anchor.point),
                            target=[x0+px+radius+dx, y0+py+radius+dy],
                            score=float(score), accepted=True))
    return matches


def solve_tracked(matches, *, fit_count=8, minimum_inliers=6):
    fit = [m for m in matches if m["accepted"] and m["index"] < fit_count]
    held = [m for m in matches if m["accepted"] and m["index"] >= fit_count]
    if len(fit) < minimum_inliers:
        return dict(matrix=None, valid=False, reason="insufficient_matches", matches=matches,
                    inliers=0, fit_matches=len(fit), heldout_matches=len(held))
    source = np.array([m["source"] for m in fit], np.float64)
    target = np.array([m["target"] for m in fit], np.float64)
    cv2.setRNGSeed(20261130)
    matrix, flags = cv2.estimateAffine2D(source, target, method=cv2.RANSAC,
        ransacReprojThreshold=1.5, maxIters=1000, confidence=.995, refineIters=10)
    if matrix is None or flags is None or not np.isfinite(matrix).all():
        return dict(matrix=None, valid=False, reason="affine_fit_failed", matches=matches,
                    inliers=0, fit_matches=len(fit), heldout_matches=len(held))
    inliers = flags.ravel().astype(bool)
    fit_errors = np.linalg.norm(project(source, matrix)-target, axis=1)
    held_errors = np.array([np.linalg.norm(project([m["source"]], matrix)[0]-m["target"]) for m in held])
    valid = int(inliers.sum()) >= minimum_inliers and np.linalg.det(matrix[:, :2]) > 0
    # Independent tracked points detect an internally consistent but spatially
    # wrong fit. Real samples have no manually measured coordinate ground truth.
    valid = bool(valid and len(held) >= 2 and held_errors.max() <= 2.)
    return dict(matrix=matrix.tolist(), valid=valid, reason="ok" if valid else "inliers_or_holdout_failed",
                matches=matches, inliers=int(inliers.sum()), fit_matches=len(fit),
                fit_rms_px=float(np.sqrt(np.mean(fit_errors[inliers]**2))),
                heldout_matches=len(held), heldout_rms_px=float(np.sqrt(np.mean(held_errors**2))) if len(held) else None,
                heldout_max_px=float(held_errors.max()) if len(held) else None)


def track_and_fit(anchors, image, radius=16):
    start = time.perf_counter()
    result = solve_tracked(track_anchors(anchors, image, search_radius=radius))
    result["solve_ms"] = clock_ms(start)
    return result


class LocalQualityScore:
    """The production full-mask objective, without building Powell's native index.

    A local candidate needs only a few evaluations. Building an acceleration
    structure intended for hundreds of Powell steps would distort its cost.
    """
    def __init__(self, source, target, rois, values):
        self.source,self.target,self.rois,self.values=source,target,rois,values

    def __call__(self, parameters, details=False):
        mapped=cv2.warpAffine(self.source,reg._scaled_affine(parameters),
            (self.target.shape[1],self.target.shape[0]),flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,borderValue=0)
        zones=[float(np.count_nonzero(mapped[y0:y1,x0:x1]!=self.target[y0:y1,x0:x1]) /
                     ((x1-x0)*(y1-y0))) for x0,y0,x1,y1 in self.rois]
        limit=max(self.values.get('shear_limit',.02),1e-6)
        penalty=self.values.get('penalty_weight',.005)*((parameters[2]/limit)**2+(parameters[3]/limit)**2)
        score=float(np.mean(zones)+penalty)
        return (score,zones) if details else score


def scoring_inputs(gray, depth, values):
    start = time.perf_counter()
    scale = values.get("preview_scale", .5)
    source = cv2.resize((gray > values.get("threshold_2d", 50)).astype(np.uint8), None,
                        fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    target = (depth > 0).astype(np.uint8)
    kernel = np.ones((values.get("morphology_kernel_size", 1),)*2, np.uint8)
    source = cv2.morphologyEx(source, cv2.MORPH_CLOSE, kernel)
    target = cv2.morphologyEx(target, cv2.MORPH_CLOSE, kernel)
    boxes = reg._affine_rois(values.get("rois"), target.shape[1], target.shape[0])
    if values.get("selected_regions") is not None:
        boxes = [b for i,b in reg._affine_regions(values.get("rois"), target.shape[1], target.shape[0], values["selected_regions"])]
    objective = LocalQualityScore(source,target,boxes,values)
    return source, target, objective, clock_ms(start)


def limits(coarse, values):
    p0 = reg._affine_parameters_from_matrix(reg._registration_matrix(coarse), values.get("preview_scale", .5))
    delta = np.array([values.get("scale_delta", .02)]*2 + [values.get("shear_limit", .02)]*2
                     + list(values.get("translation_delta", [35,25])))
    return p0, p0-delta, p0+delta


def seed_matrix(coarse, context, objective, values):
    p0, lower, upper = limits(coarse, values)
    selected = p0
    before = objective(p0)
    calibration = values.get("calibration") or {}
    if calibration.get("enabled"):
        try:
            candidate = reg._calibration_seed(calibration.get("profile"), context, p0,
                                              values.get("preview_scale", .5), lower, upper)
            value = objective(candidate)
            if value < before:
                selected, before = candidate, value
        except ValueError:
            pass
    return reg._full_affine(selected, values.get("preview_scale", .5)), float(before)


def evaluate(matrix, objective, values, coarse):
    params = reg._affine_parameters_from_matrix(np.asarray(matrix), values.get("preview_scale", .5))
    score, zones = objective(params, details=True)
    _, lower, upper = limits(coarse, values)
    return dict(loss=float(score), zone_losses=zones,
                within_bounds=bool(np.all(params >= lower) and np.all(params <= upper)))


def direct_local(gray, depth, coarse, context, values, radius=16, patch_size=31):
    started = time.perf_counter()
    source, target, objective, prepare_ms = scoring_inputs(gray, depth, values)
    seed, seed_loss = seed_matrix(coarse, context, objective, values)
    scaled = seed.copy()
    scaled[:, :2] /= values.get("preview_scale", .5)
    selection_start = time.perf_counter()
    predicted = cv2.warpAffine(source, scaled, (target.shape[1], target.shape[0]), flags=cv2.INTER_NEAREST)*255
    allowed = np.zeros_like(target)
    for x0,y0,x1,y1 in objective.rois:
        allowed[y0:y1, x0:x1] = 255
    anchors = select_anchors(predicted, allowed=allowed, patch_size=patch_size)
    selection_ms = clock_ms(selection_start)
    fit = track_and_fit(anchors, target*255, radius)
    result = dict(fit, prepare_ms=prepare_ms, template_build_ms=selection_ms,
                  seed_loss=seed_loss, seed_matrix=seed.tolist(), anchor_count=len(anchors))
    if fit["matrix"] is not None:
        matrix = (homogeneous(fit["matrix"]) @ homogeneous(seed))[:2]
        result.update(matrix=matrix.tolist(), **evaluate(matrix, objective, values, coarse))
        result["accepted"] = bool(fit["valid"] and result["within_bounds"]
                                  and result["loss"] <= values.get("max_score", .25)
                                  and result["loss"] <= seed_loss)
    else:
        result["accepted"] = False
    result["refinement_ms"] = clock_ms(started)
    return result


def make_reference(item, matrix, values, coarse_config, patch_size=31, camera_mode="gray"):
    started = time.perf_counter()
    scale = coarse_config.scale
    gray = cv2.resize(item["gray"], None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    if camera_mode == "mask":
        gray = (gray > values.get("threshold_2d",50)).astype(np.uint8)*255
    _, target, _, _ = scoring_inputs(item["gray"], item["depth"], values)
    target = target*255
    scaled_matrix = np.asarray(matrix).copy()
    scaled_matrix[:, :2] /= scale
    allowed = cv2.warpAffine(np.full(target.shape,255,np.uint8), cv2.invertAffineTransform(scaled_matrix),
                            (gray.shape[1],gray.shape[0]), flags=cv2.INTER_NEAREST)
    camera_anchors = select_anchors(gray, allowed=allowed, patch_size=patch_size)
    depth_anchors = select_anchors(target, patch_size=patch_size)
    return dict(matrix=matrix, camera_anchors=camera_anchors, depth_anchors=depth_anchors,
                scale=scale, key=item["key"], build_ms=clock_ms(started), camera_mode=camera_mode)


def reference_local(item, bundle, values, radius=16):
    started = time.perf_counter()
    scale = bundle["scale"]
    gray = cv2.resize(item["gray"], None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    if bundle["camera_mode"] == "mask":
        gray = (gray > values.get("threshold_2d",50)).astype(np.uint8)*255
    _, target, objective, prepare_ms = scoring_inputs(item["gray"], item["depth"], values)
    camera = track_and_fit(bundle["camera_anchors"], gray, radius)
    depth = track_and_fit(bundle["depth_anchors"], target*255, radius)
    result = dict(camera_tracking=camera, depth_tracking=depth, prepare_ms=prepare_ms,
                  solve_ms=camera["solve_ms"]+depth["solve_ms"], accepted=False, matrix=None)
    if camera["matrix"] is not None and depth["matrix"] is not None:
        s = np.diag([scale,scale,1.])
        camera_original = np.linalg.inv(s) @ homogeneous(camera["matrix"]) @ s
        matrix = (homogeneous(depth["matrix"]) @ homogeneous(bundle["matrix"]) @ np.linalg.inv(camera_original))[:2]
        result.update(matrix=matrix.tolist(), **evaluate(matrix,objective,values,item["coarse"]))
        coarse_loss = objective(reg._affine_parameters_from_matrix(reg._registration_matrix(item["coarse"]),values.get("preview_scale",.5)))
        result["accepted"] = bool(camera["valid"] and depth["valid"] and result["within_bounds"]
                                  and result["loss"] <= values.get("max_score",.25) and result["loss"] <= coarse_loss)
    result["refinement_ms"] = clock_ms(started)
    return result


def field_displacement(matrix, reference, gray_shape, reference_matrix):
    """Compare on a grid over the actual workpiece, not off-image extrapolation."""
    height,width = gray_shape
    points = np.array([(x,y) for y in np.linspace(0,height-1,15) for x in np.linspace(0,width-1,25)])
    target = project(points,reference)
    h,w = reference_matrix
    inside = (target[:,0]>=0)&(target[:,0]<w)&(target[:,1]>=0)&(target[:,1]<h)
    errors = np.linalg.norm(project(points[inside],matrix)-target[inside],axis=1)
    return describe(errors)


def baseline(item, values):
    start = time.perf_counter()
    result = reg.refine_affine_registration(item["gray"],item["depth"],item["coarse"],values,context=item["context"])
    return dict(refinement_ms=clock_ms(start), matrix=result.get("matrix_2d_to_3d"),
                loss=result.get("affine_score_after"), zone_losses=result.get("affine_zone_losses"),
                valid=result.get("affine_valid"), nfev=result.get("affine_function_evaluations"),
                result=result)


def synthetic_experiment(count=120, reference_image=None):
    rng = np.random.default_rng(20261130)
    if reference_image is None:
        image = np.full((1200,1920),35,np.uint8)
        points = [(x,y) for y in (150,1000,575) for x in (170,690,1220,1740)]
        anchors = []
        for x,y in points:
            texture = rng.integers(0,256,(41,41),dtype=np.uint8)
            texture = cv2.GaussianBlur(texture,(3,3),.7)
            image[y-20:y+21,x-20:x+21] = texture
            anchors.append(Anchor((x,y),image[y-15:y+16,x-15:x+16].copy()))
    else:
        image=reference_image
        anchors=select_anchors(image)
    height,width=image.shape
    validation = np.array([(x,y) for y in np.linspace(80,height-80,9) for x in np.linspace(80,width-80,13)])
    results = []
    for index in range(count+5):
        matrix = cv2.getRotationMatrix2D((width/2,height/2),float(rng.uniform(-.12,.12)),float(rng.uniform(.998,1.002)))
        matrix[0,1] += rng.uniform(-.001,.001)
        matrix[1,0] += rng.uniform(-.001,.001)
        matrix[:,2] += rng.uniform(-6,6,2)
        destination = cv2.warpAffine(image,matrix,(width,height),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
        fit = track_and_fit(anchors,destination)
        if index < 5:
            continue
        error = None if fit["matrix"] is None else np.linalg.norm(project(validation,fit["matrix"])-project(validation,matrix),axis=1)
        results.append(dict(valid=fit["valid"], solve_ms=fit["solve_ms"],
                            grid_p95_px=float(np.percentile(error,95)) if error is not None else None,
                            grid_max_px=float(error.max()) if error is not None else None))
    return dict(count=count, image_size=[width,height], fit_points=8, heldout_tracking_points=4,
                template_size=31, search_radius=16, seed=20261130,
                background='real_camera' if reference_image is not None else 'synthetic_textures',
                valid=sum(row["valid"] for row in results), solve_ms=describe([r["solve_ms"] for r in results]),
                grid_p95_px=describe([r["grid_p95_px"] for r in results]),
                grid_max_px=describe([r["grid_max_px"] for r in results]), rows=results)


def load_items(config, board_specs, selected):
    segmentation = SegmentationConfig.from_dict(feature_parameters(config,"segmentation_3d"))
    settings = preprocessing_parameters(config)
    coarse_config = reg.RegistrationConfig.from_dict(feature_parameters(config,"registration_3d"))
    items, provenance = [], []
    with DepthPreprocessor(settings) as processor:
        for label,directory,depth_path,prefix in board_specs:
            tick = time.perf_counter()
            raw = cv2.imdecode(np.fromfile(depth_path,np.uint8),cv2.IMREAD_UNCHANGED)
            if raw is None or raw.ndim != 2 or raw.dtype != np.uint16:
                raise ValueError(f"invalid uint16 depth: {depth_path}")
            pieces = segment_depth_image(raw,segmentation)
            for piece in pieces:
                pid = piece["piece_id"]
                if pid not in selected:
                    continue
                path = directory/f'{prefix}_{pid}.png'
                image = cv2.imdecode(np.fromfile(path,np.uint8),cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError(f"missing 2D image: {path}")
                gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
                # Production contract: original rows first, full width, then Pitch.
                depth,correction = processor.prepare(raw[piece["y1"]:piece["y2"],:])
                if np.shares_memory(depth,raw):
                    depth = depth.copy()
                mask = reg.platform_mask_2d(image,coarse_config,gray_image=gray)
                times,coarse = [],None
                for repeat in range(4):
                    started = time.perf_counter()
                    coarse = reg.register_platform_masks(mask,reg.platform_mask_3d(depth,coarse_config),coarse_config)
                    if repeat:times.append(clock_ms(started))
                items.append(dict(key=f'{label}-{pid:02}',dataset=label,piece_id=pid,gray=gray,depth=depth,
                                  correction=correction,coarse=coarse,coarse_ms=statistics.median(times),
                                  context=reg.affine_coordinate_context(gray.shape,depth.shape,correction)))
                provenance.append(dict(key=items[-1]["key"],image=str(path),image_sha256=fingerprint(path),
                                       depth_path=str(depth_path),rows=[piece["y1"],piece["y2"]],
                                       image_shape=list(gray.shape),depth_shape=list(depth.shape),
                                       correction=correction,coarse=coarse))
                print('prepared',items[-1]['key'],flush=True)
            print('prepared board',label,round(clock_ms(tick),1),'ms',flush=True)
            provenance.append(dict(dataset=label,depth_sha256=fingerprint(depth_path)))
    return items,provenance,coarse_config


def edge_overlay(item, matrix):
    source = (item["gray"] > 50).astype(np.uint8)*255
    target = (item["depth"] > 0).astype(np.uint8)*255
    mapped = cv2.warpAffine(source,np.asarray(matrix),(target.shape[1],target.shape[0]),flags=cv2.INTER_NEAREST)
    canvas = np.full((*target.shape,3),24,np.uint8)
    canvas[target>0] = (48,48,48)
    canvas[cv2.Canny(target,80,160)>0] = (0,220,255)
    canvas[cv2.Canny(mapped,80,160)>0] = (255,0,220)
    return canvas


def save_image(path,array):
    ok,data = cv2.imencode('.png',array)
    if not ok:raise RuntimeError('cannot encode overlay')
    data.tofile(path)


def reference_preview(item,bundle,folder,values):
    scale=bundle['scale']
    gray=cv2.resize(item['gray'],None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
    if bundle['camera_mode']=='mask':
        gray=(gray>values.get('threshold_2d',50)).astype(np.uint8)*255
    _,target,_,_=scoring_inputs(item['gray'],item['depth'],values)
    panels=[]
    for image,anchors in ((gray,bundle['camera_anchors']),(target*255,bundle['depth_anchors'])):
        panel=cv2.cvtColor(image,cv2.COLOR_GRAY2BGR)
        for index,anchor in enumerate(anchors):
            x,y=anchor.point;r=anchor.patch.shape[0]//2
            color=(0,210,255) if index<8 else (220,40,220)
            cv2.rectangle(panel,(x-r,y-r),(x+r,y+r),color,2)
            cv2.putText(panel,str(index+1),(x+5,y-5),cv2.FONT_HERSHEY_SIMPLEX,.6,color,2)
        panel=cv2.copyMakeBorder(panel,0,max(0,1000-panel.shape[0]),0,0,cv2.BORDER_CONSTANT)
        panels.append(panel)
    save_image(folder/'reference-anchors.png',np.concatenate(panels,axis=1))


def summarize(rows):
    output={}
    baselines={r['key']:r for r in rows if r['method']=='current'}
    for method in sorted({r['method'] for r in rows}):
        subset=[r for r in rows if r['method']==method]
        output[method]=dict(samples=len(subset),accepted=sum(r['accepted'] for r in subset),
            matrices=sum(r.get('matrix') is not None for r in subset),
            bounded_production_loss_pass=sum(bool(r.get('valid',r.get('accepted'))) if method=='current' else
                bool(r.get('matrix') is not None and r.get('within_bounds') and r.get('loss',999)<=.25) for r in subset),
            solve_ms=describe([r.get('solve_ms') for r in subset]),
            refinement_ms=describe([r['refinement_ms'] for r in subset]),
            coarse_plus_refinement_ms=describe([r['refinement_ms']+r['coarse_ms'] for r in subset]),
            loss_delta_to_baseline=describe([r.get('loss_delta') for r in subset]),
            projected_difference_p95_px=describe([r.get('projected_difference',{}).get('p95') for r in subset]),
            fallback_total_ms=describe([r['fallback_total_ms'] for r in subset]))
        output[method]['paired_baseline_ms']=describe([baselines[r['key']]['refinement_ms'] for r in subset])
    return output


def save_report(folder,report,items):
    (folder/'results.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    e=html.escape
    parts=['<!doctype html><meta charset="utf-8"><title>局部模板仿射配准实验</title>',
        '<style>body{font:16px system-ui;max-width:1400px;margin:32px auto;padding:0 24px;color:#223}table{border-collapse:collapse;width:100%;margin:20px 0}td,th{border:1px solid #ccd;padding:9px;text-align:left}img{max-width:100%}small{color:#567}.bad{color:#a22}</style>',
        '<h1>局部模板＋六参数仿射：真实工件实验</h1>',
        '<p>'+e(f'{report["settings"]["patch_size"]}×{report["settings"]["patch_size"]} 模板，±{report["settings"]["radius"]} 深度尺度像素搜索，8 点拟合＋4 点独立跟踪验证。全部使用原始行分片后逐片 Pitch，矩阵目标为单片矫正深度坐标。OpenCV 单线程。')+'</p>',
        '<p>合成图使用已知变换计算几何误差；真实图没有人工标注真值，矩阵差异只表示与当前算法不同，不能解释成绝对定位误差。深度值不是相机亮度，直接方案匹配共同的二值轮廓。</p>',
        '<p>'+e(('参考跟踪方案使用首块板的各片建立按片号缓存的参考，首块板不计入跟踪测试。' if report['settings'].get('reference_mode','global')=='per-piece' else '参考跟踪方案只使用首个测试片建立全局参考，其自身不计入跟踪测试。')+'后续同时跟踪相机 '+report['settings']['camera_mode']+' 图与深度轮廓，再组合矩阵，避免假定 3D 工件位置不动。现有生产标定沿用原配置，未重新拟合。')+'</p>',
        '<p>本实验为自动角点选取，尚未人工标注稳定定位孔或角点。黄色编号 1–8 参与拟合，紫色 9–12 只作独立跟踪检查；左右为相机参考图与深度参考轮廓。</p><img src="reference-anchors.png">',
        '<h2>合成测试</h2><pre>'+e(json.dumps({k:v for k,v in report['synthetic'].items() if k!='rows'},ensure_ascii=False,indent=2))+'</pre>',
        '<h2>真实样本汇总</h2><table><tr><th>方案</th><th>各自门限通过</th><th>局部匹配/拟合尝试 P50/P95 ms</th><th>精配准/候选尝试 P50/P95 ms</th><th>含粗配准 P50/P95 ms</th><th>含实际失败回退 P50/P95 ms</th></tr>']
    def pair(d):
        return '—' if d.get('p50') is None else f'{d["p50"]:.2f} / {d["p95"]:.2f}'
    for method,row in report['summary'].items():
        parts.append(f'<tr><td>{e(method)}</td><td>{row["accepted"]}/{row["samples"]}</td><td>{pair(row["solve_ms"])}</td><td>{pair(row["refinement_ms"])}</td><td>{pair(row["coarse_plus_refinement_ms"])}</td><td>{pair(row["fallback_total_ms"])}</td></tr>')
    parts+=['</table><p>当前方法沿用其有效标志。局部方案另检查：相关系数≥0.75、不取搜索边缘峰；8 拟合点至少 6 个 RANSAC 内点；至少 2 个独立跟踪点且最大残差≤2 px；保持生产参数边界、max_score，损失不差于初值。两者通过数不是统一的人工精度验收。局部尝试可能因匹配不足提前返回，不能把失败路径耗时当成成功求矩阵耗时。失败回退时间实际执行当前算法取得，包含局部尝试成本。</p>',
        '<p>计时不含解码、灰度生成、Pitch、报告和离线参考创建；精配准包括其运行时掩码准备、模板构建、求解与损失检查。已缓存模板的找点时间不能替代端到端检测时间。</p>',
        '<h2>逐片叠加与质量</h2><p>黄色：深度有效区域边缘；紫色：2D 阈值轮廓映射。列顺序：当前算法、直接局部匹配、参考跟踪。拒绝的候选仍展示其原始矩阵，不用回退结果掩盖失败。</p>']
    if report.get('real_camera_perturbation'):
        parts.insert(-1,'<h2>真实相机图片的人为小幅仿射扰动</h2><p>这是同一张真实相机图生成的已知变换，验证同图像类型条件；不是新采集的工件，也不是相机到深度的验证。</p><pre>'+e(json.dumps({k:v for k,v in report['real_camera_perturbation'].items() if k!='rows'},ensure_ascii=False,indent=2))+'</pre>')
    for item in items:
        key=item['key']; matches=[r for r in report['rows'] if r['key']==key]
        if not matches:continue
        parts.append('<h3>'+e(key)+'</h3><table><tr><th>方案</th><th>通过</th><th>损失</th><th>相对基线损失变化</th><th>与基线网格差异 P95 px</th><th>精配准 ms</th></tr>')
        for row in matches:
            parts.append('<tr>'+''.join('<td>'+e(str(value))+'</td>' for value in [row['method'],row['accepted'],round(row['loss'],6) if row.get('loss') is not None else None,round(row.get('loss_delta',0),6) if row.get('loss_delta') is not None else None,row.get('projected_difference',{}).get('p95'),round(row['refinement_ms'],2)])+'</tr>')
        parts.append('</table><img loading="lazy" src="'+e(key)+'.png">')
    parts+=['<h2>实验来源</h2><pre>'+e(json.dumps(report['environment'],ensure_ascii=False,indent=2))+'</pre>',
            '<p>完整矩阵、匹配点、失败原因、重复测量和输入哈希保存在 results.json。</p>']
    (folder/'report.html').write_text('\n'.join(parts),encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets',nargs='+',choices=['current','legacy1','legacy2'],default=['current','legacy1','legacy2'])
    parser.add_argument('--pieces',type=int,nargs='+',default=list(range(1,11)))
    parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--synthetic',type=int,default=120)
    parser.add_argument('--radius',type=int,default=16)
    parser.add_argument('--patch-size',type=int,default=31)
    parser.add_argument('--camera-mode',choices=['gray','mask'],default='gray')
    parser.add_argument('--reference-mode',choices=['global','per-piece'],default='global')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if (args.repeats<1 or args.synthetic<1 or not set(args.pieces).issubset(range(1,11))
            or args.radius<1 or args.patch_size<5 or args.patch_size%2!=1):
        parser.error('positive repetitions and pieces 1..10 required')
    cv2.setNumThreads(1)
    config_path=ROOT/'config/config.json'
    config=load_runtime_config(config_path.read_text(encoding='utf-8-sig'),str(config_path))
    values=feature_parameters(config,'dynamic_affine_3d')
    folder=args.output or ROOT/'visualization/output/local-affine'/datetime.now().strftime('run-%Y%m%d-%H%M%S')
    folder.mkdir(parents=True,exist_ok=False)
    (folder/'benchmark_source.py').write_bytes(Path(__file__).read_bytes())
    specs={'current':('current',ROOT/'demodatasets/20261120',ROOT/'demodatasets/20261120/1.png','1'),
           'legacy1':('legacy1',ROOT/'demodatasets/2061106/2D',ROOT/'demodatasets/2061106/3D/1.png','1'),
           'legacy2':('legacy2',ROOT/'demodatasets/2061106/2D',ROOT/'demodatasets/2061106/3D/2.png','2')}
    report=dict(environment=dict(python=sys.version,opencv=cv2.__version__,numpy=np.__version__,
                    cpu=platform.processor(),logical_cpus=os.cpu_count(),opencv_threads=cv2.getNumThreads(),
                    source_sha256=fingerprint(__file__),config_sha256=fingerprint(ROOT/'config/products/normal/3D/config.json')),
                values=values,complete=False,rows=[],summary={},
                settings=dict(radius=args.radius,patch_size=args.patch_size,camera_mode=args.camera_mode,
                              reference_mode=args.reference_mode),references={})
    report['synthetic']=synthetic_experiment(args.synthetic)
    print('synthetic',report['synthetic']['valid'],report['synthetic']['solve_ms'],flush=True)
    items,report['inputs'],coarse_config=load_items(config,[specs[x] for x in args.datasets],set(args.pieces))
    camera=cv2.resize(items[0]['gray'],None,fx=coarse_config.scale,fy=coarse_config.scale,interpolation=cv2.INTER_AREA)
    report['real_camera_perturbation']=synthetic_experiment(args.synthetic,camera)
    references={}
    for item in items:
        tick=time.perf_counter()
        # Warm each route once, then repeat the same inputs. Timing is compared
        # on the same physical piece; repeats are not independent workpieces.
        baseline(item,values)
        measured=[baseline(item,values) for _ in range(args.repeats)]
        b=measured[0]
        baseline_ms=statistics.median(r['refinement_ms'] for r in measured)
        row=dict(key=item['key'],dataset=item['dataset'],method='current',accepted=bool(b['valid']),
                 refinement_ms=baseline_ms,coarse_ms=item['coarse_ms'],fallback_total_ms=baseline_ms,
                 matrix=b['matrix'],loss=b['loss'],loss_delta=0.,projected_difference={'p95':0.},
                 repeats=measured)
        report['rows'].append(row)
        images=[edge_overlay(item,b['matrix'])]
        reference_key=item['piece_id'] if args.reference_mode=='per-piece' else 0
        reference=references.get(reference_key)
        if reference is None:
            if not b['valid']:raise RuntimeError('reference calibration did not pass current algorithm')
            reference=make_reference(item,b['matrix'],values,coarse_config,args.patch_size,args.camera_mode)
            references[reference_key]=reference
            record=dict(key=item['key'],build_ms=reference['build_ms'],matrix=b['matrix'],
                camera_anchors=[list(a.point) for a in reference['camera_anchors']],
                depth_anchors=[list(a.point) for a in reference['depth_anchors']],
                note='Current algorithm fit on reference only; not manually confirmed ground truth.')
            report['references'][str(reference_key)]=record
            if 'reference' not in report:
                report['reference']=record
                reference_preview(item,reference,folder,values)
        for method in ('direct_local','reference_tracking'):
            if method=='reference_tracking' and item['key']==reference['key']:
                images.append(images[0].copy())
                continue
            function=(lambda:direct_local(item['gray'],item['depth'],item['coarse'],item['context'],values,args.radius,args.patch_size)) if method=='direct_local' else (lambda:reference_local(item,reference,values,args.radius))
            function()
            trials=[function() for _ in range(args.repeats)]
            candidate=trials[0]
            fallback_times=[]
            for trial in trials:
                duration=trial['refinement_ms']
                if not trial['accepted']:
                    duration+=baseline(item,values)['refinement_ms']
                fallback_times.append(duration)
            result=dict(candidate,key=item['key'],dataset=item['dataset'],method=method,
                        coarse_ms=item['coarse_ms'],refinement_ms=statistics.median(t['refinement_ms'] for t in trials),
                        solve_ms=statistics.median(t['solve_ms'] for t in trials),
                        fallback_total_ms=statistics.median(fallback_times),
                        repeats=trials,loss_delta=(candidate['loss']-b['loss']) if candidate.get('loss') is not None else None)
            if candidate.get('matrix') is not None:
                result['projected_difference']=field_displacement(candidate['matrix'],b['matrix'],item['gray'].shape,item['depth'].shape)
                images.append(edge_overlay(item,candidate['matrix']))
            else:
                images.append(np.zeros_like(images[0]))
            report['rows'].append(result)
        height=images[0].shape[0]
        panel=np.concatenate(images,axis=1)
        save_image(folder/(item['key']+'.png'),panel)
        report['summary']=summarize(report['rows'])
        save_report(folder,report,items)
        print(item['key'],'baseline',round(baseline_ms,2),[(r['method'],r['accepted'],round(r['refinement_ms'],2),r.get('loss_delta')) for r in report['rows'] if r['key']==item['key']],round(clock_ms(tick),1),'ms',flush=True)
    report['complete']=True
    save_report(folder,report,items)
    print('REPORT',folder,flush=True)
    print(json.dumps(report['summary'],indent=2),flush=True)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
