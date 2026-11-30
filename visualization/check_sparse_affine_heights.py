"""Compare downstream height changes from registration experiments.

--fresh runs current 2D models and stores reproducible inputs. Historical fixture
mode verifies saved depth against current piece-first Pitch before reusing it.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import sys
from contextlib import ExitStack

for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'python'))
import cv2
import numpy as np
from algorithm.runtime.config import feature_parameters,load_runtime_config
from algorithm.vision3d.depth.depth_preprocessing import DepthPreprocessor,preprocessing_parameters
from algorithm.vision3d.depth.segment import SegmentationConfig,segment_depth_image
from algorithm.vision3d.measurement.height_measurement import HeightConfig
from algorithm.vision3d.measurement.joint_geometry import JointGeometry
import benchmark_local_affine as local


def load_fixture(path):
    with np.load(path) as saved:
        meta=json.loads(saved['metadata'].item())
        instances=[]
        for record in meta['instances']:
            mask=np.zeros(record['shape'],np.uint8)
            x,y,w,h=record['bounds']
            mask[y:y+h,x:x+w]=saved[record['field']]
            mask.setflags(write=False)
            instances.append(dict(record['metadata'],mask=mask))
        depth=saved['depth'].copy()
    return meta,instances,depth


def measurements(result):
    output={}
    for field in ('wire_measurements','solder_measurements'):
        for item in result[field]:
            key=(field,item.get('instance_id',item.get('source_instance_id')),item.get('endpoint','wire'))
            output[key]=item
    return output


def compare(reference,candidate):
    left,right=measurements(reference),measurements(candidate)
    changes=[]
    for key in left.keys()|right.keys():
        if key not in left or key not in right:
            changes.append(dict(key=key,count_changed=True))
            continue
        a,b=left[key],right[key]
        ah,bh=a['height_3d'],b['height_3d']
        numeric=None
        if ah.get('height_diff_mm') is not None and bh.get('height_diff_mm') is not None:
            numeric=abs(ah['height_diff_mm']-bh['height_diff_mm'])
        record=dict(key=key,judgment_changed=ah.get('is_ok')!=bh.get('is_ok'),
                    validity_changed=ah.get('is_valid')!=bh.get('is_valid'),
                    reference_changed=(ah.get('reference'),a.get('reference_instance_id'))!=(bh.get('reference'),b.get('reference_instance_id')),
                    point_changed=ah.get('point')!=bh.get('point'),height_difference_change_mm=numeric,
                    same_height_record=ah==bh,same_mask=a.get('mask_3d_local')==b.get('mask_3d_local'),
                    baseline_height=ah,candidate_height=bh)
        changes.append(record)
    return dict(measurements=len(changes),same_measurement_count=left.keys()==right.keys(),
                judgment_changes=sum(r.get('judgment_changed',False) for r in changes),
                validity_changes=sum(r.get('validity_changed',False) for r in changes),
                reference_changes=sum(r.get('reference_changed',False) for r in changes),
                point_changes=sum(r.get('point_changed',False) for r in changes),
                height_record_changes=sum(not r.get('same_height_record',False) for r in changes),
                mask_changes=sum(not r.get('same_mask',False) for r in changes),
                max_height_difference_change_mm=max((r.get('height_difference_change_mm') or 0 for r in changes),default=0),
                same_piece_judgment=reference['is_ok']==candidate['is_ok'],records=changes)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report',type=Path)
    parser.add_argument('--fresh',action='store_true',help='Run current 2D models instead of historical fixtures')
    args=parser.parse_args()
    report=json.loads(args.report.read_text(encoding='utf-8'))
    if not report['complete']:raise ValueError('finish registration benchmarking before height replay')
    cv2.setNumThreads(1)
    path=ROOT/'config/config.json'
    cfg=load_runtime_config(path.read_text(encoding='utf-8-sig'),str(path))
    depth_path=ROOT/'demodatasets/20261120/1.png'
    raw=cv2.imdecode(np.fromfile(depth_path,np.uint8),cv2.IMREAD_UNCHANGED)
    ranges={r['piece_id']:r for r in segment_depth_image(raw,SegmentationConfig.from_dict(feature_parameters(cfg,'segmentation_3d')))}
    rows=[]
    fresh={};detector=None
    if args.fresh:
        from algorithm.application.board.detect_board import DetectBoard
        from detect_and_view import algorithm_request,_map_bytes
        request=algorithm_request(None,None)
        detector=DetectBoard(lambda message:None)
        detector.configure_gpu_worker_count(1)
        initialized=detector.handle_init(request)
        if not initialized.get('ok'):raise RuntimeError(str(initialized))
        try:
            # Complete all requested 2D diagnostics before beginning 3D replay.
            for pid in (1,5,10):
                image_path=ROOT/f'demodatasets/20261120/1_{pid}.png'
                pixels=cv2.imdecode(np.fromfile(image_path,np.uint8),cv2.IMREAD_COLOR)
                with ExitStack() as stack:
                    name=_map_bytes(stack,memoryview(pixels).cast('B'))
                    prepared=detector.prepare_2d_piece(dict(board_id='sparse-height-fresh',piece_id=pid,
                        shm_name=name,image_size=pixels.nbytes,image_format='bgr8',image_width=pixels.shape[1],
                        image_height=pixels.shape[0],image_channels=3))
                    try:
                        detector.infer_2d_piece(prepared)
                        detector.finish_2d_piece(prepared,publish_cache=False)
                        fresh[pid]=prepared['joint_entry']
                    finally:
                        detector.release_prepared_2d(prepared)
                print('fresh 2D finished',pid,'instances',len(fresh[pid]['instances']),flush=True)
        except BaseException:
            detector.release()
            raise
    with DepthPreprocessor(preprocessing_parameters(cfg)) as processor:
        fixtures=list(sorted((ROOT/'visualization/output/height-cpu-probe/fixtures').glob('nov20*.npz')))
        for fixture_or_pid in ((1,5,10) if args.fresh else fixtures):
            if args.fresh:
                pid=fixture_or_pid
                meta=dict(pid=pid,entry=fresh[pid],piece=dict(piece_id=pid,y1=0,y2=ranges[pid]['y2']-ranges[pid]['y1'],
                    depth_coordinate_space='pitch_corrected_piece_3d'),config=dict(height_config=feature_parameters(cfg,'height_measurement_3d'),
                    min_component_area=detector.min_component_area,crop_roi=detector.crop_roi,wire_rois=detector.wire_rois))
                instances=fresh[pid]['instances']
                fixture=ROOT/f'demodatasets/20261120/1_{pid}.png'
                depth=None
            else:
                fixture=fixture_or_pid
                meta,instances,depth=load_fixture(fixture)
                pid=meta['pid']
            piece=ranges[pid]
            prepared,correction=processor.prepare(raw[piece['y1']:piece['y2'],:])
            if depth is None:
                depth=prepared
            elif not np.array_equal(prepared,depth):
                raise ValueError('saved depth differs from current source: '+fixture.name+'; use --fresh to regenerate inputs')
            case=next(row for row in report['pieces'] if row['key']==f'current-{pid:02}')
            if args.fresh:
                arrays={'depth':depth};records=[]
                for index,instance in enumerate(instances):
                    mask=instance['mask'];x,y,w,h=instance['_mask_bbox']
                    field=f'mask_{index}';arrays[field]=mask[y:y+h,x:x+w]
                    fields={k:v for k,v in instance.items() if k!='mask' and not isinstance(v,np.ndarray)
                            and not k.startswith('_wire_clean')}
                    records.append(dict(field=field,shape=list(mask.shape),bounds=[x,y,w,h],metadata=fields))
                fixture_meta=dict(meta,entry={k:v for k,v in meta['entry'].items() if k in
                    ('crop_box','circle','roi_boxes','image_shape','wire_roi_checks','height_order')},
                    instances=records,correction=correction,
                    registration=case['variants']['current']['trials'][0]['result'],
                    image_path=str(fixture),image_sha256=local.fingerprint(fixture))
                arrays['metadata']=np.array(json.dumps(fixture_meta,ensure_ascii=False))
                destination=args.report.parent/'fresh-fixtures';destination.mkdir(exist_ok=True)
                np.savez_compressed(destination/f'current-{pid:02}.npz',**arrays)
            runtime=JointGeometry(1)
            runtime.height_config=HeightConfig.from_dict(meta['config']['height_config'])
            runtime.min_component_area=meta['config']['min_component_area']
            runtime.crop_roi=meta['config']['crop_roi'];runtime.wire_rois=meta['config']['wire_rois']
            try:
                outputs={}
                for name,variant in case['variants'].items():
                    registration=variant['trials'][0]['result']
                    entry=dict(meta['entry'],instances=[dict(item) for item in instances])
                    outputs[name]=runtime.measure_registered_piece(pid,entry,depth,meta['piece'],registration,correction)
                for name,value in outputs.items():
                    comparison=compare(outputs['current'],value)
                    rows.append(dict(fixture=fixture.name,fixture_sha256=local.fingerprint(fixture),
                                     key=case['key'],variant=name,depth_exactly_verified=True,comparison=comparison))
                    print(case['key'],name,'height changes',comparison['height_record_changes'],
                          'max mm',comparison['max_height_difference_change_mm'],
                          'judgment changes',comparison['judgment_changes'],flush=True)
            finally:
                runtime._instance_tasks.close()
    if detector is not None:detector.release()
    output=dict(source_report=str(args.report.resolve()),source_report_sha256=local.fingerprint(args.report),
                fresh_2d_models=args.fresh,depth_path=str(depth_path),depth_sha256=local.fingerprint(depth_path),
                note=('Current 2D models regenerated masks on pieces 1/5/10; all 2D completed before 3D; ' if args.fresh else 'Three current-board real saved segmentation fixtures; ')+
                     'same verified piece-first Pitch depth for all variants; no physical ground truth.',rows=rows)
    destination=args.report.parent/'height-replay.json'
    destination.write_text(json.dumps(output,ensure_ascii=False,indent=2),encoding='utf-8')
    print(destination.resolve())


if __name__=='__main__':main()
