"""Evaluate sparse proposal search and exact bounded candidate ranking.

Only this process is instrumented. Production files/configuration are not edited.
Recorded Powell candidates are replayed separately from live optimizer timing.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import html
import json
import math
import os
from pathlib import Path
import platform
import sys
import time
from unittest.mock import patch

for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'python'))

import cv2
import numpy as np
from scipy.optimize import minimize
from algorithm.runtime.config import feature_parameters,load_runtime_config
from algorithm.vision3d.alignment import registration as reg, _affine_native
import benchmark_local_affine as local


def elapsed(start):
    return (time.perf_counter()-start)*1000


def penalty(parameters,values):
    scale=max(values.get('shear_limit',.02),1e-6)
    return values.get('penalty_weight',.005)*((parameters[2]/scale)**2+(parameters[3]/scale)**2)


class SparseScore:
    """Fixed, partitioned XY samples; proposal-only, never a quality certificate."""
    def __init__(self,source,target,rois,values,stride=8,phases=((0,0),)):
        self.source,self.target,self.values=source,target,values
        self.samples=[]
        for x0,y0,x1,y1 in rois:
            coords=[]
            for dx,dy in phases:
                yy,xx=np.meshgrid(np.arange(y0+dy,y1,stride),np.arange(x0+dx,x1,stride),indexing='ij')
                coords.append(np.column_stack((xx.ravel(),yy.ravel())))
            xy=np.concatenate(coords)
            self.samples.append((xy[:,0].astype(np.float32),xy[:,1].astype(np.float32),target[xy[:,1],xy[:,0]]))
        self.x=np.concatenate([s[0] for s in self.samples])
        self.y=np.concatenate([s[1] for s in self.samples])
        self.x64=self.x.astype(np.float64)
        self.expected=np.concatenate([s[2] for s in self.samples])
        self.sizes=np.array([len(s[0]) for s in self.samples])
        self.starts=np.cumsum([0]+self.sizes[:-1].tolist())
        self.tail=self.x>=target.shape[1]//16*16
        self.cache={}
        self.calls=0

    def __call__(self,parameters):
        key=tuple(float(v) for v in parameters)
        self.calls+=1
        if key in self.cache:return self.cache[key]
        inverse=cv2.invertAffineTransform(reg._scaled_affine(parameters)).astype(np.float32)
        sh,sw=self.source.shape
        indices=[]
        for axis in (0,1):
            a,b,c=inverse[axis]
            # Follow production/OpenCV float32 row bias and fused X term.
            bias=(self.y*b+c).astype(np.float32)
            mapped=(self.x64*float(a)+bias.astype(np.float64)).astype(np.float32)
            if self.tail.any():
                mapped[self.tail]=((self.x[self.tail]*a+self.y[self.tail]*b)+c).astype(np.float32)
            indices.append(np.rint(mapped).astype(np.int32))
        sx,sy=indices
        valid=(sx>=0)&(sx<sw)&(sy>=0)&(sy<sh)
        sampled=np.zeros(self.expected.shape,np.uint8)
        sampled[valid]=self.source[sy[valid],sx[valid]]
        counts=np.add.reduceat((sampled!=self.expected).astype(np.int32),self.starts)
        losses=counts/self.sizes
        value=float(np.mean(losses)+penalty(parameters,self.values))
        self.cache[key]=value
        return value


class ExactBlocks:
    """Existing native exact kernel with Python-controlled scan bands and bounds.

    Global destination coordinates and the original canvas width are retained.
    Source tables and target block counts are built once, outside candidate loops.
    """
    def __init__(self,source,target,rois,values,band_height=64):
        started=time.perf_counter()
        loaded=_affine_native._load_library()
        if loaded is None or loaded[2] is None:
            raise RuntimeError('The current validated AVX2/FMA exact-scoring DLL is required')
        self.build,self.kernel=loaded[2]
        self.source=np.zeros(source.size+3,np.uint8)
        self.source[:-3]=source.ravel()
        self.target=np.ascontiguousarray(target)
        self.sh,self.sw=source.shape
        self.th,self.tw=target.shape
        if (source.dtype!=np.uint8 or target.dtype!=np.uint8 or source.max()>1 or target.max()>1
                or max(*source.shape,*target.shape)>=32767):
            raise ValueError('exact kernel requires binary uint8 masks and supported dimensions')
        self.values=values
        self.areas=np.array([(x1-x0)*(y1-y0) for x0,y0,x1,y1 in rois],np.float64)
        self.total_pixels=int(self.areas.sum())
        stages=[]
        if band_height==0:
            stages=[[(i,box)] for i,box in enumerate(rois)]
        else:
            count=max(math.ceil((y1-y0)/band_height) for x0,y0,x1,y1 in rois)
            for index in range(count):
                stage=[]
                for rid,(x0,y0,x1,y1) in enumerate(rois):
                    top=y0+index*band_height
                    if top<y1:stage.append((rid,(x0,top,x1,min(top+band_height,y1))))
                stages.append(stage)
        self.boxes=np.array([box for stage in stages for _,box in stage],np.int32)
        self.tiles=np.empty(((self.sh+3)//4+1,(self.sw+7)//8+1),np.uint64)
        vector_end=self.tw//16*16
        ones_counts=[int((y1-y0)*((max(0,min(x1,vector_end)-x0)+63)//64)) for x0,y0,x1,y1 in self.boxes]
        self.ones=np.empty(sum(ones_counts),np.uint8)
        self.output=np.empty(len(self.boxes),np.uint32)
        self.groups=[]
        box_index=ones_index=0
        for stage in stages:
            n=len(stage)
            pixels=sum((b[2]-b[0])*(b[3]-b[1]) for _,b in stage)
            self.groups.append(dict(start=box_index,count=n,ones_start=ones_index,
                                    region_ids=np.array([i for i,_ in stage]),pixels=pixels))
            ones_index+=sum(ones_counts[box_index:box_index+n]);box_index+=n
        ok=self.build(self.source.ctypes.data,self.sw,self.sh,self.target.ctypes.data,self.tw,
                      self.boxes.ctypes.data,len(self.boxes),self.tiles.ctypes.data,self.ones.ctypes.data,len(self.ones))
        if not ok:raise RuntimeError('cannot build exact block tables')
        self.build_ms=elapsed(started)

    def group_counts(self,inverse,group):
        start,count=group['start'],group['count']
        self.kernel(self.source.ctypes.data,self.sw,self.sh,self.target.ctypes.data,self.tw,
                    self.tiles.ctypes.data,self.ones.ctypes.data+group['ones_start'],inverse.ctypes.data,
                    self.boxes.ctypes.data+start*16,count,self.output.ctypes.data+start*4)
        return self.output[start:start+count]

    def score(self,parameters,cutoff=np.inf,group_order=None):
        inverse=cv2.invertAffineTransform(reg._scaled_affine(parameters)).astype(np.float32)
        if not np.isfinite(inverse).all() or np.max(np.abs(inverse))>8192:
            raise ValueError('inverse outside validated native range')
        prior=penalty(parameters,self.values)
        totals=np.zeros(len(self.areas),np.uint64)
        scanned=0
        if prior>cutoff+1e-12:
            return dict(pruned=True,lower_bound=float(prior),pixels=0,score=None)
        for index in range(len(self.groups)) if group_order is None else group_order:
            group=self.groups[index]
            counts=self.group_counts(inverse,group)
            totals[group['region_ids']]+=counts.astype(np.uint64)
            scanned+=group['pixels']
            lower=float(np.mean(totals/self.areas)+prior)
            if lower>cutoff+1e-12:
                return dict(pruned=True,lower_bound=lower,pixels=scanned,score=None)
        value=float(np.mean(totals/self.areas)+prior)
        return dict(pruned=False,lower_bound=value,pixels=scanned,score=value,zones=(totals/self.areas).tolist())


def full_inputs(item,values):
    source,target,_,_=local.scoring_inputs(item['gray'],item['depth'],values)
    rois=reg._affine_rois(values.get('rois'),target.shape[1],target.shape[0])
    if values.get('selected_regions') is not None:
        rois=[b for _,b in reg._affine_regions(values.get('rois'),target.shape[1],target.shape[0],values['selected_regions'])]
    return source,target,rois


ORIGINAL_SEARCH=reg._search_affine


def capture_candidates(item,values):
    original_call=reg._AffineScore.__call__
    observed={}
    def recording(self,parameters,details=False):
        result=original_call(self,parameters,details)
        key=tuple(float(v) for v in parameters)
        observed.setdefault(key,float(result[0] if details else result))
        return result
    with patch.object(reg._AffineScore,'__call__',recording):
        result=reg.refine_affine_registration(item['gray'],item['depth'],item['coarse'],values,context=item['context'])
    return np.array(list(observed),np.float64),np.array(list(observed.values())),result


def sparse_seed_search(full,start,coarse,lower,upper,values,initial_score,*,stride=8,polish_cap=None):
    began=time.perf_counter()
    sparse=SparseScore(full.source,full.target,full.rois,values,stride=stride)
    proposed=minimize(sparse,start,method='Powell',bounds=list(zip(lower,upper)),
                      options=dict(maxfev=64,maxiter=values.get('maxiter',35),
                                   xtol=values.get('xtol',.0002),ftol=values.get('ftol',.002)))
    shortlist=[np.asarray(key) for key in sorted(sparse.cache,key=sparse.cache.get)[:8]]
    # All finalists are rescored exactly; even an attractive sparse minimum is
    # only an initial point. Original parameter bounds are preserved.
    finalists=[start,proposed.x,*shortlist]
    chosen=min(finalists,key=full)
    initial=full(chosen)
    proposal_ms=elapsed(began)
    calls=full.calls
    if polish_cap is None:
        result,stages,objectives,info=ORIGINAL_SEARCH(full,chosen,coarse,lower,upper,values,initial)
    else:
        result,stage=reg._run_affine_level(full,chosen,lower,upper,values,'sparse_then_full',
                                         values.get('maxiter',35),maxfev=polish_cap)
        # A capped exact search must keep its best observed value, not the last
        # line-search point. _run_affine_level implements this recovery.
        stages,objectives,info=[stage],[full],{}
    info=dict(info,experimental_sparse=dict(stride=stride,unique_candidates=len(sparse.cache),
              proposal_ms=proposal_ms,exact_polish_calls=full.calls-calls,polish_cap=polish_cap))
    return result,stages,objectives,info


def run_optimizer(item,values,variant):
    function=ORIGINAL_SEARCH
    if variant!='current':
        stride=4 if variant=='sparse4_seed_full' else 8
        cap=64 if variant=='sparse8_seed_full64' else None
        function=lambda *args:sparse_seed_search(*args,stride=stride,polish_cap=cap)
    started=time.perf_counter()
    with patch.object(reg,'_search_affine',function):
        result=reg.refine_affine_registration(item['gray'],item['depth'],item['coarse'],values,context=item['context'])
    return dict(ms=elapsed(started),result=result)


def candidate_replay(parameters,scores,full,blocks,sparse,repeats):
    expected=int(np.argmin(scores))
    methods={}
    sparse_values=np.array([sparse(p) for p in parameters])
    # Warm caches are not used when measuring sparse ordering cost.
    for label in ('full_exact','bounded_ordered','sparse_order_bounded','sparse_top16'):
        trials=[]
        for repeat in range(repeats):
            sparse.cache.clear()
            started=time.perf_counter()
            order=list(range(len(parameters)))
            if label in ('sparse_order_bounded','sparse_top16'):
                order=sorted(order,key=lambda i:sparse(parameters[i]))
            if label=='sparse_top16':order=order[:16]
            best=np.inf;chosen=None;scanned=pruned=exact=0
            for index in order:
                if label in ('full_exact','sparse_top16'):
                    value=full(parameters[index]);scanned+=blocks.total_pixels;exact+=1
                else:
                    record=blocks.score(parameters[index],best)
                    scanned+=record['pixels']
                    if record['pruned']:
                        # Regression guard uses the separately recorded full
                        # scores, not a value visible to the ranking method.
                        assert scores[index]>best-1e-12,(index,scores[index],best)
                        pruned+=1
                        continue
                    value=record['score'];exact+=1
                if value<best or (value==best and (chosen is None or index<chosen)):
                    chosen,best=index,value
            trials.append(dict(ms=elapsed(started),winner=chosen,score=best,
                               same_winner=chosen==expected,score_delta=float(best-scores[expected]),
                               pruned=pruned,fully_evaluated=exact,
                               pixel_fraction=scanned/(len(parameters)*blocks.total_pixels)))
        methods[label]=dict(ms=local.describe([t['ms'] for t in trials]),trials=trials,
                            same_winner=all(t['same_winner'] for t in trials))
    # Zero-tolerance all-candidate parity: partitioning cannot change objective.
    parity=[blocks.score(p)['score'] for p in parameters]
    errors=np.abs(np.asarray(parity)-scores)
    if errors.max()>1e-12:raise AssertionError(('exact block parity',float(errors.max())))
    return dict(candidate_count=len(parameters),winner=expected,methods=methods,
                exact_max_difference=float(errors.max()),sparse_top16_contains_best=expected in np.argsort(sparse_values,kind='stable')[:16],
                parameters=parameters.tolist(),full_scores=scores.tolist(),sparse_scores=sparse_values.tolist())


def compare_result(actual,reference,item):
    a,b=actual['result'],reference['result']
    matrix=np.asarray(a['matrix_2d_to_3d']);control=np.asarray(b['matrix_2d_to_3d'])
    differences=local.field_displacement(matrix,control,item['gray'].shape,item['depth'].shape)
    zones=np.asarray(a['affine_zone_losses'])-b['affine_zone_losses']
    return dict(exact_matrix=bool(np.array_equal(matrix,control)),
                loss_delta=float(a['affine_score_after']-b['affine_score_after']),
                max_zone_loss_increase=float(zones.max()),projected_difference=differences,
                same_valid=a['affine_valid']==b['affine_valid'],valid=a['affine_valid'],
                ms=actual['ms'],baseline_ms=reference['ms'],speedup=reference['ms']/actual['ms'])


def summarize(report):
    output={}
    for method in ('full_exact','bounded_ordered','sparse_order_bounded','sparse_top16'):
        rows=[r['replay']['methods'][method] for r in report['pieces']]
        trials=[t for row in rows for t in row['trials']]
        output[method]=dict(pieces=len(rows),same_best=sum(row['same_winner'] for row in rows),
            replay_ms=local.describe([row['ms']['p50'] for row in rows]),
            pixel_fraction=local.describe([t['pixel_fraction'] for t in trials]),
            pruned=local.describe([t['pruned'] for t in trials]))
    for variant in report['variants']:
        rows=[r['variants'][variant] for r in report['pieces']]
        comparisons=[t['comparison'] for row in rows for t in row['trials']]
        output[variant]=dict(pieces=len(rows),trials=len(comparisons),
            ms=local.describe([row['ms']['p50'] for row in rows]),
            paired_speedup=local.describe([t['speedup'] for t in comparisons]),
            exact_matrix=sum(t['exact_matrix'] for t in comparisons),
            no_full_loss_increase=sum(t['loss_delta']<=1e-12 for t in comparisons),
            same_valid=sum(t['same_valid'] for t in comparisons),
            max_loss_increase=max((t['loss_delta'] for t in comparisons),default=0),
            max_zone_increase=max((t['max_zone_loss_increase'] for t in comparisons),default=0),
            max_workpiece_grid_displacement=max((t['projected_difference']['maximum'] or 0 for t in comparisons),default=0))
    return output


def write_report(folder,report):
    report['summary']=summarize(report)
    (folder/'results.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    e=html.escape
    parts=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>稀疏评分与精确下界实验</title>',
      '<style>body{font:16px/1.65 system-ui;max-width:1320px;margin:36px auto;padding:0 24px;color:#203044}table{border-collapse:collapse;width:100%;margin:20px 0}th,td{border:1px solid #cdd8e3;padding:9px;text-align:left}th{background:#edf3f8}img{max-width:100%}code{background:#eef;padding:2px 5px}</style>',
      '<h1>保证配准效果前提下的稀疏评分与精确下界测试</h1>',
      '<p>真实相机图与逐片 Pitch 后深度图。使用当前配置和当前精确原生评分 DLL；OpenCV 单线程。未修改生产算法。以下将固定候选回放与重新运行优化器分开报告。</p>',
      '<h2>固定候选回放</h2><p>候选取自当前 Powell 的真实调用轨迹。全量评分与分块评分使用相同逆变换、全局坐标和取整。下界分母为原评分区全部像素数；累计下界严格大于当前最佳分数（另留 1e-12 数值余量）才淘汰。稀疏排序只调整检查顺序，不丢候选；Top-16 为有损对照。</p>',
      '<table><tr><th>方法</th><th>同批最优候选完全相同</th><th>每片候选回放 P50 / P95 ms</th><th>需处理评分面积比例中位数</th></tr>']
    for method in ('full_exact','bounded_ordered','sparse_order_bounded','sparse_top16'):
        row=report['summary'][method];s=row['replay_ms']
        parts.append(f'<tr><td>{method}</td><td>{row["same_best"]}/{row["pieces"]}</td><td>{s["p50"]:.2f} / {s["p95"]:.2f}</td><td>{row["pixel_fraction"]["p50"]:.1%}</td></tr>')
    parts+=['</table><p>此表不包含候选生成时间。稀疏排序的时间包含全部候选的稀疏评分。原生表构建时间、完整轨迹和逐片候选数保存在 JSON。需处理面积是按评分区统计，内核已有的均匀块跳过仍保留，不等于实际逐像素读取量。分块调度由 Python 实验层控制。相同候选最优不代表能让 Powell 原轨迹省时，因为 Powell 仍需要每次的完整数值。</p>',
      '<h2>实际精配准流程：稀疏给初值，再完整精修</h2>',
      '<p>稀疏 Powell 最多 64 次函数评估，保留初值、搜索终点及稀疏 Top-8，全部用完整目标重排。随后在原生产边界内执行完整 Powell，或执行完整评分 64 次预算对照。所有准备、稀疏搜索、重排和完整精修计入总耗时。基线/候选按轮交替顺序测量，先各自预热。没有事后选择性回退隐藏失败。</p>',
      '<table><tr><th>方案</th><th>每片总精配准 P50 / P95 ms</th><th>矩阵完全相同</th><th>完整损失不增加</th><th>有效标志相同</th><th>最大完整损失增加</th><th>最大工作区网格差异 px</th></tr>']
    for method in report['variants']:
        row=report['summary'][method];s=row['ms']
        parts.append(f'<tr><td>{method}</td><td>{s["p50"]:.2f} / {s["p95"]:.2f}</td><td>{row["exact_matrix"]}/{row["trials"]}</td><td>{row["no_full_loss_increase"]}/{row["trials"]}</td><td>{row["same_valid"]}/{row["trials"]}</td><td>{row["max_loss_increase"]:.7f}</td><td>{row["max_workpiece_grid_displacement"]:.4f}</td></tr>')
    parts+=['</table><p>完整损失更低或有效标志相同不等于物理定位更准确。网格差异相对当前矩阵，不是人工真值。矩阵发生变化时不能宣称测高不变；需额外检查掩码、参考归属、有效深度和高度判定。固定候选最优可能与 Powell 最终返回点不同，报告未混为一谈。</p>',
      '<h2>逐片结果与叠加</h2><p>叠加左侧为当前配准，右侧为 sparse8_seed_full；黄色是深度边缘，紫色是相机阈值轮廓。</p>']
    for row in report['pieces']:
        parts+=['<details><summary>'+e(row['key'])+' · '+str(row['replay']['candidate_count'])+' 个不同候选</summary>',
                '<pre>'+e(json.dumps({k:row[k] for k in ('exact_build_ms','replay_parity','quality')},ensure_ascii=False,indent=2))+'</pre>',
                '<img loading="lazy" src="'+e(row['key'])+'.png"></details>']
    parts+=['<h2>环境与边界</h2><pre>'+e(json.dumps(report['environment'],ensure_ascii=False,indent=2))+'</pre>',
            '<p>解码、外部 Pitch、共享内存/IPC、整板并发和测高不在本次精配准计时中；独立性能不能直接外推整板吞吐。输入哈希、当前标定、参数、重复轮次与源码快照保存在同目录。</p></html>']
    height_path=folder/'height-replay.json'
    if height_path.exists():
        height=json.loads(height_path.read_text(encoding='utf-8'))
        height_parts=['<h2>当前分割与逐片深度的测高对照</h2><p>'+e(height['note'])+'</p>',
            '<table><tr><th>样本</th><th>方案</th><th>测量项</th><th>高度记录变化数</th><th>最大高度差变化 mm</th><th>单项判定变化数</th><th>整片判定相同</th></tr>']
        for row in height['rows']:
            c=row['comparison']
            height_parts.append('<tr>'+''.join('<td>'+e(str(v))+'</td>' for v in
                (row['key'],row['variant'],c['measurements'],c['height_record_changes'],
                 round(c['max_height_difference_change_mm'],6),c['judgment_changes'],c['same_piece_judgment']))+'</tr>')
        height_parts+=['</table><p>旧缓存因与当前逐片 Pitch 有少量深度像素差异而被拒绝。本表采用 --fresh 重新运行当前 2D 模型，在全部 2D 完成后对同一当前深度、同一分割依次换矩阵测高。新的分割和深度快照保存于 fresh-fixtures/，数值与单项判定保存在 height-replay.json。仅 3 片、无物理真值；“整片判定相同”不能替代所有单项保持一致。</p>']
        parts[-1:-1]=height_parts
    (folder/'report.html').write_text('\n'.join(parts),encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--datasets',nargs='+',choices=['current','legacy1','legacy2'],default=['current','legacy1','legacy2'])
    p.add_argument('--pieces',type=int,nargs='+',default=list(range(1,11)))
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--band-height',type=int,default=64)
    p.add_argument('--variants',nargs='+',choices=['current','sparse8_seed_full','sparse4_seed_full','sparse8_seed_full64'],
                   default=['current','sparse8_seed_full','sparse4_seed_full','sparse8_seed_full64'])
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    if args.repeats<1 or args.band_height<0 or 'current' not in args.variants:p.error('positive repeats; nonnegative band height; include current baseline')
    cv2.setNumThreads(1)
    config_path=ROOT/'config/config.json'
    config=load_runtime_config(config_path.read_text(encoding='utf-8-sig'),str(config_path))
    values=feature_parameters(config,'dynamic_affine_3d')
    folder=args.output or ROOT/'visualization/output/sparse-affine'/datetime.now().strftime('run-%Y%m%d-%H%M%S')
    folder.mkdir(parents=True,exist_ok=False)
    (folder/'benchmark_source.py').write_bytes(Path(__file__).read_bytes())
    specs={'current':('current',ROOT/'demodatasets/20261120',ROOT/'demodatasets/20261120/1.png','1'),
           'legacy1':('legacy1',ROOT/'demodatasets/2061106/2D',ROOT/'demodatasets/2061106/3D/1.png','1'),
           'legacy2':('legacy2',ROOT/'demodatasets/2061106/2D',ROOT/'demodatasets/2061106/3D/2.png','2')}
    items,provenance,_=local.load_items(config,[specs[d] for d in args.datasets],set(args.pieces))
    report=dict(complete=False,environment=dict(python=sys.version,opencv=cv2.__version__,numpy=np.__version__,
        cpu=platform.processor(),opencv_threads=cv2.getNumThreads(),script_sha256=local.fingerprint(__file__),
        production_source_sha256=local.fingerprint(ROOT/'python/algorithm/vision3d/alignment/registration.py'),
        native_dll_sha256=local.fingerprint(ROOT/'python/algorithm/vision3d/alignment/native/affine_score.dll')),
        values=values,inputs=provenance,variants=args.variants,settings=dict(repeats=args.repeats,band_height=args.band_height),pieces=[])
    for item in items:
        source,target,rois=full_inputs(item,values)
        parameters,scores,captured=capture_candidates(item,values)
        full=reg._AffineScore(source,target,rois,values.get('penalty_weight',.005),values.get('shear_limit',.02),cache_enabled=False)
        full(parameters[0])
        blocks=ExactBlocks(source,target,rois,values,args.band_height)
        sparse=SparseScore(source,target,rois,values)
        replay=candidate_replay(parameters,scores,full,blocks,sparse,args.repeats)
        print(item['key'],'replay',len(parameters),'parity',replay['exact_max_difference'],
              [(k,round(v['ms']['p50'],2),v['same_winner']) for k,v in replay['methods'].items()],flush=True)
        # Production full pipeline is measured without candidate capture hooks.
        for name in args.variants:run_optimizer(item,values,name)
        variants={name:dict(trials=[]) for name in args.variants}
        for repeat in range(args.repeats):
            order=args.variants if repeat%2==0 else list(reversed(args.variants))
            current={name:run_optimizer(item,values,name) for name in order}
            for name in args.variants:
                comparison=compare_result(current[name],current['current'],item)
                variants[name]['trials'].append(dict(comparison=comparison,**current[name]))
        for row in variants.values():row['ms']=local.describe([r['ms'] for r in row['trials']])
        quality={name:row['trials'][0]['comparison'] for name,row in variants.items()}
        record=dict(key=item['key'],dataset=item['dataset'],piece_id=item['piece_id'],exact_build_ms=blocks.build_ms,
                    replay=replay,replay_parity=replay['exact_max_difference'],variants=variants,quality=quality)
        report['pieces'].append(record)
        baseline_result=variants['current']['trials'][0]['result']
        chosen=variants.get('sparse8_seed_full',variants['current'])['trials'][0]['result']
        local.save_image(folder/(item['key']+'.png'),np.concatenate((local.edge_overlay(item,baseline_result['matrix_2d_to_3d']),
                         local.edge_overlay(item,chosen['matrix_2d_to_3d'])),axis=1))
        write_report(folder,report)
        print(item['key'],'optimizer',[(k,round(v['ms']['p50'],2),round(quality[k]['loss_delta'],6),
             round(quality[k]['projected_difference']['maximum'],3)) for k,v in variants.items()],flush=True)
    report['complete']=True
    write_report(folder,report)
    print('REPORT',folder.resolve(),flush=True)
    print(json.dumps(report['summary'],indent=2),flush=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
