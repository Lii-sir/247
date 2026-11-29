"""Build an offline mathematical flow atlas from reviewed descriptions and source anchors."""
from __future__ import annotations

import argparse
import ast
from functools import lru_cache
import hashlib
import html
import json
from pathlib import Path
import re
import subprocess

from detection_math_data import build_opportunities, build_scenes

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LABELS = dict(measured='实样等价候选', proposal='待验证设想', done='已落地', constraint='既定业务约束', caution='改变语义，慎用')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


@lru_cache(maxsize=None)
def source_ref(path, symbol):
    content = (ROOT/path).read_text(encoding='utf-8-sig')
    if path.endswith('.py'):
        matches = [node.lineno for node in ast.walk(ast.parse(content))
                   if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == symbol]
    else:
        pattern = re.compile(r'\bclass\s+' + re.escape(symbol) + r'\b|\b' + re.escape(symbol) + r'\s*\(')
        matches = [number for number, line in enumerate(content.splitlines(), 1) if pattern.search(line)]
    if not matches:
        raise ValueError(f'Missing source anchor: {path}:{symbol}')
    return dict(path=path, symbol=symbol, line=matches[0])


def fmt(value):
    return f'{value:.2f}'


def make_document():
    manifest = read_json(ROOT/'config/config.json')
    two = read_json(ROOT/'config'/manifest['config_2d'])
    three = read_json(ROOT/'config'/manifest['config_3d'])
    policy = read_json(ROOT/'config'/manifest['config_inspection'])
    scenes, opportunities = build_scenes(), build_opportunities()
    all_ids=set()
    for scene in scenes:
        ids=set()
        for node in scene['nodes']:
            if node['id'] in all_ids: raise ValueError('Duplicate node '+node['id'])
            all_ids.add(node['id']);ids.add(node['id'])
            if not node['formula'] or not node['steps']: raise ValueError('Empty node '+node['id'])
            node['sources']=[source_ref(*ref) for ref in node['sources']]
            node.update(x=38+node['col']*370, y=76+node['row']*136, w=316, h=94, scene=scene['id'])
        for edge in scene['edges']:
            if edge['source'] not in ids or edge['target'] not in ids: raise ValueError('Dangling edge '+str(edge))
        scene.update(width=1120, height=max(n['y']+n['h'] for n in scene['nodes'])+54)
    probe_path=HERE/'output/math-flow-audit/probe.json'
    probe=read_json(probe_path) if probe_path.exists() else None
    rollout_path=HERE/'output/reuse-rollout/comparison.json'
    rollout=read_json(rollout_path) if rollout_path.exists() else None
    for item in opportunities:
        item['sources']=[source_ref(*ref) for ref in item['sources']]
        key=item.get('proof_key')
        if key and not probe:
            if item['state']!='done':item['state']='proposal'
            item['proof']='本地没有实现前原型记录，故不显示原型耗时；实现状态以当前代码为准。'
        elif key in ('fit_stop','local_route','wire_reuse'):
            item['measurement']=f"局部链路 {fmt(probe['baseline']['total_ms'])} → {fmt(probe[key]['total_ms'])} ms；每模式 {probe[key]['samples']} 次有效样本"
        elif key=='silver_bbox':
            p=probe[key]
            item['measurement']=f"银浆完整检查 {fmt(p['baseline']['silver_checks_ms'])} → {fmt(p['reuse_ccl_bbox']['silver_checks_ms'])} ms；每模式 {p['baseline']['samples']} 次"
        elif key=='valid_depth':
            p=probe[key]
            item['measurement']=f"独立像素谓词 {fmt(p['isin'])} → {fmt(p['two_compares'])} ms（不代表完整 3D 总耗时）"
        if item.get('measurement') and item['state']=='done':
            item['measurement']='实现前原型：'+item['measurement']
    revision=subprocess.run(['git','rev-parse','--short','HEAD'],cwd=ROOT,capture_output=True,text=True,check=True).stdout.strip()
    paths={ref['path'] for scene in scenes for node in scene['nodes'] for ref in node['sources']}
    paths.update(ref['path'] for item in opportunities for ref in item['sources'])
    hashes={path:hashlib.sha256((ROOT/path).read_bytes()).hexdigest() for path in sorted(paths)}
    t2=two['common_2d']['parameters']['threading'];t3=three['common_3d']['parameters']['threading']
    pools=dict(cpu=t3['cpu_workers'],gpu=t2['gpu_workers'],silver=t2['silver_workers'],cpu2d=t2['cpu_process_workers'],
               reg=t3['registration_workers'],height=t3['joint_workers'],pitch=1)
    coordinate_rows=[
        ['独立相机原图','(x,y)','circle、gray、full H 的输入','照片不做 Pitch'],
        ['YOLO crop','(u,v)=(x−crop_x,y−crop_y)','原始实例、2D 引线清理、参考归属','加一次 crop 原点才到原图'],
        ['粗配准缩小图','0.306 倍灰度 AREA','粗模板相关','先缩放灰度，再阈值'],
        ['精配准源图','0.5 倍二值 NEAREST','六参数仿射搜索','先阈值，再缩放；不要与粗图共用最终 mask'],
        ['Pitch 后单片深度','(X,Y)∈[0,W)×[0,hᵢ)','全部映射、参考面、采样点','rows 仅裁行，X 保留全宽，Y 从 0 开始'],
        ['物理高度','z=(d−32768)·0.0021 mm','竖直高度差，阈值 0.8 mm','不是像素位移、不是到平面的法向距离'],
        ['整板显示坐标','Yboard=Ypiece+StartRow（明确需要时）','由上位机利用显式元数据定位','当前检测输入已分片，不能再自动二次平移'],
    ]
    cache_rows=[
        ['Pitch 深度/位移 LUT','跨片/跨图；校准参数不变','angle,pitch,z_step,offset,origin,direction','已有','不能预先取整 shift'],
        ['灰度 G / 平台 mask','当前片、当前请求代次','源图身份 + 配置','已有','不能跨片用同一内容'],
        ['CCL area / bbox','当前原始实例','原始 mask + 生产者契约','已有','清理/腐蚀后需重新统计'],
        ['普通 wire cleaned patch','当前片；2D → 3D','源 mask 身份 + min_area + kernel + shape/bbox + 原点','已落地','只读源；参数不一致则回退；thin 中段是不同输入'],
        ['填洞芯片局部区 + 面积','当前片参考归属','chip instance + source mask','已落地','保留平台优先与多个候选语义'],
        ['银浆 union / chip CCL','一次 inspect_masks','classes + 原始 instances','已有','有序单独检查分支需按请求共享，不能越过短路语义'],
        ['主 mask 采样表','当前片、当前矩阵/shape','Hfull,crop_box,源/目标shape,OpenCV后端','已有','相同 class 不表示同一实例；重叠 mask 需保留'],
        ['语义覆盖次数','当前片全部原始映射 mask','instances + depth shape','已有','布尔 union 无法恢复重叠个数'],
        ['参考面与固定参考路由','当前片','有效采样 + 排除 + 参考配置','已有；拟合稳定可早停','变形后的新片不能直接复用上一片平面'],
        ['pool 有效分母 / 椭圆核','资源内跨图（纯 shape/kernel）','shape,kernel,device,dtype','pool 分母候选；椭圆核已有','只缓存不可变数据'],
        ['缓冲池','跨请求租赁，不能同时写','shape,dtype + owner/reader lease','待验证','消费者读完才可归还或覆盖'],
    ]
    formula_rows=[
        ['当前单片完成时刻','Cᵢ ≳ max(A₃,ᵢ,C₂,ᵢ) + Dᵢ + Rᵢ + Mᵢ + 队列/IPC','当前图谱明确：同片完整 2D 是 3D 读深度之前的门槛。'],
        ['机台输入前提','A₃,ᵢ ≥ C₂,ᵢ ⇒ max(A₃,ᵢ,C₂,ᵢ)=A₃,ᵢ','开始 3D 时完整 2D 已完成；保持 2D 高于 3D 的优先级，不提前交接。'],
        ['稳定吞吐下界','S ≥ max(Δ₂, t_pitch, Wcpu/mcpu, Wgpu/mgpu, W2d/m2d, Wreg/mreg, Wh/mh)','这是理想下界；CPU核竞争、内存带宽、共享锁和尾延迟都会拉高实际值。'],
        ['短路检查的期望成本','E[T]=t₁+P(pass₁)t₂+P(pass₁∩pass₂)t₃+…','仅业务允许不返回后续诊断时适用；共享成本、条件相关性和前置依赖均须保留。'],
        ['整板时间','Tboard = maxᵢ(Cᵢ) − minᵢ(A₂,ᵢ)','不是 Σ各片耗时；机台运动/曝光到达间隔与算法服务时间分别建模。'],
        ['H 的坐标合成','Tcrop = Hfull · Translate(crop_x,crop_y)','mask 数组按反向最近邻取样；平台 ROI 多边形正向投影再栅格化。'],
        ['参考面拟合','β̂ = lstsq([x,y,1]keep,dkeep)；keep_next 由 median/MAD 更新','keep 完全不变后，重复同一求解没有新信息；这是本次早停的依据。'],
        ['灰度偏置的消去','[(d−g₀)−(plane−g₀)]·s = (d−plane)·s','实数代数相等；若要严格逐位一致，仍需保留原浮点运算顺序并对照临界阈值。'],
        ['分位数不是最大值','q=Q₉₅(d)，p*=first argmin|d−q|','独立每实例；先取原始 d 的分位点，再扣该点参考面。'],
    ]
    guards=[
        '分割与 Pitch 不能交换：先整板矫正再裁片会改变片边界的碰撞、流入和丢弃。',
        '灰度缩放/阈值不能随意交换：T(resize_AREA G) 与 resize_NEAREST(T(G)) 一般不同。',
        '形态学与映射不能交换：二维 r=6 不等于三维 r=6；还必须带足 halo。',
        '普通 wire 的清理可复用；thin 全实例与 thin 中段不可互换。',
        '2D 外观取最大外轮廓，旋转用所有有效外轮廓；二者最小矩形不保证相同。',
        '保留 first-nearest 的同值点顺序、CCL 组件顺序、EPSILON 和 < / ≥ 阈值边界。',
        '原始语义 mask、测高清理 mask、测高腐蚀 mask 是三个不同对象，不能为省一次映射而混用。',
        'normal 当前不按 2D NG 跳过 3D；缺少有效 2D 实例仍会跳过。自定义检查顺序不表示所有分支都会短路。',
    ]
    return dict(meta=dict(revision=revision,date='2026-11-29',nodes=len(all_ids),source_files=len(hashes),
                state='保留完整 2D 优先级与调度；已实现 wire 清理、芯片归属、拟合早停和银浆 CCL 统计复用',hashes=hashes,
                probe_sha256=hashlib.sha256(probe_path.read_bytes()).hexdigest() if probe else None),
        scenes=scenes,opportunities=opportunities,labels=LABELS,pools=pools,probe=probe,rollout=rollout,
        config=dict(policy=policy,two=two,three=three),coordinates=coordinate_rows,caches=cache_rows,
        formulas=formula_rows,guards=guards)


def source_markup(refs):
    return ''.join('<span class="source"><code>'+html.escape(f"{r['path']}:{r['line']} · {r['symbol']}")+'</code></span>' for r in refs)


def static_book(data):
    chunks=[]
    for scene in data['scenes']:
        cards=[]
        for node in scene['nodes']:
            esc=html.escape
            cards.append(f'<details class="book-card" data-book-node="{node["id"]}"><summary><span>{node["id"]}</span>{esc(node["title"])}'
                f'<button type="button" data-open-node="{node["id"]}" aria-label="在流程图中查看{esc(node["title"],quote=True)}">定位</button></summary>'
                '<div class="book-content"><p class="equation">'+esc(node['formula'])+'</p><p><b>成本：</b>'+esc(node['cost'])+'</p><ol>'
                +''.join('<li>'+esc(step)+'</li>' for step in node['steps'])+'</ol><div class="reuse-note">'
                +'<br>'.join(esc(v) for v in node['reuse'])+'</div>'+source_markup(node['sources'])+'</div></details>')
        chunks.append(f'<section class="book-chapter" id="book-{scene["id"]}"><h3>{html.escape(scene["title"])}</h3>'+''.join(cards)+'</section>')
    return ''.join(chunks)


def static_opportunities(data):
    esc=html.escape
    parts=[]
    for item in data['opportunities']:
        measure='<p class="measurement">'+esc(item['measurement'])+'</p>' if item.get('measurement') else ''
        parts.append(f'<article class="op-card" data-state="{item["state"]}" data-op="{item["id"]}">'
            '<div class="op-heading"><span class="priority">'+esc(item['priority'])+'</span><span class="status '+item['state']+'">'+esc(LABELS[item['state']])+'</span></div>'
            '<h3>'+esc(item['title'])+'</h3><p class="equation">'+esc(item['math'])+'</p>'
            '<p>'+esc(item['action'])+'</p><p class="guard"><b>边界：</b>'+esc(item['guard'])+'</p>'+measure
            +'<p class="proof">'+esc(item['proof'])+'</p>'+source_markup(item['sources'])+'</article>')
    return ''.join(parts)


def table(headers,rows):
    esc=html.escape
    return '<div class="table-scroll"><table><thead><tr>'+''.join('<th>'+esc(h)+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join(
        '<tr>'+''.join('<td>'+esc(str(cell))+'</td>' for cell in row)+'</tr>' for row in rows)+'</tbody></table></div>'


def build(output):
    data=make_document()
    template=(HERE/'detection_math_template.html').read_text(encoding='utf-8')
    replacements=dict(__MATH_DATA__=json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c'),
        __BOOK__=static_book(data),__OPS__=static_opportunities(data),
        __COORDINATES__=table(['坐标域','定义','用途','约束'],data['coordinates']),
        __CACHES__=table(['中间量','生命周期','复用键','当前状态','不能忽略的约束'],data['caches']),
        __FORMULAS__=table(['主题','公式','含义'],data['formulas']),
        __GUARDS__=''.join('<li>'+html.escape(v)+'</li>' for v in data['guards']))
    for key,value in replacements.items():template=template.replace(key,value)
    if re.search(r'__[A-Z_]+__',template):raise ValueError('Unexpanded template placeholder')
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(template,encoding='utf-8')
    return data


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=HERE/'detection-math-flow.html')
    args=parser.parse_args()
    data=build(args.output)
    print(f"{args.output.resolve()} | {data['meta']['nodes']} nodes | {len(data['opportunities'])} reviewed opportunities | revision {data['meta']['revision']}")
