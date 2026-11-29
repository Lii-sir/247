"""Mathematical audit of the per-piece production path; documentation only."""

B = 'python/algorithm/application/board/detect_board.py'
P = 'python/algorithm/application/board/board_pipeline.py'
R = 'python/algorithm/vision3d/alignment/registration.py'
H = 'python/algorithm/vision3d/measurement/height_measurement.py'
J = 'python/algorithm/vision3d/measurement/joint_geometry.py'
S = 'python/algorithm/vision2d/silver_inspection.py'
A = 'python/algorithm/vision2d/chip_anomaly.py'
G = 'python/algorithm/vision2d/defect_geometry.py'
C = 'python/algorithm/vision2d/circle_roi.py'
I = 'python/algorithm/vision2d/segmentation_instances.py'
HR = 'python/algorithm/vision3d/measurement/height_references.py'
DLL = 'smartray_pitch_dll/PitchCorrector.cs'


def build_scenes():
    scenes = []

    def scene(key, title, subtitle, lanes):
        value = dict(id=key, title=title, subtitle=subtitle, lanes=lanes, nodes=[], edges=[])
        scenes.append(value)
        return value

    def n(s, key, title, subtitle, col, row, pool, formula, cost, steps, reuse, sources, kind='work'):
        s['nodes'].append(dict(id=key, title=title, subtitle=subtitle, col=col, row=row, pool=pool,
            formula=formula, cost=cost, steps=steps, reuse=reuse, sources=sources, kind=kind))

    def e(s, a, b, label='', kind='flow'):
        s['edges'].append(dict(source=a, target=b, label=label, kind=kind))

    s = scene('overview', '逐片总流程', '机台先完成完整 2D，再开始 3D；保持 2D 高于 3D 的既定优先级。3D 阶段内逐片 Pitch、逐片提交。',
              ['2D 逐个提交', '独立诊断 / 结果', 'Pitch 逐片产出 → 3D'])
    n(s,'o-submit','提交第 i 片 2D','到达顺序不等于等待响应',0,0,'caller',
      'A₂,ᵢ = 第 i 片 2D 请求到达时刻', '每片一次；板号 + 片号 + 请求代次',
      ['上位机按机台节拍逐个调用异步接口；是否等待上一片响应由调用方决定。',
       'BoardPipeline 允许多个片号同时在途；已消费的缓存不能跨扫描代次复用。'],
      ['同板同片只配对一次；不能拿上一板结果补当前板。'],[(P,'submit_2d')])
    n(s,'o-prepare','读图 / 圆 / crop / 灰度','灰度和平台掩码就绪',0,1,'cpu',
      'G = gray(I)；M₂ = close₅(resize_area(G, 0.306) > 50)', '图像扫描 O(N₂) + 圆搜索',
      ['raw BGR 输入挂接共享内存；encoded 输入须解码。', '当前全图灰度只生成一次，供平台掩码、后续配准和可选 SIFT 共享。'],
      ['这些输入随完整 2D 结果一起缓存；不改变先完成 2D 再执行 3D 的优先级。'],[(B,'prepare_2d_piece')])
    n(s,'o-gpu','YOLO → 掩码 → 外观','同 GPU 资源内部依次执行',0,2,'gpu',
      'I_crop → {M_class,k} → chip anomaly scores', '网络推理 + GPU/CPU 掩码搬运',
      ['每个资源槽拥有独立模型和 CUDA 流。', '本片 YOLO 后处理和 EfficientAD 外观完成后，才启动 geometry。'],
      ['普通计时不能解释全部 CUDA 同步等待；不能把网络 enqueue 时间当作纯 GPU 执行时间。'],[(B,'infer_2d_piece')])
    n(s,'o-geometry','引线弯曲 / 缺线 / 旋转','可供 3D 使用的实例快照',0,3,'cpu',
      'instances + 原始 mask + bending + chip angle', '局部形态学、轮廓与矩形',
      ['prepare_joint_piece 先完成引线检查，再完成旋转诊断。', '灰度、平台掩码、原始实例和几何参数已齐，但当前 state.entries 还未发布。'],
      ['普通 wire 的清理局部掩码、输入身份、参数和原点在此缓存，供后续 3D 使用；完整 2D 仍必须完成。'],[(B,'prepare_joint_piece'),(P,'submit_2d')])
    n(s,'o-boundary','银浆允许边界准备','与 GPU 分支并行',1,2,'silver',
      'B = detection crop 四边独立内缩', '当前 roi_inset：O(1)',
      ['normal 使用 ROI 内缩，不运行模板匹配或 SIFT。', '旧多边形/模板模式是兼容分支，不能作为当前每片固定成本。'],
      ['不要为已经是四个坐标运算的边界再引入复杂图像缓存。'],[(B,'prepare_silver_boundary'),(S,'_roi_inset_boundary')])
    n(s,'o-full2d','银浆检查 → 完整 2D 发布','当前 3D 的真实门槛',0,4,'cpu2d',
      'C₂,ᵢ = 完整 2D 回应 / 缓存就绪时刻', '独立进程 + 结果传输 + 轻量合并',
      ['geometry 和边界均结束后，独立 CPU 进程依次执行溢出、连续性和公开几何。',
       'postprocessed 回调才写 state.entries，并唤醒该片待处理的 3D。'],
      ['已共享实例 mask；不同子进程复用同一批只读共享区。'],[(P,'submit_2d'),(B,'finish_2d_piece')])
    n(s,'o-pitch','原始深度逐片 Pitch','输入全宽、只裁本片原始行',2,0,'pitch',
      'Pᵢ = P₀ + Σⱼ≤ᵢ(t_pitch,j + t_callback,j)', '逐片串行；单片内部按独立条带并行',
      ['DLL CorrectPieces 按 ranges 的顺序处理并同步调用 onPieceReady。', '回调只提交异步检测并保存 Task；不要在回调里 Wait / Result。'],
      ['LUT 已在 corrector 构造时生成；复用 corrector，不要每片重建。'],[(DLL,'CorrectPieces'),(DLL,'Project')])
    n(s,'o-submit3','Pitch 好一片，提交一片','不要等整板 Pitch 完成',2,2,'caller',
      'A₃,ᵢ ≈ Pᵢ + 提交/搬运开销', '仅 uint16 本片缓冲区 + 校正元数据',
      ['机台开始本阶段前 2D 已全部完成；3D 进入 Bridge 时不再做 Pitch，也不等待其余九片。', '兼容异常调用仍保留：同片 2D 未完则等待，从未提交且无缓存则 missing_2d_result 跳过。'],
      ['必须先发同片 2D 请求；没有“未来 2D 到来自动重试”的逻辑。'],[(P,'submit_3d_piece'),(P,'_start_piece_if_ready')])
    n(s,'o-join','同片汇合与跳过判定','当前等待完整 2D',2,4,'gate',
      'S₃,ᵢ ≥ max(A₃,ᵢ, C₂,ᵢ)', '等待不占执行器 worker；回调唤醒',
      ['有效 mask 缺失：NG 跳过；显式关闭 3D 项：disabled。', '2D NG 是否跳过取决于策略；normal 当前 skip_3d_on_2d_ng=false。'],
      ['此门控属于业务优先级。机台输入前提为 A₃,ᵢ≥C₂,ᵢ，因此正常执行没有等待未完成 2D 的额外窗口。'],[(P,'_start_piece_if_ready')],'gate')
    n(s,'o-register','本片读取 → 粗配准 → 仿射','配准进程',2,5,'reg',
      'Hᵢ : 原图 2D → 本片 Pitch 后 3D', 'O(N) 预处理 + K 次评分',
      ['当前在完整 2D 门槛之后才打开本片深度。', '配准只消耗灰度、平台掩码、深度和配置，不读取银浆检测结果。'],
      ['保持完整 2D 优先级；不提前配准、不做投机执行，本次只缩减重复纯计算。'],[(P,'_submit_joint'),(R,'register_arrays')])
    n(s,'o-height','映射 / 参考面 / 测高','独立测高进程',2,6,'height',
      'Δh = [d* − (a x* + b y* + c)] · z_step', '一次主映射表 + 局部像素与分组 P95',
      ['原始语义 mask 用于排除与参考面；清理后的 wire 用于测高，不能混用。', '全部 wire/thin/bond 参与测高；2D 弯曲 ROI 不筛除 3D 目标。'],
      ['参考面保留点稳定后早停、普通 wire 清理结果复用、局部芯片归属均有实样等价证据。'],[(J,'measure_registered_piece'),(J,'_measure_piece')])
    n(s,'o-return','合并本片结果并释放缓存','单片返回，不设整板回包屏障',1,7,'result',
      'T_board = maxᵢ Cᵢ − 第一条请求到达时刻', '小型结构合并 + JSON/IPC',
      ['最终 OK 同时要求已启用 2D 诊断和 3D 测量通过。', '消费本片缓存和共享区租约；其余片继续运行。'],
      ['不能把多个片的 elapsed_ms 相加当整板耗时。'],[('python/algorithm/application/board/board_results.py','join_piece_diagnostics'),(P,'_finish_piece_request')])
    for a,b,label,kind in [('o-submit','o-prepare','','flow'),('o-prepare','o-gpu','','flow'),('o-prepare','o-boundary','并行','fork'),
        ('o-gpu','o-geometry','','flow'),('o-geometry','o-full2d','','flow'),('o-boundary','o-full2d','边界就绪','join'),
        ('o-pitch','o-submit3','片 i 就绪立即提交','flow'),('o-submit3','o-join','','flow'),('o-full2d','o-join','完整 2D 就绪','join'),
        ('o-join','o-register','通过门控','flow'),('o-register','o-height','','flow'),('o-height','o-return','','flow'),
        ('o-join','o-return','跳过 / 禁用','skip')]: e(s,a,b,label,kind)

    s=scene('two-d','2D 数学展开','normal 当前全量分支：GPU 完成后做几何，再由独立进程完成银浆和公开几何。',
            ['图像与 GPU', 'CPU 几何 / 银浆', '可共享的不变量'])
    n(s,'d-input','图像输入','BGR8 共享视图 / encoded 解码',0,0,'cpu',
      'I ∈ {0,…,255}^(H×W×3)', 'encoded 解码 O(N₂)；BGR8 挂接避免压缩解码',
      ['不改变图片内容时，raw BGR 是更直接的数据路径。', '输入生命周期由调用方持有至相应请求完成。'],
      ['共享内存不等于整条链路零复制；crop、GPU 张量和进程输入仍有各自成本。'],[(B,'prepare_2d_piece'),(B,'_read_2d')])
    n(s,'d-circle','搜索 ROI 内找圆','灰度 → 高斯 → Hough 候选',0,1,'cpu',
      '候选评分 = ‖(c − c_expected) / scales‖₂；选择最小者', '仅圆搜索 ROI；最多 3 组 Hough 参数',
      ['normal 搜索范围 [3100,650,5100,2250]，固定半径附近搜索。', '第一组找到候选便停止；不是把三次 Hough 必定全部执行。'],
      ['候选：将后续全图灰度提前生成，再把其 ROI 视图传入圆检测，省一次 ROI 转灰度。'],[(C,'find_circle')])
    n(s,'d-crop','圆相对裁剪','所有后续局部坐标的起点',0,2,'cpu',
      'x₁ = round(cₓ + r·δₓ₁)，其余边同理；随后裁到图像边界', 'O(1) 坐标；当前有 crop.copy()',
      ['每个原始 mask 的坐标以 crop 左上角为原点。', '公开 2D 坐标必须加 crop 偏移，不能重复相加。'],
      ['每片只保存一份 crop_box 和 circle，后续 ROI 都由它们派生。'],[(B,'_stream_crop'),(C,'crop_from_config')])
    n(s,'d-gray','一次全图灰度 / 平台掩码','已落地的请求内复用',0,3,'cpu',
      'M₂ = close₅( resize_AREA(G, 0.306) > 50 )', '一次 O(N₂) 灰度；缩小后的形态学',
      ['gray_image 传给平台掩码，并保留给 3D 配准。', '不需要 3D 且没有模板边界消费者时不强制生成全图灰度。'],
      ['不能把阈值与 resize 顺序交换；这里与精配准 0.5 倍 nearest 二值图也不相同。'],[(B,'prepare_2d_piece'),(R,'platform_mask_2d')])
    n(s,'d-yolo','YOLO 实例分割','独立模型槽位 / 流',0,4,'gpu',
      'I_crop → detections(class, confidence, binary mask)', '网络前向 + 后处理；数据相关',
      ['配置控制置信度、NMS 和推理尺寸。', '本片 CPU mask 提取位于同 GPU 资源持有期间，需结合排队看 GPU 是否被 CPU 工作拖住。'],
      ['批量化可提高吞吐但可能增加首片延迟；不能默认把逐片流改成整板 batch。'],[(B,'infer_2d_piece')])
    n(s,'d-label','按类连通域整理实例','局部传回 / bbox / area',0,5,'gpu',
      'M_class = ⋃ mask_prediction；CCL₈(M_class) → instances', 'O(局部分组像素)；而非每张预测都全图传回',
      ['相邻/重叠预测先分组，按类别做 8 连通拆分。', '同类连通区域来自多个预测时按置信度确定来源元数据；小于 min_component_area 过滤。'],
      ['_mask_bbox、_mask_area_px、0/255 契约已复用到旋转、外观和 IPC。'],[(I,'extract_instances'),(I,'_label_group')])
    n(s,'d-ad','芯片外观 EfficientAD','最大外轮廓 → 透视校正 → 模型',0,6,'gpu',
      's = mean(TopK(pool₇(anomaly_map)))；可按 checkpoint 标定归一化；s > θ 为 NG', '每 chip 一次校正与对应模型预测',
      ['normal 使用 pool+top，pool_kernel=7；长宽比决定 chip_short 或 chip_long。', '池化边缘使用实际有效像素数作分母，不能直接改成固定除以 49。'],
      ['候选：pooled_count 只依赖图尺寸、kernel、device/dtype，可按模型资源缓存。', '外观只取最大外轮廓，与旋转取全部有效外轮廓不同。'],[(A,'_chip_contour_points'),(A,'_pooled_topk'),(A,'inspect')])
    n(s,'d-wire','引线清理 / 弯曲 / 缺线','wire 与 thin 原始实例',1,7,'cpu',
      'Mclean = open₅(close₅(M))；ρ = |Mclean ∩ ROI ∩ Q| / |Mclean ∩ ROI|', '局部 bbox + 形态学 halo + ROI 周边扫描',
      ['按最大重叠选 ROI，在 ROI 像素周界找两个接触段，四个端点组成有效四边形 Q。',
       'ρ ≥ 0.75 且几何有效才通过；缺线检查复用 roi_id 和分母，异常/空清理保留原始 mask 回退语义。'],
      ['已实现：普通 wire 清理结果按输入身份和参数缓存，并以局部只读 patch 传给 3D；thin 中段仍单独清理。'],[(B,'_measure_2d_wire_instances'),(G,'clean_mask_crop'),(G,'measure_wire_bending'),('python/algorithm/vision2d/wire_preparation.py','cached_wire_cleaning')])
    n(s,'d-rotation','芯片旋转','所有有效外轮廓的最小面积矩形',1,8,'cpu',
      'δ = ((atan2(vlong)·180/π + 45) mod 90) − 45；|δ| ≤ 3°', '局部轮廓 + minAreaRect',
      ['面积与 bbox 已直接使用 CCL 统计。', '保留横放/竖放均取最近图像轴的偏差语义。'],
      ['不能直接使用外观模块的最大轮廓矩形代替。'],[('python/algorithm/vision2d/chip_alignment.py','measure_chip_alignment')])
    n(s,'d-boundary','银浆边界','与 GPU 分支并行准备',2,4,'silver',
      'B = [l, W−r] × [t, H−b]（允许边界按连续坐标定义）', '当前 O(1)',
      ['银浆检查在 crop 坐标系；半开数组区间与连续多边形边界的判定不能混淆。', '允许边界、容差和最小缺陷面积均由参数决定。'],
      ['roi_inset 不需要额外图像识别。'],[(S,'_roi_inset_boundary')])
    n(s,'d-overflow','银浆溢出','只标记超容差候选区域',1,9,'cpu2d',
      'C = {p∈Msilver : signed_distance(p,B) > tolerance + ε}', 'O(银浆有效像素 / 边界外候选 + 候选 bbox)',
      ['对 C 做 8 连通，面积达到 min_area_px 才是缺陷。', '已跳过空候选的 CCL，并保持偶数左上角的 2×2 扫描对齐以保留区域顺序。'],
      ['已落地：面积从布尔向量与 CCL stats 直接得到，不再反复扫描整图。'],[(S,'measure_overflow')])
    n(s,'d-continuity','银浆连续性','每 chip 外扩矩形环带 + 72 扇区',1,10,'cpu2d',
      'R = expanded_bbox(chip) ∖ bbox(chip) ∖ all_chips；coverageₖ = |Rₖ ∩ (silver ∪ occlusion)| / |Rₖ|', 'CCL + 局部角度 / bincount + 汇总',
      ['outward_length=20 px；角度按环带像素相对 bbox 中心计算；当前遮挡膨胀=0。',
       '有效扇区须 covered_px ≥ 3 且 coverage ≥ 0.01；有 missing 扇区即断连，无有效扇区为 uncertain。',
       '当前 min_visible_sector_ratio 虽被校验，算法没有用它排除扇区；图中不赋予不存在的过滤行为。'],
      ['已实现：复用 CCL 的紧 bbox 与面积，省去再次 nonzero 芯片区域再求 min/max/面积。', '通用 helper 未收到统计时仍保留原计算；此前仅缩小汇总数组的实验与本项不同。'],[(S,'measure_continuity'),(S,'_measure_chip_component')])
    n(s,'d-publish','公开几何 / 合并完整 2D','原始 mask 与清理 mask 各有用途',1,11,'result',
      'is_ok₂ = 有有效实例 ∧ 所有已启用诊断通过（默认全量路径）', '轮廓近似 + 结果序列化 + 发布缓存',
      ['实例公开几何与引线测量几何的 epsilon / mask 不完全相同，不能直接合并 JSON。', '完整响应缓存就绪后才允许当前 3D 分支开始。'],
      ['仅能复用相同 mask 的原始面积/bbox/轮廓，不可混用不同 epsilon 或清理前后的轮廓。'],[(B,'finish_2d_piece'),('python/algorithm/vision2d/instance_geometry.py','mask_geometry')])
    seq=['d-input','d-circle','d-crop','d-gray','d-yolo','d-label','d-ad','d-wire','d-rotation','d-overflow','d-continuity','d-publish']
    for a,b in zip(seq,seq[1:]):e(s,a,b)
    e(s,'d-gray','d-boundary','可并行','fork');e(s,'d-boundary','d-overflow','等待边界','join')

    s=scene('pitch','Pitch 数学展开','校正作用于逐片局部栅格；一片处理完成便回调提交，检测侧不重复矫正。',
            ['逐片数据路径', '一次性参数 / 异步提交', '数学约束'])
    n(s,'p-source','原始 uint16 深度','先选本片原始行，保留全宽',0,0,'pitch',
      'd∈[1,65534]；z=(d−32768)·0.0021 + z_origin（mm）', '读取本片 O(N₃)',
      ['0 / 65535 是无效深度。', 'DLL CorrectPiece 的 sourceOffset 指向整板输入，本片行坐标仍从 0 重新计。'],
      ['不能用“整板矫正后再裁片”替换“裁原始片后局部矫正”：片边界处的投影和丢弃不同。'],[(DLL,'ProjectPiece'),(DLL,'Project')])
    n(s,'p-lut','复用 65536 项查找表','校准参数不变时只建立一次',1,0,'pitch',
      'recover_ideal：z′=z/cosβ；shift(d)=−z·tanβ / pitch；β=6.8°，pitch=0.02 mm', '一次 O(65536)；随后逐像素 O(1)',
      ['Python _depth_lookup 缓存参数表；DLL corrector 构造时快照参数并建表。', '同参数下同时复用新深度编码与连续坐标位移。'],
      ['已实现，不能再把三角函数当成逐像素开销。'],[(DLL,'PitchCorrector'),('python/algorithm/vision3d/depth/tilt_correction.py','_depth_lookup')])
    n(s,'p-next','取下一片范围','按传入范围顺序串行',0,1,'pitch',
      'piece i = raw[startRowᵢ:endRowᵢ, :]', '每片独立输出缓冲',
      ['先校验 ranges 与片号唯一性；不等上一片检测结果。', '每片输出内存可独立进入异步检测，但原始整板输入须持有至 CorrectPieces 返回。'],
      ['缓冲池可减少分配/搬运，但必须等消费者完成才可归还。'],[(DLL,'CorrectPieces')])
    n(s,'p-map','查表 / 坐标取整 / 边界过滤','扫描轴与条带方向正交',0,2,'pitch',
      'q′ = round_to_even(q + shift[d])；d′=LUT_depth[d]', 'O(有效输入像素)，独立条带可并行',
      ['rows 扫描时按列分条带，每条带覆盖全部本片行，跨条带不发生写冲突。', '丢弃片外坐标和无效新深度；无人工补洞。'],
      ['q + round(shift) 不等于 round(q + shift)，不能为了查表整数位移改变舍入顺序。'],[(DLL,'Project')])
    n(s,'p-max','碰撞取最大新深度','同一目标像素按 max 合并',0,3,'pitch',
      'Dout(q′,u) = max{ LUT_depth[d(q,u)] : 投影到同一(q′,u) }', 'O(投影像素)；当前条带内无需原子操作',
      ['Python 用 maximum.at；DLL 条带内顺序比较最大值。', 'max 归约可交换，但输入裁剪域、舍入和边界过滤不可改变。'],
      ['在二维掩码侧做同一仿射不能替代深度相关的 Pitch 非线性映射。'],[(DLL,'Project'),('python/algorithm/vision3d/depth/tilt_correction.py','correct_smartray_pitch')])
    n(s,'p-ready','onPieceReady(piece i)','同步回调，任务异步',0,4,'caller',
      '回调成本 = enqueue + buffer publication；不应包含完整 RTT₃,ᵢ', '每片一次',
      ['回调中调用 DetectPieceAsync 并保存 Task；立即返回去校正下一片。', '所有片发出之后再 Task.WhenAll，避免形成 Pitch→检测→下一片 Pitch 的人为串行。'],
      ['这是调用侧契约；当前 DLL 本身无法替上位机保证回调非阻塞。'],[(DLL,'CorrectPieces')])
    n(s,'p-detect','提交本片已校正 3D','Bridge 不再运行 Pitch',1,4,'caller',
      'depth_width × depth_height × 2 bytes，piece-local uint16', '共享内存/原始字节搬运 + 元数据校验',
      ['StartRow 是溯源信息；piece_depth_geometry 在检测端设 y1=0。', '测高点返回 pitch_corrected_piece_3d；不应再自动加整板 StartRow。'],
      ['若需要整板显示，由上位机用显式坐标元数据换算，不要两次补偏移。'],[('python/algorithm/application/board/board_depth.py','piece_depth_geometry')])
    for a,b in [('p-source','p-next'),('p-next','p-map'),('p-map','p-max'),('p-max','p-ready'),('p-ready','p-detect')]:e(s,a,b)
    e(s,'p-lut','p-map','共享只读表','reuse');e(s,'p-ready','p-next','回调返回，下一片','loop')

    s=scene('three-d','配准与测高数学展开','normal 使用 roi_overlap；独立 3D 中心线实验与 legacy 局部平台回退不作为本图主流程。',
            ['配准 / 参考面准备', '目标测高', '共享中间量 / 结果'])
    n(s,'h-read','门控后读取本片深度','raw packed uint16',0,0,'cpu',
      'D∈uint16^(hᵢ×W)；piece y ∈ [0,hᵢ)', '本片打开/读取；随后复用共享区',
      ['当前完整 2D 就绪后才读；空 2D/策略跳过不会先读再丢弃。', '配准与测高进程使用同一份本片深度，不各自复制一次。'],
      ['保持共享输入只读；测量腐蚀只写自己拥有的数组。'],[(P,'_start_piece_if_ready')])
    n(s,'h-mask','平台图与仿射目标预处理','两个用途的 mask 不是同一个',0,1,'reg',
      '粗：close₅(D>0)；精：close₃(D>0)；源精配准：close₃(resize_NEAREST(G>50,0.5))', 'O(N₂+N₃)；不同尺度/核分别派生',
      ['粗平台图在粗配准前生成；精配准图在后续 refine_affine_registration 内生成。2D 粗图来自灰度 AREA 缩放后阈值，精图先阈值再 NEAREST。', '配准的 D>0 会包括 65535；测高排除 65535，不能擅自统一成同一有效性定义。'],
      ['可复用完全相同的原始谓词，但不可直接用粗 mask 替代精 mask。'],[(R,'platform_mask_3d'),(R,'refine_affine_registration')])
    n(s,'h-coarse','粗配准：模板相关','归一化互相关 + 最佳平移',0,2,'reg',
      'NCC = Σ(S−S̄)(T−T̄) / √[Σ(S−S̄)² Σ(T−T̄)²]；t=(template_origin−match_origin)', '模板搜索；取全搜索响应最大值',
      ['scale=0.306；模板取配置 3D ROI，搜索取配置缩小 2D ROI。', '得到粗矩阵并保留 coarse_score；最终有效性由仿射质量决定。'],
      ['不能跨片直接复用上片平移；可作为经验证的候选先验但不是等价替换。'],[(R,'register_platform_masks')])
    n(s,'h-affine','六参数仿射 Powell 搜索','全分辨率评分 / 校准种子',0,3,'reg',
      'L(p)=meanₖ[ mismatch(Wₚ(Msrc),Mtgt;ROIₖ)/|ROIₖ| ] + 0.005[(kxy/0.02)²+(kyx/0.02)²]', 'K 次评分；主项为候选采样与像素比较',
      ['p=(sx,sy,kxy,kyx,cx,cy)，绕缩小 2D 参考点 (1000,400) 参数化。', '校准候选须坐标/Pitch上下文和边界匹配，且当前完整目标函数更好才采用；原生评分首次对照 OpenCV，不一致回退。',
       '当前 maxiter=35，未配置总评分次数上限；mean 各区损失，不能擅自改成按 ROI 面积加权。'],
      ['已有精确参数缓存与原生块计数；降低维度/固定矩阵/改目标函数属于需重新验证的算法变更。'],[(R,'refine_affine_registration'),(R,'_AffineScore')])
    n(s,'h-warp','实例映射到本片 3D','相同矩阵的反向最近邻采样表',0,4,'height',
      'Tcrop = Hfull · [[1,0,crop_x],[0,1,crop_y],[0,0,1]]；M₃(v)=M₂(round(Tcrop⁻¹v))', '一次采样表 + 每实例局部窗口；兼容时回退独立 warp',
      ['CropMaskProjection 通过坐标编码图一次 warp 构造精确采样表；有 OpenCV/AVX2/尺寸与仿射契约限制。', '主实例的原始语义 mask 用于排除/诊断；wire 清理后的测高 mask 仍独立映射。'],
      ['表已复用；不能用单通道 class label 合并所有 mask，会丢失重叠实例。'],[(J,'_align_instances'),('python/algorithm/vision3d/alignment/mask_projection.py','CropMaskProjection')])
    n(s,'h-coverage','语义覆盖与平台采样','原始对齐 mask 覆盖计数',0,5,'height',
      'C(x,y)=Σⱼ1[Mⱼ(x,y)>0]；E= dilate(C>0, r=3)', 'bbox 更新覆盖；局部 chip 排除含完整 halo',
      ['平台采样：映射平台 ROI ∩ 有效深度 ∩ 非语义排除区域。', '芯片拟合排除其他目标但保留自己：先从覆盖次数扣掉当前 chip，再做局部膨胀。'],
      ['已避免逐 chip 重建全实例并集；不能从布尔 union 减掉自己，会误删重叠处的其他实例。'],[('python/algorithm/vision3d/measurement/mask_coverage.py','MaskCoverage'),(H,'platform_samples')])
    n(s,'h-thin','thin 主轴拆分','中间 96% / 两端各 2% 轴向长度',0,6,'height',
      'v₁ = SVD(P−mean(P)) 首主轴；t=(P−μ)v₁；按 [min(t),max(t)] 划分', 'O(thin 前景像素)；每片只拆一次',
      ['2% 指轴向投影长度，不是排序后的前 2% 像素数量。', '端部映射后再膨胀 6 个 3D 像素，随后按测量类型腐蚀。'],
      ['2×2 协方差特征分解虽在实数数学上可替 SVD，但主轴符号、退化与舍入可能改变端点，需单独验证。'],[(J,'_prepare_thin_parts'),(H,'split_thin_mask')])
    n(s,'h-route','参考面归属判定','先平台相交，再芯片包含/多片相交',0,7,'height',
      'Oⱼ=|Mtarget ∩ filled_chipⱼ|；contain iff Oⱼ=|Mtarget|', '先排除不相交 bbox，再计算局部交集',
      ['目标碰到平台 ROI 优先归平台；完全被某芯片包含时选面积最小者。', '多芯片相交但不包含时选其中代表高度最高的芯片，使用其固定代表高度；仅单芯片部分相交可能 unclassified。'],
      ['已实现：每 chip 只准备一次局部填洞区域、bbox、面积；保留原判定顺序和 inclusive 平台边界。'],[(HR,'reference_chips'),(HR,'resolve_references')])
    n(s,'h-chipplane','所需芯片参考平面','只有被引用的芯片才拟合',0,8,'height',
      'β̂ = argminβ ‖Xkeepβ−dkeep‖²，X=[x,y,1]；最多 5 轮 MAD 去离群', '每轮 O(n) 组装 + 3 列最小二乘',
      ['芯片初始使用全部有效采样，不做低分位截取。', 'keep_next = |residual−median| ≤ max(50,4.4478·MAD)；稳定时后续求解输入完全相同。'],
      ['已实现：keep_next 与 keep 完全相同时早停；保留原最小二乘、MAD 阈值和参考面输出。'],[(H,'_fit_plane_points'),(J,'_fit_chip_planes')])
    n(s,'h-platform','全局平台参考平面','当前在 chip 平面准备后执行',0,9,'height',
      '初始 keep = d ≤ Q₃₅(d)；之后同样最多 5 轮鲁棒拟合', '采样像素步长下采样；并非严格最多 30000 个',
      ['只有 routes 中需要平台才拟合；无有效平台参考的测量不伪造通过。', '平台 ROI 和遮挡剔除已与诊断共享相同采样集合。'],
      ['不能用芯片面替平台面；不能用未经条件数评估的正规方程替代当前 lstsq。'],[(H,'fit_platform_plane'),(H,'_fit_plane_points')])
    n(s,'h-wire','普通 wire / thin 中段测高','清理 → 独立映射 → 腐蚀',1,10,'height',
      'Mheight = erode_r( warp(clean(Mwire)) )；wire r=2，thin r=1', '局部形态学 + 目标采样；同参考面分组',
      ['wire 的 clean 与 2D 用的原始 wire、min_area、kernel=5 相同，是可复用的确定性纯计算。', 'thin 中段在拆分后才 clean，不能用完整 thin 的 2D clean 结果。', '语义排除仍用未腐蚀的原始映射实例，不能换成测高 mask。'],
      ['已实现：wire 清理缓存附输入身份、参数、shape、bbox 和局部原点；跨进程只发布局部 patch，不匹配则回退。'],[(J,'_measure_wire_region')])
    n(s,'h-solder','bond / thin 端部测高','选择参考面，分组计算',1,11,'height',
      'Mend₃ = dilate₆(warp(Mend₂))；之后 erode₁；bond 直接用原始映射再 erode₁', '每目标独立点集、独立 P95',
      ['normal 默认先执行所有 wire 测量，再执行 solder 测量；组内实例可并行。', '同一参考面/类别分组后批量 gather，但每个实例的分位数独立。'],
      ['不能把所有焊点像素混成一个 P95；不能把像素半径 6 的膨胀移到 2D 域。'],[(J,'_measure_solder_task'),(J,'_map_height_jobs')])
    n(s,'h-p95','P95 选实际样本点','每组内部调用；共享公式节点',2,11,'height',
      'q=Q₉₅(dvalid)；j*=first argminⱼ |dⱼ−q|；Δh=(dⱼ*−a xⱼ*−b yⱼ*−c)·0.0021', '原生独立分位数选择；不支持时保留 Python 回退',
      ['同距离取行主序第一个点；毫米差为竖直方向有符号差，不是法向距离或绝对值。', '通过条件是 Δh < 0.8 mm，等于阈值不通过；多芯片交叉情形先按固定代表高度作差。'],
      ['raw P95 再减参考面 ≠ 先减参考面再取 P95，除非参考高度对所有点相同。', '已批量 gather 和原生 select；无需再做同一层级的分组重构。'],[(H,'measure_mask_heights'),('python/algorithm/vision3d/measurement/height_percentile.py','pick_height_samples')])
    n(s,'h-return','局部坐标 / 完整结果合并','最终合并 2D 诊断与 3D',2,13,'result',
      'OK = OK_height ∧ OK_enabled_2D；坐标域 = pitch_corrected_piece_3d', '结果组装、mask 几何序列化、共享区归还',
      ['当前已分片输入 y1=0，不自动恢复整板行。', '门控/诊断的 disabled、skipped、uncertain 不等价；要保留错误与跳过原因。'],
      ['公开实例的 2D epsilon 与其他几何输出不同；只能按相同语义缓存，不可粗暴共用所有多边形。'],[(J,'measure_registered_piece'),('python/algorithm/application/board/board_results.py','join_piece_diagnostics')])
    seq=['h-read','h-mask','h-coarse','h-affine','h-warp','h-coverage','h-thin','h-route','h-chipplane','h-platform','h-wire','h-solder','h-return']
    for a,b in zip(seq,seq[1:]):e(s,a,b)
    e(s,'h-wire','h-p95','每组内调用','reuse')
    e(s,'h-solder','h-p95','每组内调用','reuse')
    return scenes


def build_opportunities():
    return [
      dict(id='priority',priority='约束',state='constraint',title='完整 2D 优先于 3D：保持既定门控',
        math='机台前提 A₃,ᵢ≥C₂,ᵢ ⇒ max(A₃,ᵢ,C₂,ᵢ)=A₃,ᵢ；不存在可通过提前交接消除的 2D 输入等待。',
        action='保持完整 2D 结果发布、优先级、跳过判定和原有异步调度；不提前发起 3D 配准或测高。',
        guard='关闭“2D NG 跳过 3D”不代表取消 2D 高于 3D 的优先级；两者是不同规则。',
        proof='已按用户确认的机台顺序纠正图谱；不再列为优化机会。',sources=[(P,'submit_2d'),(P,'_start_piece_if_ready')]),
      dict(id='callback',priority='P0',state='proposal',title='Pitch 回调只提交，不能等待检测返回',
        math='Pᵢ=P₀+Σt_pitch+Σt_callback；若 callback 等待 RTT₃，就把检测时间串入下一片 Pitch。',
        action='复用 corrector；onPieceReady 内保存 DetectPieceAsync 的 Task 后立即返回，最后统一等待全部 Task。',
        guard='当前 DLL 本来就是逐片同步回调；上位机现有具体调用代码未在此仓库运行，不能据此断言机台已被阻塞。',
        proof='DLL 和 README 示例已支持正确用法；模拟器可比较回调阻塞与非阻塞。',sources=[(DLL,'CorrectPieces')]),
      dict(id='fit',priority='P1',state='done',title='平面保留点不变时终止重复求解',
        math='keep_next=keep ⇒ 下一轮 X、d、lstsq 输入完全一致 ⇒ β、MAD 和 keep 不再变化。',
        action='保留原 lstsq 与全部阈值，仅在 array_equal(next_keep,keep) 时 break。',
        guard='只能用保留点逐元素完全相同作判断；不能随意以系数差小于某阈值替代，后者可能改变出界点。',
        proof_key='fit_stop',proof='六片实样，45 次拟合的求解由 225 次降至 177 次；完整输出相同。',sources=[(H,'_fit_plane_points')]),
      dict(id='route',priority='P1',state='done',title='芯片归属用局部交集计数',
        math='|A∩B| = count_nonzero(A[Bbox(A)∩Bbox(B)] & B[同一交集])。',
        action='每 chip 只准备一次局部填洞区域、bbox、面积；先排 bbox 不相交，再统计局部重叠。',
        guard='保留平台优先、最小包含芯片、多片相交和单片部分相交的全部规则。不要换成最大 IoU 归属。',
        proof_key='local_route',proof='六片实样：参考面、所有高度点、掩码与 OK/NG 完全一致。',sources=[(HR,'chip_region'),(HR,'reference_chips')]),
      dict(id='wire',priority='P1',state='done',title='2D 清理过的普通 wire 直接供 3D 使用',
        math='clean(Mwire,min_area,5) 在两段使用相同输入和参数；无需重新 close/open/CCL。',
        action='发布不可变的局部 cleaned patch、原点及参数标识；3D 只做映射和腐蚀。',
        guard='只适用于生产者拥有且已固定的普通 wire；thin 先拆中段后再清理。实际实现包含跨进程局部 patch 发布和租约，输入/参数不匹配时重新计算。',
        proof_key='wire_reuse',proof='六片实样累计命中 117 次重复清理，2D 与 3D 完整输出一致。',sources=[(B,'_measure_2d_wire_instances'),(J,'_measure_wire_region')]),
      dict(id='silver',priority='P1',state='done',title='银浆连续性复用 CCL 的紧包围框',
        math='CCL stats 已含 x,y,w,h；component 为紧裁片 ⇒ bbox=(origin_x,origin_y,w,h)。',
        action='用已知 bbox 替代 _measure_chip_component 开头 nonzero(component) 再求 min/max。',
        guard='仅在调用者保证紧连通域裁片时可用；通用 helper 的任意空边输入仍保留原回退。',
        proof_key='silver_bbox',proof='六片完整公开银浆结果相同；区别于此前未见收益的“仅缩小汇总数组”。',sources=[(S,'measure_continuity'),(S,'_measure_chip_component')]),
      dict(id='valid',priority='P1',state='measured',title='默认 uint16 无效值检查用两个比较',
        math='d∉{0,65535} ⇔ (d≠0) ∧ (d≠65535)。',
        action='对 uint16 + invalid_values=(0,65535) 建专用快路径；其余配置仍走通用 isin。',
        guard='只测了独立谓词，尚未验证完整 3D 集成收益。不要把它套到配准的 D>0，那会额外排除 65535 并改变评分。',
        proof_key='valid_depth',proof='单片 778×1511 uint16 像素逐个一致；50 轮交替测量。',sources=[(H,'_valid_depth')]),
      dict(id='pool',priority='P2',state='proposal',title='外观池化的边缘分母按模型资源缓存',
        math='pooled_count = pool_sum(ones(H,W),k) 只依赖尺寸、kernel、dtype/device。',
        action='缓存完全相同操作生成的只读分母，避免每 chip 创建 ones 并再跑一次池化。',
        guard='原分母在边缘小于 k²；不能直接固定除以 49。缓存须按 GPU 资源隔离并处理尺寸变化。',
        proof='代码依赖确认；尚无实测收益，需测 GPU 调度与内存占用。',sources=[(A,'_pooled_topk')]),
      dict(id='circlegray',priority='P2',state='proposal',title='圆搜索 ROI 与全图共享同一次灰度转换',
        math='gray(I)[ROI] = gray(I[ROI])（同转换、同像素，不含后续模糊）。',
        action='需要全图灰度的生产路径提前生成 G，圆检测接收其 ROI；不需要全图的 2D-only 路径仍只转 ROI。',
        guard='须保留搜索 ROI、模糊边界、Hough 参数和返回坐标；不能混用模糊后的灰度。',
        proof='可严格对照像素；尚未集成计时。',sources=[(C,'find_circle'),(B,'prepare_2d_piece')]),
      dict(id='input',priority='P2',state='proposal',title='让 Pitch 输出直接进入稳定的单片原始深度通道',
        math='每片反复复制成本约 O(2·W·h) bytes / copy；传输无须压缩再解压。',
        action='审核调用侧 uint16[]→字节→共享区→子进程的复制次数；若接口可支持，使用受租约管理的池化输出缓冲。',
        guard='原始 Bridge 单片接口已支持 uint16；本次没有上位机实时调用链证据，不把“零复制”作为已实现结果。',
        proof='架构候选，需记录每个缓冲的 owner/reader/completion 后验证。',sources=[(DLL,'CorrectPiece'),(P,'_submit_joint')]),
      dict(id='order',priority='P2',state='proposal',title='业务允许短路时，按拒绝概率与独立增量成本排序',
        math='E[T]=t₁+P(pass₁)t₂+…；两项可自由排序且无共享依赖时，优先较大的 P(fail)/t。',
        action='只在允许缺少后续诊断的模式下，对已经满足依赖的检测项用真实条件 NG 率与增量耗时评估顺序。',
        guard='normal 当前全量运行；3D 显式顺序分支还使用 short_circuit=False。不能直接删后续工作，不能跨越 YOLO/掩码等前置依赖，也不能忽略共享准备成本与相关性。',
        proof='数学期望推导；尚未采集生产条件概率或改变返回契约，因此未给出提速数字。',sources=[('python/algorithm/runtime/defect_plan.py','evaluate_in_order'),(J,'_measure_piece')]),
      dict(id='existing',priority='—',state='done',title='已经实现的复用，避免重复重构',
        math='LUT；请求内灰度；CCL bbox/area；mask union；主映射表；覆盖计数；独立 P95 分组。',
        action='维护现有缓存键与生命周期，不再为这些点重复设计新缓存。',
        guard='全部图像相关缓存限定当前片/当前请求代次；只允许校准表和纯 shape/kernel 数据跨图像复用。',
        proof='当前源代码及最近 2D 优化回放证据；不是本次新改动。',sources=[(B,'prepare_2d_piece'),(J,'_align_instances'),(J,'_map_height_jobs')]),
      dict(id='noncommute',priority='慎用',state='caution',title='数学上看似简单，但会改变当前检测定义',
        math='Q₉₅(d−plane)≠Q₉₅(d)−plane(p*)；warp(dilate M)≠dilate(warp M)；round(q+δ)≠q+roundδ。',
        action='把 SVD→2×2 特征分解、Powell→固定矩阵、AREA→NEAREST 等列为算法变更，独立做质量复验。',
        guard='不能只凭“OK/NG 暂时一样”宣称等价；应核对采样点、参考面、边界像素、区域顺序与输出字段。',
        proof='本图明确保留这些不交换、不等价的运算顺序。',sources=[(H,'measure_mask_heights'),(H,'split_thin_mask'),(DLL,'Project')]),
    ]
