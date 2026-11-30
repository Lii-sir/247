# 独立检测结果查看器

仿射单片/整批并发及优化开关实验：见 [Windows跨机器完整测试流程](AFFINE_CROSS_MACHINE_TESTING.md)，使用不加载模型的`benchmark_affine.py`。

局部模板匹配＋`estimateAffine2D` 实验使用 `benchmark_local_affine.py`，独立运行，不改变生产配准或配置：

```powershell
& .\.venv\Scripts\python.exe -B .\visualization\benchmark_local_affine.py --repeats 3 --synthetic 120
```

默认测试 3 组、30 片本地 2D/深度配对，使用 31×31 模板、±16 深度尺度像素搜索，8 点拟合、4 点独立跟踪验证。`--radius 32 --patch-size 61 --reference-mode per-piece` 可对比扩大窗口和按片号缓存参考；首块板用于建参考，不计入参考跟踪测试。`--datasets current` 可只测当前板。结果写入 `output/local-affine/` 下的新目录，含 `report.html`、逐片叠加 PNG、完整 JSON 和本次脚本快照。合成几何误差、真实图评分、相对现有矩阵的差异、失败回退耗时分别记录；自动角点匹配结果不能代替人工标注精度或正式测高验收。

分区稀疏 XOR 与精确下界评分实验使用 `benchmark_sparse_affine.py`：

```powershell
& .\.venv\Scripts\python.exe -B .\visualization\benchmark_sparse_affine.py --repeats 3
```

实验复用当前 AVX2/FMA 精确评分 DLL，捕获真实 Powell 候选后，对比完整评分、精确分块下界、稀疏排序后精确下界、有损 Top-16。另对比实际精配准流程中的“稀疏初值＋完整 Powell”和完整评分预算方案。固定候选最优一致、优化器矩阵一致、完整评分变化和总耗时分别记录，不能用单次评分倍数代替配准提速。默认使用单线程 OpenCV、逐片 Pitch，输出到 `output/sparse-affine/` 新目录，不修改正式流程或参数。`--band-height 0` 使用整评分区分块，默认 64 行；实验下界不作为 Powell 的目标函数返回值。

测高影响可运行 `check_sparse_affine_heights.py <本次 results.json 路径> --fresh`，重新执行当前 2D 模型；全部选定 2D 完成后，在相同分割和逐片 Pitch 深度上替换矩阵测高，保存 `height-replay.json` 和 `fresh-fixtures/`。省略 `--fresh` 可检查已有缓存，但任何深度不一致会中止，不混用历史输入。本项仅覆盖当前板 1/5/10 三片，不替代设备精度验收。

## 逐片检测数学流程图

打开 [检测数学与数据依赖图谱](detection-math-flow.html)，查看“2D 逐个提交、Pitch 每产出一片立即提交 3D”的完整数据路径。自包含 HTML 支持离线打开、节点公式与源码位置、关键路径示意、优化候选筛选和打印。

四张图分别展开总流程、2D、Pitch、配准测高；46 个节点说明当前计算顺序、坐标转换、参考面和 P95 的精确定义。保持机台“完整 2D 优先于 3D，开始 3D 时 2D 已完成”的约束；不提前交接。已落地普通 wire 清理复用、芯片归属局部统计、平面拟合稳定早停和银浆 CCL 统计复用，其他未验证设想单独标记。

重新生成：

```powershell
& .\.venv\Scripts\python.exe -B .\visualization\build_detection_math_flow.py
```

生成器读取当前配置并校验 Python/C# 源码锚点；若本地存在 `output/math-flow-audit/probe.json`，会把实现前的隔离原型数据与哈希嵌入页面。时序模拟在完成全部 2D 后启动 Pitch / 3D，对比逐片异步提交与回调阻塞反例；全部使用示意服务时间，不是机台性能预测。本次正式实现与包含 IPC 的真实请求测试另见页面证据区。


## 2D / 3D 配准叠加展示

完成联合检测后，报告在原有2D、3D视图上方新增“2D→3D配准叠加检查”：使用本片返回的实际仿射矩阵，将2D彩色原图投影到3D深度片画布。支持2D叠加比例、左右划分、滚轮缩放、拖动和适应画布。

- 青色实线：服务实际返回的`mask_3d_local`。
- 紫色虚线：原始`mask_2d`轮廓按同一矩阵投影，可勾选用于核对映射一致性。
- 使用2D原图坐标与3D片局部坐标，不再添加crop或整板行偏移；Pitch已执行时展示的是补偿后深度预览。
- 仅展示已有矩阵，不重新求解或改判定；配准无效会明确提示。纯2D/片级失败没有矩阵时不显示叠加面板。历史透视矩阵不会被近似为仿射展示。
- 图像采用报告内缩略预览，但绘制仍使用原始像素坐标，不能把颜色差值当几何精度指标。轮廓已简化，像素边缘允许取整差异。

已有报告需用`generate_report.py --force`重新生成，或重新检测。验证台运行期间，后续报告会读取新的查看器模板。回归：`node --test visualization/tests/test_alignment_viewer.cjs`。

## 按板号/片号选图并交互验证（新入口）

双击项目根目录 `启动检测验证台.cmd`，或执行：

```powershell
& .\.venv\Scripts\python.exe -B .\visualization\validation_lab\server.py --open
```

打开 `http://127.0.0.1:8770/`，批量选择2D和3D图。默认解析2D的“板号_片号”和3D的“板号”，支持在表格中手动改编号；联合模式提交前检查每板片号齐全、无重复且深度图唯一。也支持只验证少量2D片图。

检测走正式Python服务并复用模型，右侧嵌入现有交互报告，可切换片/图层、缩放、点击测量编号定位，保存原始JSON/CSV/日志。产品NG与请求失败分别展示。上传及报告保存在output下，不修改生产配置。详见 [验证台说明](validation_lab/README.md)。原来的CLI、离线报告和独立配准台继续保留。

上位机接口见 [调用说明](../process/HOST_INTEGRATION.md)，返回字段见
[输出说明](../process/OUTPUT_PARAMETERS.md)。调用按 Bridge、Pitch 分组；输出按对象逐字段说明含义、单位和坐标系。
测试脚本、CSV 和日志的使用说明仍见本 README。

## 引线弯曲 OK / NG 展示

默认开启“引线弯曲 OK / NG”图层：绿色为 OK、红色为 NG、灰色为 ROI 外不参与判定。
2D 图上绘制对应实例轮廓、评估四边形、实例编号和覆盖率；缺线 ROI 单独标红。
下方表格使用完整 2D 实例测量，与联合 3D 高度按实例编号合并，显示弯曲结论、覆盖率和失败原因。
无效测量显示“NG · 无效”，覆盖率留空；ROI 外实例显示“ROI 外”，不计入 NG 数。
点击表格编号可放大并高亮该引线。独立 HTML 内嵌脚本，旧报告须用 `generate_report.py --force`
从已保存的 `result.json` 重新生成，再重新打开或刷新页面，无需重新推理。

查看器回归：`node --test visualization/tests/test_bending_viewer.cjs`；报告生成回归：
`.venv/Scripts/python.exe -B -m unittest discover -s visualization/tests -p 'test_*.py'`。

## 当前银浆边界：ROI 内缩

当前配置使用 `silver_overflow_2d.parameters.boundary.mode=roi_inset`，默认单位 `px`，
四边 `insets.left/top/right/bottom` 独立设置。复用圆定位后的检测 ROI，无模板特征匹配。
图上黄色边界标注“ROI 内缩边界”，检查卡显示“银浆边界生成”；失败时显示不确定/边界失败，
不回退模板坐标。修改后重新初始化并检测，新报告才会使用新边界。
参数、初值来源和坐标约定见 [2D 配置说明](../config/products/normal/2D/README.md)。

以下模板标定说明仅适用于主动切回 `polygon + calibration_path` 的旧模板模式。

## 银浆允许边界：模板标定 → SIFT 映射 → 查看黄色边界

启用模板模式后，银浆溢出可以使用 `config/products/normal/2D/calibration/silver_boundary.json` 中的标定多边形。
SIFT 匹配的是模板与当前图像的特征点，得到 Homography 后映射人工标定的边界顶点；
边界顶点由标定人员绘制。缺少标定点时返回 `not_configured / is_ok=null`。

**1. 用现有 HTML 查看器标定。** 在项目根目录运行：

```powershell
& .\.venv\Scripts\python.exe -B .\visualization\calibrate_silver_boundary.py `
  --image .\demodatasets\2D\001.png --open
```

建议选择视角、分辨率与生产图一致的标准良品图。页面中勾选“点击添加边界点”，
沿真正允许银浆区域顺时针或逆时针点击至少三个顶点。滚轮缩放，按住 Shift 拖动；
点必须位于检测 crop 内，不能自交。点击“下载标定 JSON”，得到 `silver_boundary.json`。
查看器把屏幕坐标转换成原图像素坐标；记录原图尺寸和 SHA-256，以免把标定点装到另一张图。

**2. 显式安装下载的标定。** `--image` 必须使用标定时同一张原图：

```powershell
& .\.venv\Scripts\python.exe -B .\visualization\calibrate_silver_boundary.py `
  --image .\demodatasets\2D\001.png `
  --apply "$env:USERPROFILE\Downloads\silver_boundary.json"
```

脚本校验点序、边界面积、原图尺寸和哈希；复制原图为 `config/products/normal/2D/calibration/` 下的模板，
保存标定并备份旧 JSON/配置为带时间戳的 `.bak` 文件。仅更新银浆 `boundary` 配置，
不修改其它检测阈值。安装后重启服务或重新初始化算法。

**3. 检测并查看边界：**

```powershell
& .\.venv\Scripts\python.exe -B .\visualization\detect_and_view.py `
  --mode stream --parallel --timeout 900 --open
```

查看器的“银浆标定边界”开关显示黄色多边形及 B1/B2…顶点，紫色表示银浆，红色轮廓是
实际越界像素。银浆边界配准卡片显示匹配数、内点数和重投影误差；详细 JSON 保存
`homography_template_to_image`。所有目标图共用同一个标定文件，每张图独立计算变换。
当前标定启用 `fallback_to_template_points=true`：匹配不足或配准不可靠时，直接把
`template_points` 当作目标原图坐标，随后正常检测银浆溢出；不缩放、不平移点集。
此时 `registration.status=fallback`、`fallback_used=true`、`is_valid=false`，
查看器显示“已回退到模板原始点（未配准）”，检测结论仍来自实际越界像素。
该方式适合模板与目标图像素尺寸和拍摄位置一致的场景；目标位置变化时回退边界不会跟随。
设为 `false` 可恢复匹配失败时返回 `uncertain / is_ok=null`。
模板内容或尺寸与标定记录不一致、标定点非法、边界落出 crop 时仍返回不确定结果。

也可仅为本次检测选择其它标定文件，不改生产配置：

```powershell
& .\.venv\Scripts\python.exe -B .\visualization\detect_and_view.py `
  --mode stream --parallel --silver-calibration D:\calibration\silver_boundary.json --open
```

标定 JSON 中的 `template_path` 相对于标定 JSON 所在目录解析，`template_points` 使用
完整模板原图坐标。运行时先映射到当前原图，再转换到检测 crop；响应中的
`boundary.coordinate_system=image` 表示坐标已经转回原图，查看器不会再叠加 crop 偏移。
普通离线报告只展示算法实际返回的边界，不重新运行 SIFT 或自行推算边界。

```powershell
& .\.venv\Scripts\python.exe -B -m unittest discover -s .\tests -p test_silver_boundary.py -v
```

查看器与算法/C# Bridge 独立，不修改现有服务或检测流程。`generate_report.py` 只读取已保存结果，不加载 YOLO；可选的 `detect_and_view.py` 是独立检测客户端，调用现有 Python 服务，保存原始结果并生成报告。

## 最简单：检测并查看现有样本

在项目根目录执行：

```powershell
& .\.venv\Scripts\python.exe .\visualization\detect_and_view.py --open
```

默认读取 `demodatasets/2D` 的 10 张图片以及 `demodatasets/3D` 的唯一深度图，在客户端准备单片深度，按对应片号分别提交 2D 和 3D 请求，结束后生成并打开报告。需要已安装算法依赖和可用 CUDA GPU；初始化或检测失败也会保存错误 JSON/日志和报告。

输出保存在 `visualization/output/<时间戳>/`：`result.json`、`report.html` 和 `python.log`。报告自包含；查看时不需要保持 Python 服务运行。

### 连续两批：首次启动推理 → 复用已加载模型再次推理

```powershell
$root = "D:\python_programs\LXD_project\247-likai"
Set-Location $root
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:BRIDGE_MAX_WORKERS = "13"
$env:BRIDGE_BOARD_TIMEOUT_SECONDS = "900"
& "$root\.venv\Scripts\python.exe" -B "$root\visualization\detect_and_view.py" `
  --mode stream --parallel --repeat 2 --timeout 900 --open
```

`--repeat 2` 只启动一个服务进程、只调用一次 `init_algorithm`。第一批完整结束后，
第二批使用相同的 2D 图片和 3D 样本分片，不重新加载模型。每批使用独立板号
（`-run-01`、`-run-02`），防止缓存串板；每批重新建立共享内存，模拟新的采集批次。
所有批次完成后才释放模型并生成 HTML，避免报告生成干扰后续推理计时。

输出目录包含：

- `startup.json`：服务 PID、初始化响应、模型加载耗时及初始化次数。
- `summary.json`：逐批输入准备、客户端检测耗时、请求时间窗口及是否复用模型。
- `batch-01/result.json`、`batch-01/report.html`：第一批。
- `batch-02/result.json`、`batch-02/report.html`：第二批。
- `python.log`：同一个服务进程的日志。

`batch_wall_ms` 含本批文件读取及共享内存准备，不含初始化、释放服务和报告生成；
`total_with_startup_ms` 仅在第一批额外计入初始化。第二批仍进行真实推理，不复用检测结果。
产品 NG 不阻止下一批；协议/检测请求失败则保留已有结果并停止后续批次。
不指定 `--repeat` 时仍只运行一次，保留原有 `result.json`、`report.html` 输出路径。

### 流式并发的线程预算

流式检测现在可使用五个独立线程池：输入准备、GPU 推理、银浆边界配准、2D 后处理、联合 3D。
银浆 SIFT/匹配不再占用 2D 后处理线程，配准/掩码映射/测高不再占用输入准备线程。
各分支通过完成回调衔接，不占住工作线程等待另一个分支；同片完整 2D 后处理仍需等待推理和边界准备。
GPU 每个工作槽使用独立 YOLO 与 EfficientAD 模型副本；两个新增 CPU 池不额外复制 GPU 模型。

| 配置项 / 环境变量 | 当前配置 / 缺省规则 | 用途 |
| --- | --- | --- |
| 配置 `config/products/normal/3D/config.json` 的 `common_3d.parameters.threading.worker_budget` | 50 | 当前配置的工作线程池总预算；最小为 2，代码不设硬编码上限 |
| `common_3d.parameters.threading.cpu_workers`（3D 配置） | 5 | `bridge-cpu`：2D 输入读取/解码/ROI 准备、推理后联合几何准备、整板深度读取/分片 |
| `common_3d.parameters.threading.joint_workers`（3D 配置，新增） | 5 | `bridge-joint`：单片粗配准、仿射/透视配准、掩码映射、测高 |
| `common_2d.parameters.threading.postprocess_workers`（2D 配置） | 5 | `bridge-postprocess`：完整 2D 诊断、银浆溢出/连续性判断、结果整理；不含提前计算的边界配准 |
| `common_2d.parameters.threading.silver_workers`（2D 配置，新增） | 5 | `bridge-silver`：银浆边界 SIFT 特征提取、匹配、RANSAC、模板点映射/回退 |
| 配置 `config/products/normal/2D/config.json` 的 `common_2d.parameters.threading.gpu_workers` | 3 | GPU 推理工作线程数；统一板级检测中每个线程使用独立模型副本 |
| `BRIDGE_MAX_WORKERS` / `BRIDGE_CPU_WORKERS` / `BRIDGE_POSTPROCESS_WORKERS` / `BRIDGE_GPU_WORKERS` | 对应配置缺省时回退 | JSON 配置优先，环境变量不覆盖已有 JSON 值 |
| `BRIDGE_SILVER_WORKERS` / `BRIDGE_JOINT_WORKERS`（新增） | 对应配置缺省时回退 | 显式设置会启用独立银浆/联合 3D 池，并计入线程预算 |
| `BRIDGE_NATIVE_THREADS` | `1` | 服务启动、导入数值库之前，为 OpenBLAS/OpenMP/MKL 设置默认线程数 |

当前配置是 **5 准备 + 3 GPU + 5 银浆边界 + 5 后处理 + 5 联合 3D = 23 个工作槽**，上限预算保留为 50。
`worker_budget` 是校验上限，不会自动创建 50 个工作线程，也不包括数值库内部线程和服务辅助线程。
五池独立时须满足 `cpu_workers + gpu_workers + silver_workers + postprocess_workers + joint_workers <= worker_budget`。
全部计数必须为正整数；多路 GPU 只适用于统一板级检测，旧版独立 2D/3D 接口仍限 1 路。

兼容旧配置：某个新增键及其环境变量都缺省时，该池不单独创建；银浆复用后处理池，联合 3D 复用准备池，预算只统计唯一的池。
旧配置预算为 2 时仍支持准备/后处理共享 1 线程、GPU 1 线程。显式启用独立池则必须提供足够预算。
未显式配置准备/后处理数量时，自动分配先预留新增独立池的预算，再分配剩余容量。

修改后应重启 Python 服务并初始化 board，或在服务空闲且没有缓存待配对板时重新执行初始化；不支持文件自动热重载。
以 `init_algorithm` 返回的 `threading` 为最终生效值；`init` 只反映调用时的设置（首次初始化前是环境变量/内置缺省值）。
`silver_pool_shared=false`、`joint_pool_shared=false` 表示启用独立池。
日志中可检查线程名前缀 `bridge-silver_*`、`bridge-joint_*`；阶段名仍为 `silver_prepare`、`joint`、`cpu_postprocess`，
排队耗时分别为 `silver_prepare_queue_ms`、`joint_queue_ms`、`cpu_postprocess_queue_ms`。
整板响应仍等待全部 2D 诊断与联合 3D 结果完成；共享图像保持到读图分支全部结束再释放。
仅拆分调度资源，不更改检测分辨率、SIFT 特征数、匹配阈值、回退边界、判定逻辑或对外接口。
5/5 是可调整的初始设置，不保证为任意 CPU/32GB 内存/32GB 显存组合的最优值，须根据吞吐、排队及内存峰值测试调整。

已有 `OPENBLAS_NUM_THREADS`、`OMP_NUM_THREADS`、`MKL_NUM_THREADS` 配置优先于
`BRIDGE_NATIVE_THREADS`；这些设置在服务进程启动时生效。`init` 响应的 `threading`
字段包含线程池分配和这三个环境变量值，保存在 `startup.json` 中。变量值不是对
已加载库实际线程数的运行时采样。OpenCV 沿用 YOLO 初始化后的单线程设置。

本机 i7-12700KF、约 16 GB 内存、相同 10 片样本的对照（均启用模板特征缓存）：

| 调度方式 | 首批检测，含输入准备、不含初始化 | 复用模型后的检测 |
| --- | --- | --- |
| 原版：12 个 CPU 工作线程共享全部阶段 | 78.101 s | 42.427 s |
| 独立后处理 2 路，库内部默认 1 线程 | 43.610 s | 39.131 s |
| 独立后处理 4 路，库内部默认 1 线程 | 40.270 s | 38.216 s |
| 独立后处理 3 路（之前的默认值），库内部默认 1 线程 | 39.505 s | 37.439 s、37.036 s |

原始日志分别保存在 `output/thread-baseline-20261014`、
`output/thread-optimized-p2-20261015`、`output/thread-optimized-p4-20261015` 和
`output/thread-optimized-p3-20261015`，汇总为 `output/thread-comparison-20261015.json`。
这是少量连续样本对照，首次推理、系统缓存及负载会影响耗时，不能当作稳定的收益比例。
按片号对齐后，对比 `is_ok`、`is_valid`、配准有效性、状态和缺陷面积等 9340 个字段，
变化仅出现在银浆配准的回退状态。原版两批的回退片数为 2、5，默认配置三批均为 3；
缺陷判定及缺陷面积一致。SIFT/FLANN/RANSAC 仍存在运行间波动，不能据此认定边界精度完全等价。

### CPU 后处理降排队与局部计算优化

为减少后处理工作线程占用时间，本地实现了三项不改检测阈值的优化：

- 连续性扇区统计由每个扇区多次扫描/分配整块掩码，改为一次计算扇区索引后用 `bincount` 聚合。
- 引线形态学与连通域判断仅处理实例包围框加足够形态学边界的局部图块；坐标恢复后轮廓、弯曲率和 ROI 分配与整图路径一致。
- 几何包围框使用 OpenCV 直接求取，轮廓也只在前景包围框内提取。

共 67 项单元测试通过；另与改动前算法做了 50 组连续性统计逐字段/掩码对照。相同样本逐片比较引线、ROI、芯片旋转、银浆连续性/溢出和 `is_ok`，未发现输出变化。

线程池对照在相同 10 片、模型已加载条件下：

| 配置 | 热运行整批 | CPU 后处理排队平均/最大 | CPU 后处理执行平均 |
| --- | ---: | ---: | ---: |
| 改动前，后处理 3 路 | 36.152 s | 6.698 / 18.879 s | 7.249 s/片 |
| 计算优化，后处理 3 路 | 33.129 s | 5.116 / 14.507 s | 6.241 s/片 |
| 计算优化，后处理 4 路 | 31.957 s | 3.485 / 9.886 s | 7.189 s/片 |
| 计算优化，后处理 5 路（当前默认） | 30.759 s、28.877 s | 1.826 / 4.582 s；1.892 / 4.170 s | 7.499 s/片；7.879 s/片 |

5 路使尾部排队显著下降，但并未使每片 CPU 执行时间随线程增加而下降；多线程争用和目标图 SIFT 波动仍影响执行时间。该 CPU 后处理设置针对本机 12 核 CPU 和这批样本，不保证其他机器最优，可在两份阶段配置中调整，或用环境变量临时覆盖。上表的后处理实测是在 13 线程总预算下完成；当前配置预算为 14。
基线及结果日志保存在 `output/cpu-postprocess-baseline-20261015`、
`output/cpu-postprocess-optimized-20261015` 和 `output/cpu-postprocess-final-p5-20261015`。

### 详细耗时日志：定位排队、GPU 等待和 CPU 后处理

```powershell
$root = "D:\python_programs\LXD_project\247-likai"
Set-Location $root
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:BRIDGE_MAX_WORKERS = "13"
$env:BRIDGE_BOARD_TIMEOUT_SECONDS = "900"
$env:BRIDGE_TIMING_LOG = "1"
# 可选诊断开关：额外同步 EfficientAD GPU 工作；会影响吞吐，不用于正常性能基准。
$env:BRIDGE_TIMING_CUDA_SYNC = "1"
& "$root\.venv\Scripts\python.exe" -B "$root\visualization\detect_and_view.py" `
  --mode stream --parallel --repeat 2 --timeout 900 --open
```

服务 stderr（客户端保存到 `python.log`）中的 `[TIMING]` 行是 JSON，含 `board_id`、
`piece_id`、`request_id`、`pid`、`thread`、`phase`、`stage`、`elapsed_ms`。
`event=begin/end` 是成对的阶段开始/结束；`duration` 记录队列、锁等待或框架上报耗时；异常也保存结束耗时。
`phase_summary` 汇总一个阶段的所有测量，`efficientad_chip_begin/end` 标明芯片实例，
`gpu_memory` 记录当前显存分配和保留量，`silver_fallback` 记录匹配失败原因。
这些日志不会进入协议 stdout。关闭文本日志可设 `BRIDGE_TIMING_LOG=0`，JSON 计时仍保留。

每批 `result.json` 的 `responses_2d[*].timings` 包含详细 2D 耗时；
`response.results_board.pieces[*].timings` 包含逐片联合 3D 耗时。
每批另外导出 UTF-8 `timings.csv`（`board_id,phase,piece_id,stage,elapsed_ms`），
HTML 中展开“配准、参考平面与阶段耗时”可查看选中片的 2D/联合 3D/整板计时。

主要字段：

| 阶段 | 字段 |
| --- | --- |
| 线程池排队 | `cpu_prepare_queue_ms`, `gpu_queue_ms`, `gpu_model_slot_wait_ms`, `cpu_postprocess_queue_ms`, `joint_queue_ms` |
| 2D 输入与 ROI | `input_shared_memory_read_ms`, `input_image_decode_ms`, `circle_find_ms`, `roi_copy_ms` |
| YOLO | `cuda_before_yolo_ms`, `yolo_predict_wall_ms`, `cuda_after_yolo_ms`, `mask_extract_to_cpu_ms`，以及框架返回的 `yolo_reported_preprocess_ms`, `yolo_reported_inference_ms`, `yolo_reported_postprocess_ms` |
| 芯片外观 | `efficientad_chip_rectify_ms`, `efficientad_preprocess_ms`, `efficientad_forward_enqueue_ms`, `efficientad_cuda_after_ms`, `efficientad_score_and_response_ms` |
| 银浆边界 | `silver_prepare_phase_ms`, `silver_boundary_build_ms`, `silver_template_read_decode_ms`, `silver_template_hash_ms`, `silver_template_sift_ms`, `silver_target_sift_ms`, `silver_flann_match_ms`, `silver_ransac_ms` |
| 银浆检测 | `silver_overflow_measure_ms`, `silver_continuity_measure_ms` |
| 联合 3D | `coarse_registration_ms`, `affine_registration_ms`, `mask_alignment_ms`, `height_measurement_ms` |
| 高度子步骤 | `height_fit_platform_plane_ms`, `height_fit_chip_plane_ms`, `height_wire_regions_ms`, `height_solder_ms` |
| 协议输出，仅日志 | `response_json_encode_ms`, `response_write_lock_wait_ms`, `response_pipe_write_ms` |

`matching_input_wait_ms` 表示一方数据已就绪后等待另一方的时间，不占用工作线程。`silver_prepare_phase_ms` 是与 GPU 推理并行的图像边界准备分支；`silver_total_ms` 是银浆边界准备与掩码判断工作的累计值，不是单独的后处理墙钟时间。

整板排队请同时看全部片：新增`board_max_*queue_ms`/`board_max_*process_wait_ms`、`board_max_admission_wait_ms`、`board_slowest_joint_pipeline_ms`及`board_wait_2d_after_3d_ms`。`results_board.pipeline_diagnostics`标出最后完成的片号和最终等待的分支，各片`timeline`给出相对3D受理时刻的事件位置（不是可累加的耗时）。目标14900KF已改为保护主进程4P和2D后处理2P，配准4进程用2P＋2E、测高7进程用14E（每进程2工作位）；允许3D分批以保护2D。仅看一片722ms不能解释整板1355ms，具体字段见3D配置说明。

验证台和CLI的`benchmark.two_d_latency`按实际请求RTT统计2D≤1000ms目标，含最大值、P95和超标片号。它独立于产品OK/NG，未完成或请求失败不会被当成达标；无独立2D请求的批量入口不推断该目标。
`shared_memory_read_decode_ms` 现在仅统计实际输入读取/解码，不再把 ROI/平台掩码算入其中。

3D接口已改为原始小端uint16数组及宽高，算法中移除PNG解码；3D流式输入改看`depth_read_ms`、`depth_shared_memory_read_ms`、`depth_array_view_ms`及板级`shared_memory_read_ms`。`detect_and_view.py`和验证台仍可选择原始16位PNG样本，文件解码在客户端输入准备阶段完成，发送给算法的是紧密排列的原始像素；这部分读文件时间不属于算法计时。2D及包含2D读图的批量`shared_memory_read_decode_ms`保留原含义。
所有计时单位为毫秒；父阶段包含子阶段、多片可能重叠，不能将全部字段相加。

Pitch也已移到提交前：`detect_and_view.py`及验证台先完成3D文件读取/矫正和共享输入准备，再开始检测计时；检测的`elapsed_ms/total_detect_ms`、CLI的`batch_wall_ms`及验证台的`total_wall_ms`不含此3D预处理。配置`smartray_pitch_3d`只由输入适配器消费，检测器不创建Pitch池、不再按开关重新矫正。SDK上位机先用独立DLL处理，再传入uint16和可选`pitch_correction`元数据。
YOLO 框架返回的三项耗时不一定覆盖首次 warmup/初始化等整个 `predict()` 调用开销；
若 `yolo_predict_wall_ms` 很长而 `yolo_reported_*` 很小，应优先检查框架调用的额外开销。
单片重复操作（如多个芯片的 EfficientAD）在该片 JSON/CSV 中累加，日志保留每次调用。
未开启额外 CUDA 同步时，`efficientad_forward_enqueue_ms` 主要反映 CPU 提交时间，
异步 GPU 等待可能计入 `efficientad_score_and_response_ms`；不能把提交时间当成纯 GPU 推理时间。

查看最新一次运行中最慢的 30 个阶段：

```powershell
$run = Get-ChildItem "$root\visualization\output" -Directory |
  Where-Object { Test-Path (Join-Path $_.FullName "summary.json") } |
  Sort-Object LastWriteTime -Descending | Select-Object -First 1
Get-ChildItem $run.FullName -Filter timings.csv -Recurse |
  ForEach-Object { Import-Csv $_.FullName } |
  Sort-Object { [double]$_.elapsed_ms } -Descending |
  Select-Object -First 30 board_id,phase,piece_id,stage,elapsed_ms |
  Format-Table -AutoSize
```

恢复正常吞吐测试时使用 `$env:BRIDGE_TIMING_CUDA_SYNC = "0"`；额外同步不影响算法判定，
但改变 CPU/GPU 交叠与计时分布，必须在相同诊断设置下比较各批数据。

指定自己的数据：

```powershell
& .\.venv\Scripts\python.exe .\visualization\detect_and_view.py `
  --images-2d D:\data\2D --depth D:\data\3D\board.png `
  --board-id board-001 --open
```

EfficientAD 评分可以在启动时显式传参：

```powershell
& .\.venv\Scripts\python.exe .\visualization\detect_and_view.py `
  --score-mode pool+top --score-pool-kernel 7 `
  --threshold "chip_short=0.4,chip_long=2.0" --open
```

两个模型的阈值独立。`--threshold` 推荐按模型名分别传入，示例值 `0.4`、`2.0` 仅演示语法，不是产线推荐阈值。只传 `chip_short=0.4` 不会改变 `chip_long` 的配置或默认阈值。为兼容旧命令，单个数字仍作为显式覆盖两个模型的选项，但不建议用于需要独立阈值的场景。

`--threshold` 会随每张 2D 推理请求传递，不是算法初始化参数。优先级是：本次请求中对应模型的阈值 → 初始化配置中对应模型的阈值 → 该模型 checkpoint 自己的校准阈值。`pool+top` 优先使用各自 checkpoint 的 `pool_top_threshold`；没有该字段时兼容回退到该模型原始 `threshold`。运行覆盖只影响判定和异常框，不改权重或 checkpoint，响应的每个芯片都返回实际 `threshold` 和 `threshold_source`。Python 协议也支持在单片 `detect_2d_piece` 请求的 `threshold` 字段中传数值或每模型字典；C# `DetectPieceFile` 同样接受单个 `double` 或 `Dictionary<string,double>`。只指定一个模型的阈值时，另一个模型沿用其配置/自身 checkpoint 阈值。

在 `config/products/normal/2D/config.json` 的 `chip_anomaly_2d.thresholds` 中设置分数阈值。

```json
"threshold": {"chip_short": 0.4, "chip_long": 2.0}
```

自定义 Python 协议客户端也可在 `detect_2d_piece` 或独立 `detect(stage=2d)` 请求中传：

```json
"threshold": {"chip_short": 0.4, "chip_long": 2.0}
```

池化归一化仍按 checkpoint 对应 kernel 的校准值读取；更改 kernel 或评分模式后应验证并重新校准阈值。


## 1. 保存检测结果

查看器输入的是 Bridge 返回的 JSON。当前 `Bridge.Demo` 只打印摘要，没有自动保存完整响应；建议上位机将 `DetectResponse` 序列化为 JSON 保存，例如：

```csharp
File.WriteAllText("D:/results/board-001.json", JsonSerializer.Serialize(response));
```

也可以保存同一块板的逐片响应数组（不能混合多个板号）：

```json
[
  {"cmd":"detect_2d_piece", "board_id":"board-001", "piece_id":1, "results_2d":{}},
  {"cmd":"detect_2d_piece", "board_id":"board-001", "piece_id":2, "results_2d":{}},
  {"cmd":"detect_3d_piece", "board_id":"board-001", "piece_id":1, "results_piece":{}}
]
```

## 2. 生成独立 HTML 报告

在项目根目录执行：

```powershell
& .\.venv\Scripts\python.exe .\visualization\generate_report.py `
  --result D:\results\board-001.json `
  --images-2d .\demodatasets\2D `
  --depth .\demodatasets\3D\_2_221241743_00033.png `
  --output D:\results\board-001.report.html `
  --open
```

生成的 HTML 是自包含文件，可以直接双击打开或复制到没有 Python 环境的电脑上查看。

如果只保存 C# `DetectResponse`，部分 Python 原始诊断字段会因 DTO 不完整而缺失；报告不推测这些字段。逐片 2D 的银浆/芯片诊断应一起保存，或使用上述独立客户端保存完整原始响应。

## 查看内容

- 整板 OK/NG、配准状态、耗时；
- 10 个片号的独立状态和配准分数；
- 2D 原图、ROI、圆和 mask 轮廓；
- 3D 深度伪彩、对齐 mask 和测高点；
- 引线弯曲、引线高度、焊脚高度；
- 银浆、芯片旋转、芯片异常等服务返回的诊断；
- 原始 JSON 和配准明细。

2D 图片目录会按照文件名自然排序，对应片号 1～N；如果上位机提交顺序不是文件名顺序，应在 JSON 中提供 `images_2d` 路径映射，或不要加载原图，只查看结果轮廓。

银浆溢出诊断如果返回 `measurement.regions[].box_xyxy`，查看器会在 2D 原图上用醒目的红色框绘制对应区域，并在框旁显示缺陷像素面积。

路径映射示例：

```json
{
  "response": {"ok": true, "results_board": {"pieces": []}},
  "responses_2d": [],
  "images_2d": [{"piece_id": 1, "path": "D:/data/2D/piece-01.png"}],
  "image_3d": "D:/data/3D/board.png"
}
```

## 验证

```powershell
& .\.venv\Scripts\python.exe -B -m unittest discover -s .\visualization\tests -v
& .\.venv\Scripts\python.exe -B .\visualization\tests_threshold.py -v
```

注意：深度伪彩预览将有效灰度归一化，不能当作毫米高度图；精确毫米数只展示算法返回的测量。原图会缩小嵌入报告，叠加轮廓仍使用原始图像坐标。输入 JSON 应来自可信本地检测程序。

联合 3D 检测的 `height_3d.point` 返回整板原始深度图坐标（`point_coordinate_space: "board_3d"`）：当前按行切片，因此 `x` 不变，`y = 分片内 y + depth_start_row`。引线、焊脚和实例中的高度点一致；`mask_3d_local` 与参考平面仍使用分片坐标。报告显示分片预览时自动减回行偏移；旧报告缺少坐标标记时继续按旧的局部坐标解释。独立 3D 引线测高的 `results_3d.pieces[].points` 原本已经是整图坐标，不再加偏移。
