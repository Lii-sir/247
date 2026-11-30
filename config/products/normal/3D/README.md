# 3D 配置

| 模块 | `thresholds` | `parameters` |
| --- | --- | --- |
| `registration_3d` | `threshold_2d` 灰度阈值、`minimum_score` 配准最低分数 | 初始尺度、模板与搜索 ROI、形态学核 |
| `dynamic_affine_3d` | `threshold_2d` 灰度阈值 | 仿射搜索范围、迭代与收敛设置、标定初值和缓存 |
| `height_measurement_3d` | 平台面与芯片面最少有效点数、引线及两类焊脚高度上限 | 深度标定、平台 ROI、采样分位数和掩码处理参数 |
| `common_3d`、`segmentation_3d`、`smartray_pitch_3d` | `{}` | 片数、并发、调用端分片与 Pitch 矫正 |

验证台在提交前按配置分片和矫正。产线由上位机调用矫正 DLL 准备单片深度。项目选择和 2D NG 跳过规则统一在 [inspection.json](../inspection.json)。

`height_measurement_3d.parameters.reference_mode` 为 `roi_overlap` 时，复用本片 2D 定位圆还原平台 ROI，先对实例掩码判归属。完全在平台 ROI 内或跨到平台 ROI 的实例用本片共用平台面，各自取 P95 测量点。全在同一芯片外轮廓内的实例用该芯片顶面。

跨多颗芯片且未接触平台 ROI 时，取整个实例有效深度的 P95 测量点。每颗芯片的代表高度由其拟合平面在 `fit_center_3d_local` 处的预测值换算得到，记录为 `representative_height_mm`。拟合中心取最后一轮实际参与拟合点的平均坐标，样本已排除其他实例重叠区、无效深度和此前筛掉的离群点。测高差为实例 P95 高度减去相关芯片中最高的代表高度。相关芯片平面缺失或实例没有有效点时，测高为无效。

拟合完成后，每个测量阶段按实例类别和实际使用的参考面或固定基准分批。组内将各实例的有效深度坐标打包，一次读取深度并批量计算各实例的 P95、测量点和高度差。`instance_workers` 控制可以并行准备和处理的组数，测量结果按原实例顺序返回。

同片平台和芯片拟合复用实例覆盖计数。平台排除全部实例，芯片拟合用覆盖计数减去该芯片的掩码后排除其余实例，重叠像素仍计入排除区。芯片只在自身包围框及膨胀所需的外圈构建排除掩码。平台诊断和拟合共用一次有效深度筛选。细引线拆分、部分掩码腐蚀和批量取点可复用已知包围框，P95 取点保留原行扫描顺序。

Windows x64 下，`height_percentile.dll` 可对成组的 `uint16` 深度批量选择测量点。DLL 缺失、数据不满足本地接口要求，或设置 `YINXKJ_DISABLE_RUST_HEIGHT_PERCENTILE=1` 时，改用 NumPy。用 `cargo build --release --manifest-path python/algorithm/vision3d/measurement/native/Cargo.toml` 构建 DLL，并部署到同目录。

取样框可能只覆盖平台的一部分。与平台 ROI 和芯片均无交集时，延用平台归属并使用共用面。只与一颗芯片部分重合且未接触平台 ROI 时，标记 `unclassified`，该实例的高度无效。每片只拟合被使用的平台和芯片参考面。`legacy` 可以恢复原有的参考面选择规则。

## 单片原始深度输入

上位机按相同板号、片号提交 2D 和 3D。传入的 3D 必须是已经分片的深度图。

```json
{
  "cmd": "detect_3d_piece",
  "board_id": "2",
  "piece_id": 3,
  "shm_name": "camera_depth_2_3",
  "data_format": "uint16",
  "image_width": 1200,
  "image_height": 1000,
  "data_size": 2400000
}
```

共享内存每行紧密排列小端 `uint16`，字节数等于宽 × 高 × 2。上位机持有共享内存至本次响应完成。文件助手 `DetectPieceFile` 读取原始单片 16 位深度 PNG，C# 将其转换为相同的共享内存布局。

```csharp
DetectResponse result = await bridge.ThreeD.DetectPieceAsync(
    boardId, pieceId, depth, width, height, pitchCorrection);

result = await bridge.ThreeD.DetectPieceSharedMemoryAsync(
    boardId, pieceId, shmName, checked(width * height * 2), width, height, pitchCorrection);
```

返回对象 `ResultsPiece` 的测高点使用单片坐标。下文的整板时序或统计是历史基准，当前检测入口按片工作。线上接口和缓存语义详见[接口说明](../../../../process/OUTPUT_PARAMETERS.md)。

## 终态片与异常缓存清理

当 2D 的最终结果明确标记 `2d_ng`、`no_2d_result` 或 `no_3d_checks` 时，服务释放该片实例/灰度及共享内存缓存，只保留返回跳过结果所需的公开诊断。后续同板同片 3D 仍返回原跳过原因，不读取深度。仅有终态记录的板不计入 `BRIDGE_MAX_PENDING_BOARDS`（服务默认 4 块板）；仍有正常片等待 3D 或在途任务的板继续计数。

2D 计算异常清理失败片；配准、测高或内部任务提交异常也终结该片并清理其缓存，返回 `3d_piece_failed`。计算失败后要重测，先重新提交同片 2D；其他正常片的数据不受影响。外部深度读取/解码失败保留有效 2D，允许重新提交深度，不视为已放弃检测。

终态记录沿用空闲 90 秒期限，并限制历史板数为 `max(16, max_pending_boards × 4)`；过期或超出数量时回收，之后迟到的 3D 可能返回 `missing_2d_result`。`ReleaseBoard`、服务关闭和算法重新初始化都会清除终态记录。在途共享内存仍等待实际使用者归还租约后释放。上位机人工取消或放弃剩余正常片时，仍需调用 `ReleaseBoard`。

## 联合测高的引线边缘剔除

参数位于 `height_measurement_3d.parameters`，按类别独立设置：

| 参数 | 当前项目初值 | 旧配置缺项默认值 | 作用范围 |
| --- | --- | --- | --- |
| `wire_measurement_erode_px` | 2 | 0 | `wire` 的测高区域 |
| `thin_measurement_erode_px` | 1 | 0 | `thin` 划分两端焊脚后，中间引线的测高区域 |

两者均为非负整数，单位为 **3D 深度图像素半径**。`0` 关闭；半径 `r` 对应
`(2r+1) × (2r+1)` 的椭圆腐蚀核。当前值是可调初值，需按深度分辨率、实际线宽和反光范围校准。
修改后需重新初始化算法。

处理顺序：全部已检测实例的2D掩码清理（thin取中间段）→ 配准映射至深度图 → 按类别收缩测量掩码 →
剔除无效深度 → 原始深度 P95 代表点 → 相对平台参考面计算高度差。
收缩涵盖掩码全部边缘，包括thin中间段划分产生的边缘；测高不再按2D引线ROI筛选或裁剪。
若收缩后没有像素或内部均为无效深度，则返回 `Height3D.IsValid=false`、`IsOk=false`、
`Point=null`，不会回退到原始边缘。平台参考面不可用时仍按原逻辑返回测量无效。

只修改独立映射得到的引线测高掩码；平台/芯片平面采样使用的完整语义掩码不缩小，
该引线参数不控制 `thin` 两端焊脚及 `bond`，两者使用下节的独立参数；2D 弯曲检测和独立 3D 中心线接口不受影响。
C# 返回字段不变：`WireMeasurements[].Mask3DLocal` 是收缩后实际测量区域；
`Height3D.Point` 仍转换为整板深度图坐标；实例 `Masks[].Mask3DLocal` 仍表示完整对齐掩码。

效率处理：关闭时跳过腐蚀；开启时只在实例包围框内原地腐蚀、复用已生成的对齐缓冲区，
形态学核按半径缓存。uint8 测量掩码也只在包围框内枚举像素，避免为每根引线分配整幅深度图
大小的布尔数组；像素顺序不变，关闭时保留原来的 P95 点及并列值选择规则。

## 联合测高的焊点/焊脚边缘剔除

参数同样位于 `height_measurement_3d.parameters`：

| 参数 | 当前项目初值 | 旧配置缺项默认值 | 作用范围 |
| --- | --- | --- | --- |
| `bond_measurement_erode_px` | 1 | 0 | YOLO `bond` 焊点 |
| `thin_solder_measurement_erode_px` | 1 | 0 | 从原始 `thin` 拆出的 start/end 两端焊脚，两端共用此参数 |

两者均为非负整数，单位为 3D 深度图像素半径，0 关闭；椭圆核大小为 `(2r+1) × (2r+1)`。
当前 1 像素只是可调初值，需结合线宽、配准误差和反光范围校准，修改需重新初始化。

`thin_measurement_erode_px` 只控制中间引线，`thin_solder_measurement_erode_px` 只控制两端焊脚。
中间段、两端均从原始 thin 掩码独立拆分后处理，不会先内缩整个 thin 再拆端部，也不会重复内缩。

焊点/焊脚流程：配准映射 → 用原区域确定芯片归属、选择或拟合参考面 → 按类型内缩测量区 →
过滤无效深度 → 原始深度 P95 代表点 → 计算相对参考面高度差。芯片面、平台面、局部平台环带、
完整语义排除掩码均不因内缩参数变化而改变。

thin 两端在映射后仍先使用 `thin_solder_search_dilation_px`（当前 6）向外膨胀搜索，再按焊脚参数内缩。
因此剔除的是最终搜索掩码的外圈，不等同于剔除真实焊料轮廓边缘，膨胀与内缩参数需要配合调整。
若内缩后为空、内部没有有效深度或参考面不可用，则返回 `Height3D.IsValid=false/IsOk=false`，
测点和高度为空，不回退到外圈反光区域。

C# 方法和字段不增加。`SolderMeasurements[].Mask3DLocal` 是实际内缩后的测量区，仍为分片深度坐标；
`Height3D.Point` 仍为整板深度坐标。实例 `Masks[].Mask3DLocal` 和 `Mask2D` 保留原区域。

效率：关闭时直接复用原掩码；开启时仅为包围框内腐蚀生成独立小数组，不复制或回填整幅掩码，
不会原地改写共享 bond/实例掩码。局部像素坐标恢复至分片坐标后再读取深度、计算参考面及输出几何，
最后按原流程转换整板测点。形态学核与引线处理共用缓存。

## 线程配置与14900KF混合核布局

正式流式现在有三组独立常驻CPU进程：配准、2D重后处理、3D映射测高。主进程仅保留输入准备、GPU提交、早期2D几何及最终汇合。3D映射、参考面拟合、引线/焊脚测高不再由主进程joint/instance池执行。无thread回退；旧同步接口仍可直接调用同一CPU核心，不是正式备用执行方式。

目标CPU i9-14900KF是8P＋16E、32逻辑线程，不能把24个物理核视为等性能核心。此前配准组先取10核，按性能排序会拿走全部P核，最终主进程只剩2个E核；2D读图、早期几何及GPU提交可能因此变慢。

现在先保护2D的快核，再分配3D：

|用途|14900KF默认布局|
|---|---|
|主进程：2D读图、几何、GPU提交、IPC|4个P核|
|2D后处理|2个P核，2个进程|
|配准|剩余2个P核＋2个E核，4个进程|
|3D映射测高|14个E核，7个进程，每进程2个实例工作位|

`main_reserved_physical_cores=4`表示先从Windows返回的拓扑中保护性能等级最高的4个物理核，不写死CPU编号。启用时2D后处理优先分配剩余快核，配准和测高随后分配；主进程仍可使用所有最终剩余核，在14900KF此布局下为4P。同核SMT不拆给不同组，三组启用亲和性时与主进程不重叠。其他CPU不保证同样的P/E组合；当前配置需要至少24个可用物理核，仍只支持单处理器组。

目标是每张2D请求发出至响应不超过1000ms，再优化整板3D吞吐；静态配置不等于已保证所有请求达标，须以目标机实际RTT验收。3D允许分批，不能为了零排队耗尽2D快核。之前的共享发布解锁、逐片时间线和整板排队诊断继续保留。

`common_3d.parameters.threading`当前配置：

```json
{
  "worker_budget": 80,
  "cpu_workers": 6,
  "main_reserved_physical_cores": 4,
  "registration_workers": 4,
  "registration_affinity": {"enabled": true, "physical_cores": 4},
  "joint_workers": 7,
  "joint_affinity": {"enabled": true, "physical_cores": 14},
  "instance_workers": 2
}
```

- `registration_workers`：常驻配准进程数，同时限制父进程共享区准备线程。执行平台掩码、粗配准与仿射；Powell、评分及停止条件保持。
- `registration_affinity`：配准组保留物理核数，至少等于进程数。关闭enabled仍进程计算，只取消绑核。
- `joint_workers`：常驻3D映射测高进程数，同时控制父进程的轻量准备池。矩阵确定后立即异步交接，不要求凑齐其它片，不占父线程等待子进程。
- `main_reserved_physical_cores`：主进程优先保护的高性能物理核数，缺省0兼容旧策略。非负整数；保护完整物理核及其SMT。此策略只约束启用亲和性的子进程组，关闭亲和性的组仍可能共享主进程CPU。
- `joint_affinity`：第三组专用核，当前14物理核；至少等于joint_workers。映射、平台/芯片面、引线与焊脚均在此组完成。
- `instance_workers`：**每个3D测高进程内部**的本地实例工作位，默认1。现在不是主进程全板共用的20/64/128线程池。每进程只分1个物理核时应设1；增加实例并发需要相应增加每进程分配的物理核，不是把线程数直接放大。旧同步接口的兼容实例执行器仍按此值配置，但正式流式不会在主进程调用它。
- `cpu_workers`：主进程输入、深度准备与早期2D几何线程；不执行正式映射测高。
- `worker_budget`：只校验父进程桥接线程槽位（当前25），不包括13个常驻CPU进程、各子进程本地实例执行器或调用侧Pitch池。不是操作系统线程/核心总上限。

旧配置缺项时：joint_workers仍继承旧的父池数量；joint_affinity缺失继承registration_affinity的enabled，物理核数默认joint_workers；instance_workers缺失默认1。CPU进程始终存在，没有线程回退。推荐同步迁移两份配置，不沿用此前instance_workers=64/128的共享池建议。

### 数据所有权与算法一致性

每板的补偿后整板深度只发布一份到共享内存，配准与测高复用同一个depth块；当前片只按y1:y2取全宽视图。每片原2D实例mask也只发布一份，2D后处理与3D测高复用同一共享块与必要标量字段，不把GPU模型、检测器、Tensor或全幅输出数组通过pickle传递。mask在worker只读，映射输出和测量掩码各自持有，原始父实例不会被改写。

共享发布使用按数据块的锁：同一个depth/mask只复制一次，不同片的gray/mask可独立准备。像素分配和复制不再持有板共享输入的生命周期锁，因此后续片获取租约、调度提交及其它数据块准备不会被一次像素复制串行阻塞。板在复制期间释放时，尚未发布的块会被关闭/取消，已发布块仍由真实任务租约保护。

正式YOLO批量转换产生的`uint8、0/255`掩码携带内部规范化标记，跨进程保留；映射直接读取原数组，省去再次比较、类型转换及乘255。thin拆分产生的端部掩码、测高前已转为0/255的清理掩码也复用规范输入。兼容入口未标记的掩码仍执行`>0`二值化，不能仅凭`uint8`类型跳过转换（它也可能是0/1或灰度掩码）。标记不出现在公开检测结果中，无需配置。

通过像素一致性验证的 OpenCV 5.0.0 AVX2 后端为同片同尺寸、同裁剪原点的实例复用一张最近邻逆映射坐标表。每个实例只在投影包围框内取样并提取轮廓，仍返回完整单片尺寸的掩码给测高。其他后端和独立裁剪后的引线测量掩码使用原有映射，保留各自的最近邻半像素取整规则。

测高核心抽取为无模型的JointGeometry，旧同步和新子进程共用同一方法。实例ID、顺序、thin一次分段、参考面、P95代表点与边缘剔除、坐标转换保持。height_points_to_board仍仅执行一次；整板最终在主进程合并完整2D诊断，3D先完成不能提前给最终OK。

板关闭/失败后真实进程任务结束前租约保留共享块；未开始准备的旧代工作跳过。重新初始化前排空旧工作，三组进程逆序关闭并恢复原CPU范围。任一组初始化失败清理之前已创建的组；进程异常明确失败，不静默回退。GPU助手按需导入Torch，CPU清理与3D worker不依赖Torch。

Windows 上 Bridge 在启动阶段把本进程加入专用 Job Object，之后启动的工作进程继承该组。常规退出由 `release` 关闭缓存、进程池和模型。主进程异常退出时，Windows 随进程关闭 Job 句柄并终止该组剩余的工作进程。

### 核对运行状态

初始化响应保存`registration_execution`、`cpu_2d_execution`、`joint_measurement_execution`（均位于threading）。检查各组workers[].cpu_ids与最终threading.main_cpu_ids无交集；`main_reserved_cpu_ids`必须包含在main_cpu_ids内，`main_reserved_cores`包含其效率等级。每片联合结果的joint_measurement_worker含PID、CPU集合、OpenCV/BLAS线程和instance_workers；当前每个测高进程2物理核、2实例工作位，OpenCV/BLAS=1，无Torch。

启动使用常驻pythonw，不另开CMD。仅2D验证的内存配置取消空闲配准与测高组的核预留，保留2D组策略；不写磁盘。核分区只约束本程序，缓存、内存带宽与系统其它程序仍共享。

### 计时与实图复验

|字段|含义|
|---|---|
|registration_queue_ms / registration_phase_ms|配准准备、入队及IPC延迟 / 配准进程计算|
|joint_measurement_dispatch_queue_ms / joint_measurement_shared_memory_ms|父准备线程排队 / 复用深度并准备实例mask|
|joint_measurement_queue_ms|从提交测高到worker开始，含上述准备与IPC|
|joint_measurement_phase_ms|测高进程挂接输入、映射、参考面、全部高度及公开结果|
|joint_measurement_result_transfer_ms / joint_measurement_log_relay_ms|结果返回与调度 / 父进程转发日志|
|joint_measurement_process_roundtrip_ms|提交测高到父进程收到结果|
|mask_alignment_ms / height_measurement_ms|原函数边界的子进程计算；instance等work字段是本进程局部累计工作|
|mask_projection_table_ms|同片实例共用的逆映射坐标表构建时间，包含在mask_alignment_ms内|
|joint_phase_ms|配准与映射测高两个计算阶段之和，不含队列与IPC|
|joint_pipeline_ms|本片提交配准到完整测高结果就绪，包含两个队列、复制与IPC|

### 定位整板比单片慢在哪里

一片`joint_pipeline_ms=722`不能证明整板其余9片也在722ms内完成。此前4个配准进程/4个测高进程对10片会分批执行；还可能受提前准入窗口、晚到的2D输入或最终2D诊断影响。新增字段：

|位置/字段|含义|
|---|---|
|每片`joint_admission_wait_ms`|两路输入都就绪后，等待调度准入的时间；旧窗口/父调度等待以前不在joint_pipeline内|
|每片`registration_process_wait_ms`|配准实际投递进程池到worker开始，含进程队列与IPC；不含共享输入准备|
|每片`joint_measurement_process_wait_ms`|测高实际投递进程池到worker开始；与上项同口径|
|每片`registration_to_measurement_handoff_ms`|父进程接收到配准结果后，至提交测高之间的交接，含日志及父调度锁等待|
|整板`board_max_registration_queue_ms / board_max_measurement_queue_ms`|该板全部片的最大提交等待（含共享准备），不能只看第一片|
|整板`board_max_registration_process_wait_ms / board_max_measurement_process_wait_ms`|全部片中最大的进程队列/IPC等待|
|整板`board_max_admission_wait_ms`|最大调度准入等待|
|整板`board_max_registration_phase_ms / board_max_measurement_phase_ms`|最慢实际执行阶段，用于区分排队和慢片计算|
|整板`board_slowest_joint_pipeline_ms / board_last_3d_pipeline_ms`|最慢片耗时/最后完成片自身耗时，不保证是同一片|
|整板`board_wait_2d_after_3d_ms`|全部3D结果已完成后，仍等待2D最终诊断的时间；不跳过最终NG检查|
|整板`board_finalization_ms`|最后的结果合并耗时|

`results_board.pipeline_diagnostics`还给出`last_3d_piece_id`、`last_2d_piece_id`、`slowest_piece_id`、实际阶段容量、`completion_gate`及最后3D片的worker PID/CPU集合。`completion_gate=3d_results`表示最后就绪的是3D分支，`2d_diagnostics`表示3D已经完成而2D诊断较晚。

每片`timeline`是**相对3D请求受理时刻的时间位置**，不是时长：输入就绪、准入、共享准备开始、进程投递、worker开始/结束、结果收到、片完成、2D诊断完成。早已就绪的2D时间位置可以为负值。不要把timeline各值相加。C# `ResultsBoard.PipelineDiagnostics`和`BoardPieceResult.Timeline`保留这些信息。

新配置优先保护2D的P核，3D剩余工作位为4配准/7测高，整板仍会分批；不保证整板等于单片722ms。不同片计算量、异构CPU性能、主进程准备和跨板请求仍影响耗时。检测算法、阈值、片号顺序和最终判定保持不变。
|joint_queue_ms|兼容原字段，等于registration_queue_ms，不代表整条链路全部等待|

先使用8/8/8核布局在目标32核电脑预热后复验。比较整板total_detect_ms及长尾，检查全部片矩阵、轮廓、ROI、采样点、高度和NG一致；对照时剔除timings及worker执行诊断字段。此配置是资源布局起点，真实节拍尚未验证，不承诺固定耗时。

## 提交前Pitch预处理；检测流程从分片开始

`homography_2d_to_3d` 以 3×3 齐次矩阵表示仿射映射，底行为 `[0,0,1]`。

`smartray_pitch_3d`现在只供调用侧预处理使用，检测端不读取，也不会在算法初始化时创建Pitch池。验证台在发送请求前按此块的`enabled_3d`开关矫正；上位机先调用独立`SmartRay.PitchCorrection.dll`，再调用Bridge。已由SDK矫正的数据直接提交，不要重复矫正。启用前至少确认：

- 正式配置不再使用`input_state`。如果数据已由SDK补偿，请将`enabled_3d`设为`false`，否则会重复处理。旧`input_state`字段会被忽略，不再触发跳过。
- `angle_deg`为实际Pitch角，`scan_axis=rows/columns`对应深度图扫描方向。
- `transform_direction=recover_ideal`使用Z=Z′/cosβ、X=X′−Z′tanβ；`document_forward`使用文档正向公式。按设备导出定义确认方向。
- 外触发`scan_pitch_mm>0`；内触发设置`trigger_mode=internal`、`transport_rate_mm_s>0`、`scan_rate_hz>0`，以速度/频率计算基础步距。
- `gray_offset`、`z_step_mm`必须与测高配置的灰度零点、垂直分辨率一致；`z_origin_mm`是灰度零点对应的设备物理Z，并非旋转中心。
- 此功能块仅包含3D参数；算法名在内部固定，配置不需要`model`、`enabled_2d`、`image_role`或`input_state`。旧配置中的默认2D字段可兼容读取，但尝试启用2D同步映射会报错。正式补偿返回信息也不再带2D映射字段。

检测端直接使用传入的单片深度，不因配置开关或元数据再做矫正。验证台与CLI在3D预处理结束后才启动检测计时；返回`elapsed_ms`、`total_detect_ms`及验证台检测总耗时不包含矫正，不再输出`smartray_pitch_ms`/`pitch_projection_*`等检测计时字段。原始矫正函数及独立配准台仍可单独试验，那里记录的是预处理本身的耗时。

输入可携带`pitch_correction`元数据，只用于坐标标签、矩阵上下文和展示，不触发矫正。未携带时标记为 `piece_3d`，携带 `applied=true` 时标记为 `pitch_corrected_piece_3d`。联合单片、测高点、mask和平面保持同一坐标空间。离线报告默认引用原始深度PNG，并依据元数据重建展示栅格；若报告引用的文件本身已经矫正，报告外层envelope设置`image_3d_preprocessed=true`，跳过展示阶段重复矫正，同时保留正确坐标标签。

单片处理用 `corrector.CorrectPiece(rawDepth, width, height, startRow, endRow)`。返回后由上位机决定是否提交
`ThreeD.DetectPieceAsync`，已补偿的检测点标为 `pitch_corrected_piece_3d`。
行范围使用原始深度图坐标，矫正的投影边界以该片为准。 [单片调用示例](../../../../smartray_pitch_dll/README.md#逐片切分和矫正)

C#数组/共享内存/文件辅助接口末尾可传可选`Dictionary<string, object> correction`。C#文件辅助方法只读取像素，默认认为文件已由调用方准备，不再自动执行矫正。Python验证台/CLI文件适配器会按预处理配置先矫正，再发送像素和元数据。

C# DTO新增元数据属性，现有测高点/掩码字段保持；源码已构建验证。上位机若继续引用旧DLL，新增属性不会出现在旧类型中，需要更新引用的构建产物。不要重复对SDK已矫正数据启用原始数据补偿。

## 固定位置分片（2026-11-06）

`segmentation_3d.parameters`新增：

- `mode`：`auto`（默认，原有效值定位流程）或`fixed`（直接使用预设矩形）。
- `fixed_rois`：从上到下排列的区域列表，每项为整数`[x1,y1,x2,y2]`。实际项目为10片就必须配置10项，与`expected_piece_count`、`common_3d.input.piece_count`一致。

固定模式只验证配置和图像尺寸，不生成整图有效掩码、不统计行列、不扫描阈值，也不复制分片图像；返回与自动模式相同的piece_id/x1/y1/x2/y2/defects结构，调用方继续读取原数组视图。

坐标为 **Pitch处理后的整板深度像素**，左上角为(0,0)，右/下边界不包含。要求非负、正面积、在图内、从上往下且行范围不重叠；越界或数量错误直接报错，不静默裁剪、不自动回退。`padding_x/y`和自动阈值参数在fixed模式不再作用于最终坐标。

联合路径仍保留全宽X，只按y1:y2读取；独立3D测高使用x1:x2，因此应填实际标定X范围，不能随意改成全宽。固定窗口需要覆盖产品且避开相邻片。固定模式不通过像素判断空窗或实体缺片，后续检测仍需判定有效性。

### 获取坐标

可直接使用配准台高级设置中的“自动扫描并生成固定分片”：只选择3D整板，设置与正式流程相同的Pitch，然后扫描一次，即自动生成全部`fixed_rois`并切换本页为fixed模式。无需2D配准，仍按下面第3、4步导出并加载正式配置。按钮会强制扫描，不沿用已有固定坐标；扫描失败不改原配置。

1. 在配准台使用与正式流程相同的Pitch参数，以auto模式运行一张代表性整板。
2. 高级设置中点击“将本板分片设为固定”，本页的分片JSON会填入mode=fixed及全部实际区域；默认正式配置仍为auto，未代填实际坐标。
3. 检查范围后导出参数，把导出文件的`parameters.segmentation_3d`复制到正式文件的`segmentation_3d.parameters`。
4. 重启Python服务或重新初始化算法加载新配置。图尺寸、触发起点、Pitch或位置标定改变后重新标定；切换分片原点后重新计算配准矩阵。

配准台保存的新矩阵会记录分片模式和固定ROI，分片设置不匹配时拒绝复用；老矩阵文件没有该字段时保留原兼容行为并提示核对局部原点。仅配置切换不会验证不同实物板的定位稳定性。

## 实例并行处理

`common_3d.parameters.threading.instance_workers`默认16，必须为正整数；设为1恢复串行。该线程池在检测器初始化时配置、跨片/跨板复用，释放或重新初始化时等待任务结束并关闭，与联合阶段`joint_workers`线程池独立。它是额外的实例任务线程池，不计入桥接层原有worker_budget。

仿射矩阵确定后，各实例独立映射并提取几何，输入掩码和矩阵只读；结果按原实例顺序汇总，编号保持。流式联合路径和旧整板批量路径共用实现。任务失败先取消未运行任务、等待已运行任务结束，再向上报告错误。

`mask_alignment_ms`仍为该片映射阶段的墙钟耗时；新增`instance_alignment_work_ms`为实例任务耗时之和。并行累计工作时间可能超过墙钟耗时，不能将二者相加。子线程使用独立计时字典，最终由父线程汇总，防止多片并发混计。配置修改需重新初始化算法。

引线测高也使用`instance_workers`线程池，逐根独立处理，全部wire/thin按输入顺序连续编号，不再过滤ROI外实例或按ROI裁剪。形态学清理保留完整依赖边界，把局部偏移合入2D至3D矩阵，保持原坐标。清理后为空或缺少有效深度也保留无效记录。高度百分位、无效深度和内缩规则不变。

3D测高已移除目标选择ROI参数及裁剪函数。`wire_rois/roi_offsets`仅供2D弯曲、缺线诊断使用，不决定引线或焊点是否测高；3D内部高度结论仅依据高度结果，整体联合结论仍合并2D检查。高度记录可携带已有`bending_2d`，3D中不再重新计算弯曲。引脚平台的`platform_roi_offsets`用于参考平面采样，配准ROI用于求矩阵，均保留。bond和thin端点继续全量测高。

每个thin在引线阶段仅拆分一次，父线程保存中间区域与两端焊脚区域，后续焊脚复用；每次测量重新准备，避免复用旧比例。`height_wire_regions_ms`仍为整个引线阶段墙钟，包含`height_prepare_thin_ms`；`height_wire_work_ms`为各根引线的累计工作耗时。

芯片外部填充区域及面积在父线程统一准备（`height_prepare_chip_regions_ms`），焊脚归属查询只读，不再在子任务中写缓存。平台/芯片参考面和引线处理完成后，各bond及thin端点使用同一实例线程池并行计算；子任务只返回结果，父线程按原实例及start/end顺序写回字段。即使某任务失败，也先结束所有运行中的兄弟任务，再返回错误。

焊脚计时：`height_solder_wall_ms`为整段焊脚任务墙钟；`height_solder_work_ms`累计完整子任务（含thin端点映射、膨胀）；原`height_solder_ms`保留为其中测高/归属/几何处理的累计耗时。三者相互包含或重叠，不应相加。上述改动不调整仿射参数、参考面选择、测高百分位或合格阈值。

## 仿射评分范围与诊断

`dynamic_affine_3d.parameters.score_mode`为`full`（默认，原生整图评分）或`roi`（仅手动对照的试验路径）。ROI版本虽通过像素一致性检查，但每次评分构造坐标数组、浮点转换和remap可能比原生warpAffine更慢，不能仅凭处理像素减少认定提速；用户日志出现仿射阶段严重回退后，代码缺省值和正式配置均恢复full。ROI模式区域裁剪、分区平均和剪切惩罚不变；保留全局目标坐标和原画幅尾部取整边界。当前逐像素验证的后端为OpenCV5 AVX2；其他后端、关闭优化或超出remap尺寸限制时自动使用full，并在返回值`affine_score_mode`显示实际方式。

配准结果新增`affine_function_evaluations`（优化器nfev）、`affine_optimizer_success/status`、`affine_stop_reason`、`affine_optimizer_ms`，以及`affine_score_calls/total_ms/mean_ms`。score_calls包含初始和最终检查，通常比nfev多2次；平均评分耗时可区分评分次数与单次评分成本。停止原因与最终损失合格判断独立，未改变Powell参数、迭代上限或合格阈值。

## 仿射优化开关与测试

支持的 Windows x64 工控机上，仿射评分可用 Rust DLL 在一次调用里计算同一候选矩阵的所有 ROI 错配数，再按原 ROI 顺序归一化。对二值掩码，每片预先为各 ROI 的每行每个评分块（最多 64 像素）计算一次目标前景像素数。DLL 用每块的逆变换端点限定源像素范围。若源范围可判定为全前景或全背景，直接用预计算的目标前景数得到错配数。其余像素按原最近邻规则逐个比较。设 `YINXKJ_DISABLE_RUST_AFFINE_BLOCKS=1` 可对照逐像素 Rust 评分，设 `YINXKJ_DISABLE_RUST_AFFINE=1` 可对照 OpenCV 评分。

`dynamic_affine_3d.parameters.cache_enabled`当前配置为true，省略时false。缓存仅属于本片/本次优化的固定评分分辨率，以完全相同的6参数作键；不量化参数、不保存变换图、不跨片复用。开关不会改变目标函数或Powell评估序列。

新增`affine_cache_hits/misses/hit_rate`、`affine_warp_evaluations`和`affine_score_compute_ms/compute_mean_ms`。`affine_function_evaluations`仍是SciPy调用目标函数的次数，缓存命中也计入；`affine_score_calls`还包含优化外检查；`affine_warp_evaluations`才是真正执行评分变换的次数。`affine_score_total_ms/mean_ms`包含缓存查询，compute两项只统计实际计算。均在每片`registration`中。

实图测试由使用者执行：同一套10片输入、同配置和并发，分别cache_enabled=false/true，比较每片最终矩阵、最终损失、各区损失、真实变换次数及`affine_registration_ms`。命中率不设30%硬门槛，以墙钟和输出一致性判断。重新初始化后参数生效。

`calibration.enabled`默认false；可以把完整profile内嵌到`calibration.profile`，也可以只保留`calibration.profile_path`，路径相对于`config/products/normal/3D/config.json`所在目录，例如`calibration/affine_initializer.json`。启用时校验原始2D尺寸、深度宽度、坐标来源及Pitch几何设置后，仅复用线性4项，当前片粗配准参考点位置不变，不复用历史平移和分片行偏移。候选必须位于原粗配准搜索边界内，完整分辨率损失严格更低才作为起点；不匹配、非法或不改善均保留粗配准，并在`affine_initialization.reason`说明原因。片高和分片模式可不同，因为未复用历史平移。仅支持独立2D相机坐标。

还支持 `format="affine_initializer_profile"`、`version=1`、`mode="coarse_relative"` 的统计初始化文件，其 `matrix` 为粗配准到最终仿射的相对修正 `R`：`M_start = R @ M_coarse_current`。训练使用各片 `M_final @ inverse(M_coarse)` 的均值，线性项和平移都随当前片粗配准合成；不会直接套用某片的历史平移。它同样受上述上下文、原始搜索边界和完整评分保护约束，通过时 `affine_initialization.source` 为 `calibration_coarse_relative`。旧的配准台矩阵格式仍保持只复用线性四项的行为。

生成工具：`python -B visualization/build_affine_initializer.py --results results.json --matrices-csv matrices.csv --output-dir visualization/output/affine-initializer`。输入是完整的 `board_piece_registration_v1` 报告，CSV用于交叉核验；不同Pitch/坐标上下文不能混合训练。输出完整模型、默认关闭的calibration块，以及按整板留出的folds模型和矩阵预测报告。`initializer-profile.json` 是初始化修正，不能作为最终配准矩阵载入复用。

矩阵级留板验证只比较对已保存拟合矩阵的预测差异，不会重新评估图像损失，也不能证明提速或测高精度。原图验证可用 `visualization/benchmark_affine.py --board-id 1 --variants current calibration --profile <folds/holdout-1.json>`；该选项从同一 `board_piece` 命名图像目录中只选择指定板，仍检查对应深度图板号。先逐板使用未参与训练的folds模型做对照，再决定是否把完整模型嵌入正式配置并启用。

新增`affine_initial_parameters`、`affine_coarse_parameters`及`affine_initial_score`；`affine_score_before`仍代表原粗配准初值的完整评分。候选检查计入score_calls但不计入SciPy nfev。此功能可能改变收敛结果，需用同一板/不同板对照最终各区损失、映射位置与测高结果后再正式启用。

每个仿射评分器预分配完整目标warp缓冲及各评分区的布尔差异缓冲，后续评分复用，不再逐次申请同尺寸数组。仍使用原生`warpAffine`、最近邻和常量零边界；各区差异比例、等权平均、剪切惩罚及Powell停止条件保持不变。缓冲仅属于当前片及当前评分分辨率，不跨并发配准共享；无需新增配置。

`multiscale.enabled`默认false。启用时先在`search_scale`（默认0.5）分辨率搜索，再做完整分辨率局部精修；两阶段迭代上限分别由`search_maxiter/refine_maxiter`控制。完整规范掩码先闭运算再降采样，矩阵按源/目标实际尺寸比例换算；6参数及边界始终保持完整分辨率单位，评分框同步floor/ceil缩放且不丢弃某个分区。各分辨率使用独立缓存，低分辨率损失不参与最终合格判断。

精修窗口半径为原搜索半径乘`refine_window_ratio`（默认0.25），且截在原边界内。完整评分退化、超过阈值、碰到新窗口边界或阶段异常时，回退原粗配准起点和原边界的完整搜索。保留实际完整评分候选中较好的解，不能据此保证等同原优化器的最优解。`affine_stages`逐级记录nfev、尺寸、边界、耗时、停止状态，顶层nfev/optimizer_ms为各级之和；`affine_multiscale`说明回退与最终解来源。完整阶段墙钟仍看timings中的affine_registration_ms；新增affine_optimization_pipeline_ms还覆盖级间准备和验证。实际速度和质量须由实图验证，默认不启用。

`maxfev`为每次Powell调用的评估上限；多尺度`search_maxfev/refine_maxfev`为null时继承它。`total_maxfev`限制本次配准所有优化阶段的调用总数（含回退）；均默认null，非null须为正整数。缓存命中也消耗优化器评估预算，初始/候选/最终验收等额外检查不消耗该预算但计入实际耗时。每阶段保存已评估最佳有限参数的副本，仅在预算截断时优先取它，避免未完成线搜索丢掉更好试探点。`affine_budget`与`affine_stages`标记预算消耗、skipped及used_best_observed；总预算耗尽导致回退未运行时有fallback_not_run标记。停止状态与最终质量独立。实图分组步骤见[仿射验收说明](../../../../visualization/AFFINE_OPTIMIZATION_TESTING.md)。

## Pitch条带并行

`smartray_pitch_3d.parameters.projection_workers`配置为8，必须为正整数；设为1串行。省略按1处理。此参数属于调用侧预处理；验证台和连续CLI批次通过`DepthPreprocessor`复用独立线程池，配置改变或关闭时释放。检测器不拥有Pitch池。SDK侧使用独立DLL的`ProjectionWorkers`。

Python按标定参数缓存65536项连续位移及深度编码表（最多8组，只读共享）；仍先把连续位移加到行/列坐标，再执行`np.rint`，不单独取整位移。各条带清零并直接写入整幅输出的独立区域，不再申请条带深度输出或复制合并。统计数据与同栅格强度图的碰撞平局规则保持。

`correct_smartray_depth(..., out=buffer)`支持复用同尺寸、可写、C连续的uint16输出，输出不可与深度或强度图共享内存。关闭矫正时默认仍原样返回输入；显式提供输出时复制到输出。持续输入建议复用调用侧对象：

```python
from algorithm.vision3d.depth.depth_preprocessing import DepthPreprocessor
with DepthPreprocessor(settings) as preprocessor:
    for depth in frames:
        raw_bytes, correction = preprocessor.encode(depth)
        # 线程池和私有输出缓冲被复用；字节快照在锁内生成，后续帧不会改写它。
        # 之后把raw_bytes及correction提交检测，预处理仍不计入检测耗时。
```

独立预处理细分计时中，`pitch_lookup_prepare_ms`表示查表获取/首次构建，`pitch_lookup_work_ms`表示条带查表，`pitch_strip_clear_work_ms`表示条带区域清零。`pitch_output_merge_ms`现在只汇总标量统计，不复制深度像素。

按非扫描轴分条带：rows扫描分列，columns扫描分行。每个条带覆盖整个扫描方向，投影和碰撞聚合仅写自己的缓冲，父线程按条带顺序合并，因此跨行的大位移不会造成并发写冲突。投影公式、np.rint取整、0/65535无效值、越界过滤、碰撞取最大矫正深度保持不变。同栅格强度图复用本次投影点，平局仍取最大的原始源索引，不再二次投影。

`smartray_pitch_ms`和`pitch_projection_work_ms`等仅属于独立预处理实验，正式检测响应不再输出这些计时。矫正算法的投影、取整与碰撞规则保持；本次仅调整执行位置和计时边界。
