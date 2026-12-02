# 上位机调用接口说明

## 1. Bridge：检测接口

引用 `Bridge.dll`，命名空间 `Bridge`。负责启动检测服务、提交 2D/3D 数据和取得结果。

调用顺序：**初始化 → 逐片提交 2D → Pitch 完成一片就提交一片 3D → 收齐 2D/3D 结果 → 释放板缓存。** 上位机无需等待整板 2D 返回；对应片的 2D 必须已提交，若仍在执行，服务端会等待该片完成再启动该片 3D。当前代码按片检查依赖，没有等待整板 2D 完成的统一门槛；满足条件的 3D 可与其他片的 2D 重叠执行，实际开始时间取决于线程池资源。

### 初始化与释放

| 接口 | 作用 | 返回 |
|---|---|---|
| `new PythonBridge(pythonExe, pythonScript)` | 创建检测桥；两个参数分别为 Python 程序和 `python/transport/bridge_server.py` 的路径；默认并发上限为 13 | `PythonBridge` 实例 |
| `new PythonBridge(pythonExe, pythonScript, maxConcurrentRequests)` | 创建检测桥并指定并发上限，范围为 2～13 | `PythonBridge` 实例 |
| `Init()` | 启动 Python 通信进程 | `BridgeBaseResponse` |
| `InitAlgorithm()` / `InitAlgorithm("board")` | 使用默认配置入口初始化统一检测服务 | `BridgeBaseResponse` |
| `InitAlgorithm("board", configPath)` | 使用指定型号配置初始化模型和检测参数；例如 `config/products/normal/config.json` | `BridgeBaseResponse` |
| `ReleaseBoard(boardId)` | 释放指定板的缓存及终态记录，保留模型 | `DetectResponse` |
| `Release()` / `Dispose()` | 停止服务并释放资源，退出时调用 | `BridgeBaseResponse` / 无 |
| `ReloadDefectConfig(configPath)` / `ReloadDefectConfigText(configText, configPath = null)` | 更新旧独立 2D 配置；当前统一检测流程在空闲、释放板缓存后重新调用 `InitAlgorithm` | `BridgeBaseResponse` |

`PythonBridge` 初始化后重复使用。`RequestTimeoutMilliseconds` 是请求超时，默认 120000 毫秒；`MaxConcurrentRequests` 是只读并发上限。`configPath` 使用型号配置入口，不是其中的 `2D/config.json`。

明确跳过 3D 或算法计算失败后，内部自动回收该片像素缓存；3D 计算失败重测需先重新提交该片 2D。深度读取失败仍可直接重传 3D。人工取消或放弃其余正常片时，调用 `ReleaseBoard`。

### 2D：`bridge.TwoD`

| 接口 | 作用 |
|---|---|
| `DetectPieceFile(boardId, pieceId, imagePath, threshold = null)` | 从图片文件检测一片 2D |
| `DetectPieceSharedMemory(boardId, pieceId, shmName, imageSize, width, height, channels, imageFormat = "rgb8", threshold = null)` | 从紧密排列的共享内存图片检测一片 2D |
| `DetectPieceSharedMemoryLayout(boardId, pieceId, shmName, imageSize, width, height, channels, stride, offset = 0, threshold = null)` | 从带行步长和起始偏移的 BGR8 共享内存检测一片 2D |
| 上述接口的 `...Async(...)` | 参数相同，异步返回该片结果 |
| `Detect2DFile(imagePath)` / `Detect2DSharedMemory(shmName, imageSize, width, height, channels, imageFormat = "rgb8")` | 旧独立 2D 接口，不用于当前同板同片 2D/3D 配对 |

同步返回 `DetectResponse`，异步返回 `Task<DetectResponse>`；2D 结果读取 `Results2D`。

### 3D：`bridge.ThreeD`

| 接口 | 作用 |
|---|---|
| `DetectPiece(boardId, pieceId, depth, width, height, correction = null)` | 提交已分好的单片 `ushort[]` 深度数据并检测 |
| `DetectPieceFile(boardId, pieceId, path, correction = null)` | 读取已分好的单片 Gray16 PNG 并检测 |
| `DetectPieceSharedMemory(boardId, pieceId, shmName, dataSize, width, height, correction = null)` | 从共享内存读取已分好的单片深度并检测 |
| 上述接口的 `...Async(...)` | 参数相同，异步返回该片结果 |

同步返回 `DetectResponse`，异步返回 `Task<DetectResponse>`；联合结果读取 `ResultsPiece`。Bridge 不负责分片或 Pitch 校正。

### 检测参数

| 参数 | 含义 |
|---|---|
| `boardId` | 本次扫描的唯一板号；同板 2D/3D 一致，重新扫描换新号 |
| `pieceId` | 片号；同片 2D/3D 一致，当前 normal 为 1～10 |
| `imagePath` / `path` | 图片文件路径 |
| `shmName` | 共享内存名称；任务完成前保持内存存在且数据不变 |
| `width` / `height` | 本次图片或深度片的宽、高，单位像素 |
| `channels` | 2D 通道数；BGR8/RGB8 为 3，灰度为 1 |
| `imageFormat` | 2D 像素格式；BGR 数据传 `"bgr8"`，RGB 传 `"rgb8"`，灰度传 `"gray8"` |
| `imageSize` | 2D 数据字节数；紧密排列为 `width × height × channels` |
| `stride` | 2D 每行字节数；Layout 接口固定 BGR8，至少为 `width × 3` |
| `offset` | 2D 数据在共享内存中的起始字节偏移；Layout 的 `imageSize` 从此位置计数，至少为 `stride × (height - 1) + width × 3`，内存容量至少为 `offset + imageSize` |
| `threshold` | 可选芯片外观异常阈值；数值或按模型名设置的字典，省略则使用配置 |
| `depth` | 按行排列的 `ushort[]`；长度为 `width × height` |
| `dataSize` | 3D 数据字节数，必须为 `width × height × 2`；小端 uint16、无文件头、无行填充 |
| `correction` | Pitch 元数据，直接传 `CorrectedDepthPiece.PitchCorrection`；只记录校正信息，不会重复校正 |

## 2. Pitch：深度校正接口

引用 `SmartRay.PitchCorrection.dll`，命名空间 `SmartRay.PitchCorrection`。负责深度 Pitch 校正和按行分片。

| 接口 | 作用 | 返回 |
|---|---|---|
| `new PitchCorrector(options)` | 根据标定参数创建校正器；跨片、跨板复用，参数改变后重新创建 | `PitchCorrector` |
| `Correct(input, width, height)` | 校正整张深度图 | `ushort[]` |
| `CorrectInto(input, output, width, height)` | 校正到调用方提供的输出数组；输入输出不能是同一数组 | 无 |
| `CorrectPiece(input, width, height, startRow, endRow)` | 先按原始行范围裁一片，再进行校正 | `CorrectedDepthPiece`，`PieceId = 0` |
| `CorrectPieces(input, width, height, pieces, onPieceReady, cancellationToken = default)` | 按传入顺序逐片校正，每完成一片调用回调 | 无；每片通过回调返回 |

### Pitch 输入参数

| 参数 | 含义 |
|---|---|
| `input` | 原始整张深度，按行排列的 `ushort[]`，长度为 `width × height` |
| `output` | 调用方提供的输出数组，长度为 `width × height` |
| `width` / `height` | 原始整张深度宽、高，单位像素 |
| `startRow` / `endRow` | 原始图的分片行范围，从 0 开始，包含开始行、不包含结束行；保留全宽 |
| `pieces` | `IEnumerable<DepthPieceRange>`；用 `new DepthPieceRange(pieceId, startRow, endRow)` 设置各片 |
| `onPieceReady` | `Action<CorrectedDepthPiece>`；拿到一片后调用 `bridge.ThreeD.DetectPieceAsync(...)` 并保存任务，回调内不等待检测结束 |
| `cancellationToken` | 可选取消标记 |

### `PitchOptions` 标定参数

| 字段 | 含义 | 默认值 / 当前 normal 值 |
|---|---|---|
| `Enabled` | 是否校正；关闭时复制原数据 | `true` |
| `AngleDegrees` | Pitch 角度，绝对值小于 60° | `0` / `6.8` |
| `ScanPitchMm` | 扫描步距，毫米，必须大于 0 | 需设置 / `0.02` |
| `ZStepMm` | 每个深度编码对应的毫米数 | `0.00105` / `0.0021` |
| `GrayOffset` | 深度零点编码 | `32768` |
| `ZOriginMm` | 高度原点，毫米 | `0` |
| `Axis` | 扫描方向：`Rows` 行方向、`Columns` 列方向 | `Rows` |
| `Direction` | `RecoverIdeal` 恢复理想坐标，`DocumentForward` 正向变换 | `RecoverIdeal` |
| `ProjectionWorkers` | 校正计算并行度 | `1` / `8` |

所有返回字段见 [输出字段说明](OUTPUT_PARAMETERS.md)。

按“逐片 2D、间隔 300 ms、第 10 片后延时 1000 ms、逐片 Pitch/3D”调用的 C# 示例见 [流程示例](examples/README.md)。
