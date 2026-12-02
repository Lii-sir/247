# 上位机检测流程调用示例

依据提供的“流程-检测流程.json”：提交第 1 片 2D → 延时 300 ms → 提交第 2 片 → … → 提交第 10 片 → 延时 1000 ms → 启动 Pitch → 每完成一片就提交对应 3D → 收齐 2D/3D 结果 → 释放板缓存。

将 [HostWorkflowExample.cs](HostWorkflowExample.cs) 加入上位机项目，引用 `Bridge.dll`、`SmartRay.PitchCorrection.dll` 及 `System.Text.Json`（Bridge 配套目录中提供）。环境为 Windows x64、.NET Framework 4.8、支持 C# 6 或更高版本的编译器。

```csharp
// 应用启动时执行一次，bridge 和 corrector 在不同板之间复用。
string root = @"D:\python_programs\LXD_project\247-likai";
string manifest = Path.Combine(root, "config", "products", "normal", "config.json");
var bridge = new PythonBridge(
    Path.Combine(root, ".venv", "Scripts", "python.exe"),
    Path.Combine(root, "python", "transport", "bridge_server.py"));
await Task.Run(() => { bridge.Init(); bridge.InitAlgorithm("board", manifest); });
DepthPieceRange[] ranges;
PitchCorrector corrector = HostWorkflowExample.LoadPitch(manifest, out ranges);

// 每板执行一次；同一实例上先等上一板结束，再开始下一板。
string boardId = "工单板号-" + Guid.NewGuid().ToString("N");
// imagePaths：片号 1..10 的图片路径；rawDepth：相机原始整板 ushort[]，按行排列。
HostBoardResult result = await HostWorkflowExample.InspectBoardAsync(
    bridge, corrector, ranges, boardId, imagePaths,
    rawDepth, boardWidth, boardHeight);

bool boardOk = result.IsOk;
BoardPieceResult firstPiece = result.ThreeD[0].ResultsPiece;
var wires = firstPiece.WireMeasurements;
var solders = firstPiece.SolderMeasurements;
// 应用退出、全部检测任务结束后调用 bridge.Dispose()。
```

上面代码需 `using Bridge; using SmartRay.PitchCorrection; using System; using System.IO; using System.Threading.Tasks;`。`imagePaths`、`rawDepth`、`boardWidth`、`boardHeight` 由上位机采集模块提供。本例在一板开始时已持有输入；真实产线可在相机每片采集完成时提交对应 2D，300 ms 延时只用于复现文件里的节拍。

| 输入或返回 | 含义 |
|---|---|
| `imagePaths[0..9]` | 对应片号 1～10 的 2D 文件路径；按顺序提交，但不逐片等待检测结束 |
| `rawDepth` | 未做 Pitch 的整板原始深度；本板方法返回前不可修改或复用该数组 |
| `ranges` | 自动读取型号 `3D/config.json → segmentation_3d.parameters.fixed_rois` 的 y1/y2；保留全宽，行范围为 `[y1,y2)` |
| `corrector` | 使用同文件的 `smartray_pitch_3d.parameters` 创建；本例支持当前 normal 的外触发配置 |
| `result.TwoD` | 10 片 2D 响应，按提交片号排列；读取 `Results2D` |
| `result.ThreeD` | 10 片 3D 响应，按提交片号排列；读取 `ResultsPiece` |
| `result.IsOk` | 所有请求成功且每片 2D/联合结果均合格；请求失败会抛异常 |

**两个时序约定：**300 ms 从调用异步接口后开始计时，不是串口/管道实际发出时刻的硬实时保证；第 10 片提交后延时 1000 ms 就启动 Pitch，无需等待整板 2D 返回。提交 3D 时，如果对应片的 2D 正在执行，服务端会等待该片完成，再启动该片 3D；对应 2D 必须已提交，不能先提交 3D 再补 2D。文件中的空 `board_id` 在此对应调用方传入的同一个唯一板号。

2D 产品 NG 不等于请求失败；本例仍提交对应 3D，由算法配置决定测量或返回跳过原因。取消令牌停止后续提交，已经发出的任务结束后才执行 `ReleaseBoard`；初始化和 `Dispose` 不应放在逐板循环中。测高点和 `Mask3DLocal` 均使用本次提交的矫正后单片坐标，字段详见 [输出说明](../OUTPUT_PARAMETERS.md)。

本示例直接展开当前 31 个流程节点，不是任意流程 JSON 解释器。[原流程副本](workflow.json) 用于核对顺序。构建工程为 `HostWorkflowExample.csproj`，使用现有 Bridge/Pitch DLL，不重新编译算法。

已通过 net48 x64 编译，以及模拟协议服务的正常、NG、2D 失败、3D 失败、取消五种场景验证；模拟测试不加载 GPU 模型。验证代码位于 `verification/`，无需加入上位机工程。
