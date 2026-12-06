# 2D Rust CPU 后处理

`inspection_2d.rs` 通过 `inspection_2d.dll` 的 C ABI 接入，Python 桥接在
`../_inspection_native.py`。DLL 默认可用即启用，缺失或不兼容时走原算法。
GPU 推理及传输、业务结果组装和 OpenCV 已有的原生算子继续由原调用层负责。

| 检测部分 | 此次 Rust 计算 | 继续复用的原生算子 |
| --- | --- | --- |
| 实例掩码构建 | 邻接分组、局部掩码合并、按标签批量生成紧凑掩码、置信度来源 rank 归约 | OpenCV 连通域及其标签顺序 |
| 银浆溢出/断连 | 批量类别掩码合并；已有 `silver_scan.dll` 继续负责矩形扫描和扇区计数 | 距离变换、连通域和形态学 |
| 引线弯曲/缺线 | ROI 计数、循环周界交点扫描、覆盖像素统计 | 原凸包及多边形光栅化规则 |
| 公开实例几何 | 融合面积/包围框扫描、轮廓点坐标批量偏移 | 原轮廓提取及多边形简化 |
| 芯片旋转 | 面积/包围框扫描、float32 最长边选择 | 原最小外接矩形、角度计算和舍入 |

DLL 不创建线程、不分配堆内存、不持有输入，不改变现有进程池或 CPU 亲和性。
每次调用使用调用者私有输出，`ctypes.CDLL` 在执行时释放 GIL；支持只读及带步长的
uint8/bool 数组，其他类型按原路径处理。运行时检查 CPU、OS 的 AVX2/POPCNT 支持；
不支持时使用标量实现。八个以下预测的邻接分组保留原路径，避免桥接开销。

## 构建和回退

Windows x64，Rust 1.88+，无第三方 Rust crate 或 C 运行时依赖。项目根目录执行：

```powershell
& python/algorithm/vision2d/native/build_inspection.ps1
```

使用 rustc 自带的 rust-lld，先生成临时 DLL，成功后替换目标文件。与已有的
`build.ps1` / `silver_scan.dll` 独立。加载 DLL 后重新构建或启用新文件需要重启检测服务。

```powershell
$env:YINXKJ_DISABLE_RUST_2D = '1'  # 关闭此次新增的 Rust 路径
```

已有银浆扫描的独立开关仍为 `YINXKJ_DISABLE_RUST_SILVER=1`；关闭新增路径不会关闭它。

## 验证和性能口径

```powershell
cargo fmt --manifest-path python/algorithm/vision2d/native/inspection_2d/Cargo.toml -- --check
cargo clippy --offline --manifest-path python/algorithm/vision2d/native/inspection_2d/Cargo.toml --all-targets -- -D warnings
cargo test --offline --manifest-path python/algorithm/vision2d/native/inspection_2d/Cargo.toml
& ./.venv/Scripts/python.exe -B -m unittest discover -s tests -p test_rust_2d.py
& ./.venv/Scripts/python.exe -B visualization/benchmark_rust_2d.py --repeats 80
```

Rust 单元测试需在安装完整 MSVC C++ 库和 Windows SDK 的开发者命令行中运行。
DLL 的正式构建不需要这些 C++ 库。差异测试使用 `tests/rust_2d_reference/` 中
改动前源码，逐项精确比较掩码、编号、置信度归属、轮廓顺序、交点、坐标、旋转和结论，
覆盖空掩码、>255 重叠预测、裁剪/全图、反向步长、只读及并发。

`visualization/output/rust-2d/benchmark.json` 保存合成输入与源码 SHA256、原路径
profile、含桥接开销的中位数/P95。该基准仅测 CPU 工作负载，排除 GPU、IPC、采集与
整板调度；不能用局部倍数推断机台节拍。生产收益仍需相同真实数据预热后的整板对照。
