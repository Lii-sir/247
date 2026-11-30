# 上位机输出字段说明

调用方式见 [调用接口说明](HOST_INTEGRATION.md)。以下按 C# 返回对象逐字段列出；JSON 列为通信字段名。

`Ok` 表示请求执行成功，`IsOk` 表示产品/检测项合格。空对象或可空字段的 `null` 表示未提供或无确定结果；缺失字段产生的默认值不能视为实际测量值。

## 1. Bridge 输出

### 通用响应：`BridgeBaseResponse`

| C# 字段 | JSON 字段 | 类型 | 含义 |
|---|---|---|---|
| `RequestId` | `request_id` | `string?` | 请求标识，用于对应请求与响应 |
| `Ok` | `ok` | `bool` | 本次请求是否执行成功；产品合格结论读取结果中的 IsOk |
| `Cmd` | `cmd` | `string?` | 本次执行的命令名称 |
| `Stage` | `stage` | `string?` | 检测阶段：2d、3d 或 board |
| `Message` | `message` | `string?` | 状态或原因说明 |
| `Error` | `error` | `string?` | 错误码或错误原因 |
| `Timings` | `timings` | `Dictionary<string, double>` | 阶段耗时字典；*_ms 单位为毫秒，父子阶段和并行阶段不能直接相加 |
| `ModelLoadTimings` | `model_load_timings` | `Dictionary<string, double>` | 各模型加载耗时，毫秒 |
| `CsharpRoundtripMs` | `csharp_roundtrip_ms` | `double` | C# 发送请求到收到对应原始响应的往返时间，毫秒 |
| `CsharpTotalMs` | `csharp_total_ms` | `double` | C# 检测方法内部计时总耗时，毫秒；不保证包含准入等待或计时前的文件读取 |

### 检测响应：`DetectResponse`

继承 `BridgeBaseResponse` 的全部字段，另有：

| C# 字段 | JSON 字段 | 类型 | 含义 |
|---|---|---|---|
| `ElapsedMs` | `elapsed_ms` | `double` | 服务端本次请求汇总耗时，毫秒 |
| `Results2D` | `results_2d` | `Results2D?` | 本片 2D 检测结果 |
| `Results3D` | `results_3d` | `Results3D?` | 历史独立 3D 结果，当前单片流程读取 ResultsPiece |
| `BatchId` | `batch_id` | `string?` | 兼容的批次或板号字段 |
| `BoardId` | `board_id` | `string?` | 本次扫描的板号 |
| `PieceId` | `piece_id` | `int?` | 片号，与提交时的片号一致 |
| `CacheState` | `cache_state` | `CacheState?` | 本板的 2D 缓存状态 |
| `Released` | `released` | `ReleaseSummary?` | 板缓存释放结果 |
| `ResultsBoard` | `results_board` | `ResultsBoard?` | 历史整板联合结果，当前单片流程读取 ResultsPiece |
| `ResultsPiece` | `results_piece` | `BoardPieceResult?` | 本片 2D＋3D 联合结果 |
| `CsharpImageReadMs` | `csharp_image_read_ms` | `double` | C# 文件读图或输入准备耗时，毫秒 |
| `CsharpSharedMemoryWriteMs` | `csharp_shared_memory_write_ms` | `double` | C# 创建及写入共享内存耗时，毫秒；外部共享内存接口通常为 0 |
| `MissingPieceIds` | `missing_piece_ids` | `List<int>` | 缺失或失败的片号列表 |

### 2D 结果：`Results2D`

| C# 字段 | JSON 字段 | 类型 | 含义 |
|---|---|---|---|
| `FirstNgCheck` | `first_ng_check` | `string?` | 按配置检查顺序遇到的首个 NG 项，未提供时为空 |
| `IsOk` | `is_ok` | `bool` | 本片 2D 综合结论 |
| `Rectangles` | `rectangles` | `List<RectangleResult2D>` | 引线弯曲评估四边形列表 |
| `Circle` | `circle` | `CircleResult2D?` | 定位圆，使用完整 2D 原图坐标 |
| `CropBox` | `crop_box` | `List<int>` | 检测区域在原图中的 [x1,y1,x2,y2] |
| `WireRois2D` | `wire_rois_2d` | `List<List<int>>` | 引线 ROI 列表 [x1,y1,x2,y2]，坐标相对于 2D 检测 crop |
| `Instances` | `instances` | `List<InstanceResult2D>` | 分割实例列表 |
| `WireBending2D` | `wire_bending_2d` | `WireBending2DResult?` | 引线存在性和弯曲综合结果 |
| `SilverContinuity2D` | `silver_continuity_2d` | `Diagnostic2D?` | 银浆连通检测结果 |
| `SilverOverflow` | `silver_overflow_2d` | `Diagnostic2D?` | 银浆溢出检测结果 |
| `ChipRotation2D` | `chip_rotation_2d` | `ChipAlignment2DResult?` | 芯片旋转检测结果 |
| `ChipAnomaly2D` | `chip_anomaly_2d` | `ChipAnomaly2DResult?` | 芯片外观异常检测结果 |

### 分割实例：`InstanceResult2D`

| C# 字段 | JSON 字段 | 类型 | 含义 |
|---|---|---|---|
| `InstanceId` | `instance_id` | `int` | 当前片内的分割实例编号 |
| `ClassId` | `class_id` | `int` | 模型类别编号 |
| `ClassName` | `class_name` | `string` | 模型类别名称，例如 chip、wire、thin、bond、silver |
| `Confidence` | `confidence` | `double` | 模型置信度，不是产品合格概率 |
| `Mask2D` | `mask_2d` | `MaskGeometry` | 2D 原图坐标中的掩码几何 |
| `Rectangle` | `rectangle` | `List<List<int>>` | 2D 原图中的四个有序顶点 |
| `RectangleRatio` | `rectangle_ratio` | `double` | 实例的弯曲评估覆盖率，不适用时可能保留默认值 |
| `Bending2D` | `bending_2d` | `WireBendingResult?` | 该实例的引线弯曲结果 |
| `ChipRotation2D` | `chip_rotation_2d` | `ChipAlignmentEntry2D?` | 芯片旋转检测结果 |
| `ChipAnomaly2D` | `chip_anomaly_2d` | `ChipAnomalyEntry2D?` | 芯片外观异常检测结果 |
| `IsOk` | `is_ok` | `bool` | 当前实例综合结论 |

### 定位圆：`CircleResult2D`

| C# 字段 | JSON 字段 | 类型 | 含义 |
|---|---|---|---|
| `X` | `x` | `int` | 像素横坐标 |
| `Y` | `y` | `int` | 像素纵坐标 |
| `Radius` | `radius` | `int` | 定位圆半径，像素 |

### 掩码几何：`MaskGeometry`

| C# 字段 | JSON 字段 | 类型 | 含义 |
|---|---|---|---|
| `AreaPx` | `area_px` | `int` | 实际掩码面积，像素数 |
| `BoundingBox` | `bounding_box` | `List<int>` | 包围框 [x1,y1,x2,y2]，右/下边界不包含 |
| `Contours` | `contours` | `List<List<List<int>>>` | 外轮廓点列表，各轮廓为 [[x,y],...]；可能经过简化 |

### 弯曲评估四边形：`RectangleResult2D`

| C# 字段 | JSON 字段 | 类型 | 含义 |
|---|---|---|---|
| `Points` | `points` | `List<List<int>>` | 弯曲评估四边形的四个有序顶点，使用 2D 原图坐标 |
| `MaskRatio` | `mask_ratio` | `double` | 评估四边形内的实例像素数 / ROI 内该实例像素数 |
| `IsOk` | `is_ok` | `bool` | 产品或当前检测项是否合格；可空类型的 null 表示没有确定结论 |

### 2D 引线汇总：`WireBending2DResult`

| C# 字段 | JSON 字段 | 类型 | 含义 |
|---|---|---|---|
| `Status` | `status` | `string?` | 当前检测状态或无法测量的原因 |
| `Enabled` | `enabled` | `bool` | 是否启用该项 |
| `IsOk` | `is_ok` | `bool?` | 产品或当前检测项是否合格；可空类型的 null 表示没有确定结论 |
| `RoiChecks` | `roi_checks` | `List<WireRoiCheck2D>` | 各 ROI 的缺线与弯曲结果 |
| `Measurements` | `measurements` | `List<WireMeasurement2DResult>` | 逐实例的引线弯曲测量列表 |

### ROI 检查：`WireRoiCheck2D`

| C# 字段 | JSON 字段 | 类型 | 含义 |
|---|---|---|---|
| `RoiId` | `roi_id` | `int` | 配置 ROI 编号，从 1 开始；未分配时可为空 |
| `Box` | `box` | `List<int>` | 引线 ROI 在 2D 原图中的 [x1,y1,x2,y2] |
| `MaskPixelCount` | `mask_pixel_count` | `int` | 分配给 ROI 的引线像素数；清理失败时为原掩码像素数 |
| `InstanceIds` | `instance_ids` | `List<int>` | 参与该 ROI 检查的实例编号列表 |
| `BendingChecks` | `bending_checks` | `List<WireRoiBendingCheck2D>` | ROI 内逐实例的弯曲结果 |
| `IsOk` | `is_ok` | `bool` | 产品或当前检测项是否合格；可空类型的 null 表示没有确定结论 |
| `Status` | `status` | `string` | ROI 状态，例如 ok/wire_missing/bending_unavailable/bending_out_of_range |

### ROI 内实例检查：`WireRoiBendingCheck2D`

| C# 字段 | JSON 字段 | 类型 | 含义 |
|---|---|---|---|
| `InstanceId` | `instance_id` | `int` | 当前片内的分割实例编号 |
| `MaskRatio` | `mask_ratio` | `double` | 评估四边形内的实例像素数 / ROI 内该实例像素数 |
| `Status` | `status` | `string` | 当前检测状态或无法测量的原因 |
| `IsValid` | `is_valid` | `bool` | 是否成功得到有效结果 |
| `IsOk` | `is_ok` | `bool` | 产品或当前检测项是否合格；可空类型的 null 表示没有确定结论 |

### 2D 引线测量：`WireMeasurement2DResult`

| C# 字段 | JSON 字段 | 类型 | 含义 |
|---|---|---|---|
| `RegionId` | `region_id` | `int` | 引线测量区域编号 |
| `InstanceId` | `instance_id` | `int` | 当前片内的分割实例编号 |
| `ClassName` | `class_name` | `string` | 模型类别名称，例如 chip、wire、thin、bond、silver |
| `Mask2D` | `mask_2d` | `MaskGeometry` | 2D 原图坐标中的掩码几何 |
| `Bending2D` | `bending_2d` | `WireBendingResult` | 该实例的引线弯曲结果 |

### 单实例弯曲结果：`WireBendingResult`

| C# 字段 | JSON 字段 | 类型 | 含义 |
|---|---|---|---|
| `IsValid` | `is_valid` | `bool` | 是否成功得到有效结果 |
| `IsOk` | `is_ok` | `bool` | 产品或当前检测项是否合格；可空类型的 null 表示没有确定结论 |
| `MaskRatio` | `mask_ratio` | `double` | 评估四边形内的实例像素数 / ROI 内该实例像素数 |
| `Status` | `status` | `string` | 弯曲状态，例如 ok/bending_out_of_range/empty_mask/outside_rois/insufficient_intersections |
| `RoiId` | `roi_id` | `int?` | 配置 ROI 编号，从 1 开始；未分配时可为空 |
| `RoiMaskPixelCount` | `roi_mask_pixel_count` | `int` | 清理后该实例在分配 ROI 内的像素数，覆盖率分母 |
| `CoveredMaskPixelCount` | `covered_mask_pixel_count` | `int` | 其中落在评估四边形内的像素数，覆盖率分子 |
| `Rectangle` | `rectangle` | `List<List<int>>` | 弯曲评估四边形的四个有序顶点，使用 2D 原图坐标，不要求为矩形 |

### 芯片旋转汇总：`ChipAlignment2DResult`

| C# 字段 | JSON 字段 | 类型 | 含义 |
|---|---|---|---|
| `Enabled` | `enabled` | `bool` | 是否启用该项 |
| `IsOk` | `is_ok` | `bool?` | 产品或当前检测项是否合格；可空类型的 null 表示没有确定结论 |
| `Status` | `status` | `string` | 当前检测状态或无法测量的原因 |
| `MaxAngleDeg` | `max_angle_deg` | `double` | 允许的最大偏角，度 |
| `Chips` | `chips` | `List<ChipAlignmentEntry2D>` | 各芯片结果列表 |

### 单芯片旋转：`ChipAlignmentEntry2D`

| C# 字段 | JSON 字段 | 类型 | 含义 |
|---|---|---|---|
| `InstanceId` | `instance_id` | `int` | 当前片内的分割实例编号 |
| `ClassName` | `class_name` | `string` | 模型类别名称，例如 chip、wire、thin、bond、silver |
| `CenterXy` | `center_xy` | `List<double>` | 中心 [x,y]，完整 2D 原图坐标 |
| `Rectangle` | `rectangle` | `List<List<int>>` | 芯片旋转矩形四个顶点，使用 2D 原图坐标 |
| `WidthPx` | `width_px` | `double` | 旋转矩形长边，像素 |
| `HeightPx` | `height_px` | `double` | 旋转矩形短边，像素 |
| `AngleDeg` | `angle_deg` | `double` | 芯片主方向角，度 |
| `AxisDeviationDeg` | `axis_deviation_deg` | `double` | 相对最近图像轴的有符号偏角，度 |
| `MaxAngleDeg` | `max_angle_deg` | `double` | 允许的最大偏角，度 |
| `MaskFillRatio` | `mask_fill_ratio` | `double` | 芯片掩码面积 / 旋转矩形面积 |
| `IsOk` | `is_ok` | `bool` | 芯片偏角是否满足 MaxAngleDeg 限制 |
| `Status` | `status` | `string` | 芯片旋转状态，例如 aligned/rotated |

### 芯片外观汇总：`ChipAnomaly2DResult`

| C# 字段 | JSON 字段 | 类型 | 含义 |
|---|---|---|---|
| `Enabled` | `enabled` | `bool` | 是否启用该项 |
| `IsOk` | `is_ok` | `bool?` | 产品或当前检测项是否合格；可空类型的 null 表示没有确定结论 |
| `Status` | `status` | `string` | 当前检测状态或无法测量的原因 |
| `RatioDefinition` | `ratio_definition` | `string` | 长宽比的定义说明 |
| `AspectRatioModels` | `aspect_ratio_models` | `List<ChipAspectRatioModel2D>` | 长宽比范围与模型的对应列表 |
| `Chips` | `chips` | `List<ChipAnomalyEntry2D>` | 各芯片结果列表 |

### 长宽比模型：`ChipAspectRatioModel2D`

| C# 字段 | JSON 字段 | 类型 | 含义 |
|---|---|---|---|
| `Range` | `range` | `List<double>` | 模型匹配的长宽比区间 |
| `Model` | `model` | `string` | 使用的模型名称 |

### 单芯片外观：`ChipAnomalyEntry2D`

| C# 字段 | JSON 字段 | 类型 | 含义 |
|---|---|---|---|
| `InstanceId` | `instance_id` | `int` | 当前片内的分割实例编号 |
| `ClassName` | `class_name` | `string` | 模型类别名称，例如 chip、wire、thin、bond、silver |
| `Model` | `model` | `string` | 使用的模型名称 |
| `Category` | `category` | `string` | 模型类别标签 |
| `AspectRatio` | `aspect_ratio` | `double` | 芯片长边 / 短边 |
| `ModelAspectRatioRange` | `model_aspect_ratio_range` | `List<double>` | 本次模型对应的长宽比范围 |
| `RectificationAngleDeg` | `rectification_angle_deg` | `double` | 芯片图像矫正角度，度 |
| `Rectangle` | `rectangle` | `List<List<int>>` | 芯片旋转矩形四个顶点，使用 2D 原图坐标 |
| `RectifiedSize` | `rectified_size` | `List<int>` | 矫正后图片尺寸 [width,height] |
| `ModelInputSize` | `model_input_size` | `List<int>` | 模型输入尺寸 [width,height] |
| `Score` | `score` | `double` | 用于最终异常判定的分数 |
| `ScoreTopK` | `score_topk` | `double` | Top-K 聚合异常分数 |
| `ScoreMax` | `score_max` | `double` | 最大异常分数 |
| `Threshold` | `threshold` | `double` | 当前芯片实际使用的外观异常阈值 |
| `Prediction` | `prediction` | `string` | 外观判定标签；Score > Threshold 为 NG，否则为 OK |
| `DecisionRule` | `decision_rule` | `string` | 外观判定规则文本 |
| `IsOk` | `is_ok` | `bool` | 产品或当前检测项是否合格；可空类型的 null 表示没有确定结论 |
| `ActiveScales` | `active_scales` | `List<int>` | 参与评分的尺度列表，部分模式为空 |
| `AnomalyBoxes` | `anomaly_boxes` | `List<ChipAnomalyBox2D>` | 异常区域列表 |

### 异常区域：`ChipAnomalyBox2D`

| C# 字段 | JSON 字段 | 类型 | 含义 |
|---|---|---|---|
| `CropXyxy` | `crop_xyxy` | `List<int>` | 异常框 [x1,y1,x2,y2]，使用矫正后的芯片图坐标 |
| `ImagePolygon` | `image_polygon` | `List<List<int>>` | 异常区域顶点，使用完整 2D 原图坐标 |

### 银浆诊断：`Diagnostic2D`

| C# 字段 | JSON 字段 | 类型 | 含义 |
|---|---|---|---|
| `Enabled` | `enabled` | `bool` | 是否启用；部分响应不提供该字段，默认 false 不能单独证明未运行 |
| `Status` | `status` | `string` | 溢出：ok/overflow/no_silver/not_configured/uncertain/disabled；连通：ok/disconnected/uncertain/disabled |
| `IsOk` | `is_ok` | `bool?` | 产品或当前检测项是否合格；可空类型的 null 表示没有确定结论 |
| `Message` | `message` | `string?` | 状态或原因说明 |
| `Boundary` | `boundary` | `BoundaryResult2D?` | 银浆允许边界 |
| `Measurement` | `measurement` | `JsonElement?` | 银浆动态 JSON 测量结果，字段见下方 Measurement 表 |
| `Registration` | `registration` | `BoundaryRegistration2D?` | 银浆边界生成、模板配准或回退结果 |

### 银浆边界：`BoundaryResult2D`

| C# 字段 | JSON 字段 | 类型 | 含义 |
|---|---|---|---|
| `Mode` | `mode` | `string` | 边界生成模式，当前为 roi_inset，兼容 polygon/line |
| `Points` | `points` | `List<List<double>>` | 允许边界顶点；坐标系由 CoordinateSystem 指定 |
| `CoordinateSystem` | `coordinate_system` | `string` | 边界坐标系；image 为完整原图，crop 为检测区域局部坐标 |
| `IsWithinCrop` | `is_within_crop` | `bool?` | 边界是否全部位于检测 ROI；false 本身不表示产品 NG |

### 银浆边界配准：`BoundaryRegistration2D`

| C# 字段 | JSON 字段 | 类型 | 含义 |
|---|---|---|---|
| `Method` | `method` | `string` | 边界生成/配准方式，例如 roi_inset、sift_ransac、template_points_fallback |
| `Status` | `status` | `string` | 边界生成或配准状态：ok/fallback/failed/not_configured |
| `IsValid` | `is_valid` | `bool` | 边界构建或配准是否有效；模板回退为 false |
| `FallbackUsed` | `fallback_used` | `bool` | 是否使用模板原始点回退 |
| `Matches` | `matches` | `int?` | 筛选后的候选匹配数 |
| `Inliers` | `inliers` | `int?` | RANSAC 内点数 |
| `InlierRatio` | `inlier_ratio` | `double?` | 内点数 / 候选匹配数 |
| `ReprojectionErrorPx` | `reprojection_error_px` | `double?` | 内点平均重投影误差，原图像素 |
| `TemplateName` | `template_name` | `string?` | 边界模板名称 |
| `TemplateSize` | `template_size` | `List<int>` | 模板尺寸 [width,height] |
| `TemplateSha256` | `template_sha256` | `string?` | 模板校验哈希 |
| `Message` | `message` | `string?` | 状态或原因说明 |
| `HomographyTemplateToImage` | `homography_template_to_image` | `List<List<double>>` | 模板原图到目标原图的 3×3 矩阵 |

### 单片 2D＋3D 联合结果：`BoardPieceResult`

| C# 字段 | JSON 字段 | 类型 | 含义 |
|---|---|---|---|
| `Skip3DReason` | `skip_3d_reason` | `string?` | 跳过原因：no_2d_result 无有效 2D 实例；missing_2d_result 缺少 2D 结果；2d_ng 按配置因 2D NG 跳过；no_3d_checks 未启用 3D 检查；未跳过时为空 |
| `FirstNgCheck` | `first_ng_check` | `string?` | 按配置检查顺序遇到的首个 NG 项，未提供时为空 |
| `DefectChecks3D` | `defect_checks_3d` | `Dictionary<string, DefectCheckResult>?` | 按检测项名称保存的 3D 检查结论，值为 DefectCheckResult |
| `Timeline` | `timeline` | `Dictionary<string, double>` | 相对本片任务起点的事件时间，毫秒；用于时间线，不能作为阶段耗时累加 |
| `PitchCorrection` | `pitch_correction` | `Dictionary<string, JsonElement>?` | Pitch 校正元数据，字段见下方 PitchCorrection 表 |
| `DepthCoordinateSpace` | `depth_coordinate_space` | `string?` | 深度坐标系；当前单片为 piece_3d，校正后为 pitch_corrected_piece_3d |
| `PieceId` | `piece_id` | `int` | 片号，与提交时的片号一致 |
| `Timings` | `timings` | `Dictionary<string, double>` | 阶段耗时字典；*_ms 单位为毫秒，父子阶段和并行阶段不能直接相加 |
| `Image2DSize` | `image_2d_size` | `List<int>` | 原始 2D 图片尺寸 [width,height] |
| `Crop2D` | `crop_2d` | `List<int>` | 2D 检测区域在原图中的 [x1,y1,x2,y2] |
| `WireRois2D` | `wire_rois_2d` | `List<List<int>>` | 引线 ROI 列表 [x1,y1,x2,y2]，坐标相对于 2D 检测 crop |
| `WireRoiChecks` | `wire_roi_checks` | `List<WireRoiCheck2D>` | 各引线 ROI 的存在性和弯曲结果 |
| `DepthStartRow` | `depth_start_row` | `int` | 深度分片开始行；当前提交单片时为 0，不是原始整板行号 |
| `DepthEndRow` | `depth_end_row` | `int` | 深度分片结束行，不含该行；当前提交单片时为单片高度 |
| `HeightPointCoordinateSpace` | `height_point_coordinate_space` | `string?` | 测高点坐标系；当前单片为 piece_3d 或 pitch_corrected_piece_3d |
| `Registration` | `registration` | `RegistrationResult` | 2D 到本片 3D 的配准结果 |
| `IsOk` | `is_ok` | `bool` | 本片 2D＋3D 综合结论；no_3d_checks 时仅依据 2D，不能证明执行过测高 |
| `ReferencePlanes` | `reference_planes` | `ReferencePlanesResult` | 平台和芯片参考面 |
| `WireMeasurements` | `wire_measurements` | `List<WireMeasurementResult>` | 引线测量列表 |
| `SolderMeasurements` | `solder_measurements` | `List<SolderMeasurementResult>` | 焊点及细线端部测量列表 |
| `ChipAnomaly2D` | `chip_anomaly_2d` | `ChipAnomaly2DResult?` | 芯片外观异常检测结果 |
| `SilverOverflow2D` | `silver_overflow_2d` | `Diagnostic2D?` | 银浆溢出检测结果 |
| `SilverContinuity2D` | `silver_continuity_2d` | `Diagnostic2D?` | 银浆连通检测结果 |
| `Masks` | `masks` | `List<AlignedMaskResult>` | 对齐后的实例列表 |

### 单项 3D 检查：`DefectCheckResult`

| C# 字段 | JSON 字段 | 类型 | 含义 |
|---|---|---|---|
| `Enabled` | `enabled` | `bool` | 是否启用该项 |
| `Status` | `status` | `string?` | 当前检测状态或无法测量的原因 |
| `IsOk` | `is_ok` | `bool?` | 产品或当前检测项是否合格；可空类型的 null 表示没有确定结论 |

### 2D/3D 配准：`RegistrationResult`

| C# 字段 | JSON 字段 | 类型 | 含义 |
|---|---|---|---|
| `Status` | `status` | `string?` | 当前检测状态或无法测量的原因 |
| `Scale` | `scale` | `double` | 配准尺度参数 |
| `Tx` | `tx` | `double` | 到本片深度图的 X 平移参数，像素 |
| `Ty` | `ty` | `double` | 到本片深度图的 Y 平移参数，像素 |
| `Score` | `score` | `double` | 2D/3D 配准匹配评分 |
| `IsValid` | `is_valid` | `bool` | 是否成功得到有效结果 |
| `Matrix2DTo3D` | `matrix_2d_to_3d` | `List<List<double>>` | 完整 2D 原图到本片深度坐标的 2×3 仿射矩阵 |

### 3D 引线测量：`WireMeasurementResult`

| C# 字段 | JSON 字段 | 类型 | 含义 |
|---|---|---|---|
| `RegionId` | `region_id` | `int` | 引线测量区域编号 |
| `InstanceId` | `instance_id` | `int` | 当前片内的分割实例编号 |
| `ClassName` | `class_name` | `string` | 模型类别名称，例如 chip、wire、thin、bond、silver |
| `Mask2D` | `mask_2d` | `MaskGeometry` | 2D 原图坐标中的掩码几何 |
| `Mask3DLocal` | `mask_3d_local` | `MaskGeometry` | 本片深度坐标中的掩码几何；测量项中为实际采样区域 |
| `Bending2D` | `bending_2d` | `WireBendingResult` | 该实例的引线弯曲结果 |
| `Height3D` | `height_3d` | `HeightMeasurementResult` | 该实例的高度测量结果 |

### 焊点测量：`SolderMeasurementResult`

| C# 字段 | JSON 字段 | 类型 | 含义 |
|---|---|---|---|
| `MeasurementId` | `measurement_id` | `int` | 当前片内的焊点测量编号 |
| `SourceInstanceId` | `source_instance_id` | `int` | 来源分割实例编号 |
| `ClassName` | `class_name` | `string` | 模型类别名称，例如 chip、wire、thin、bond、silver |
| `Endpoint` | `endpoint` | `string` | bond 表示焊点；start/end 表示细线起点/终点 |
| `Location` | `location` | `string` | 测高参考位置类别，例如平台或芯片 |
| `ReferenceInstanceId` | `reference_instance_id` | `int?` | 关联参考芯片实例编号，可为空 |
| `ChipInside` | `chip_inside` | `bool` | 是否位于关联芯片内 |
| `ReferencePlane` | `reference_plane` | `PlaneResult?` | 实际用于测高的参考面 |
| `Mask2D` | `mask_2d` | `MaskGeometry` | 2D 原图坐标中的掩码几何 |
| `Mask3DLocal` | `mask_3d_local` | `MaskGeometry` | 本片深度坐标中的掩码几何；测量项中为实际采样区域 |
| `Height3D` | `height_3d` | `HeightMeasurementResult` | 该实例的高度测量结果 |

### 高度结果：`HeightMeasurementResult`

| C# 字段 | JSON 字段 | 类型 | 含义 |
|---|---|---|---|
| `Reference` | `reference` | `string` | 测高使用的参考面或基准标签 |
| `IsValid` | `is_valid` | `bool` | 是否取得有效深度点及可用参考基准 |
| `IsOk` | `is_ok` | `bool?` | 高度差是否满足该项阈值；null 表示无确定结论 |
| `HeightMm` | `height_mm` | `double?` | 深度编码换算的测量点高度，毫米 |
| `HeightDiffMm` | `height_diff_mm` | `double?` | 测量点相对同位置参考面的有符号竖直高度差，毫米 |
| `Point` | `point` | `ImagePoint?` | 实际测量像素点；无有效测量时为空 |
| `PointCoordinateSpace` | `point_coordinate_space` | `string?` | 测量点坐标系；当前单片为 piece_3d 或 pitch_corrected_piece_3d |

### 测量点：`ImagePoint`

| C# 字段 | JSON 字段 | 类型 | 含义 |
|---|---|---|---|
| `X` | `x` | `int` | 像素横坐标 |
| `Y` | `y` | `int` | 像素纵坐标 |

### 参考面汇总：`ReferencePlanesResult`

| C# 字段 | JSON 字段 | 类型 | 含义 |
|---|---|---|---|
| `WirePlatform` | `wire_platform` | `PlaneResult?` | 引线平台参考面，可为空 |
| `Chips` | `chips` | `List<ChipPlaneResult>` | 各芯片结果列表 |

### 芯片参考面：`ChipPlaneResult`

| C# 字段 | JSON 字段 | 类型 | 含义 |
|---|---|---|---|
| `InstanceId` | `instance_id` | `int` | 当前片内的分割实例编号 |
| `Plane` | `plane` | `PlaneResult?` | 对应芯片参考面，可为空 |

### 平面参数：`PlaneResult`

| C# 字段 | JSON 字段 | 类型 | 含义 |
|---|---|---|---|
| `Name` | `name` | `string` | 参考面名称 |
| `Coefficients` | `coefficients` | `List<double>` | 平面系数 [a,b,c]，满足 depth_gray = a×x + b×y + c；x/y 为本片坐标 |
| `ValidPoints` | `valid_points` | `int` | 参考面拟合保留的有效采样点数 |

### 对齐实例：`AlignedMaskResult`

| C# 字段 | JSON 字段 | 类型 | 含义 |
|---|---|---|---|
| `InstanceId` | `instance_id` | `int` | 当前片内的分割实例编号 |
| `ClassId` | `class_id` | `int` | 模型类别编号 |
| `ClassName` | `class_name` | `string` | 模型类别名称，例如 chip、wire、thin、bond、silver |
| `Confidence` | `confidence` | `double` | 模型置信度，不是产品合格概率 |
| `Mask2D` | `mask_2d` | `MaskGeometry` | 2D 原图坐标中的掩码几何 |
| `Mask3DLocal` | `mask_3d_local` | `MaskGeometry` | 本片深度坐标中的掩码几何；测量项中为实际采样区域 |
| `Bending2D` | `bending_2d` | `WireBendingResult?` | 该实例的引线弯曲结果 |
| `Height3D` | `height_3d` | `HeightMeasurementResult?` | 该实例的高度测量结果 |
| `BondLocation` | `bond_location` | `string?` | 焊点所在的参考位置类别 |
| `ReferenceInstanceId` | `reference_instance_id` | `int?` | 关联参考芯片实例编号，可为空 |
| `ChipInside` | `chip_inside` | `bool?` | 是否位于关联芯片内 |
| `Plane3D` | `plane_3d` | `PlaneResult?` | 该芯片的深度参考面 |
| `ChipAnomaly2D` | `chip_anomaly_2d` | `ChipAnomalyEntry2D?` | 芯片外观异常检测结果 |

### 板缓存状态：`CacheState`

| C# 字段 | JSON 字段 | 类型 | 含义 |
|---|---|---|---|
| `BoardId` | `board_id` | `string` | 本次扫描的板号 |
| `ExpectedPieceCount` | `expected_piece_count` | `int` | 配置要求的片数 |
| `ReceivedPieceCount` | `received_piece_count` | `int` | 当前缓存的 2D 片数 |
| `PieceIds` | `piece_ids` | `List<int>` | 当前保留的 2D 片号，含已释放像素但保留跳过结果的片 |
| `ReadyFor3D` | `ready_for_3d` | `bool` | 配置要求的 2D 片是否已全部就绪 |

### 缓存释放结果：`ReleaseSummary`

| C# 字段 | JSON 字段 | 类型 | 含义 |
|---|---|---|---|
| `BoardId` | `board_id` | `string` | 本次扫描的板号 |
| `Released2DCount` | `released_2d_count` | `int` | 本次释放的 2D 缓存片数 |
| `Released3D` | `released_3d` | `bool` | 是否释放了本板 3D 缓存 |

### 银浆 Measurement：溢出字段

| JSON 字段 | 含义 |
|---|---|
| `silver_area_px` | 参与检测的银浆面积，像素数 |
| `outside_area_px` | 允许边界外的银浆面积，像素数 |
| `candidate_area_px` | 超过距离容差的候选面积，像素数 |
| `defect_area_px` | 经过最小区域面积筛选的缺陷面积，像素数 |
| `defect_ratio` | 缺陷面积 / 银浆面积 |
| `max_outside_distance_px` | 相对边界的最大外侧距离，像素 |
| `regions` | 越界区域列表 |
| `regions[].area_px` | 该区域面积，像素数 |
| `regions[].box_xyxy` | 区域包围框 [x1,y1,x2,y2]，原图坐标 |
| `regions[].max_outside_distance_px` | 该区域最大外侧距离，像素 |
| `defect_contours` | 越界缺陷轮廓，原图坐标 |

### 银浆 Measurement：连通字段

| JSON 字段 | 含义 |
|---|---|
| `chip_area_px` | 芯片面积，像素数 |
| `ring_area_px` | 芯片外围检测环带面积，像素数 |
| `silver_area_px` | 环带中的银浆面积，像素数 |
| `occluded_area_px` | 环带中的遮挡面积，像素数 |
| `valid_area_px` | 汇总层为环带扣除遮挡后的面积；当前逐芯片层为环带面积，像素数 |
| `covered_sector_count` | 覆盖满足条件的扇区数量 |
| `valid_sector_count` | 参与判定的扇区数量 |
| `ignored_sector_count` | 未参与判定的扇区数量 |
| `missing_sector_count` | 覆盖不足的扇区数量 |
| `coverage_ratio` | 覆盖扇区数 / 有效扇区数；无有效扇区时为 null，仅汇总层提供 |
| `center_xy` | 检测中心 [x,y]，原图坐标 |
| `sectors` | 所有芯片的扇区明细 |
| `chips` | 逐芯片明细，包含以上面积、数量、中心、sectors 字段及下方两个包围框 |
| `chips[].bbox_xyxy` | 芯片包围框 [x1,y1,x2,y2]，原图坐标 |
| `chips[].outer_bbox_xyxy` | 外围检测区域包围框，原图坐标 |
| `sectors[].chip_index` | 所属芯片索引 |
| `sectors[].index` | 扇区索引，从 0 开始 |
| `sectors[].angle_start_deg` | 扇区开始角，度 |
| `sectors[].angle_end_deg` | 扇区结束角，度 |
| `sectors[].ring_px` | 扇区环带像素数 |
| `sectors[].valid_px` | 扇区参与判定的像素数，当前等于 ring_px |
| `sectors[].silver_px` | 扇区银浆像素数 |
| `sectors[].occluded_px` | 扇区遮挡像素数 |
| `sectors[].covered_px` | 银浆与允许遮挡合并后的覆盖像素数 |
| `sectors[].visible_ratio` | valid_px / ring_px |
| `sectors[].coverage` | covered_px / valid_px；无有效像素时为 null |
| `sectors[].status` | covered 已覆盖、missing 覆盖不足、insufficient 像素不足 |

### 历史兼容结果

以下对象保留用于读取旧响应。当前单片 3D 读取 `DetectResponse.ResultsPiece`。

### 整板联合结果：`ResultsBoard`

| C# 字段 | JSON 字段 | 类型 | 含义 |
|---|---|---|---|
| `PipelineDiagnostics` | `pipeline_diagnostics` | `Dictionary<string, JsonElement>?` | 历史整板流程的诊断信息字典 |
| `PitchCorrection` | `pitch_correction` | `Dictionary<string, JsonElement>?` | Pitch 校正元数据，字段见下方 PitchCorrection 表 |
| `DepthCoordinateSpace` | `depth_coordinate_space` | `string?` | 历史整板深度坐标系：board_3d 或 pitch_corrected_board_3d |
| `IsOk` | `is_ok` | `bool` | 历史整板综合结论 |
| `RegistrationOk` | `registration_ok` | `bool` | 整板各片配准是否全部有效 |
| `Pieces` | `pieces` | `List<BoardPieceResult>` | 各片结果列表 |

### 独立 3D 结果：`Results3D`

| C# 字段 | JSON 字段 | 类型 | 含义 |
|---|---|---|---|
| `PitchCorrection` | `pitch_correction` | `Dictionary<string, JsonElement>?` | Pitch 校正元数据，字段见下方 PitchCorrection 表 |
| `DepthCoordinateSpace` | `depth_coordinate_space` | `string?` | 历史深度坐标系：board_3d 或 pitch_corrected_board_3d |
| `IsOk` | `is_ok` | `bool` | 产品或当前检测项是否合格；可空类型的 null 表示没有确定结论 |
| `Pieces` | `pieces` | `List<Piece3D>` | 各片结果列表 |

### 独立 3D 单片：`Piece3D`

| C# 字段 | JSON 字段 | 类型 | 含义 |
|---|---|---|---|
| `PieceId` | `piece_id` | `int` | 片号，与提交时的片号一致 |
| `IsOk` | `is_ok` | `bool` | 产品或当前检测项是否合格；可空类型的 null 表示没有确定结论 |
| `SubstrateHeightMm` | `substrate_height_mm` | `double` | 基板基准高度，毫米 |
| `Points` | `points` | `List<DepthPoint3D>` | 历史独立 3D 代表测量点列表 |

### 独立 3D 测量点：`DepthPoint3D`

| C# 字段 | JSON 字段 | 类型 | 含义 |
|---|---|---|---|
| `HeightMm` | `height_mm` | `double` | 深度编码换算的测量点高度，毫米 |
| `HeightDiffMm` | `height_diff_mm` | `double` | 测量点相对本片基板基准的高度差，毫米 |
| `X` | `x` | `int` | 历史整板深度图的像素横坐标 |
| `Y` | `y` | `int` | 历史整板深度图的像素纵坐标 |

## 2. Pitch 输出

### `CorrectedDepthPiece`

| C# 字段 | 类型 | 含义 |
|---|---|---|
| `PieceId` | `int` | CorrectPieces 返回输入的片号；CorrectPiece 返回 0 |
| `Depth` | `ushort[]` | 校正后的单片深度，按行排列，可直接传给 3D 检测 |
| `Width` | `int` | 单片宽度，像素 |
| `Height` | `int` | 单片高度，像素 |
| `StartRow` | `int` | 该片在原始整板中的开始行，仅记录来源；不是 Bridge 测高点的偏移 |
| `PitchCorrection` | `Dictionary<string,object>` | 本次校正元数据，可直接传给 Bridge 的 correction 参数 |

### `PitchCorrection` 元数据

Pitch 回调的字典与 Bridge 响应中的 `PitchCorrection` 使用以下键；标为服务端的键由 Bridge 响应补充。关闭校正时只返回 `applied` 和 `reason`。

| 字典键 | 含义 |
|---|---|
| `applied` | 输入深度是否已进行 Pitch 校正 |
| `reason` | disabled：关闭校正；external_preprocessing：外部已校正；external_preprocessing_not_reported：未提供校正信息；not_applied：未校正 |
| `model` | 校正模型标识 smartray_pitch |
| `angle_deg` | 实际 Pitch 角度，度 |
| `scan_pitch_mm` | 扫描步距，毫米 |
| `z_step_mm` | 每个深度编码对应的毫米数 |
| `gray_offset` | 深度零点编码 |
| `z_origin_mm` | 高度原点，毫米 |
| `scan_axis` | rows：行方向；columns：列方向 |
| `transform_direction` | recover_ideal：恢复理想坐标；document_forward：正向变换 |
| `enabled_3d` | 服务端：已报告本次 3D 输入经过外部校正 |
| `resampling` | 服务端：重采样规则，nearest_forward_max_z 表示正向最近邻投影、重叠时保留最高值 |
