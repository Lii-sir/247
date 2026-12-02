using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using Bridge;
using SmartRay.PitchCorrection;

/// <summary>对应“流程-检测流程.json”：逐片 2D、300 ms 间隔、1000 ms 延时、逐片 Pitch/3D。</summary>
public static class HostWorkflowExample
{
    /// <summary>从型号配置入口读取 3D 切片范围与 Pitch 参数。型号切换时重新调用。</summary>
    public static PitchCorrector LoadPitch(string manifestPath, out DepthPieceRange[] ranges)
    {
        string manifest = Path.GetFullPath(manifestPath);
        using (JsonDocument entry = JsonDocument.Parse(File.ReadAllText(manifest)))
        {
            string stagePath = Path.GetFullPath(Path.Combine(
                Path.GetDirectoryName(manifest), entry.RootElement.GetProperty("config_3d").GetString()));
            using (JsonDocument stage = JsonDocument.Parse(File.ReadAllText(stagePath)))
            {
                JsonElement segmentation = stage.RootElement.GetProperty("segmentation_3d").GetProperty("parameters");
                if (segmentation.GetProperty("mode").GetString() != "fixed" ||
                    segmentation.GetProperty("expected_piece_count").GetInt32() != 10)
                    throw new InvalidOperationException("本流程示例要求固定分为 10 片。");

                ranges = segmentation.GetProperty("fixed_rois").EnumerateArray()
                    .Select((box, index) => new DepthPieceRange(index + 1,
                        box[1].GetInt32(), box[3].GetInt32())).ToArray();
                if (ranges.Length != 10)
                    throw new InvalidOperationException("fixed_rois 必须包含 10 个分片范围。");

                JsonElement pitch = stage.RootElement.GetProperty("smartray_pitch_3d").GetProperty("parameters");
                // 当前 normal 使用外触发；内触发需按扫描速度/频率换算真实步距后接入。
                if (pitch.GetProperty("trigger_mode").GetString() != "external")
                    throw new InvalidOperationException("本示例只读取外触发 scan_pitch_mm。");
                string axis = pitch.GetProperty("scan_axis").GetString();
                string direction = pitch.GetProperty("transform_direction").GetString();
                if (axis != "rows" && axis != "columns")
                    throw new InvalidOperationException("不支持的 scan_axis。");
                if (direction != "recover_ideal" && direction != "document_forward")
                    throw new InvalidOperationException("不支持的 transform_direction。");
                return new PitchCorrector(new PitchOptions
                {
                    Enabled = pitch.GetProperty("enabled_3d").GetBoolean(),
                    AngleDegrees = pitch.GetProperty("angle_deg").GetDouble(),
                    ScanPitchMm = pitch.GetProperty("scan_pitch_mm").GetDouble(),
                    ZStepMm = pitch.GetProperty("z_step_mm").GetDouble(),
                    GrayOffset = pitch.GetProperty("gray_offset").GetDouble(),
                    ZOriginMm = pitch.GetProperty("z_origin_mm").GetDouble(),
                    Axis = axis == "rows" ? ScanAxis.Rows : ScanAxis.Columns,
                    Direction = direction == "recover_ideal" ? TransformDirection.RecoverIdeal : TransformDirection.DocumentForward,
                    ProjectionWorkers = pitch.GetProperty("projection_workers").GetInt32()
                });
            }
        }
    }

    /// <summary>
    /// 执行一块板。images2D[0..9] 对应片号 1..10；rawDepth 是整板原始 uint16 深度。
    /// 调用期间保持 rawDepth 不变。bridge/corrector 在应用启动时创建并跨板复用。
    /// </summary>
    public static async Task<HostBoardResult> InspectBoardAsync(
        PythonBridge bridge, PitchCorrector corrector, DepthPieceRange[] ranges,
        string boardId, IReadOnlyList<string> images2D,
        ushort[] rawDepth, int boardWidth, int boardHeight,
        CancellationToken cancellationToken = default(CancellationToken))
    {
        if (bridge == null || corrector == null) throw new ArgumentNullException("bridge/corrector");
        if (string.IsNullOrWhiteSpace(boardId)) throw new ArgumentException("本次扫描必须有唯一 boardId。");
        if (images2D == null || images2D.Count != 10)
            throw new ArgumentException("images2D 必须按片号排列且包含 10 张图。");
        if (boardWidth <= 0 || boardHeight <= 0 || rawDepth == null ||
            rawDepth.LongLength != (long)boardWidth * boardHeight)
            throw new ArgumentException("整板原始深度的长度必须等于宽×高。");
        if (ranges == null || ranges.Length != 10 ||
            ranges.Where((r, i) => r == null || r.PieceId != i + 1 || r.StartRow < 0 ||
                r.EndRow <= r.StartRow || r.EndRow > boardHeight).Any())
            throw new ArgumentException("分片范围必须按 1..10 排列，且位于原始整板内。");
        foreach (string image in images2D)
            if (!File.Exists(image)) throw new FileNotFoundException("2D 图片不存在。", image);

        var twoD = new List<Task<DetectResponse>>();
        var threeD = new List<Task<DetectResponse>>();
        Exception primaryError = null;
        try
        {
            // 1. 只提交任务，不逐片 await 检测结果。JSON 的 300 ms 是节点间延时。
            for (int pieceId = 1; pieceId <= 10; pieceId++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                twoD.Add(bridge.TwoD.DetectPieceFileAsync(boardId, pieceId, images2D[pieceId - 1]));
                if (pieceId < 10)
                    await Task.Delay(300, cancellationToken).ConfigureAwait(false);
            }

            // 2. 第 10 片提交后延时 1000 ms，即可启动 Pitch，无需等待整板 2D 返回。
            await Task.Delay(1000, cancellationToken).ConfigureAwait(false);
            cancellationToken.ThrowIfCancellationRequested();

            // 3. 从原始整板按行取片，保留全宽；每片 Pitch 完成后立即异步提交 3D。
            await Task.Run(() => corrector.CorrectPieces(rawDepth, boardWidth, boardHeight, ranges, piece =>
            {
                cancellationToken.ThrowIfCancellationRequested();
                threeD.Add(bridge.ThreeD.DetectPieceAsync(boardId, piece.PieceId,
                    piece.Depth, piece.Width, piece.Height, piece.PitchCorrection));
                // 回调内不 Wait、不取 Result，后续片矫正可与已提交 3D 重叠。
            }, cancellationToken), cancellationToken).ConfigureAwait(false);

            // 4. 全部提交后统一收齐结果；服务端会等待对应片正在执行的 2D。
            // 2D 产品 NG 仍提交 3D，由服务端按配置测量或返回跳过结果。
            await Task.WhenAll(twoD.Concat(threeD)).ConfigureAwait(false);
            DetectResponse[] results2D = await Task.WhenAll(twoD).ConfigureAwait(false);
            DetectResponse[] results3D = await Task.WhenAll(threeD).ConfigureAwait(false);
            cancellationToken.ThrowIfCancellationRequested();
            foreach (DetectResponse result in results2D)
            {
                CheckRequest(result);
                if (result.Results2D == null) throw new InvalidOperationException("缺少 2D 返回结果。");
            }
            if (results3D.Length != 10) throw new InvalidOperationException("3D 结果未收齐。");
            foreach (DetectResponse result in results3D)
            {
                CheckRequest(result);
                if (result.ResultsPiece == null) throw new InvalidOperationException("缺少单片 3D 返回结果。");
            }
            return new HostBoardResult(boardId, results2D, results3D);
        }
        catch (Exception error)
        {
            primaryError = error;
            throw;
        }
        finally
        {
            // 取消表示停止后续提交；Bridge 已发出的任务仍要结束，再释放板缓存。
            try { await Task.WhenAll(twoD.Concat(threeD)).ConfigureAwait(false); }
            catch when (primaryError != null) { }
            try
            {
                DetectResponse released = await Task.Run(() => bridge.ReleaseBoard(boardId)).ConfigureAwait(false);
                CheckRequest(released);
            }
            catch when (primaryError != null) { } // 保留最初的检测/取消异常。
        }
    }

    private static void CheckRequest(BridgeBaseResponse response)
    {
        if (response == null || !response.Ok)
            throw new InvalidOperationException(response == null ? "接口未返回结果。" :
                response.Cmd + "：" + response.Error + " " + response.Message);
    }
}

public sealed class HostBoardResult
{
    public string BoardId { get; private set; }
    public DetectResponse[] TwoD { get; private set; }
    public DetectResponse[] ThreeD { get; private set; }
    public bool IsOk
    {
        get { return TwoD.Length == 10 && ThreeD.Length == 10 &&
            TwoD.All(r => r.Ok && r.Results2D != null && r.Results2D.IsOk) &&
            ThreeD.All(r => r.Ok && r.ResultsPiece != null && r.ResultsPiece.IsOk); }
    }

    public HostBoardResult(string boardId, DetectResponse[] twoD, DetectResponse[] threeD)
    {
        BoardId = boardId;
        TwoD = twoD;
        ThreeD = threeD;
    }
}
