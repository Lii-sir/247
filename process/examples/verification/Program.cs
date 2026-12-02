using System;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using Bridge;
using SmartRay.PitchCorrection;

internal static class Program
{
    private static void Require(bool value, string message)
    {
        if (!value) throw new Exception(message);
    }

    private static int Main(string[] args)
    {
        try { Run(args[0], args[1]).GetAwaiter().GetResult(); return 0; }
        catch (Exception error) { Console.Error.WriteLine(error); return 1; }
    }

    private static async Task Run(string root, string fakeServer)
    {
        string manifest = Path.Combine(root, "config/products/normal/config.json");
        DepthPieceRange[] ranges;
        PitchCorrector corrector = HostWorkflowExample.LoadPitch(manifest, out ranges);
        Require(ranges.Length == 10 && ranges[0].StartRow == 305 && ranges[9].EndRow == 9165,
            "分片范围必须从当前配置读取");
        string image = Path.Combine(root, "demodatasets/20261120/1_1.png");
        string[] paths = Enumerable.Repeat(image, 10).ToArray();
        ushort[] raw = Enumerable.Repeat((ushort)33000, 2 * 9400).ToArray();
        using (var bridge = new PythonBridge(Path.Combine(root, ".venv/Scripts/python.exe"), fakeServer))
        {
            bridge.Init();
            bridge.InitAlgorithm("board", manifest);
            HostBoardResult result = await HostWorkflowExample.InspectBoardAsync(
                bridge, corrector, ranges, "normal", paths, raw, 2, 9400);
            Require(result.IsOk && result.ThreeD.Length == 10, "正常板应返回全部结果");
            Require(result.ThreeD.Select(r => r.ResultsPiece.PieceId).SequenceEqual(Enumerable.Range(1, 10)),
                "异步返回不能打乱片号对应关系");
            result = await HostWorkflowExample.InspectBoardAsync(
                bridge, corrector, ranges, "ng", paths, raw, 2, 9400);
            Require(!result.IsOk && result.ThreeD.Length == 10, "产品 NG 仍应提交并收齐 3D");
            foreach (string board in new[] { "fail2d", "fail3d" })
            {
                bool failed = false;
                try { await HostWorkflowExample.InspectBoardAsync(bridge, corrector, ranges, board, paths, raw, 2, 9400); }
                catch (InvalidOperationException) { failed = true; }
                Require(failed, "请求失败应抛出异常：" + board);
            }
            using (var cancel = new CancellationTokenSource(800))
            {
                bool canceled = false;
                try { await HostWorkflowExample.InspectBoardAsync(bridge, corrector, ranges, "cancel", paths, raw, 2, 9400, cancel.Token); }
                catch (OperationCanceledException) { canceled = true; }
                Require(canceled, "取消应停止后续提交并返回取消异常");
            }
        }
        Console.WriteLine("PASS: configuration, normal/NG, 2D failure, 3D failure, cancellation");
    }
}
