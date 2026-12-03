using System.Runtime.CompilerServices;
using HarmonyLib;
using Sts2Headless;

internal static class StartupHook
{
    public static void Initialize()
    {
        // Match the archived CLI's stdout boundary before resolving any game types.
        Console.SetOut(Console.Error);
        GameAssemblies.Register();
        Install();
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void Install()
    {
        var h = new Harmony("sts2.fool-card-eval.user-dir");
        h.Patch(AccessTools.Method(typeof(VirtualFs), nameof(VirtualFs.Map)),
                prefix: new HarmonyMethod(AccessTools.Method(typeof(StartupHook), nameof(MapUserPath))));
        if (Environment.GetEnvironmentVariable("FOOL_EVAL_CAPTURE") == "1")
            NativeTelemetry.Install();
    }

    private static bool MapUserPath(string path, ref string __result)
    {
        const string prefix = "user://";
        if (!path.StartsWith(prefix, StringComparison.Ordinal)) return true;
        var user = Environment.GetEnvironmentVariable("FOOL_EVAL_ENGINE_USER")
            ?? throw new InvalidOperationException("Missing batch engine user directory");
        __result = Path.Combine(user, path[prefix.Length..]);
        return false;
    }
}
