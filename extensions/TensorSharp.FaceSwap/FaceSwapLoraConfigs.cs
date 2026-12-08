// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.
using TensorSharp.Chat;
using TensorSharp.Runtime;

namespace TensorSharp.FaceSwap;

/// <summary>
/// Where the face-swap plug-in configs are. The engine takes a plug-in config from any path
/// (<c>--lora</c>, and <see cref="LoraCliFlags.Resolve"/> for a programmatic request); this
/// class only says which file.
/// <list type="bullet">
///   <item><c>TENSORSHARP_FACESWAP_CONFIG_DIR</c> when it is set: that directory, outright.</item>
///   <item>else a source checkout: the directory tree of the running binary and of the current
///   directory is walked upward for a <c>config/lora</c> folder, which is where the engine
///   keeps the speed plug-in's config.</item>
///   <item>else the manifests this extension ships, in <c>face-swap/lora</c> beside its
///   assembly.</item>
/// </list>
/// A path is resolved once per file and process-wide.
/// </summary>
public static class FaceSwapLoraConfigs
{
    /// <summary>A directory that holds the face-swap plug-in configs: for a server that does not run from a source checkout.</summary>
    public const string DirectoryVariable = "TENSORSHARP_FACESWAP_CONFIG_DIR";

    /// <summary>The folder, beside the extension's assembly, that its build puts the BFS manifests in.</summary>
    public const string ShippedFolder = "face-swap";

    private static readonly Dictionary<string, string> Resolved = new(StringComparer.Ordinal);

    /// <summary>The absolute path of the plug-in config <paramref name="fileName"/>, or null when no rule finds it.</summary>
    public static string? Find(string fileName)
    {
        lock (Resolved)
        {
            if (!Resolved.TryGetValue(fileName, out string? path))
            {
                path = Find(fileName, Environment.GetEnvironmentVariable(DirectoryVariable),
                    new[] { AppContext.BaseDirectory, Directory.GetCurrentDirectory() },
                    Path.Combine(AppContext.BaseDirectory, ShippedFolder, "lora"));
                if (path != null) Resolved[fileName] = path;
            }
            return path;
        }
    }

    /// <summary>The config's path, or a 500 naming where it was looked for.</summary>
    /// <exception cref="WebUiRequestRejectedException">No rule finds the file.</exception>
    public static string PathOf(string fileName) =>
        Find(fileName) ?? throw new WebUiRequestRejectedException(500, new
        {
            error = $"The face-swap plug-in config '{fileName}' was not found. {DirectoryVariable} names the directory " +
                "that holds it; without it a source checkout's config/lora is used, and the BFS adapters ship " +
                $"beside the TensorSharp.FaceSwap assembly ({ShippedFolder}/lora). '{FaceSwapPreset.SpeedLoraConfig}' is " +
                "TensorSharp's own; speedLora: false runs without it.",
        });

    /// <summary>The lookup over explicit roots, in the order the class documents.</summary>
    internal static string? Find(string fileName, string? overrideDirectory, IEnumerable<string> walkRoots, string shippedDirectory)
    {
        // An operator who set the variable means that directory, not a checkout that happens to be around.
        if (!string.IsNullOrWhiteSpace(overrideDirectory))
        {
            string candidate = Path.Combine(overrideDirectory, fileName);
            return File.Exists(candidate) ? Path.GetFullPath(candidate) : null;
        }
        foreach (string root in walkRoots)
        {
            if (string.IsNullOrWhiteSpace(root)) continue;
            string? directory = Path.GetFullPath(root);
            for (int depth = 0; directory != null && depth < 8; depth++, directory = Path.GetDirectoryName(directory))
            {
                string candidate = Path.Combine(directory, "config", "lora", fileName);
                if (File.Exists(candidate)) return Path.GetFullPath(candidate);
            }
        }
        string shipped = Path.Combine(shippedDirectory, fileName);
        return File.Exists(shipped) ? Path.GetFullPath(shipped) : null;
    }
}

/// <summary>A plug-in config the face-swap preset named could not be turned into weights.</summary>
public sealed class FaceSwapPluginException : Exception
{
    public FaceSwapPluginException(Exception inner) : base(inner.Message, inner) { }
}

internal static class FaceSwapLoras
{
    /// <summary>
    /// The plan's plug-in configs as the specs the edit path takes: absolute paths, with the
    /// weights a config names downloaded and hash-checked when missing, exactly as
    /// <c>--lora</c> does at startup.
    /// </summary>
    /// <exception cref="FaceSwapPluginException">A config is malformed or its weights could not be had.</exception>
    public static IReadOnlyList<LoraSpec> Resolve(FaceSwapPlan plan)
    {
        try
        {
            return LoraCliFlags.Resolve(plan.LoraConfigs.Select(config => new LoraSpec(FaceSwapLoraConfigs.PathOf(config))));
        }
        // The engine's config resolver reports a malformed manifest as ArgumentException and a
        // weights file it could not have as FileNotFoundException or IOException.
        catch (Exception ex) when (ex is ArgumentException or IOException or NotSupportedException or InvalidOperationException)
        {
            throw new FaceSwapPluginException(ex);
        }
    }

    /// <summary>The refusal a request gets for it: a missing or undownloadable plug-in is the operator's to fix.</summary>
    public static WebUiRequestRejectedException Rejection(FaceSwapPluginException ex) =>
        new(500, new { error = "The face-swap plug-ins could not be loaded: " + ex.Message });
}
