// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.
using System.Text.Json;
using TensorSharp.Chat;
using TensorSharp.Runtime;

namespace TensorSharp.FaceSwap.Tests;

public sealed class FaceSwapLoraConfigsTests : IDisposable
{
    private readonly string _temp = Path.Combine(Path.GetTempPath(), "tensorsharp-faceswap-" + Guid.NewGuid().ToString("N"));

    public FaceSwapLoraConfigsTests() => Directory.CreateDirectory(_temp);

    public void Dispose()
    {
        try { Directory.Delete(_temp, recursive: true); }
        catch (IOException) { }
    }

    private string Place(string relative)
    {
        string path = Path.Combine(_temp, relative);
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        File.WriteAllText(path, "{}");
        return Path.GetFullPath(path);
    }

    [Fact]
    public void TheOverrideDirectoryWinsOutright()
    {
        string overridden = Place("override/plug-in.json");
        Place("checkout/config/lora/plug-in.json");

        string? found = FaceSwapLoraConfigs.Find("plug-in.json",
            Path.GetDirectoryName(overridden),
            new[] { Path.Combine(_temp, "checkout") },
            Path.Combine(_temp, "shipped"));

        Assert.Equal(overridden, found);
    }

    [Fact]
    public void ASetOverrideDirectoryThatLacksTheFileFindsNothingElse()
    {
        Place("checkout/config/lora/plug-in.json");

        string? found = FaceSwapLoraConfigs.Find("plug-in.json",
            Path.Combine(_temp, "override-empty"),
            new[] { Path.Combine(_temp, "checkout") },
            Path.Combine(_temp, "shipped"));

        Assert.Null(found);
    }

    [Fact]
    public void ASourceCheckoutIsFoundByWalkingUpToItsConfigLoraFolder()
    {
        string inCheckout = Place("TensorSharp/config/lora/plug-in.json");

        string? found = FaceSwapLoraConfigs.Find("plug-in.json", null,
            new[] { Path.Combine(_temp, "TensorSharp/TensorSharp.Server.Host/bin") },
            Path.Combine(_temp, "shipped"));

        Assert.Equal(inCheckout, found);
    }

    [Fact]
    public void TheShippedManifestsAreTheLastResort()
    {
        string shipped = Place("shipped/plug-in.json");

        string? found = FaceSwapLoraConfigs.Find("plug-in.json", null,
            new[] { Path.Combine(_temp, "no-checkout") },
            Path.GetDirectoryName(shipped)!);

        Assert.Equal(shipped, found);
    }

    [Fact]
    public void NowhereIsNull()
    {
        string? found = FaceSwapLoraConfigs.Find("plug-in.json", null,
            new[] { _temp, "", Path.Combine(_temp, "missing") },
            Path.Combine(_temp, "shipped"));

        Assert.Null(found);
    }

    [Fact]
    public void AConfigThatIsNowhereIsA500NamingIt()
    {
        WebUiRequestRejectedException rejected =
            Assert.Throws<WebUiRequestRejectedException>(() => FaceSwapLoraConfigs.PathOf("no-such-face-swap-plug-in.json"));

        Assert.Equal(500, rejected.StatusCode);
        string error = FaceSwapPresetTests.Error(rejected);
        Assert.Contains("no-such-face-swap-plug-in.json", error);
        Assert.Contains(FaceSwapLoraConfigs.DirectoryVariable, error);
    }

    [Fact]
    public void EveryAdapterVersionShipsWithTheExtension_AndTheEngineTakesTheManifest()
    {
        Assert.NotEmpty(FaceSwapPreset.LoraConfigs);

        foreach ((string version, string fileName) in FaceSwapPreset.LoraConfigs)
        {
            string path = FaceSwapLoraConfigs.PathOf(fileName);
            Assert.True(path.EndsWith(Path.Combine("face-swap", "lora", fileName), StringComparison.OrdinalIgnoreCase),
                $"{version}: {path}");

            // What the engine reads of a plug-in before anything is downloaded.
            Assert.Equal(LoraCliFlags.QwenImagePluginType, LoraCliFlags.DeclaredPluginType(new LoraSpec(path)));

            using JsonDocument manifest = JsonDocument.Parse(File.ReadAllText(path),
                new JsonDocumentOptions { CommentHandling = JsonCommentHandling.Skip });
            JsonElement root = manifest.RootElement;
            Assert.Equal("qwen-image-2.1-lora", root.GetProperty("type").GetString());
            Assert.Equal(1.0, root.GetProperty("scale").GetDouble());
            JsonElement weights = root.GetProperty("weights");
            string url = Assert.Single(weights.GetProperty("urls").EnumerateArray()).GetString()!;
            // A weight pinned to a revision of the BFS repository; the next line ties it to the file the manifest names.
            Assert.Matches(@"^https://huggingface\.co/Alissonerdx/BFS-Best-Face-Swap/resolve/[0-9a-f]{40}/[\w.]+\.safetensors$", url);
            Assert.Matches("^[0-9a-f]{64}$", weights.GetProperty("sha256").GetString());
            Assert.EndsWith(Path.GetFileName(new Uri(url).AbsolutePath), weights.GetProperty("path").GetString());
        }
    }

    [Fact]
    public void TheSpeedPlugInIsTheEngineOwnConfig_NotOneThisExtensionShips()
    {
        string? path = FaceSwapLoraConfigs.Find(FaceSwapPreset.SpeedLoraConfig);

        Assert.NotNull(path);
        Assert.Equal(Path.Combine("config", "lora", FaceSwapPreset.SpeedLoraConfig), Path.GetRelativePath(FindCheckout(), path));
        Assert.Equal(LoraCliFlags.QwenImagePluginType, LoraCliFlags.DeclaredPluginType(new LoraSpec(path)));
        Assert.False(File.Exists(Path.Combine(AppContext.BaseDirectory, FaceSwapLoraConfigs.ShippedFolder, "lora", FaceSwapPreset.SpeedLoraConfig)));
    }

    [Fact]
    public void TheEngineOwnConfigFolderHoldsNoFaceSwapManifest()
    {
        // The face-swap manifests are the extension's: one dropped into the engine's config/lora
        // would have to be offered by TensorAgent's catalog or its tests fail.
        string[] engineConfigs = Directory.GetFiles(Path.Combine(FindCheckout(), "config", "lora"), "bfs-head-*.json");

        Assert.Empty(engineConfigs);
    }

    private static string FindCheckout()
    {
        for (DirectoryInfo? directory = new(AppContext.BaseDirectory); directory != null; directory = directory.Parent)
            if (File.Exists(Path.Combine(directory.FullName, "TensorSharp.slnx")))
                return directory.FullName;
        throw new InvalidOperationException($"No TensorSharp checkout above {AppContext.BaseDirectory}; these tests run from one.");
    }
}
