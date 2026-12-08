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

namespace TensorSharp.FaceSwap.Tests;

public sealed class FaceSwapPresetTests
{
    private const string TwoImages = """{"imagePaths":["target.png","head.png"]}""";

    private static JsonElement Json(string text)
    {
        using var document = JsonDocument.Parse(text);
        return document.RootElement.Clone();
    }

    private static FaceSwapPlan Prepare(string text, bool turbo = false) => FaceSwapPreset.Prepare(Json(text), turbo);

    private static WebUiRequestRejectedException Rejected(string text, bool turbo = false) =>
        Assert.Throws<WebUiRequestRejectedException>(() => Prepare(text, turbo));

    internal static string Error(WebUiRequestRejectedException rejected) =>
        Assert.IsType<string>(rejected.Payload.GetType().GetProperty("error")!.GetValue(rejected.Payload));

    [Fact]
    public void ByDefault_TheHeadSwapPromptRunsOnTheSpeedPlugInsSchedule()
    {
        FaceSwapPlan plan = Prepare(TwoImages);

        Assert.Equal(FaceSwapPreset.Prompt, plan.Body.GetProperty("prompt").GetString());
        Assert.Equal(FaceSwapPreset.DistilledSteps, plan.Body.GetProperty("steps").GetInt32());
        Assert.True(plan.SpeedLora);
        Assert.Equal(
            new[] { FaceSwapPreset.SpeedLoraConfig, "bfs-head-v1.1-qwen-2.1.json" },
            plan.LoraConfigs);
    }

    [Fact]
    public void WithoutTheSpeedPlugIn_TheTemplateStepCountIsUsed()
    {
        FaceSwapPlan plan = Prepare("""{"imagePaths":["a","b"],"speedLora":false}""");

        Assert.False(plan.SpeedLora);
        Assert.Equal(FaceSwapPreset.DefaultSteps, plan.Body.GetProperty("steps").GetInt32());
        Assert.Equal(new[] { "bfs-head-v1.1-qwen-2.1.json" }, plan.LoraConfigs);
    }

    [Fact]
    public void OnTurbo_TheSpeedPlugInIsDroppedForTurboOwnEightSteps()
    {
        FaceSwapPlan plan = Prepare(TwoImages, turbo: true);

        Assert.False(plan.SpeedLora);
        Assert.Equal(FaceSwapPreset.DistilledSteps, plan.Body.GetProperty("steps").GetInt32());
        Assert.Equal(new[] { "bfs-head-v1.1-qwen-2.1.json" }, plan.LoraConfigs);
    }

    [Theory]
    [InlineData("v1.1", "bfs-head-v1.1-qwen-2.1.json")]
    [InlineData(" V1 ", "bfs-head-v1-qwen-2.1.json")]
    [InlineData("V1.1-Alternative", "bfs-head-v1.1-alternative-qwen-2.1.json")]
    [InlineData("", "bfs-head-v1.1-qwen-2.1.json")]
    public void TheAdapterVersionSelectsThePlugIn(string version, string config)
    {
        FaceSwapPlan plan = Prepare($$"""{"imagePaths":["a","b"],"speedLora":false,"loraVersion":"{{version}}"}""");

        Assert.Equal(new[] { config }, plan.LoraConfigs);
    }

    [Fact]
    public void AnExplicitPromptAndTheEditFieldsArePassedOn()
    {
        FaceSwapPlan plan = Prepare(
            """{"imagePaths":["a","b"],"prompt":"my swap","cfg":1.5,"seed":42,"keepSourceSize":true,"targetArea":1048576}""");

        Assert.Equal("my swap", plan.Body.GetProperty("prompt").GetString());
        Assert.Equal(1.5, plan.Body.GetProperty("cfg").GetDouble());
        Assert.Equal(42, plan.Body.GetProperty("seed").GetInt64());
        Assert.True(plan.Body.GetProperty("keepSourceSize").GetBoolean());
        Assert.Equal(1048576, plan.Body.GetProperty("targetArea").GetInt64());
    }

    [Fact]
    public void ThePresetOwnFieldsAreNotPassedToTheEditPath()
    {
        FaceSwapPlan plan = Prepare("""{"imagePaths":["a","b"],"loraVersion":"v1","speedLora":true,"promptMode":"fixed"}""");

        Assert.False(plan.Body.TryGetProperty("loraVersion", out _));
        Assert.False(plan.Body.TryGetProperty("speedLora", out _));
        Assert.False(plan.Body.TryGetProperty("promptMode", out _));
    }

    [Fact]
    public void StepsThatContradictTheSpeedScheduleAreRefused()
    {
        WebUiRequestRejectedException rejected = Rejected("""{"imagePaths":["a","b"],"steps":25}""");

        Assert.Equal(400, rejected.StatusCode);
        Assert.Contains("8-step schedule", Error(rejected));
    }

    [Fact]
    public void StepsThatContradictTurboAreRefused()
    {
        WebUiRequestRejectedException rejected = Rejected("""{"imagePaths":["a","b"],"steps":25}""", turbo: true);

        Assert.Equal(400, rejected.StatusCode);
        Assert.Contains("Turbo", Error(rejected));
    }

    [Fact]
    public void AnAutomaticStepCountContradictsNothing()
    {
        FaceSwapPlan plan = Prepare("""{"imagePaths":["a","b"],"steps":0}""");

        Assert.Equal(0, plan.Body.GetProperty("steps").GetInt32());
    }

    [Theory]
    [InlineData("""{"imagePaths":["a"]}""")]
    [InlineData("""{"imagePaths":["a","b","c"]}""")]
    [InlineData("""{"imagePath":"a"}""")]
    [InlineData("""{"prompt":"head_swap"}""")]
    public void TwoImagesAreRequired(string body)
    {
        WebUiRequestRejectedException rejected = Rejected(body);

        Assert.Equal(400, rejected.StatusCode);
        Assert.Contains("exactly two images", Error(rejected));
    }

    [Theory]
    [InlineData("[]")]
    [InlineData("""["a","b"]""")]
    public void ABodyThatIsNotAJsonObjectIsRefusedBeforeAnythingIsReadOfIt(string body)
    {
        WebUiRequestRejectedException rejected = Rejected(body);

        Assert.Equal(400, rejected.StatusCode);
        Assert.Contains("JSON object", Error(rejected));
    }

    [Fact]
    public void AMaskIsRefused()
    {
        WebUiRequestRejectedException rejected = Rejected("""{"imagePaths":["a","b"],"maskPath":"m.png"}""");

        Assert.Equal(400, rejected.StatusCode);
        Assert.Contains("mask", Error(rejected));
    }

    [Fact]
    public void AnUnknownAdapterVersionIsRefusedWithTheSupportedOnes()
    {
        WebUiRequestRejectedException rejected = Rejected("""{"imagePaths":["a","b"],"loraVersion":"v2"}""");

        Assert.Equal(400, rejected.StatusCode);
        string error = Error(rejected);
        Assert.Contains("v2", error);
        foreach (string version in FaceSwapPreset.LoraConfigs.Keys)
            Assert.Contains($"'{version}'", error);
    }

    [Theory]
    [InlineData("""{"imagePaths":["a","b"],"loraVersion":2}""")]
    [InlineData("""{"imagePaths":["a","b"],"speedLora":"no"}""")]
    public void FieldsOfTheWrongKindAreRefused(string body) => Assert.Equal(400, Rejected(body).StatusCode);

    [Fact]
    public void TheAutomaticPromptIsRefusedWithTheReason()
    {
        WebUiRequestRejectedException rejected = Rejected("""{"imagePaths":["a","b"],"promptMode":"AUTO"}""");

        Assert.Equal(400, rejected.StatusCode);
        Assert.Contains("not available", Error(rejected));
    }

    [Fact]
    public void TheBodyIsIndependentOfTheDocumentItWasReadFrom()
    {
        FaceSwapPlan plan;
        using (var document = JsonDocument.Parse(TwoImages))
            plan = FaceSwapPreset.Prepare(document.RootElement, turbo: false);

        Assert.Equal(FaceSwapPreset.Prompt, plan.Body.GetProperty("prompt").GetString());
    }
}
