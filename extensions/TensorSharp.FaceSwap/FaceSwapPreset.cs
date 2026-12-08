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

namespace TensorSharp.FaceSwap;

/// <summary>
/// An image-edit request with the face-swap preset applied: the JSON body the stock
/// <c>/api/image-edit</c> path runs, and the plug-in config file names it is made with (the
/// speed plug-in first when there is one, then the BFS adapter).
/// </summary>
public sealed record FaceSwapPlan(JsonElement Body, IReadOnlyList<string> LoraConfigs, bool SpeedLora);

/// <summary>
/// The BFS head-swap preset: a validated two-image edit, its fixed prompt and its plug-in set.
/// Pure request logic, so a host can prepare a face swap without a model; the edit itself is
/// the engine's own image-edit path.
/// </summary>
public static class FaceSwapPreset
{
    /// <summary>
    /// The BFS head-swap prompt, verbatim from the BFS-Best-Face-Swap workflow
    /// (https://huggingface.co/Alissonerdx/BFS-Best-Face-Swap). <c>&lt;image1&gt;</c> names the
    /// first reference (the target whose body, pose, lighting and environment are kept) and
    /// <c>&lt;image2&gt;</c> the second (the head reference whose identity, hair, eye color and
    /// nose structure are transferred); the pipeline tags references in upload order, so the
    /// order of the two images carries the meaning.
    /// </summary>
    public const string Prompt =
        "head_swap: start with <image1> as the base image, keeping its lighting, environment, and background. " +
        "remove the head from <image1> completely and replace it with the head from <image2>, strictly preserving " +
        "the hair, eye color, nose structure from <image2>. copy the direction of the eye, head rotation, " +
        "micro expressions from <image1>, high quality, sharp details, 4k";

    /// <summary>The BFS head-swap steps the workflow template starts at when no step-distillation
    /// plug-in is in the set.</summary>
    public const int DefaultSteps = 25;

    /// <summary>The step count of the speed plug-in's recipe, and Turbo's own.</summary>
    public const int DistilledSteps = 8;

    /// <summary>
    /// The step-distillation plug-in stacked ahead of the adapter by default: TensorSharp's own
    /// Pruna 8-step recipe (<c>config/lora/</c> of a source checkout). A recipe plug-in fixes
    /// the run at its own step count.
    /// </summary>
    public const string SpeedLoraConfig = "qwen-image-2.1-pruna-8step.json";

    /// <summary>
    /// <c>loraVersion</c> to the BFS adapter's plug-in config. The three ship with this extension
    /// (<see cref="FaceSwapLoraConfigs"/>); all are style plug-ins, so they carry no sampling
    /// recipe and stack with the speed plug-in.
    /// </summary>
    public static readonly IReadOnlyDictionary<string, string> LoraConfigs =
        new Dictionary<string, string>(StringComparer.Ordinal)
        {
            ["v1.1"] = "bfs-head-v1.1-qwen-2.1.json",
            ["v1.1-alternative"] = "bfs-head-v1.1-alternative-qwen-2.1.json",
            ["v1"] = "bfs-head-v1-qwen-2.1.json",
        };

    /// <summary>
    /// Validate the two-image contract, fill the preset defaults and choose the plug-in set.
    /// <paramref name="body"/> takes everything <c>/api/image-edit</c> takes (<c>imagePaths</c>,
    /// <c>prompt</c>, <c>steps</c>, <c>cfg</c>, <c>seed</c>, <c>width</c>/<c>height</c>,
    /// <c>targetArea</c>, <c>keepSourceSize</c>, ...) plus the preset's own
    /// <c>loraVersion</c> (<c>v1.1</c>, the default; <c>v1.1-alternative</c>; <c>v1</c>) and
    /// <c>speedLora</c> (default true). An absent prompt gets the fixed head-swap template; an
    /// absent steps count gets 8 with the speed plug-in and <see cref="DefaultSteps"/> without
    /// it. On <paramref name="turbo"/> (Qwen-Image-2.1-Turbo, which is step-distilled already
    /// and refuses a second schedule) the speed plug-in is dropped and the run is Turbo's own
    /// 8 steps.
    /// <para>The returned body is what the stock edit path runs: the preset's own fields are
    /// removed from it, everything else is passed on for the engine to read and validate.</para>
    /// </summary>
    /// <exception cref="WebUiRequestRejectedException">A 400 with the reason.</exception>
    public static FaceSwapPlan Prepare(JsonElement body, bool turbo)
    {
        if (body.ValueKind != JsonValueKind.Object)
            throw Reject(400, "Expected a JSON object.");

        var fields = new Dictionary<string, JsonElement>(StringComparer.Ordinal);
        foreach (JsonProperty property in body.EnumerateObject())
            fields[property.Name] = property.Value.Clone();

        // The two references carry their meaning by order: the target first (its body, pose,
        // lighting and environment are kept, and it drives the output geometry), the head
        // reference second.
        if (!fields.TryGetValue("imagePaths", out JsonElement imagePaths)
            || imagePaths.ValueKind != JsonValueKind.Array || imagePaths.GetArrayLength() != 2)
            throw Reject(400, "Face swap needs exactly two images in imagePaths: the target first, " +
                "then the head reference. Upload both through /api/upload, or send the " +
                "'target' and 'face' files to /api/face-swap directly.");
        if (fields.ContainsKey("maskPath"))
            throw Reject(400, "Face swap does not take a mask.");
        if (fields.TryGetValue("promptMode", out JsonElement promptMode) && promptMode.ValueKind == JsonValueKind.String
            && string.Equals(promptMode.GetString(), "auto", StringComparison.OrdinalIgnoreCase))
            throw Reject(400, "promptMode 'auto' is not available: the automatic prompt needs picture-aware " +
                "scoring inside TensorSharp, which the engine does not expose outside itself. " +
                "Send the prompt, or drop promptMode for the fixed head-swap template.");

        string version = "v1.1";
        if (fields.TryGetValue("loraVersion", out JsonElement versionElement))
        {
            if (versionElement.ValueKind != JsonValueKind.String)
                throw Reject(400, "loraVersion must be a string.");
            version = (versionElement.GetString() ?? "").Trim().ToLowerInvariant();
            if (version.Length == 0) version = "v1.1";
        }
        if (!LoraConfigs.TryGetValue(version, out string? adapterConfig))
            throw Reject(400, $"Unknown loraVersion '{version}'. Supported: " +
                string.Join(", ", LoraConfigs.Keys.Select(key => $"'{key}'")) + ".");

        bool speedRequested = true;
        if (fields.TryGetValue("speedLora", out JsonElement speedElement))
        {
            if (speedElement.ValueKind is not (JsonValueKind.True or JsonValueKind.False))
                throw Reject(400, "speedLora must be true or false.");
            speedRequested = speedElement.ValueKind == JsonValueKind.True;
        }
        bool speedLora = speedRequested && !turbo;

        // 0 is the engine's "auto", which is the recipe's own count: no contradiction.
        int requestedSteps = 0;
        bool hasSteps = fields.TryGetValue("steps", out JsonElement stepsElement)
            && stepsElement.ValueKind == JsonValueKind.Number && stepsElement.TryGetInt32(out requestedSteps);
        if (speedLora && hasSteps && requestedSteps > 0 && requestedSteps != DistilledSteps)
            throw Reject(400, "The Pruna 8-step speed plug-in samples its own 8-step schedule; " +
                "pass steps: 8, drop steps, or set speedLora: false for the checkpoint's own schedule.");
        if (turbo && hasSteps && requestedSteps > 0 && requestedSteps != DistilledSteps)
            throw Reject(400, "Qwen-Image-2.1-Turbo samples its own 8-step schedule; pass steps: 8 or drop steps.");

        if (!fields.TryGetValue("prompt", out JsonElement prompt) || prompt.ValueKind != JsonValueKind.String
            || string.IsNullOrWhiteSpace(prompt.GetString()))
            fields["prompt"] = JsonSerializer.SerializeToElement(Prompt);
        if (!fields.ContainsKey("steps"))
            fields["steps"] = JsonSerializer.SerializeToElement(speedLora || turbo ? DistilledSteps : DefaultSteps);

        // The preset's own fields said what they had to; the edit request is everything else.
        fields.Remove("loraVersion");
        fields.Remove("speedLora");
        fields.Remove("promptMode");

        var configs = new List<string>(2);
        if (speedLora) configs.Add(SpeedLoraConfig);
        configs.Add(adapterConfig);
        return new FaceSwapPlan(JsonSerializer.SerializeToElement(fields), configs, speedLora);
    }

    private static WebUiRequestRejectedException Reject(int statusCode, string error) =>
        new(statusCode, new { error });
}
