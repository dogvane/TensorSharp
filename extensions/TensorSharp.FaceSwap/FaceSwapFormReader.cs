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
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.Primitives;
using TensorSharp.Chat;

namespace TensorSharp.FaceSwap;

/// <summary>The two pictures of a multipart face swap, and the request's other fields.</summary>
public sealed record FaceSwapForm(IFormFile Target, IFormFile Face, IReadOnlyDictionary<string, JsonElement> Fields);

/// <summary>
/// The multipart form of <c>POST /api/face-swap</c>: the <c>target</c> and <c>face</c> files,
/// and the fields of the JSON route, each parsed as its JSON value exactly as
/// <c>/api/image-edit</c> reads them. Pure form logic; storing the files is the endpoint's.
/// </summary>
public static class FaceSwapFormReader
{
    // The edit request's fields a form forwards. Masks are not among them: a face swap takes none.
    private static readonly string[] TextFields = { "prompt", "negativePrompt", "loraVersion" };
    private static readonly string[] JsonFields =
    {
        "steps", "cfg", "seed", "targetArea", "width", "height", "keepSourceSize",
        "referenceFloor", "reuseReferenceKv", "reuseTextEncoderKv", "speedLora",
    };

    /// <summary>
    /// Read the form. <c>target</c> (image 1: the base whose lighting, environment and
    /// composition are kept) and <c>face</c> (image 2: the head reference whose identity is
    /// transferred) name the pictures; <c>target[]</c> / <c>face[]</c> keep the legacy browsers'
    /// array syntax working, and two <c>image</c> parts in order are taken when neither is named.
    /// </summary>
    /// <exception cref="WebUiRequestRejectedException">400 for a missing picture, a field with
    /// several values or a value that is not the JSON it should be, 413 for a picture over
    /// <paramref name="maxFileBytes"/>.</exception>
    public static FaceSwapForm Read(IFormCollection form, long maxFileBytes)
    {
        ArgumentNullException.ThrowIfNull(form);
        IFormFile? target = Select(form, "target");
        IFormFile? face = Select(form, "face");
        if (target == null && face == null)
        {
            IFormFile[] images = form.Files.Where(file => file.Name is "image" or "image[]").ToArray();
            if (images.Length >= 2)
            {
                target = images[0];
                face = images[1];
            }
        }
        if (target == null || face == null || ReferenceEquals(target, face))
            throw Reject(400, "Face swap needs two image files: 'target' (the base image) and 'face' (the head reference).");
        foreach (IFormFile file in new[] { target, face })
            if (file.Length == 0 || file.Length > maxFileBytes)
                throw Reject(file.Length == 0 ? 400 : 413, "The target or face image is empty or exceeds the upload size limit.");

        var fields = new Dictionary<string, JsonElement>(StringComparer.Ordinal);
        foreach (string name in TextFields)
            if (form.TryGetValue(name, out StringValues text))
            {
                if (text.Count != 1) throw Reject(400, $"{name} must have one value.");
                fields[name] = JsonSerializer.SerializeToElement(text[0]);
            }
        foreach (string name in JsonFields)
            if (form.TryGetValue(name, out StringValues json))
            {
                if (json.Count != 1) throw Reject(400, $"{name} must have one value.");
                try
                {
                    using var value = JsonDocument.Parse(json[0] ?? "");
                    fields[name] = value.RootElement.Clone();
                }
                catch (JsonException)
                {
                    throw Reject(400, $"Invalid {name}. Use JSON numbers or true/false for boolean fields.");
                }
            }
        if (form.Files.GetFiles("mask").Count > 0 || form.ContainsKey("mask") || form.ContainsKey("maskPath"))
            throw Reject(400, "Face swap does not take a mask.");
        return new FaceSwapForm(target, face, fields);
    }

    /// <summary>The JSON body the stock edit path runs for a stored form: its fields and the two stored picture names.</summary>
    public static JsonElement ToBody(FaceSwapForm form, IReadOnlyList<string> imagePaths)
    {
        var body = new Dictionary<string, JsonElement>(form.Fields, StringComparer.Ordinal)
        {
            ["imagePaths"] = JsonSerializer.SerializeToElement(imagePaths),
        };
        return JsonSerializer.SerializeToElement(body);
    }

    private static IFormFile? Select(IFormCollection form, string role)
    {
        IReadOnlyList<IFormFile> direct = form.Files.GetFiles(role);
        if (direct.Count > 0) return direct[0];
        IReadOnlyList<IFormFile> legacy = form.Files.GetFiles(role + "[]");
        return legacy.Count > 0 ? legacy[0] : null;
    }

    private static WebUiRequestRejectedException Reject(int statusCode, string error) =>
        new(statusCode, new { error });
}
