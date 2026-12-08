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

namespace TensorSharp.FaceSwap.Tests;

public sealed class FaceSwapFormReaderTests
{
    private const long Limit = 1024;

    private static IFormFile Part(string name, string fileName, int bytes = 16)
    {
        byte[] content = new byte[bytes];
        return new FormFile(new MemoryStream(content), 0, content.Length, name, fileName);
    }

    private static IFormCollection Form(IFormFile[] files, Dictionary<string, StringValues>? fields = null)
    {
        var parts = new FormFileCollection();
        foreach (IFormFile file in files) parts.Add(file);
        return new FormCollection(
            new Dictionary<string, StringValues>(fields ?? new Dictionary<string, StringValues>(), StringComparer.OrdinalIgnoreCase),
            parts);
    }

    private static WebUiRequestRejectedException Rejected(IFormCollection form, long limit = Limit) =>
        Assert.Throws<WebUiRequestRejectedException>(() => FaceSwapFormReader.Read(form, limit));

    private static string Error(WebUiRequestRejectedException rejected) => FaceSwapPresetTests.Error(rejected);

    private static FaceSwapForm Read(IFormCollection form) => FaceSwapFormReader.Read(form, Limit);

    [Fact]
    public void TheTargetAndFaceAreReadInTheirsRoles()
    {
        FaceSwapForm form = Read(Form(new[]
        {
            Part("face", "head.png"), Part("target", "body.png"),
        }));

        Assert.Equal("body.png", form.Target.FileName);
        Assert.Equal("head.png", form.Face.FileName);
    }

    [Fact]
    public void TheLegacyArraySyntaxNamesThePicturesToo()
    {
        FaceSwapForm form = Read(Form(new[]
        {
            Part("target[]", "body.png"), Part("face[]", "head.png"),
        }));

        Assert.Equal("body.png", form.Target.FileName);
        Assert.Equal("head.png", form.Face.FileName);
    }

    [Fact]
    public void TwoImagePartsInOrderAreTakenWhenNeitherIsNamed()
    {
        FaceSwapForm form = Read(Form(new[] { Part("image", "body.png"), Part("image[]", "head.png") }));

        Assert.Equal("body.png", form.Target.FileName);
        Assert.Equal("head.png", form.Face.FileName);
    }

    [Fact]
    public void TheFieldsAreReadAsTheJsonTheEditPathTakes()
    {
        var fields = new Dictionary<string, StringValues>
        {
            ["prompt"] = "a swap",
            ["loraVersion"] = "v1",
            ["steps"] = "12",
            ["seed"] = "42",
            ["cfg"] = "1.5",
            ["keepSourceSize"] = "true",
            ["speedLora"] = "false",
        };
        FaceSwapForm form = Read(
            Form(new[] { Part("target", "body.png"), Part("face", "head.png") }, fields));

        Assert.Equal("a swap", form.Fields["prompt"].GetString());
        Assert.Equal("v1", form.Fields["loraVersion"].GetString());
        Assert.Equal(12, form.Fields["steps"].GetInt32());
        Assert.Equal(42, form.Fields["seed"].GetInt64());
        Assert.Equal(1.5, form.Fields["cfg"].GetDouble());
        Assert.True(form.Fields["keepSourceSize"].GetBoolean());
        Assert.False(form.Fields["speedLora"].GetBoolean());
    }

    [Fact]
    public void TheBodyCarriesTheFieldsAndTheTwoStoredNames()
    {
        FaceSwapForm form = Read(
            Form(new[] { Part("target", "body.png"), Part("face", "head.png") },
                new Dictionary<string, StringValues> { ["seed"] = "7" }));

        JsonElement body = FaceSwapFormReader.ToBody(form, new[] { "stored-1.png", "stored-2.png" });

        Assert.Equal(7, body.GetProperty("seed").GetInt64());
        Assert.Equal(
            new[] { "stored-1.png", "stored-2.png" },
            body.GetProperty("imagePaths").EnumerateArray().Select(entry => entry.GetString()));
    }

    [Theory]
    [InlineData("target")]
    [InlineData("face")]
    public void BothPicturesAreRequired(string present)
    {
        WebUiRequestRejectedException rejected = Rejected(Form(new[] { Part(present, "a.png") }));

        Assert.Equal(400, rejected.StatusCode);
        Assert.Contains("'target' (the base image) and 'face' (the head reference)", Error(rejected));
    }

    [Fact]
    public void AnEmptyPictureIsRefused()
    {
        WebUiRequestRejectedException rejected = Rejected(Form(new[]
        {
            Part("target", "body.png", bytes: 0), Part("face", "head.png"),
        }));

        Assert.Equal(400, rejected.StatusCode);
        Assert.Contains("empty", Error(rejected));
    }

    [Fact]
    public void APictureOverTheUploadLimitIsTooLarge()
    {
        WebUiRequestRejectedException rejected = Rejected(Form(new[]
        {
            Part("target", "body.png", bytes: 2048), Part("face", "head.png"),
        }));

        Assert.Equal(413, rejected.StatusCode);
        Assert.Contains("upload size limit", Error(rejected));
    }

    [Theory]
    [InlineData("steps")]
    [InlineData("cfg")]
    [InlineData("seed")]
    public void AFieldThatIsNotTheJsonItShouldBeIsRefused(string field)
    {
        var fields = new Dictionary<string, StringValues> { [field] = "twelve" };
        WebUiRequestRejectedException rejected = Rejected(
            Form(new[] { Part("target", "a.png"), Part("face", "b.png") }, fields));

        Assert.Equal(400, rejected.StatusCode);
        Assert.Contains($"Invalid {field}", Error(rejected));
    }

    [Fact]
    public void AFieldWithSeveralValuesIsRefused()
    {
        var fields = new Dictionary<string, StringValues> { ["prompt"] = new StringValues(new[] { "one", "two" }) };
        WebUiRequestRejectedException rejected = Rejected(
            Form(new[] { Part("target", "a.png"), Part("face", "b.png") }, fields));

        Assert.Equal(400, rejected.StatusCode);
        Assert.Contains("prompt must have one value", Error(rejected));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AMaskIsRefused(bool asFile)
    {
        IFormFile[] files = asFile
            ? new[] { Part("target", "a.png"), Part("face", "b.png"), Part("mask", "m.png") }
            : new[] { Part("target", "a.png"), Part("face", "b.png") };
        Dictionary<string, StringValues>? fields = asFile
            ? null
            : new Dictionary<string, StringValues> { ["maskPath"] = "m.png" };

        WebUiRequestRejectedException rejected = Rejected(Form(files, fields));

        Assert.Equal(400, rejected.StatusCode);
        Assert.Contains("mask", Error(rejected));
    }
}
