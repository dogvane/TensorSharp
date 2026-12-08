// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.
using System.Net;
using System.Net.Http.Json;
using System.Text.Json;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;
using TensorSharp.Server;
using TensorSharp.Chat;

namespace TensorSharp.FaceSwap.Tests;

/// <summary>
/// The hosting startup on an in-process host shaped like TensorSharp.Server.Host: a stock
/// route, and the Web UI's fallback, which answers every path no route matched. No model is
/// loaded, so what is checked is the attachment: the routes exist, they are the host's own, and
/// everything else answers as it did. (The real host is covered by
/// <see cref="FaceSwapHostAttachmentTests"/>.)
/// </summary>
public sealed class FaceSwapAttachmentTests
{
    private const string NotAnImageModelError = "The loaded model is not a Qwen-Image-2.1 model.";

    private static JsonContent TwoImages => JsonContent.Create(new { imagePaths = new[] { "target.png", "head.png" } });

    [Fact]
    public async Task Attached_TheRoutesAreTheHostOwnEndpoints()
    {
        await using Host host = await StartAsync(attached: true);

        using HttpResponseMessage prompt = await host.Client.PostAsync("/api/face-swap/prompt", TwoImages);

        Assert.Equal(HttpStatusCode.NotImplemented, prompt.StatusCode);
        string error = await ErrorAsync(prompt);
        Assert.Contains("automatic prompt", error);
        Assert.Contains("does not expose", error);
    }

    [Fact]
    public async Task Attached_WithoutAnImageModel_ThePlainRouteIsRefused()
    {
        await using Host host = await StartAsync(attached: true);

        using HttpResponseMessage swap = await host.Client.PostAsync("/api/face-swap", TwoImages);

        Assert.Equal(HttpStatusCode.BadRequest, swap.StatusCode);
        Assert.Equal(NotAnImageModelError, await ErrorAsync(swap));
    }

    [Fact]
    public async Task Attached_WithoutAnImageModel_AMultipartFaceSwapIsRefusedToo()
    {
        await using Host host = await StartAsync(attached: true);
        using var content = new MultipartFormDataContent
        {
            { new ByteArrayContent(new byte[32]), "target", "target.png" },
            { new ByteArrayContent(new byte[32]), "face", "head.png" },
        };

        using HttpResponseMessage swap = await host.Client.PostAsync("/api/face-swap", content);

        Assert.Equal(HttpStatusCode.BadRequest, swap.StatusCode);
        Assert.Equal(NotAnImageModelError, await ErrorAsync(swap));
    }

    [Fact]
    public async Task Attached_WithoutAnImageModel_TheStreamAnswersADoneErrorFrame()
    {
        await using Host host = await StartAsync(attached: true);

        using HttpResponseMessage stream = await host.Client.PostAsync("/api/face-swap/stream", TwoImages);

        // The response had begun as an event stream, so the refusal is a frame, not a status.
        Assert.Equal(HttpStatusCode.OK, stream.StatusCode);
        Assert.Equal("text/event-stream", stream.Content.Headers.ContentType?.MediaType);
        string frames = await stream.Content.ReadAsStringAsync();
        Assert.StartsWith("data: ", frames);
        Assert.Contains("\"done\":true", frames);
        Assert.Contains(NotAnImageModelError, frames);
    }

    [Fact]
    public async Task Attached_TheHostOwnRoutesAndItsFallbackAreUntouched()
    {
        await using Host host = await StartAsync(attached: true);

        Assert.Equal("stock", await ReadAsync(host.Client, HttpMethod.Get, "/api/stock"));
        Assert.Equal("fallback", await ReadAsync(host.Client, HttpMethod.Get, "/api/anything-else"));
        // An unmatched method on one of the routes is an unmatched path on this host, as for its own routes.
        Assert.Equal("fallback", await ReadAsync(host.Client, HttpMethod.Put, "/api/face-swap"));
    }

    [Fact]
    public async Task Attached_TheRoutesMatchIgnoringCase_LikeTheHostRouting()
    {
        await using Host host = await StartAsync(attached: true);

        using HttpResponseMessage prompt = await host.Client.PostAsync("/API/Face-Swap/Prompt", TwoImages);

        Assert.Equal(HttpStatusCode.NotImplemented, prompt.StatusCode);
    }

    [Fact]
    public async Task NotAttached_TheHostAnswersAFaceSwapPathWithItsFallback()
    {
        await using Host host = await StartAsync(attached: false);

        Assert.Equal("fallback", await ReadAsync(host.Client, HttpMethod.Post, "/api/face-swap"));
        Assert.Equal("fallback", await ReadAsync(host.Client, HttpMethod.Post, "/api/face-swap/prompt"));
    }

    private static async Task<Host> StartAsync(bool attached)
    {
        var builder = WebApplication.CreateBuilder();
        builder.WebHost.UseUrls("http://127.0.0.1:0");
        builder.Logging.ClearProviders();
        // What a face swap resolves on the host; no model is loaded into it.
        builder.Services.AddSingleton(new ModelService());
        // The production registration, minus the discovery by assembly name: the hosting
        // startup is invoked the way the host invokes it.
        if (attached) new FaceSwapHostingStartup().Configure(builder.WebHost);
        WebApplication app = builder.Build();
        app.MapGet("/api/stock", () => "stock");
        app.MapFallback(() => "fallback");
        try
        {
            await app.StartAsync();
        }
        catch
        {
            await app.DisposeAsync();
            throw;
        }
        var client = new HttpClient(new SocketsHttpHandler { UseProxy = false })
        {
            BaseAddress = new Uri(app.Urls.Single()),
            Timeout = TimeSpan.FromSeconds(30),
        };
        return new Host(app, client);
    }

    private static async Task<string> ReadAsync(HttpClient client, HttpMethod method, string path)
    {
        using HttpResponseMessage response = await client.SendAsync(new HttpRequestMessage(method, path));
        return await response.Content.ReadAsStringAsync();
    }

    private static async Task<string> ErrorAsync(HttpResponseMessage response)
    {
        string body = await response.Content.ReadAsStringAsync();
        using JsonDocument document = JsonDocument.Parse(body);
        return document.RootElement.GetProperty("error").GetString()!;
    }

    private sealed class Host : IAsyncDisposable
    {
        private readonly WebApplication _app;

        public Host(WebApplication app, HttpClient client)
        {
            _app = app;
            Client = client;
        }

        public HttpClient Client { get; }

        public async ValueTask DisposeAsync()
        {
            Client.Dispose();
            await _app.StopAsync();
            await _app.DisposeAsync();
        }
    }
}
