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
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Routing;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;
using TensorSharp.Chat;
using TensorSharp.Models;
using TensorSharp.Models.QwenImage;
using TensorSharp.Models.QwenImage21;
using TensorSharp.Runtime;
using TensorSharp.Server;
using TensorSharp.Server.Hosting;
using TensorSharp.Server.ProtocolAdapters;

namespace TensorSharp.FaceSwap;

/// <summary>
/// The three face-swap routes, as thin over the engine's public surface as the host's own Web
/// UI adapter is: <see cref="FaceSwapPreset"/> shapes an ordinary image-edit request, the
/// service behind the host's <c>/api/image-edit</c> runs it through the same queue, checks
/// and reply shape, and the LoRA plug-ins are handed to it per request. The adapter is the
/// host's own singleton, so the queue, the upload policy and the model lock are the ones
/// every other picture request uses.
/// <list type="bullet">
///   <item><c>POST /api/face-swap</c> — multipart (<c>target</c> + <c>face</c> files and fields)
///   or JSON (<c>imagePaths</c>, two uploaded names). Returns <c>{ ok, url, width, height,
///   elapsedSeconds }</c>.</item>
///   <item><c>POST /api/face-swap/stream</c> — JSON only; the <c>/api/image-edit/stream</c> SSE
///   frames: a preview per step and a terminal <c>{ done, url }</c> or <c>{ done, error }</c>.</item>
///   <item><c>POST /api/face-swap/prompt</c> — not implemented: 501, with the reason.</item>
/// </list>
/// </summary>
public sealed class FaceSwapEndpoints
{
    public const string FaceSwapPath = "/api/face-swap";
    public const string StreamPath = "/api/face-swap/stream";
    public const string PromptPath = "/api/face-swap/prompt";

    // The service's own refusal text for a loaded model that is not Qwen-Image-2.1: repeated
    // here so a wrong model is refused, as on the host's routes, before the body is read.
    private const string NotAnImageModelError = "The loaded model is not a Qwen-Image-2.1 model.";

    private const string PromptUnavailable =
        "The automatic prompt (/api/face-swap/prompt and promptMode \"auto\") is not part of this extension: " +
        "it needs picture-aware scoring inside TensorSharp, which the engine does not expose outside itself. " +
        "Send the prompt, or omit it for the fixed head-swap template.";

    private readonly ModelService _models;
    private readonly ILogger<FaceSwapEndpoints> _logger;

    public FaceSwapEndpoints(ModelService models, ILogger<FaceSwapEndpoints> logger)
    {
        _models = models ?? throw new ArgumentNullException(nameof(models));
        _logger = logger ?? throw new ArgumentNullException(nameof(logger));
    }

    /// <summary>The routes on the host's route builder. Called once, by <see cref="FaceSwapStartupFilter"/>.</summary>
    public static void Map(IEndpointRouteBuilder routes)
    {
        ArgumentNullException.ThrowIfNull(routes);
        routes.MapPost(FaceSwapPath, async (HttpContext context) =>
            await AnswerAsync(context, endpoints => endpoints.FaceSwapAsync(context)).ConfigureAwait(false))
            .DisableRequestTimeout();
        routes.MapPost(StreamPath, async (HttpContext context) =>
            await AnswerAsync(context, endpoints => endpoints.StreamAsync(context)).ConfigureAwait(false))
            .DisableRequestTimeout();
        routes.MapPost(PromptPath, () =>
            Results.Json(new { error = PromptUnavailable }, statusCode: StatusCodes.Status501NotImplemented))
            .DisableRequestTimeout();
    }

    /// <summary>True when the loaded model is Qwen-Image-2.1-Turbo, which is step-distilled already.</summary>
    public static bool IsTurbo(ModelBase? model) => model is QwenImage21DiffusionModel { Variant: QwenImageVariant.Turbo };

    /// <summary><c>POST /api/face-swap</c>: the two pictures as multipart files or as uploaded names, then the preset's edit.</summary>
    public async Task FaceSwapAsync(HttpContext context)
    {
        // Refused before the body is read: a wrong model or a full upload directory must not
        // cost the client a multi-megabyte upload first.
        RequireImageModel();
        var uploads = context.RequestServices.GetRequiredService<UploadStoragePolicy>();
        WebUiChatService service = RequireAdapter(context.RequestServices).Chat;
        service.EnsureImageEditAvailable();

        HttpRequest request = context.Request;
        CancellationToken cancellationToken = context.RequestAborted;
        JsonElement body;
        if (request.HasFormContentType)
        {
            FaceSwapHttp.RaiseUploadRequestBodyLimit(context, uploads.MaxFileBytes);
            IFormCollection form = await request.ReadFormAsync(cancellationToken).ConfigureAwait(false);
            FaceSwapForm parsed = FaceSwapFormReader.Read(form, uploads.MaxFileBytes);
            IReadOnlyList<string> stored = await StoreAsync(service, parsed, cancellationToken).ConfigureAwait(false);
            // The edit path takes uploaded names; the two files were just stored as any /api/upload is.
            body = FaceSwapFormReader.ToBody(parsed, stored);
        }
        else
        {
            using var document = await JsonDocument.ParseAsync(request.Body, cancellationToken: cancellationToken).ConfigureAwait(false);
            body = document.RootElement.Clone();
        }

        bool turbo = IsTurbo(_models.Model);
        FaceSwapPlan plan = FaceSwapPreset.Prepare(body, turbo);
        IReadOnlyList<LoraSpec> loras = ResolveLoras(plan);
        _logger.LogInformation("Face swap: adapter={Adapter} speedPlugIn={SpeedPlugIn} turbo={Turbo}",
            Path.GetFileName(plan.LoraConfigs[^1]), plan.SpeedLora, turbo);
        object reply = await service.ImageEditAsync(plan.Body, loras, cancellationToken).ConfigureAwait(false);
        await FaceSwapHttp.WriteJsonAsync(context, StatusCodes.Status200OK, reply).ConfigureAwait(false);
    }

    /// <summary><c>POST /api/face-swap/stream</c>: JSON only; the stock edit's SSE frames.</summary>
    public async Task StreamAsync(HttpContext context)
    {
        HttpResponse response = context.Response;
        CancellationToken cancellationToken = context.RequestAborted;
        FaceSwapHttp.BeginSse(response);

        // The checks the plain route answers with a status code are a { done, error } frame
        // here: the response has already begun as an event stream.
        IAsyncEnumerable<object> frames;
        try
        {
            RequireImageModel();
            WebUiChatService service = RequireAdapter(context.RequestServices).Chat;
            service.EnsureImageEditAvailable();
            using var document = await JsonDocument.ParseAsync(context.Request.Body, cancellationToken: cancellationToken).ConfigureAwait(false);
            FaceSwapPlan plan = FaceSwapPreset.Prepare(document.RootElement, IsTurbo(_models.Model));
            frames = service.ImageEditStreamAsync(plan.Body, ResolveLoras(plan), cancellationToken);
        }
        catch (Exception ex) when (ex is WebUiRequestRejectedException or JsonException or FaceSwapPluginException)
        {
            await FaceSwapHttp.WriteEventAsync(response, new { done = true, error = Error(ex) }, cancellationToken).ConfigureAwait(false);
            return;
        }

        try
        {
            await foreach (object frame in frames.WithCancellation(cancellationToken).ConfigureAwait(false))
                await FaceSwapHttp.WriteEventAsync(response, frame, cancellationToken).ConfigureAwait(false);
        }
        catch (WebUiRequestRejectedException ex)
        {
            await FaceSwapHttp.WriteEventAsync(response, new { done = true, error = ex.Message }, cancellationToken).ConfigureAwait(false);
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
            // The client disconnected; the service sees the same token and its worker unwinds.
        }
    }

    /// <summary>
    /// A route's answer: what it wrote, or the refusal it threw — a service refusal keeps the
    /// status and the body it chose, the way the host's own Web UI adapter answers one. Anything
    /// else is a failure the host's exception handling reports, so it propagates.
    /// </summary>
    private static async Task AnswerAsync(HttpContext context, Func<FaceSwapEndpoints, Task> route)
    {
        try
        {
            await route(context.RequestServices.GetRequiredService<FaceSwapEndpoints>()).ConfigureAwait(false);
        }
        catch (Exception ex) when (!context.Response.HasStarted)
        {
            switch (ex)
            {
                case WebUiRequestRejectedException rejected:
                    await FaceSwapHttp.WriteJsonAsync(context, rejected.StatusCode, rejected.Payload).ConfigureAwait(false);
                    break;
                case JsonException json:
                    await FaceSwapHttp.WriteJsonAsync(context, StatusCodes.Status400BadRequest, new { error = "Bad request: " + json.Message }).ConfigureAwait(false);
                    break;
                case InvalidDataException:
                    await FaceSwapHttp.WriteJsonAsync(context, StatusCodes.Status400BadRequest, new { error = FaceSwapHttp.MultipartError }).ConfigureAwait(false);
                    break;
                case BadHttpRequestException bad:
                    await FaceSwapHttp.WriteJsonAsync(context, bad.StatusCode, new { error = "Invalid face-swap request." }).ConfigureAwait(false);
                    break;
                default:
                    throw;
            }
        }
    }

    private void RequireImageModel()
    {
        if (_models.Model is not IImageGenerationModel { SupportsImageEdit: true })
            throw new WebUiRequestRejectedException(StatusCodes.Status400BadRequest, new { error = NotAnImageModelError });
    }

    private static WebUiAdapter RequireAdapter(IServiceProvider services) =>
        services.GetService<WebUiAdapter>()
        ?? throw new WebUiRequestRejectedException(StatusCodes.Status503ServiceUnavailable, new
        {
            error = "This host does not serve the Web UI routes the face swap runs through.",
        });

    private IReadOnlyList<LoraSpec> ResolveLoras(FaceSwapPlan plan)
    {
        try
        {
            return FaceSwapLoras.Resolve(plan);
        }
        catch (FaceSwapPluginException ex)
        {
            _logger.LogError(ex, "Face swap rejected: the plug-in configs could not be resolved");
            throw FaceSwapLoras.Rejection(ex);
        }
    }

    /// <summary>
    /// Store the two pictures through the host's own upload path: it reserves the upload quota
    /// before a byte is written, names the files and applies its content policy. Returns the two
    /// names in order (target, face). Extensionless parts are images the decoders sniff, so give
    /// them one.
    /// </summary>
    private static async Task<IReadOnlyList<string>> StoreAsync(
        WebUiChatService service, FaceSwapForm form, CancellationToken cancellationToken)
    {
        WebUiUploadFile[] parts = { Part(form.Target), Part(form.Face) };
        object stored = await service.UploadFilesAsync(parts, cancellationToken).ConfigureAwait(false);

        var names = new List<string>(2);
        using (var document = JsonDocument.Parse(JsonSerializer.Serialize(stored)))
        {
            if (document.RootElement.ValueKind == JsonValueKind.Object
                && document.RootElement.TryGetProperty("files", out JsonElement files)
                && files.ValueKind == JsonValueKind.Array)
            {
                foreach (JsonElement entry in files.EnumerateArray())
                    if (entry.ValueKind == JsonValueKind.Object && entry.TryGetProperty("file", out JsonElement file)
                        && file.ValueKind == JsonValueKind.String && !string.IsNullOrWhiteSpace(file.GetString()))
                        names.Add(file.GetString()!);
            }
        }
        if (names.Count != 2)
            throw new WebUiRequestRejectedException(StatusCodes.Status500InternalServerError, new
            {
                error = "The face-swap uploads could not be stored; check the upload budget.",
            });
        return names;

        static WebUiUploadFile Part(IFormFile file)
        {
            string fileName = file.FileName ?? string.Empty;
            if (string.IsNullOrWhiteSpace(Path.GetExtension(fileName)))
                fileName += ".png";
            return new WebUiUploadFile(fileName, file.Length, file.OpenReadStream);
        }
    }

    private static string Error(Exception ex) => ex switch
    {
        FaceSwapPluginException plugin => "The face-swap plug-ins could not be loaded: " + plugin.Message,
        JsonException json => "Bad request: " + json.Message,
        _ => ex.Message,
    };
}
