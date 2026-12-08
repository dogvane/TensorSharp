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
using Microsoft.AspNetCore.Http.Features;

namespace TensorSharp.FaceSwap;

/// <summary>
/// The wire forms of <c>TensorSharp.Server</c>'s Web UI transport: a payload with its status
/// as JSON, and frames as <c>data:</c> events. The host's own <c>SseWriter</c> is internal, so
/// the two writes are repeated here; the payload shapes still come from the service
/// (<c>TensorSharp.Chat.WebUiChatService</c>), never from this class.
/// </summary>
internal static class FaceSwapHttp
{
    /// <summary>The host's answer to a multipart body Kestrel or the form reader could not take.</summary>
    public const string MultipartError = "Invalid multipart form data or upload exceeds the request size limit.";

    /// <summary>Property names as the payloads declare them, like <c>Results.Json</c>: the service's objects are camelCase already.</summary>
    public static async Task WriteJsonAsync(HttpContext context, int statusCode, object payload)
    {
        context.Response.StatusCode = statusCode;
        context.Response.ContentType = "application/json; charset=utf-8";
        await context.Response.WriteAsync(JsonSerializer.Serialize(payload)).ConfigureAwait(false);
    }

    /// <summary>A stream has begun: from here a refusal is a frame, not a status code.</summary>
    public static void BeginSse(HttpResponse response)
    {
        response.ContentType = "text/event-stream";
        response.Headers.CacheControl = "no-cache";
        response.Headers.Connection = "keep-alive";
    }

    /// <summary>One <c>data:</c> event, flushed so the client sees it now.</summary>
    public static async Task WriteEventAsync(HttpResponse response, object frame, CancellationToken cancellationToken)
    {
        await response.WriteAsync($"data: {JsonSerializer.Serialize(frame)}\n\n", cancellationToken).ConfigureAwait(false);
        await response.Body.FlushAsync(cancellationToken).ConfigureAwait(false);
    }

    /// <summary>
    /// The upload routes' body limit in place of the server-wide one, for the multipart route
    /// only: <c>TensorSharp.Server.Hosting.ServerOptionsBuilder.ResolveUploadRequestBodyBytes</c> of
    /// the upload cap, never lowering a limit something else already raised. Must run before
    /// the body is read. Returns true when the limit was raised.
    /// </summary>
    public static bool RaiseUploadRequestBodyLimit(HttpContext context, long uploadMaxFileBytes)
    {
        var feature = context.Features.Get<IHttpMaxRequestBodySizeFeature>();
        if (feature == null || feature.IsReadOnly)
            return false;
        long limit = TensorSharp.Server.Hosting.ServerOptionsBuilder.ResolveUploadRequestBodyBytes(uploadMaxFileBytes);
        if (feature.MaxRequestBodySize is not long current || current >= limit)
            return false;
        feature.MaxRequestBodySize = limit;
        return true;
    }
}
