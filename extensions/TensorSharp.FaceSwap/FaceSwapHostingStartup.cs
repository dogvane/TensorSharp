// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Routing;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;

// What ASP.NET Core looks for in a hosting startup assembly: the host calls
// FaceSwapHostingStartup.Configure while it builds its web host.
[assembly: HostingStartup(typeof(TensorSharp.FaceSwap.FaceSwapHostingStartup))]

namespace TensorSharp.FaceSwap;

/// <summary>
/// The face-swap routes of <c>TensorSharp.Server.Host</c>, added to the running host without a
/// change to it. The stock host names no extension assembly itself, so it is told at launch:
/// <c>ASPNETCORE_HOSTINGSTARTUPASSEMBLIES=TensorSharp.FaceSwap</c>, with
/// <c>DOTNET_ADDITIONAL_DEPS</c> pointing at this assembly's <c>.deps.json</c> beside the host's
/// binary (<c>face-swap-server.ps1</c> / <c>.sh</c> set both).
/// <para>
/// The routes are the host's own endpoints once they are mapped: served by its routing, inside
/// its exception handling and request logging, like <c>/api/image-edit</c>. What makes that
/// possible from outside is the route builder its <c>UseRouting</c> and <c>UseEndpoints</c>
/// share, which the application builder's <see cref="IApplicationBuilder.Properties"/> hold by
/// the time the pipeline is configured and before it is built: that is where
/// <see cref="FaceSwapEndpoints.Map"/> adds them.
/// </para>
/// </summary>
public sealed class FaceSwapHostingStartup : IHostingStartup
{
    public void Configure(IWebHostBuilder builder) => builder.ConfigureServices(services =>
    {
        services.AddTransient<FaceSwapEndpoints>();
        services.AddTransient<IStartupFilter, FaceSwapStartupFilter>();
    });
}

/// <summary>
/// Maps the face-swap routes after the host configured its pipeline and before the pipeline is
/// built, onto the route builder its own endpoints went into. They are endpoints of the host
/// then: a request for one is routed, executed and logged like any other.
/// <para>
/// Not a middleware after the pipeline, where the requests no host route matched would end up:
/// with the Web UI on, the host's fallback route answers those with <c>index.html</c>, so they
/// never get that far.
/// </para>
/// </summary>
public sealed class FaceSwapStartupFilter : IStartupFilter
{
    private readonly ILogger<FaceSwapStartupFilter> _logger;

    public FaceSwapStartupFilter(ILogger<FaceSwapStartupFilter> logger) =>
        _logger = logger ?? throw new ArgumentNullException(nameof(logger));

    public Action<IApplicationBuilder> Configure(Action<IApplicationBuilder> next) => app =>
    {
        next(app);
        IEndpointRouteBuilder? routes = app.Properties.Values.OfType<IEndpointRouteBuilder>().FirstOrDefault();
        if (routes is null)
        {
            _logger.LogError("Face swap not attached: the host's application builder exposes no route builder " +
                "(no IEndpointRouteBuilder in its Properties), so there is nowhere to map {FaceSwap}, {Stream} and {Prompt}.",
                FaceSwapEndpoints.FaceSwapPath, FaceSwapEndpoints.StreamPath, FaceSwapEndpoints.PromptPath);
            return;
        }
        FaceSwapEndpoints.Map(routes);
        _logger.LogInformation("Face swap extension attached: POST {FaceSwap}, POST {Stream} (SSE) and POST {Prompt}",
            FaceSwapEndpoints.FaceSwapPath, FaceSwapEndpoints.StreamPath, FaceSwapEndpoints.PromptPath);
    };
}
