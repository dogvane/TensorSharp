// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.
using System.ComponentModel;
using System.Diagnostics;
using System.Net;
using System.Net.Http.Json;
using System.Net.Sockets;
using System.Text;

namespace TensorSharp.FaceSwap.Tests;

/// <summary>
/// The stock TensorSharp.Server.Host binary, started the way an operator starts it with the
/// extension (<c>face-swap-server</c>), and once as an ordinary start. No model is loaded, so
/// this is the attachment itself: the unmodified host serves the face-swap routes only when it
/// was told to load the extension, and its own liveness route answers either way.
/// </summary>
public sealed class FaceSwapHostAttachmentTests
{
    private const string AttachedLine = "Face swap extension attached";

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task TheStockHostServesTheFaceSwapRoutesOnlyWhenToldTo(bool attached)
    {
        string? hostDirectory = FindHostDirectory();
        Assert.True(hostDirectory != null,
            "TensorSharp.Server.Host is not built. Build TensorSharp.Server.Host, then extensions/TensorSharp.FaceSwap, then these tests.");
        if (attached)
            Assert.True(File.Exists(Path.Combine(hostDirectory!, "TensorSharp.FaceSwap.deps.json")),
                $"TensorSharp.FaceSwap is not dropped into {hostDirectory}. Build extensions/TensorSharp.FaceSwap after the host.");

        await using StockHost host = await StockHost.StartAsync(hostDirectory!, attached);

        using HttpResponseMessage health = await host.Client.GetAsync("/health");
        Assert.Equal(HttpStatusCode.OK, health.StatusCode);

        using HttpResponseMessage prompt = await host.Client.PostAsync("/api/face-swap/prompt", new StringContent("{}"));
        using HttpResponseMessage swap = await host.Client.PostAsync("/api/face-swap",
            JsonContent.Create(new { imagePaths = new[] { "target.png", "head.png" } }));
        if (attached)
        {
            Assert.Equal(HttpStatusCode.NotImplemented, prompt.StatusCode);
            Assert.Equal(HttpStatusCode.BadRequest, swap.StatusCode);
            Assert.Contains("not a Qwen-Image-2.1 model", await swap.Content.ReadAsStringAsync());
        }
        else
        {
            // An ordinary start: no such route, and (the Web UI is off) the host's fallback is a 404.
            Assert.Equal(HttpStatusCode.NotFound, prompt.StatusCode);
            Assert.Equal(HttpStatusCode.NotFound, swap.StatusCode);
        }
        Assert.Equal(attached, (await host.OutputAsync()).Contains(AttachedLine, StringComparison.Ordinal));
    }

    private static string? FindHostDirectory()
    {
        for (DirectoryInfo? directory = new(AppContext.BaseDirectory); directory != null; directory = directory.Parent)
        {
            string candidate = Path.Combine(directory.FullName, "TensorSharp.Server.Host", "bin", "TensorSharp.Server.Host.dll");
            if (File.Exists(candidate)) return Path.GetDirectoryName(candidate);
        }
        return null;
    }

    /// <summary>A running TensorSharp.Server.Host with no model, its output so far, and a client for it.</summary>
    private sealed class StockHost : IAsyncDisposable
    {
        private const string ExtensionAssembly = "TensorSharp.FaceSwap";
        private const string HostingStartupVariable = "ASPNETCORE_HOSTINGSTARTUPASSEMBLIES";
        private const string AdditionalDepsVariable = "DOTNET_ADDITIONAL_DEPS";

        private readonly Process _process;
        private readonly StringBuilder _output;
        private readonly HttpClient _client;

        private StockHost(Process process, HttpClient client, StringBuilder output)
        {
            _process = process;
            _client = client;
            _output = output;
        }

        public HttpClient Client => _client;

        public async Task<string> OutputAsync()
        {
            // A moment for the startup lines still in the pipes to land.
            await Task.Delay(200);
            lock (_output) return _output.ToString();
        }

        public static async Task<StockHost> StartAsync(string hostDirectory, bool attached)
        {
            int port = FreePort();
            var start = new ProcessStartInfo("dotnet")
            {
                UseShellExecute = false,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                CreateNoWindow = true,
                WorkingDirectory = hostDirectory,
            };
            start.ArgumentList.Add(Path.Combine(hostDirectory, "TensorSharp.Server.Host.dll"));
            foreach (string argument in new[] { "--host", "127.0.0.1", "--port", port.ToString(), "--no-webui" })
                start.ArgumentList.Add(argument);
            // Never inherited from whoever runs the tests: the ordinary start must be exactly that.
            start.Environment.Remove(HostingStartupVariable);
            start.Environment.Remove(AdditionalDepsVariable);
            if (attached)
            {
                // What face-swap-server sets.
                start.Environment[HostingStartupVariable] = ExtensionAssembly;
                start.Environment[AdditionalDepsVariable] = Path.Combine(hostDirectory, ExtensionAssembly + ".deps.json");
            }

            Process process = Process.Start(start)!;
            var output = new StringBuilder();
            _ = Task.WhenAll(
                Task.Run(async () => CopyAsync(process.StandardOutput, output)),
                Task.Run(async () => CopyAsync(process.StandardError, output)));
            var client = new HttpClient(new SocketsHttpHandler { UseProxy = false })
            {
                BaseAddress = new Uri($"http://127.0.0.1:{port}/"),
                Timeout = TimeSpan.FromSeconds(30),
            };
            try
            {
                // The host binds its port once its startup is done; a refused start exits instead.
                DateTime deadline = DateTime.UtcNow.AddSeconds(180);
                while (true)
                {
                    if (process.HasExited)
                        throw new InvalidOperationException(
                            $"TensorSharp.Server.Host exited with {process.ExitCode} before it answered:\n{output}");
                    try
                    {
                        using HttpResponseMessage health = await client.GetAsync("/health");
                        if (health.IsSuccessStatusCode) break;
                    }
                    catch (HttpRequestException)
                    {
                    }
                    if (DateTime.UtcNow > deadline)
                        throw new TimeoutException($"TensorSharp.Server.Host did not answer /health in time:\n{output}");
                    await Task.Delay(250);
                }
                return new StockHost(process, client, output);
            }
            catch
            {
                TryKill(process);
                client.Dispose();
                throw;
            }

            static async Task CopyAsync(StreamReader reader, StringBuilder into)
            {
                string? line;
                while ((line = await reader.ReadLineAsync()) != null)
                {
                    lock (into) into.AppendLine(line);
                }
            }
        }

        public async ValueTask DisposeAsync()
        {
            _client.Dispose();
            TryKill(_process);
            await _process.WaitForExitAsync();
            _process.Dispose();
        }

        private static void TryKill(Process process)
        {
            try
            {
                if (!process.HasExited) process.Kill(entireProcessTree: true);
            }
            catch (InvalidOperationException)
            {
            }
            catch (Win32Exception)
            {
            }
        }

        private static int FreePort()
        {
            using var listener = new TcpListener(IPAddress.Loopback, 0);
            listener.Start();
            int port = ((IPEndPoint)listener.LocalEndpoint).Port;
            listener.Stop();
            return port;
        }
    }
}
