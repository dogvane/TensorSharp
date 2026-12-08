# TensorSharp.FaceSwap

Qwen-Image-2.1 face swap — the head-swap workflow of
[BFS-Best-Face-Swap](https://huggingface.co/Alissonerdx/BFS-Best-Face-Swap) — as an
extension of `TensorSharp.Server.Host`. **TensorSharp is not changed for it**: the
stock host binary is started as it is, and the extension attaches to the running
process. Everything the swap does goes through the engine's public surface
(`TensorSharp.Chat.WebUiChatService`, `TensorSharp.Runtime.LoraSpec`), so the
extension is only what a face swap adds: the fixed prompt, the choice of adapter
and speed plug-in, the two-picture request contract, and the BFS plug-in
manifests.

```text
TensorSharp.Server.Host (unmodified)          TensorSharp.FaceSwap (this project)
├── WebUiAdapter ── WebUiChatService ◄────────┼── FaceSwapEndpoints: POST /api/face-swap
│     /api/image-edit's queue, checks,        │     POST /api/face-swap/stream
│     reply shape and model lock              │     POST /api/face-swap/prompt (501)
├── route table ◄─────────────────────────────┼── FaceSwapStartupFilter maps onto it
└── plug-in loader (`LoraCliFlags.Resolve`) ◄─┼── lora/bfs-head-*.json (3 manifests)
                                              └── TensorSharp's own config/lora/qwen-image-2.1-pruna-8step.json
```

## Routes

| Route | Body | Answer |
|---|---|---|
| `POST /api/face-swap` | multipart: `target` + `face` files and fields; or JSON: `imagePaths` (two uploaded names) and fields | `{ ok, url, width, height, elapsedSeconds }` — the `/api/image-edit` reply |
| `POST /api/face-swap/stream` | JSON only | the `/api/image-edit/stream` SSE frames: a preview per step, then `{ done, url }` or `{ done, error }` |
| `POST /api/face-swap/prompt` | — | 501: not part of this extension (below) |

The two pictures, in this order: **image 1** (`target`) is the one whose body, pose,
lighting and environment are kept and which drives the output size; **image 2**
(`face`) is the head reference whose identity is transferred. Reversing them swaps
the roles.

| Field | Default | Meaning |
|---|---|---|
| `imagePaths` (JSON) / `target` + `face` (multipart) | required | exactly two: the target first, the head reference second |
| `prompt` | the BFS head-swap template | overrides it; the references keep their roles |
| `loraVersion` | `v1.1` | `v1.1`, `v1.1-alternative` (stronger expression transfer) or `v1` |
| `speedLora` | `true` | `false` drops the Pruna 8-step plug-in: 25 steps on the checkpoint's own schedule |
| `steps` | 8 with the speed plug-in, 25 without, 8 on Turbo | with the speed plug-in only 8 is valid (its recipe) |
| `cfg`, `seed`, `width`, `height`, `targetArea`, `keepSourceSize`, … | engine defaults | passed to `/api/image-edit` unchanged |
| `maskPath`, `mask` | — | refused: a face swap takes no mask |

On Qwen-Image-2.1-Turbo the speed plug-in is dropped without being asked (Turbo is
step-distilled already and refuses a second schedule) and the run is Turbo's own
8 steps; `steps` other than 8 is refused.

The LoRA set is chosen **per request** — what the stock HTTP API cannot do (`--lora`
is a startup setting there). It is swapped in under the same lock as the run, so a
face swap that waited behind a plain edit is made with its own plug-ins and the
plain edit with the startup's.

A request is refused (400) before its body is read when the loaded model is not
Qwen-Image-2.1, and with 507 when the upload directory has no room for the result —
the engine's own checks, called the way the host's `/api/image-edit` route calls
them.

## How it attaches

The extension is an [ASP.NET Core hosting startup]
(`[assembly: HostingStartup]`, `IHostingStartup`). The host is told to load it by
name at launch:

```powershell
$env:ASPNETCORE_HOSTINGSTARTUPASSEMBLIES = "TensorSharp.FaceSwap"
$env:DOTNET_ADDITIONAL_DEPS = "<TensorSharp.Server.Host>\bin\TensorSharp.FaceSwap.deps.json"
dotnet TensorSharp.Server.Host\bin\TensorSharp.Server.Host.dll --config ... --backend ggml_cuda
```

`DOTNET_ADDITIONAL_DEPS` is what lets the host's dependency resolver find an
assembly its own `deps.json` does not list; `ASPNETCORE_ADDITIONAL_DEPS` does not
apply to a host started as `dotnet <app>.dll`. `face-swap-server.ps1` /
`face-swap-server.sh` set both and run the host with the arguments given. An
ordinary start of the host never loads the extension.

Inside, the hosting startup registers an `IStartupFilter`. The filter runs after
the host configured its pipeline and before the pipeline is built: at that point
the route builder the host's `UseRouting` and `UseEndpoints` share is in the
application builder's `Properties`, and that is what the three routes are mapped
on. They are the host's own endpoints then — routed, executed and logged like
`/api/image-edit`, inside its exception handling — not a middleware bolted around
it. (A middleware appended after the pipeline would not do: with the Web UI on, the
host's fallback route answers every unmatched path with `index.html`.)

## Build and run

```bash
dotnet build TensorSharp.Server.Host/TensorSharp.Server.Host.csproj -c Release
dotnet build extensions/TensorSharp.FaceSwap/TensorSharp.FaceSwap.csproj -c Release
```

The second build drops the extension into `TensorSharp.Server.Host/bin/` (its
assembly, `TensorSharp.FaceSwap.deps.json`, and `face-swap/lora/` with the three
BFS manifests). Building the host again does not remove it. The project is
deliberately not listed in `TensorSharp.slnx`, so that a solution build stays
exactly the stock one.

Then, from the repository root:

```bash
export TENSORSHARP_MODELS="$PWD/../models"      # where the plug-in weights are / download to
extensions/TensorSharp.FaceSwap/face-swap-server.sh \
  --config config/qwen-image-2.1.json --backend ggml_cuda --host 127.0.0.1 --port 5000
# or, with dotnet run:
export ASPNETCORE_HOSTINGSTARTUPASSEMBLIES=TensorSharp.FaceSwap
export DOTNET_ADDITIONAL_DEPS="$PWD/TensorSharp.Server.Host/bin/TensorSharp.FaceSwap.deps.json"
dotnet run --project TensorSharp.Server.Host -c Release --no-build -- --config ... --port 5000
```

The server log says `Face swap extension attached: POST /api/face-swap, ...` once
the routes are in. `GET /health` and every stock route answer as before.

```bash
curl --noproxy '*' --fail-with-body http://127.0.0.1:5000/api/face-swap \
  -F 'target=@target.png' -F 'face=@head.png' -F 'seed=42'
```

## Where the plug-in configs come from

The engine takes a plug-in config from any path, so nothing had to be added to its
`config/lora/` (where every file must be offered by TensorAgent's catalog, or its
tests fail). `FaceSwapLoraConfigs` finds one by:

1. `TENSORSHARP_FACESWAP_CONFIG_DIR`, when set: that directory, outright;
2. else a source checkout: `config/lora/` found walking up from the host's binary
   or the working directory — where TensorSharp keeps
   `qwen-image-2.1-pruna-8step.json`, the speed plug-in the preset stacks;
3. else `face-swap/lora/` beside the extension's assembly, where the three BFS
   manifests ship.

Weights download and hash-check on first use into `TENSORSHARP_MODELS`, as for any
`--lora`. The BFS files are MIT-licensed; the Qwen-Image-2.1 base model they adapt
keeps its Qwen Research License. Do not use or share results involving people who
have not given consent.

## What is not here

- **The automatic prompt** (`/api/face-swap/prompt`, `promptMode: "auto"`). It
  scores attribute questions against the pictures with the image model's own
  Qwen3-VL, which needs the text encoder's picture-aware next-token scoring — all
  of it internal to `TensorSharp.Models` (`QwenImageTextEncoder`, `ImageCond`,
  `EncodeWithDeepStack`), and the service's picture lock is private on top. There
  is no public surface for it, so it would mean changing TensorSharp; the route
  answers 501 and `promptMode: "auto"` is refused with the reason. The in-tree
  implementation is kept at the tag `faceswap-in-tree-snapshot`.
- **TensorAgent's catalog.** `LoraCatalog` is compiled in; the app's UI lists no
  BFS adapter unless its source says so.

## Tests

```bash
dotnet test extensions/TensorSharp.FaceSwap.Tests/TensorSharp.FaceSwap.Tests.csproj -c Release
```

The preset, the multipart form and the config lookup are unit-tested; the
attachment is tested on an in-process host that has the Web UI fallback, and on
the real `TensorSharp.Server.Host` binary — started once as an ordinary start and
once with the extension — which needs the host to be built (no model is loaded).

[ASP.NET Core hosting startup]: https://learn.microsoft.com/aspnet/core/fundamentals/host/platform-specific-configuration
