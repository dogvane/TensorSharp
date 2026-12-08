# Qwen-Image-2.1 face swap (BFS Head Swap)

TensorSharp reproduces the head-swap workflow of
[BFS-Best-Face-Swap](https://huggingface.co/Alissonerdx/BFS-Best-Face-Swap)
([guide](https://huggingface.co/Alissonerdx/BFS-Best-Face-Swap/blob/main/docs/qwen-image-2.1.md),
[workflow](https://huggingface.co/Alissonerdx/BFS-Best-Face-Swap/blob/main/workflows/Head%20Swap%20V1%20Qwen%202.1%20Workflow.json))
on the Qwen-Image-2.1 pipeline, without Python or ComfyUI. The server preset is an
extension of `TensorSharp.Server.Host` —
[`extensions/TensorSharp.FaceSwap`](../../extensions/TensorSharp.FaceSwap/README.md)
— which attaches to the unmodified host; the plug-in manifests ship with it:

| Plug-in config | Weights | Notes |
|---|---|---|
| [`lora/bfs-head-v1.1-qwen-2.1.json`](../../extensions/TensorSharp.FaceSwap/lora/bfs-head-v1.1-qwen-2.1.json) | `bfs_head_v1.1_qwen_2.1.safetensors` | Recommended by the BFS guide |
| [`lora/bfs-head-v1.1-alternative-qwen-2.1.json`](../../extensions/TensorSharp.FaceSwap/lora/bfs-head-v1.1-alternative-qwen-2.1.json) | `bfs_head_v1.1_alternative_qwen_2.1.safetensors` | Stronger expression transfer |
| [`lora/bfs-head-v1-qwen-2.1.json`](../../extensions/TensorSharp.FaceSwap/lora/bfs-head-v1-qwen-2.1.json) | `bfs_head_v1_qwen_2.1.safetensors` | Original release |

All three are style plug-ins: they carry no sampling recipe, keep the
checkpoint's own schedule, and stack with the step-distillation plug-ins. The
manifests are not among the engine's own [LoRA plug-ins](qwenimage21.md#lora-plug-ins)
in `config/lora/`; the engine takes a plug-in config from any path.

The BFS files are MIT-licensed; the Qwen-Image-2.1 base model they adapt keeps its
Qwen Research License. Do not use or share results involving people who have
not given consent — the BFS guide says the same.

## Inputs and prompt

Two images, in this order:

- **Image 1 (`<image1>`)** — the target: its body, pose, composition, lighting
  and environment are kept. It also drives the output geometry, like every
  Qwen-Image-2.1 edit.
- **Image 2 (`<image2>`)** — the head reference: its identity, hair, eye color
  and nose structure are transferred.

Reversing the order swaps the roles. The prompt is the workflow's, verbatim;
the pipeline tags the references in upload order ahead of the text:

```text
head_swap: start with <image1> as the base image, keeping its lighting, environment, and background. remove the head from <image1> completely and replace it with the head from <image2>, strictly preserving the hair, eye color, nose structure from <image2>. copy the direction of the eye, head rotation, micro expressions from <image1>, high quality, sharp details, 4k
```

Start at LoRA strength 1.0 (the plug-in default) and adjust only after
checking identity, hair boundary, skin blending and expression transfer.

## Launch the CLI

```bash
export TENSORSHARP_MODELS="$PWD/../models"   # from the repository root; model files live in <dir>/qwen-image-2.1

dotnet run --project TensorSharp.Cli -c Release --no-build -- \
  --config config/qwen-image-2.1.json \
  --backend ggml_cuda \
  --image target.png --image head.png \
  --lora config/lora/qwen-image-2.1-pruna-8step.json \
  --lora extensions/TensorSharp.FaceSwap/lora/bfs-head-v1.1-qwen-2.1.json \
  --prompt 'head_swap: start with <image1> as the base image, keeping its lighting, environment, and background. remove the head from <image1> completely and replace it with the head from <image2>, strictly preserving the hair, eye color, nose structure from <image2>. copy the direction of the eye, head rotation, micro expressions from <image1>, high quality, sharp details, 4k' \
  --keep-source-size \
  --diffusion-seed 42 --output swapped.png
```

- The Pruna plug-in carries the sampling recipe, so the run takes **8 Euler
  steps at CFG 1** on the recipe's own sigmas — an explicit
  `--diffusion-steps` other than 8 is refused, as for every recipe plug-in.
  Drop `--lora config/lora/qwen-image-2.1-pruna-8step.json` to sample the
  checkpoint's own 40-step schedule (the ComfyUI template starts at 25).
- `--keep-source-size` keeps the target's exact size, the way the workflow's
  canvas follows image 1. Explicit `--width`/`--height` (multiples of 32)
  choose a fixed canvas instead, and both references are then conditioned at
  about 1 megapixel of their own aspect.
- `--lora-scale 1.0 --lora <bfs config>` weakens the adapter; the BFS guide's
  examples all run at 1.0.
- The BFS LoRA was trained on the base checkpoint. TensorSharp refuses
  step-distillation plug-ins on [Turbo](qwenimage21.md#qwen-image-2.1-turbo),
  and Turbo was not the BFS training target.

### Qwen-Image-2.1-Turbo

Turbo works as the face-swap base with one change: the BFS adapter alone, at
Turbo's own 8-step schedule. The Pruna speed plug-in is a step-distillation
plug-in, and Turbo refuses any plug-in that brings a second schedule — Turbo
*is* the speed-up — and the BFS adapter (no recipe) loads beside it like every
style plug-in:

```bash
dotnet run --project TensorSharp.Cli -c Release --no-build -- \
  --config config/qwen-image-2.1-turbo.json --backend ggml_cuda \
  --image target.png --image head.png \
  --lora extensions/TensorSharp.FaceSwap/lora/bfs-head-v1.1-qwen-2.1.json \
  --prompt '<the head-swap prompt>' \
  --keep-source-size --diffusion-seed 42 --output swapped-turbo.png
```

The run logs `variant = turbo (declared)` and the Turbo schedule. Measured
against the base+Pruna run of the section above (same prompt, seed, images,
2080 Ti, 896×1152): 66.2 s versus 69 s — Turbo drops the plug-in stack's ~5 %
per-step cost, and its Q5_K_S denoiser steps at the same cost as the base
checkpoint's. The swapped picture kept the same composition and identity at
both checkpoints; a different schedule draws its own details, so per-seed
outputs differ. On the server preset the adaptation is automatic: a Turbo
model drops the speed plug-in and defaults to 8 steps without a request field.

## Server preset: `/api/face-swap`

The server preset is not part of `TensorSharp.Server.Host`'s own routes: the host
has no mechanism to load an extension assembly, so the extension is an
[ASP.NET Core hosting startup] of the unmodified host, which is told to load it
at launch. Build the host, then the extension, which drops into the host's
`bin/`:

```bash
dotnet build TensorSharp.Server.Host/TensorSharp.Server.Host.csproj -c Release
dotnet build extensions/TensorSharp.FaceSwap/TensorSharp.FaceSwap.csproj -c Release

extensions/TensorSharp.FaceSwap/face-swap-server.sh \
  --config config/qwen-image-2.1.json --backend ggml_cuda --host 127.0.0.1 --port 5000
```

(`face-swap-server.ps1` on Windows. The script sets
`ASPNETCORE_HOSTINGSTARTUPASSEMBLIES=TensorSharp.FaceSwap` and
`DOTNET_ADDITIONAL_DEPS=<host bin>/TensorSharp.FaceSwap.deps.json` and runs the
host's binary with the arguments given; a plain start of the host never loads
the extension. The log says `Face swap extension attached`.)

Upload both pictures, then swap:

```bash
curl --fail-with-body http://127.0.0.1:5000/api/upload \
  -F 'file=@target.png'
curl --fail-with-body http://127.0.0.1:5000/api/upload \
  -F 'file=@head.png'

curl --fail-with-body http://127.0.0.1:5000/api/face-swap \
  -H 'Content-Type: application/json' \
  -d '{"imagePaths":["<target upload name>","<head upload name>"],"seed":42}'
```

The reply is the [`/api/image-edit`](qwenimage21.md#launch-tensorsharpserverhost)
shape: `{ ok, url, width, height, elapsedSeconds }` — the edit runs through the
same queue, checks and reply as `/api/image-edit`, with the preset's plug-ins
handed to it for that request only.

Multipart, without a separate upload round trip:

```bash
curl --fail-with-body http://127.0.0.1:5000/api/face-swap \
  -F 'target=@target.png' -F 'face=@head.png' -F 'seed=42'
```

Request fields (multipart or JSON):

| Field | Default | Meaning |
|---|---|---|
| `imagePaths` (JSON) / `target` + `face` files (multipart) | required | Exactly two images, target first, head reference second |
| `prompt` | the fixed head-swap template | Overrides the template; the references keep their `<image1>`/`<image2>` roles |
| `loraVersion` | `v1.1` | `v1.1`, `v1.1-alternative` or `v1` |
| `speedLora` | `true` | `false` drops the Pruna plug-in: the run takes 25 steps on the checkpoint's schedule |
| `steps` | 8 with the speed plug-in, 25 without, 8 on Turbo | Only `steps: 8` is valid while `speedLora` is true (the recipe's schedule) |
| `cfg`, `seed`, `width`, `height`, `targetArea`, `keepSourceSize` | model defaults | Same meaning as `/api/image-edit`; a mask is refused |

`/api/face-swap/stream` streams the same SSE frames as
`/api/image-edit/stream` (step previews and a terminal `{done, url}` or
`{done, error}`). The streaming route takes JSON only — save the two files
through `/api/upload` and send `imagePaths`.

The preset finds its plug-in configs in TensorSharp's `config/lora/` when the
server runs from a source checkout, and the BFS manifests beside its own
assembly; set `TENSORSHARP_FACESWAP_CONFIG_DIR` to the directory that holds
them when it does not. The plug-in weights download on first use into
`TENSORSHARP_MODELS` like the CLI's.

### Not in the extension

- **The automatic prompt.** The in-tree version of this preset could inspect the
  pictures with the image model's own Qwen3-VL (`/api/face-swap/prompt`,
  `promptMode: "auto"`) and compose a pose-aware prompt. That needs the text
  encoder's picture-aware next-token scoring, which `TensorSharp.Models` does not
  expose — and the picture lock of `TensorSharp.Chat` is private on top — so it
  cannot live outside TensorSharp. The route answers 501 and `promptMode: "auto"`
  is refused with the reason; send the prompt explicitly instead.
- **TensorAgent's catalog** is compiled in: the app does not list the BFS
  adapters.

## How this maps to the ComfyUI workflow

Every node of `Head Swap V1 Qwen 2.1 Workflow.json` has a counterpart here;
nothing else needed to be installed:

| ComfyUI node | Source | TensorSharp |
|---|---|---|
| `UNETLoader`, `CLIPLoader`, `VAELoader` | ComfyUI built-in | `config/qwen-image-2.1.json` and its download specs |
| `LoraLoaderModelOnly` ×2 (Pruna 8-step, BFS v1.1) | ComfyUI built-in | repeated `--lora` / the preset's plug-in set |
| `TextEncodeQwenImage21` | ComfyUI built-in | the conditioner, which tags `<image1>`/`<image2>` ahead of the prompt |
| `QwenImage21Cache` | ComfyUI built-in | the pipeline's always-on [prefix KV cache](qwenimage21.md#prefix-kv-cache) |
| `KSampler` (deis_2m/simple, 8 steps, CFG 1) | ComfyUI built-in | Euler on the Pruna recipe's sigmas at CFG 1 |
| `EmptyLatentImage`, `VAEDecode`, `LoadImage`, `ResolutionSelector`, `SaveImageAdvanced`, `PreviewImage` | ComfyUI built-in | size/seed parameters, VAE decode, PNG output |
| `ImageResizeKJv2`, `ImageConcatMulti`, `AddLabel`, `ImageCompare`, `GetNode`, `SetNode` | [ComfyUI-KJNodes](https://github.com/kijai/ComfyUI-KJNodes) (Set/Get are its frontend virtual nodes) | reference conditioning; the rest are display-only |
| `Image Comparer (rgthree)` | [rgthree-comfy](https://github.com/rgthree/rgthree-comfy) | display-only |

Differences from the workflow, and why:

- **Sampler.** The workflow runs `deis_2m` with the `simple` scheduler at 8
  steps; TensorSharp runs Euler on the sigmas Pruna trained the 8-step
  adapter for (`"shift": "none"`, the card's vector verbatim). Sampling the
  adapter on its trained schedule is the engine's rule for every recipe
  plug-in, and stable-diffusion.cpp parity for these schedules was measured
  at 53–61 dB PSNR (see the [LoRA performance](qwenimage21.md#lora-performance) notes).
- **Reference sizing.** The workflow stretches both pictures to the
  `ResolutionSelector` canvas (2048×2048 at its default `1:1` × 2) before
  conditioning. TensorSharp conditions each reference at about 1 megapixel at
  its own aspect and samples at the target's geometry — the pipeline's own
  multi-reference behavior, which the workflow's usage note also describes
  ("Extra refs can differ in size or aspect"). Pass explicit
  `--width`/`--height` when a fixed canvas matters.
- **Resolution.** The workflow's note recommends generating near 2K because
  small edits shift the whole picture's color and detail. On the GPU backends
  an edit already samples at the native 2048×2048 area by default, at the
  target's aspect ratio (1792×2336 for an 896×1152 target), so the default is
  that size and costs about four times a 1024×1024 picture. `targetArea:
  1048576` asks for about 1K instead, and `--keep-source-size` samples at the
  target's own area when that is smaller.

## Validation

Run against the engine before relying on the preset:

```bash
python -I eng/validation/qwen-image21-bench.py --engine tensorsharp \
  --models-dir "$TENSORSHARP_MODELS/qwen-image-2.1" \
  --width 1024 --height 1024 --steps 8 --cfg 1 --seed 42 \
  --mode edit --image target.png --image head.png \
  --lora "$TENSORSHARP_MODELS/qwen-image-2.1/loras/p_qwen_image_2.1_8step_v0.1.safetensors" \
  --lora-config config/lora/qwen-image-2.1-pruna-8step.json \
  --prompt '<the head-swap prompt>'
```

The extension's own tests cover its request logic and its attachment to the
host (with no model loaded):

```bash
dotnet test extensions/TensorSharp.FaceSwap.Tests/TensorSharp.FaceSwap.Tests.csproj -c Release
```

Re-run the end-to-end swap after engine changes rather than trusting this
document's word.

[ASP.NET Core hosting startup]: https://learn.microsoft.com/aspnet/core/fundamentals/host/platform-specific-configuration
