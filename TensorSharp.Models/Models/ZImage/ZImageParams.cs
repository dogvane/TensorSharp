// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;

namespace TensorSharp.Models.ZImage
{
    /// <summary>
    /// Sampling / generation parameters for a Z-Image run. Defaults track the Turbo reference
    /// (FlowMatch Euler, 8 steps, no CFG). The prompt is supplied as a precomputed embedding
    /// (the HF text encoder is out of scope for this port) — a flat F32 array of shape
    /// <c>[seqLen, capFeatDim=2560]</c>, padding already stripped.
    /// </summary>
    public sealed class ZImageParams
    {
        /// <summary>Output image width in pixels (must be a multiple of 16). Default 1024.</summary>
        public int Width { get; set; } = 1024;

        /// <summary>Output image height in pixels (must be a multiple of 16). Default 1024.</summary>
        public int Height { get; set; } = 1024;

        /// <summary>Number of FlowMatch Euler steps. Turbo uses 8.</summary>
        public int Steps { get; set; } = 8;

        /// <summary>Random seed for the initial latent noise.</summary>
        public long Seed { get; set; } = 42;

        /// <summary>
        /// CFG guidance scale. Turbo uses 0 (single forward per step, no negative pass). Set &gt; 1
        /// to enable the cond/neg two-pass CFG with <see cref="CfgTruncation"/> and optionally a
        /// negative prompt embedding.
        /// </summary>
        public float GuidanceScale { get; set; } = 0f;

        /// <summary>
        /// Normalized-time threshold above which CFG is forced off (high-noise regime). Default 1.0
        /// (never triggers for Turbo). Only matters when <see cref="GuidanceScale"/> &gt; 1.
        /// </summary>
        public float CfgTruncation { get; set; } = 1.0f;

        /// <summary>
        /// Precomputed positive prompt embedding, flat F32, row-major <c>[seqLen, 2560]</c>.
        /// <see cref="PromptEmbedSeqLen"/> gives seqLen. Padding must already be stripped.
        /// Either supply this OR <see cref="Prompt"/> (raw text, encoded by the Qwen3 text encoder if
        /// one was passed to <see cref="ZImageModel"/>).
        /// </summary>
        public float[] PromptEmbed { get; set; }

        /// <summary>Raw positive prompt text. Used when the ZImageModel was constructed with a Qwen3
        /// text-encoder GGUF; the pipeline encodes it to a [seq,2560] embedding internally.</summary>
        public string Prompt { get; set; }

        /// <summary>Sequence length (token count) of <see cref="PromptEmbed"/> along dim 0.</summary>
        public int PromptEmbedSeqLen { get; set; }

        /// <summary>Optional precomputed negative prompt embedding for CFG (same layout).</summary>
        public float[] NegativePromptEmbed { get; set; }

        /// <summary>Optional raw negative prompt text (encoded by the Qwen3 text encoder if present).</summary>
        public string NegativePrompt { get; set; }

        public int NegativePromptEmbedSeqLen { get; set; }

        /// <summary>Optional per-step progress callback: (step1Based, totalSteps).</summary>
        public Action<int, int> OnStep { get; set; }

        /// <summary>
        /// Optional initial latent (flat F32 <c>[16, 1, H_lat, W_lat]</c>); if null, the pipeline
        /// generates noise from <see cref="Seed"/>. Useful for parity testing against Python output.
        /// </summary>
        public float[] InitialLatent { get; set; }
    }
}
