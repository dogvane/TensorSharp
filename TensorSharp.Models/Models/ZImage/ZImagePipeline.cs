// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// Z-Image inference pipeline (batch=1, Turbo, no CFG). Ported from src/zimage/pipeline.py generate().
// Prompt embeddings are supplied precomputed (the HF text encoder is out of scope).
using System;
using TensorSharp.Models.QwenImage;

namespace TensorSharp.Models.ZImage
{
    internal sealed class ZImagePipeline : IDisposable
    {
        public const int VaeScale = 16;   // vae_scale_factor(8) * 2

        private readonly IAllocator _allocator;
        private readonly ZImageDiT _dit;
        private readonly ZImageVae _vae;
        private readonly Qwen3Model _textEncoder;   // null => caller supplies precomputed embeds

        public ZImagePipeline(IAllocator allocator, ZImageDiT dit, ZImageVae vae, Qwen3Model textEncoder = null)
        {
            _allocator = allocator;
            _dit = dit;
            _vae = vae;
            _textEncoder = textEncoder;
        }

        /// <summary>Run a single text-to-image generation. Returns the decoded RGB image.</summary>
        public RgbImage Generate(ZImageParams p)
        {
            if (p.Width % VaeScale != 0 || p.Height % VaeScale != 0)
                throw new ArgumentException($"Width/Height must be multiples of {VaeScale}.");

            // ---- resolve prompt embedding: encode raw text via Qwen3 if an encoder is present ----
            if ((p.PromptEmbed == null || p.PromptEmbedSeqLen <= 0))
            {
                if (_textEncoder == null || string.IsNullOrEmpty(p.Prompt))
                    throw new ArgumentException("Either PromptEmbed (precomputed) or Prompt (raw text, with a text encoder) is required.");
                (p.PromptEmbed, p.PromptEmbedSeqLen) = EncodePrompt(p.Prompt);
            }
            if (p.GuidanceScale > 1f && p.NegativePromptEmbed == null && !string.IsNullOrEmpty(p.NegativePrompt) && _textEncoder != null)
            {
                (p.NegativePromptEmbed, p.NegativePromptEmbedSeqLen) = EncodePrompt(p.NegativePrompt);
            }

            int hLat = 2 * (p.Height / VaeScale);
            int wLat = 2 * (p.Width / VaeScale);
            int capSeq = p.PromptEmbedSeqLen;

            // ---- initial latent noise [16, 1, H_lat, W_lat] ----
            float[] latents;
            if (p.InitialLatent != null)
            {
                if (p.InitialLatent.Length != ZImageDiT.InChannels * 1 * hLat * wLat)
                    throw new ArgumentException("InitialLatent has wrong length.");
                latents = (float[])p.InitialLatent.Clone();
            }
            else
            {
                latents = new float[ZImageDiT.InChannels * 1 * hLat * wLat];
                GaussianRng.FillStandardNormal(latents, p.Seed);
            }

            // ---- scheduler (static shift) ----
            int imageSeqLen = (hLat / ZImageDiT.PatchSize) * (wLat / ZImageDiT.PatchSize);
            var sched = new ZImageScheduler(p.Steps, shift: 3.0f);

            // ---- denoise loop ----
            for (int i = 0; i < sched.Steps; i++)
            {
                float t = sched.Timesteps[i];
                // skip the trailing zero step (last index when sigma->0)
                if (t == 0f && i == sched.Steps - 1) { p.OnStep?.Invoke(i + 1, sched.Steps); continue; }

                float tNorm = (1000f - t) / 1000f;

                // DiT forward (returns 16-channel prediction, [16,1,Hl,Wl])
                float[] modelOut = _dit.Forward(latents, hLat, wLat, tNorm, p.PromptEmbed, capSeq);

                // sign flip + Euler step (in place)
                for (int k = 0; k < modelOut.Length; k++) modelOut[k] = -modelOut[k];
                sched.Step(latents, modelOut, i);

                p.OnStep?.Invoke(i + 1, sched.Steps);
            }

            // ---- decode ----
            // latents: [16, 1, Hl, Wl] -> the VAE expects [1, latentChannels, Hl, Wl]. The DiT's 16-channel
            // latent IS the VAE latent (latentChannels derived from weights — see ZImageVae). Squeeze F=1.
            for (int k = 0; k < latents.Length; k++) latents[k] = latents[k] / ZImageVae.ScalingFactor + ZImageVae.ShiftFactor;

            using Tensor z = ToTensor(latents, 1, ZImageDiT.InChannels, hLat, wLat);
            using Tensor img = _vae.Decode(z);   // [1, 3, H, W]

            return ToRgbImage(img, p.Width, p.Height);
        }

        private unsafe RgbImage ToRgbImage(Tensor img, int width, int height)
        {
            // img: [1,3,H,W]. Apply (x/2 + 0.5) clamp [0,1]; pack to planar CHW float[] for RgbImage.
            int c = (int)img.Sizes[1], h = (int)img.Sizes[2], w = (int)img.Sizes[3];
            float[] chw = new float[c * h * w];
            float* ip = TensorComputePrimitives.GetFloatPointer(img);
            for (int i = 0; i < chw.Length; i++)
            {
                float v = ip[i] / 2f + 0.5f;
                if (v < 0f) v = 0f; else if (v > 1f) v = 1f;
                chw[i] = v;
            }
            return RgbImage.FromPlanarChw(w, h, chw);
        }

        private unsafe Tensor ToTensor(float[] data, params long[] shape)
        {
            var t = new Tensor(_allocator, DType.Float32, shape);
            float* p = TensorComputePrimitives.GetFloatPointer(t);
            fixed (float* s = data) Buffer.MemoryCopy(s, p, t.ElementCount() * 4, data.Length * 4);
            return t;
        }

        /// <summary>Encode a raw prompt string to a [seq, 2560] embedding via the Qwen3 text encoder
        /// (second-to-last hidden layer). Applies the Qwen3 chat template, tokenizes, runs the trunk.
        /// Returns (flatEmbed, seqLen).</summary>
        private (float[], int) EncodePrompt(string prompt)
        {
            string templated = ZImagePrompt.Build(prompt);
            int[] tokens = _textEncoder.Tokenizer.Encode(templated, addSpecial: false).ToArray();
            float[] hidden = _textEncoder.EncodeHidden(tokens);   // [seq, 2560]
            return (hidden, tokens.Length);
        }

        public void Dispose() { }
    }

    /// <summary>
    /// Deterministic Gaussian RNG (Box-Muller / ziggurat-free). NOT bit-exact with PyTorch's Philox/PCG —
    /// for parity testing supply ZImageParams.InitialLatent exported from the Python repo instead.
    /// Seeded for reproducible-but-not-identical generation.
    /// </summary>
    internal static class GaussianRng
    {
        public static unsafe void FillStandardNormal(float[] dst, long seed)
        {
            // splitmix64 to seed a 128-bit xoshiro256++ state
            ulong s = (ulong)seed;
            var st = new RngState();
            for (int i = 0; i < 4; i++)
            {
                s += 0x9E3779B97F4A7C15UL;
                ulong z = s; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
                z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL; z ^= z >> 31;
                st.S[i] = z;
            }

            for (int i = 0; i < dst.Length; i += 2)
            {
                // Box-Muller from two uniforms
                double u1 = Math.Max(1.0 / 4294967296.0, (NextU32(st) >> 8) * (1.0 / 16777216.0));
                double u2 = (NextU32(st) >> 8) * (1.0 / 16777216.0);
                double r = Math.Sqrt(-2.0 * Math.Log(u1));
                double theta = 2.0 * Math.PI * u2;
                dst[i] = (float)(r * Math.Cos(theta));
                if (i + 1 < dst.Length) dst[i + 1] = (float)(r * Math.Sin(theta));
            }
        }

        private static ulong RotL(ulong x, int k) => (x << k) | (x >> (64 - k));

        private sealed class RngState { public readonly ulong[] S = new ulong[4]; }

        // xoshiro256++ over a 4-ulong state.
        private static uint NextU32(RngState st)
        {
            ulong result = RotL(st.S[0] + st.S[3], 23) + st.S[0];
            ulong t = st.S[1] << 17;
            st.S[2] ^= st.S[0]; st.S[3] ^= st.S[1]; st.S[1] ^= st.S[2]; st.S[0] ^= st.S[3];
            st.S[2] ^= t; st.S[3] = RotL(st.S[3], 45);
            return (uint)(result >> 32);
        }
    }
}
