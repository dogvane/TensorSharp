// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// Z-Image S3-DiT (single-stream diffusion transformer), ported from the reference Python
// src/zimage/transformer.py. Managed per-op path: matmuls via Ops.Addmm/AddmmBatch, attention via
// Ops.Softmax, norms/RoPE/modulation as host-pointer float[] kernels. Weights come from
// ZImageWeights (sharded safetensors, BF16 upcast to F32). Currently targets the batch=1 Turbo path.
using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using TensorSharp.Core;
using TensorSharp.GGML;
using TensorSharp.Runtime;

namespace TensorSharp.Models.ZImage
{
    /// <summary>
    /// The Z-Image transformer (S3-DiT). Inherits <see cref="ModelBase"/> so all Linear layers
    /// run through GGML quantized matmul (<see cref="ModelBase.LinearForward"/>) — the 6B-parameter
    /// DiT stays quantized (Q8_0/Q4_0) on GPU (< 7GB VRAM) instead of expanding to 24GB of F32.
    /// Weight names from the ComfyUI/lumina2 GGUF are remapped to our diffusers-style names, and
    /// the fused attention.qkv is split into to_q/to_k/to_v, in the constructor after LoadWeights.
    /// </summary>
    internal sealed unsafe partial class ZImageDiT : ModelBase
    {
        // Quick-access for F32 weights (same reference as ModelBase._weights).
        private Dictionary<string, Tensor> _fw => _weights;
        private const int Dim = 3840;
        private const int NumLayers_ = 30;   // "_" suffix to avoid shadowing ModelBase.NumLayers
        private const int NumRefinerLayers = 2;
        public const int NumHeads = 30;
        public const int NumKvHeads = 30;
        public const int HeadDim = Dim / NumHeads;          // 128
        public const int InChannels = 16;                    // 4 latent * f_patch1 * patch2 * patch2
        public const int CapFeatDim = 2560;
        public const int PatchSize = 2;
        public const int FPatchSize = 1;

        // Override: treat all non-F32 non-8bit quantized weights as F32 (avoid F16 quant matmul issues).
        protected override bool IsQuantizedLinearWeight(GgufTensorInfo info)
        {
            // Only Q4_0/Q8_0 etc go to _quantWeights; everything else (F32, F16) goes to _weights as F32.
            if (info.Type == GgmlTensorType.F32) return false;
            // Block-quantized types (Q8_0 etc) are fine as quantized; F16/BF16 should be dequantized to F32.
            return info.Type >= GgmlTensorType.Q4_0;
        }
        public const float TScale = 1000.0f;
        public const float NormEps = 1e-5f;
        public const int AdalnEmbedDim = 256;                // min(dim, 256) — t-embedding width
        public const int FfnHidden = 10240;                  // int(dim/3*8)
        public const int SeqMultiOf = 32;
        public const float RopeTheta = 256.0f;
        private static readonly int[] RopeAxesDims = { 32, 48, 48 };   // sums to 128 = head_dim
        private static readonly int[] RopeAxesLens = { 1536, 512, 512 };

        private const int FreqEmbedDim = 256;
        private const float MaxPeriod = 10000f;
        private const string PatchKey = "2-1";   // all_x_embedder / all_final_layer ModuleDict key

        // x_embedder input width = f_patch * patch * patch * in_channels = 1*2*2*16 = 64.
        // The latent is genuinely 16-channel (transformer.in_channels=16).
        private const int PatchInDim = FPatchSize * PatchSize * PatchSize * InChannels;   // 64

        // precomputed RoPE cos/sin tables, one pair per axis: axis i has shape [axisLen_i, axisDims_i/2]
        private float[][] _ropeCos;
        private float[][] _ropeSin;

        // Lazy device-resident RoPE tables for the CUDA fused QK-norm+RoPE kernel.
        private Tensor[] _ropeCosT;
        private Tensor[] _ropeSinT;

        private void EnsureRopeDeviceTables()
        {
            if (_ropeCosT != null) return;
            _ropeCosT = new Tensor[3];
            _ropeSinT = new Tensor[3];
            for (int a = 0; a < 3; a++)
            {
                _ropeCosT[a] = ToTensor(_ropeCos[a], _ropeCos[a].Length);
                _ropeSinT[a] = ToTensor(_ropeSin[a], _ropeSin[a].Length);
            }
        }

        // GGUF path: load via ModelBase + LinearForward (quantized matmul). All F32/safetensors
        // weights (bias, RMSNorm, pad tokens) go into _weights; quantized 2D linears into _quantWeights.
        // ComfyUI GGUF keys are NOT remapped here; instead, the constructor calls
        // RemapWeightNames() after LoadWeights() to rename + split fused QKV.
        public ZImageDiT(string ggufPath, BackendType backend) : base(ggufPath, backend)
        {
            Config = new ModelConfig { Architecture = "zimage", HiddenSize = Dim, NumLayers = NumLayers_ };
            // DiT GGUF has no tokenizer data — skip ParseTokenizer.
            EnsureQuantBackendAvailable();
            LoadWeights();
            RemapWeightNames();
            (_ropeCos, _ropeSin) = PrecomputeRope();
            Console.WriteLine($"ZImageDiT loaded: layers={NumLayers_}, dim={Dim}, heads={NumHeads}, head_dim={HeadDim}, quant_weights={_quantWeights.Count}, f32_weights={_weights.Count}");
        }

        public void Dispose()
        {
            if (_ropeCosT != null) { for (int i = 0; i < 3; i++) { _ropeCosT[i]?.Dispose(); _ropeSinT[i]?.Dispose(); } }
            base.Dispose();
        }

        /// <summary>
        /// After <see cref="LoadWeights"/> has filled _quantWeights / _weights with the raw
        /// ComfyUI GGUF keys, this method renames them to our diffusers-style names and splits
        /// fused attention.qkv into to_q/to_k/to_v. The new entries are inserted into
        /// _quantWeights (sharing the same underlying mmap'd data via partial views).
        /// </summary>
        private void RemapWeightNames()
        {
            // Collect entries to move (cannot modify dictionary while iterating).
            var toMove = new List<(string oldKey, string newKey, QuantizedWeight? qw, Tensor? fw)>();
            foreach (var kv in _quantWeights) toMove.Add((kv.Key, null, kv.Value, null));
            foreach (var kv in _weights) toMove.Add((kv.Key, null, null, kv.Value));

            var addQuant = new Dictionary<string, QuantizedWeight>();
            var addF32 = new Dictionary<string, Tensor>();

            foreach (var (ok, _, qw, fw) in toMove)
            {
                string nk = RemapKey(ok, out bool skip, out int _);
                if (skip) continue;
                if (nk == null || nk == ok) { if (qw != null) addQuant[nk ?? ok] = qw; else addF32[nk ?? ok] = fw; }
                else { if (qw != null) addQuant[nk] = qw; else addF32[nk] = fw; }
            }

            _quantWeights.Clear();
            foreach (var kv in addQuant) _quantWeights[kv.Key] = kv.Value;
            _weights.Clear();
            foreach (var kv in addF32) _weights[kv.Key] = kv.Value;

            // Now split qkv.weight into to_q, to_k, to_v (3 sub-views into the same quantized data).
            SplitQkv("layers.");
            SplitQkv("noise_refiner.");
            SplitQkv("context_refiner.");
        }

        private void SplitQkv(string prefix)
        {
            int dim = Dim;
            for (int i = 0; ; i++)
            {
                string qkvKey = $"{prefix}{i}.attention.qkv.weight";
                if (_quantWeights.TryGetValue(qkvKey, out var qw))
                {
                    // ne1=out, ne0=in. For qkv, ne1=3*dim, ne0=dim.
                    long ne0 = qw.Ne0, ne1 = qw.Ne1;
                    long totalBytes = qw.RawBytes;
                    IntPtr data = qw.Data;
                    if (ne1 != 3 * dim || ne0 != dim) throw new InvalidOperationException($"Unexpected qkv shape: ne0={ne0} ne1={ne1}");
                    long rowBytes = totalBytes / ne1;
                    for (int p = 0; p < 3; p++)
                    {
                        long offset = p * dim * rowBytes;
                        string partKey = $"{prefix}{i}.attention.{(p == 0 ? "to_q" : p == 1 ? "to_k" : "to_v")}.weight";
                        IntPtr partPtr = new IntPtr(data.ToInt64() + offset);
                        var view = QuantizedWeight.CreateExternalView(partPtr, dim * rowBytes, qw.GgmlType, ne0, dim, qw);
                        _quantWeights[partKey] = view;
                    }
                    _quantWeights.Remove(qkvKey);
                }
                else if (_weights.TryGetValue(qkvKey, out var qwF32))
                {
                    // F32 QKV weight: split into to_q/to_k/to_v as F32 tensors
                    long n0 = qwF32.Sizes[0], n1 = qwF32.Sizes[1];  // [3*dim, dim] for F32
                    if (n0 != 3 * dim || n1 != dim) throw new InvalidOperationException($"Unexpected F32 qkv shape: [{n0},{n1}]");
                    int perPart = dim;
                    long totalElems = qwF32.ElementCount();
                    for (int p = 0; p < 3; p++)
                    {
                        string partKey = $"{prefix}{i}.attention.{(p == 0 ? "to_q" : p == 1 ? "to_k" : "to_v")}.weight";
                        // F32 tensor: narrow along the first dimension
                        using var part = qwF32.Narrow(0, p * perPart, perPart);
                        Tensor partCopy = new Tensor(_allocator, DType.Float32, perPart, dim);
                        unsafe
                        {
                            float* dst = TensorComputePrimitives.GetFloatPointer(partCopy);
                            float* src = TensorComputePrimitives.GetFloatPointer(part);
                            Buffer.MemoryCopy(src, dst, (long)perPart * dim * 4, (long)perPart * dim * 4);
                        }
                        _weights[partKey] = partCopy;
                    }
                    _weights.Remove(qkvKey);
                }
                else break;
            }
        }

        // Map a raw GGUF key to our diffusers-style name. Returns null if already correct, "skip" to skip.
        private static string? RemapKey(string name, out bool skip, out int /*unused*/ _)
        {
            skip = false; _ = 0;
            // Map x_embedder -> all_x_embedder.2-1
            if (name == "x_embedder.weight") return "all_x_embedder.2-1.weight";
            if (name == "x_embedder.bias") return "all_x_embedder.2-1.bias";
            // final_layer -> all_final_layer.2-1
            if (name.StartsWith("final_layer.")) return "all_final_layer.2-1." + name.Substring("final_layer.".Length);
            // noise_refiner / context_refiner / layers: keep as-is (our code uses same block prefix)
            return name;  // unchanged
        }

        // ModelBase abstract stubs — Z-Image DiT is NOT an autoregressive generator.
        public override float[] Forward(int[] tokens) => throw new NotSupportedException("ZImageDiT uses Forward(latent, ...), not Forward(tokens).");
        public override void ResetKVCache() { }

        // =====================================================================================
        // Public entry: forward over a batch-of-1 latent + caption embedding.
        //   latent: flat F32 [16, 1, H_lat, W_lat] (the unsqueezed noise/prediction)
        //   tNorm: normalized timestep in [0,1] (pipeline feeds (1000 - t)/1000; DiT multiplies by TScale)
        //   capFeat: caption embedding flat F32 [capSeq, CapFeatDim], padding already stripped
        // Returns: flat F32 [16, 1, H_lat, W_lat] model output (NOT sign-flipped; pipeline negates).
        // =====================================================================================
        public float[] Forward(float[] latent, int hLat, int wLat, float tNorm, float[] capFeat, int capSeq)
        {
            // ---- timestep embedding -> [1, 256] adaln_input ----
            float[] adalnInput = TimestepEmbedder(tNorm * TScale);   // [AdalnEmbedDim]

            // ---- patchify image + build per-axis position ids + pad to multiple of SeqMultiOf ----
            PatchResult pr = PatchifyAndEmbed(latent, hLat, wLat, capFeat, capSeq);

            // ---- embed image tokens: Linear (64 -> Dim) over all real+pad tokens ----
            float[] patchFeat = new float[pr.ImageTokenCount * PatchInDim];
            BuildPatchFeatures(latent, hLat, wLat, pr, patchFeat);
            float[] xFlat = LinearRows(patchFeat, pr.ImageTokenCount, PatchInDim, "all_x_embedder." + PatchKey + ".weight", "all_x_embedder." + PatchKey + ".bias");
            // overwrite pad positions with learned x_pad_token
            OverwritePadTokens(xFlat, pr.ImageTokenCount, pr.ImagePadLen, "x_pad_token");

            // NAN check after image embed
            bool xNan = false; for (int i = 0; i < Math.Min(10, xFlat.Length); i++) if (float.IsNaN(xFlat[i])) { xNan = true; break; }
            if (xNan) Console.Error.WriteLine($"[nan] xFlat has NaN! first 6: {xFlat[0]:G6} {xFlat[1]:G6} {xFlat[2]:G6} {xFlat[3]:G6} {xFlat[4]:G6} {xFlat[5]:G6} ;latent0={latent[0]:G4}");

            // ---- caption embedder: RMSNorm(CapFeatDim) then Linear(CapFeatDim -> Dim) ----
            float[] capProj = new float[pr.CapTokenCount * Dim];
            Array.Copy(pr.CapPadded, capProj, pr.CapPadded.Length);
            CapEmbedderInPlace(capProj, pr.CapTokenCount);

            // ---- build RoPE freqs (cos/sin per token) for image and caption using their pos ids ----
            float[,] xCosSin = BuildCosSinForIds(pr.ImagePosIds, pr.ImageTokenCount);   // [token, 2*half]
            float[,] capCosSin = BuildCosSinForIds(pr.CapPosIds, pr.CapTokenCount);

            // ---- attention masks: 1.0 for real tokens, 0 for pad; converted to additive -inf later ----
            float[] xMask = BuildPadMask(pr.ImageTokenCount, pr.ImageRealLen);
            float[] capMask = BuildPadMask(pr.CapTokenCount, pr.CapRealLen);

            // ---- run image through noise_refiner (2 modulated blocks) ----
            for (int li = 0; li < NumRefinerLayers; li++)
                TransformerBlockModulated(xFlat, pr.ImageTokenCount, xMask, xCosSin, pr.ImagePosIds, adalnInput, "noise_refiner." + li);

            // ---- run caption through context_refiner (2 non-modulated blocks) ----
            for (int li = 0; li < NumRefinerLayers; li++)
                TransformerBlockPlain(capProj, pr.CapTokenCount, capMask, capCosSin, pr.CapPosIds, "context_refiner." + li);

            // ---- unify: per sample cat([image_real, caption_real]) with continuous pos ids ----
            int unifiedLen = pr.ImageRealLen + pr.CapRealLen;
            // pad unified to multiple of SeqMultiOf (Python pad_sequence pads to max in batch; batch=1 -> no extra pad, but keep real length)
            float[] unified = new float[unifiedLen * Dim];
            // image real tokens first
            Buffer.BlockCopy(xFlat, 0, unified, 0, pr.ImageRealLen * Dim * 4);
            // caption real tokens after
            Buffer.BlockCopy(capProj, 0, unified, pr.ImageRealLen * Dim * 4, pr.CapRealLen * Dim * 4);

            // unified RoPE cos/sin: concatenate the real portions
            float[,] unifiedCosSin = new float[unifiedLen, 2 * (HeadDim / 2)];
            CopyCosSinRange(xCosSin, 0, unifiedCosSin, 0, pr.ImageRealLen);
            CopyCosSinRange(capCosSin, 0, unifiedCosSin, pr.ImageRealLen, pr.CapRealLen);

            float[] unifiedMask = new float[unifiedLen];
            for (int i = 0; i < unifiedLen; i++) unifiedMask[i] = 1f;   // all real, no pad

            // unified NaN check
            bool uNan = false; for (int i = 0; i < Math.Min(5, unifiedLen); i++) if (float.IsNaN(unified[i])) uNan = true;
            bool xNan2 = false; for (int i = 0; i < Math.Min(5, xFlat.Length); i++) if (float.IsNaN(xFlat[i])) xNan2 = true;
            bool cNan = false; for (int i = 0; i < Math.Min(5, capProj.Length); i++) if (float.IsNaN(capProj[i])) cNan = true;
            bool aNan = false; for (int i = 0; i < Math.Min(5, adalnInput.Length); i++) if (float.IsNaN(adalnInput[i])) aNan = true;
            if (uNan) Console.Error.WriteLine($"[nan] unified has NaN! xNan={xNan2} cNan={cNan} aNan={aNan} first.x={xFlat[0]:G6} first.c={capProj[0]:G6} first.a={adalnInput[0]:G6} first.u={unified[0]:G6}");
            if (float.IsNaN(adalnInput[0])) Console.Error.WriteLine($"[nan] adalnInput is NaN! first 6: {adalnInput[0]:G6} {adalnInput[1]:G6} {adalnInput[2]:G6} {adalnInput[3]:G6} {adalnInput[4]:G6} {adalnInput[5]:G6}");

            // unified pos ids: image-real rows then caption-real rows (concat along axis 0)
            int[,] unifiedPosIds = new int[unifiedLen, 3];
            for (int i = 0; i < pr.ImageRealLen; i++)
            { unifiedPosIds[i, 0] = pr.ImagePosIds[i, 0]; unifiedPosIds[i, 1] = pr.ImagePosIds[i, 1]; unifiedPosIds[i, 2] = pr.ImagePosIds[i, 2]; }
            for (int i = 0; i < pr.CapRealLen; i++)
            { int r = pr.ImageRealLen + i; unifiedPosIds[r, 0] = pr.CapPosIds[i, 0]; unifiedPosIds[r, 1] = pr.CapPosIds[i, 1]; unifiedPosIds[r, 2] = pr.CapPosIds[i, 2]; }

            // ---- 30 main modulated blocks ----
            for (int li = 0; li < NumLayers_; li++)
            {
                if (li < 3) Console.Error.WriteLine($"[nan] before block {li}: unified[0]={unified[0]:G6} NAN={float.IsNaN(unified[0])}");
                TransformerBlockModulated(unified, unifiedLen, unifiedMask, unifiedCosSin, unifiedPosIds, adalnInput, "layers." + li);
                if (li < 3) Console.Error.WriteLine($"[nan] after  block {li}: unified[0]={unified[0]:G6} NAN={float.IsNaN(unified[0])}");
            }

            // ---- FinalLayer: SiLU(temb)->Linear(256->Dim) gives scale; LayerNorm(no affine)*scale; Linear(Dim->16) ----
            FinalLayerInPlace(unified, unifiedLen, adalnInput);

            // ---- unpatchify: take first ImageRealLen tokens, reshape back to [16,1,H_lat,W_lat] ----
            return Unpatchify(unified, unifiedLen, pr, hLat, wLat);
        }

        // ---- patchify bookkeeping (no projection) ----
        private sealed class PatchResult
        {
            public int FTokens, HTokens, WTokens;     // patch grid dims
            public int ImageRealLen;                    // F*H*W tokens (pre-pad)
            public int ImagePadLen;                     // pad to multiple of SeqMultiOf
            public int ImageTokenCount;                 // ImageRealLen + ImagePadLen
            public int CapRealLen;
            public int CapPadLen;
            public int CapTokenCount;
            public int[,] ImagePosIds;                  // [ImageTokenCount, 3]
            public int[,] CapPosIds;                    // [CapTokenCount, 3]
            public float[] CapPadded;                   // [CapTokenCount * CapFeatDim] (last real row repeated)
        }

        private PatchResult PatchifyAndEmbed(float[] latent, int hLat, int wLat, float[] capFeat, int capSeq)
        {
            int pF = FPatchSize, pH = PatchSize, pW = PatchSize;
            int F = 1;
            int H = hLat, W = wLat;
            int fT = F / pF, hT = H / pH, wT = W / pW;

            var pr = new PatchResult { FTokens = fT, HTokens = hT, WTokens = wT };

            // ---- caption padding to multiple of SeqMultiOf ----
            pr.CapRealLen = capSeq;
            pr.CapPadLen = ((-capSeq) % SeqMultiOf + SeqMultiOf) % SeqMultiOf;
            pr.CapTokenCount = capSeq + pr.CapPadLen;
            pr.CapPadded = new float[pr.CapTokenCount * CapFeatDim];
            Buffer.BlockCopy(capFeat, 0, pr.CapPadded, 0, capSeq * CapFeatDim * 4);
            // repeat last real caption row into pad region (Python: cap_feat[-1:].repeat(pad,1))
            if (pr.CapPadLen > 0)
            {
                for (int p = 0; p < pr.CapPadLen; p++)
                    Buffer.BlockCopy(capFeat, (capSeq - 1) * CapFeatDim * 4,
                                     pr.CapPadded, (capSeq + p) * CapFeatDim * 4, CapFeatDim * 4);
            }
            // caption pos ids: start (1,0,0), spans [CapTokenCount] on axis 0
            pr.CapPosIds = new int[pr.CapTokenCount, 3];
            for (int i = 0; i < pr.CapTokenCount; i++) { pr.CapPosIds[i, 0] = 1 + i; pr.CapPosIds[i, 1] = 0; pr.CapPosIds[i, 2] = 0; }

            // ---- image patchify: latent is laid out (C_in_packed=16, F=1, H, W). The 16 channels are
            // (C=4) grouped as (C, pF, pH, pW) ordering per the DiT's reshape. Build tokens in the
            // permutation (F_t, H_t, W_t, pF, pH, pW, C) flattened to (pF*pH*pW*C=16) features. ----
            pr.ImageRealLen = fT * hT * wT;
            pr.ImagePadLen = ((-pr.ImageRealLen) % SeqMultiOf + SeqMultiOf) % SeqMultiOf;
            pr.ImageTokenCount = pr.ImageRealLen + pr.ImagePadLen;

            // image pos ids: real tokens start at (capSeq + capPad + 1, 0, 0); meshgrid over (fT,hT,wT)
            int imgStart0 = capSeq + pr.CapPadLen + 1;
            pr.ImagePosIds = new int[pr.ImageTokenCount, 3];
            int idx = 0;
            for (int fi = 0; fi < fT; fi++)
                for (int hi = 0; hi < hT; hi++)
                    for (int wi = 0; wi < wT; wi++)
                    {
                        pr.ImagePosIds[idx, 0] = imgStart0 + fi;
                        pr.ImagePosIds[idx, 1] = hi;
                        pr.ImagePosIds[idx, 2] = wi;
                        idx++;
                    }
            // pad positions get (0,0,0) — they'll be overwritten by x_pad_token and masked out
            for (int p = pr.ImageRealLen; p < pr.ImageTokenCount; p++)
            { pr.ImagePosIds[p, 0] = 0; pr.ImagePosIds[p, 1] = 0; pr.ImagePosIds[p, 2] = 0; }

            return pr;
        }

        // Build per-token patch feature rows from the (C=16, F=1, H, W) latent into patchFeat [tokenCount, 64].
        // Python: image.view(C, fT, pF, hT, pH, wT, pW).permute(1,3,5,2,4,6,0).reshape(token, pF*pH*pW*C).
        // Token feature order = (pF, pH, pW, C); with pF=1, that's (pH, pW, C). Each feature maps to
        // latent channel c at spatial (h=hi*pH+ph, w=wi*pW+pw), frame f=0.
        private static void BuildPatchFeatures(float[] latent, int hLat, int wLat, PatchResult pr, float[] patchFeat)
        {
            int pF = FPatchSize, pH = PatchSize, pW = PatchSize;
            int F = 1, H = hLat, W = wLat;
            int fT = pr.FTokens, hT = pr.HTokens, wT = pr.WTokens;
            int tok = 0;
            for (int fi = 0; fi < fT; fi++)
                for (int hi = 0; hi < hT; hi++)
                    for (int wi = 0; wi < wT; wi++)
                    {
                        int rowBase = tok * PatchInDim;
                        int f = 0;
                        for (int pf = 0; pf < pF; pf++)
                            for (int ph = 0; ph < pH; ph++)
                                for (int pw = 0; pw < pW; pw++)
                                    for (int c = 0; c < InChannels; c++)
                                    {
                                        int h = hi * pH + ph;
                                        int w = wi * pW + pw;
                                        patchFeat[rowBase + f] = LatentAt(latent, c, fi + pf, h, w, F, H, W);
                                        f++;
                                    }
                        tok++;
                    }
            // pad token rows: repeat last real token row
            for (int p = 0; p < pr.ImagePadLen; p++)
                Buffer.BlockCopy(patchFeat, (pr.ImageRealLen - 1) * PatchInDim * 4,
                                 patchFeat, (pr.ImageRealLen + p) * PatchInDim * 4, PatchInDim * 4);
        }

        private static float LatentAt(float[] latent, int ch, int f, int h, int w, int F, int H, int W)
        {
            // latent shape [InChannels=16, F, H, W], row-major
            long idx = ((long)ch * F + f) * H * W + (long)h * W + w;
            return latent[idx];
        }

        private static void LatentSet(float[] latent, int ch, int f, int h, int w, int F, int H, int W, float v)
        {
            long idx = ((long)ch * F + f) * H * W + (long)h * W + w;
            latent[idx] = v;
        }

        // inverse of BuildPatchFeatures: unified[0..imageRealLen] tokens (each 16 wide after FinalLayer) -> latent [16,1,H,W]
        private static float[] Unpatchify(float[] unified, int unifiedLen, PatchResult pr, int hLat, int wLat)
        {
            int pF = FPatchSize, pH = PatchSize, pW = PatchSize;
            int F = 1, H = hLat, W = wLat;
            int fT = pr.FTokens, hT = pr.HTokens, wT = pr.WTokens;
            float[] outLatent = new float[InChannels * F * H * W];
            int tok = 0;
            for (int fi = 0; fi < fT; fi++)
                for (int hi = 0; hi < hT; hi++)
                    for (int wi = 0; wi < wT; wi++)
                    {
                        int rowBase = tok * InChannels;
                        int f = 0;
                        for (int pf = 0; pf < pF; pf++)
                            for (int ph = 0; ph < pH; ph++)
                                for (int pw = 0; pw < pW; pw++)
                                    for (int c = 0; c < InChannels; c++)
                                    {
                                        int h = hi * pH + ph;
                                        int w = wi * pW + pw;
                                        LatentSet(outLatent, c, fi + pf, h, w, F, H, W, unified[rowBase + f]);
                                        f++;
                                    }
                        tok++;
                    }
            return outLatent;
        }

        // Linear via GGML quant matmul + optional F32 bias. Replaces the old Ops.Addmm-based Linear.
        private unsafe Tensor Linear(Tensor input, string weightName, string biasName)
        {
            Tensor result = LinearForward(input, weightName);
            if (biasName != null && _fw.TryGetValue(biasName, out var biasT))
            {
                int rows = (int)result.Sizes[0], outDim = (int)result.Sizes[1];
                float* rp = GetFloatPtr(result), bp = GetFloatPtr(biasT);
                for (int r = 0; r < rows; r++)
                    for (int d = 0; d < outDim; d++) rp[(long)r * outDim + d] += bp[d];
            }
            return result;
        }

        // y = x W^T + b over a flat [rows, inDim] array, returns flat [rows, outDim].
        private unsafe float[] LinearRows(float[] x, int rows, int inDim, string weightName, string biasName)
        {
            using Tensor xt = ToTensor(x, rows, inDim);
            using Tensor y = LinearForward(xt, weightName);
            if (biasName != null && _fw.TryGetValue(biasName, out var biasT))
            {
                int outDim = (int)y.Sizes[1];
                float* yp = GetFloatPtr(y), bp = GetFloatPtr(biasT);
                int obs = (int)y.ElementCount();
                for (int i = 0; i < obs; i += outDim)
                    for (int d = 0; d < outDim; d++) yp[i + d] += bp[d];
            }
            int outDim2 = (int)y.Sizes[1];
            return FromTensor(y, outDim2);
        }

        // =====================================================================================
        // Math helpers (host-pointer float[] kernels)
        // =====================================================================================

        // TimestepEmbedder: sinusoidal [cos, sin] (256) -> Linear(256->1024) -> SiLU -> Linear(1024->256)
        private float[] TimestepEmbedder(float t)
        {
            float[] freq = TimestepSinusoid(t, FreqEmbedDim);   // [256], cos-then-sin
            using Tensor f0 = ToTensor(freq, 1, FreqEmbedDim);
            using Tensor h1 = LinearForward(f0, "t_embedder.mlp.0.weight");  // [1,1024]
            if (_fw.TryGetValue("t_embedder.mlp.0.bias", out var b0))
            { float* bp = GetFloatPtr(b0); float* hp = GetFloatPtr(h1); for (int i = 0; i < 1024; i++) hp[i] += bp[i]; }
            SiluInPlace(h1);
            using Tensor t1 = LinearForward(h1, "t_embedder.mlp.2.weight");   // [1,256]
            if (_fw.TryGetValue("t_embedder.mlp.2.bias", out var b2))
            { float* bp = GetFloatPtr(b2); float* hp = GetFloatPtr(t1); for (int i = 0; i < 256; i++) hp[i] += bp[i]; }
            return FromTensor(t1, FreqEmbedDim);
        }

        // static timestep_embedding: cat([cos(args), sin(args)], dim=-1), dim even -> no zero pad
        private static float[] TimestepSinusoid(float t, int dim)
        {
            int half = dim / 2;
            float[] emb = new float[dim];
            for (int i = 0; i < half; i++)
            {
                float freq = MathF.Exp(-MathF.Log(MaxPeriod) * i / half);
                float a = t * freq;
                emb[i] = MathF.Cos(a);
                emb[half + i] = MathF.Sin(a);
            }
            return emb;
        }

        private unsafe void OverwritePadTokens(float[] x, int tokenCount, int padLen, string paramName)
        {
            if (padLen <= 0) return;
            float[] pad;
            // x_pad_token might be quantized (in _quantWeights) or F32 (in _weights after F16→F32 dequant).
            // The GGUF key is bare "x_pad_token" (no ".weight" suffix).
            if (_quantWeights.TryGetValue(paramName, out var qPad))
            {
                pad = DequantizeWeight1d(qPad, Dim);
            }
            else if (_fw.TryGetValue(paramName, out var fwPad))
            {
                pad = TensorToFloatArray(fwPad);
            }
            else
            {
                // Fallback with ".weight" suffix
                string lookup = paramName + ".weight";
                pad = TensorToFloatArray(_fw[lookup]);
            }
            int realLen = tokenCount - padLen;
            fixed (float* xp = x, pp = pad)
                for (int p = 0; p < padLen; p++)
                {
                    float* dst = xp + (long)(realLen + p) * Dim;
                    for (int d = 0; d < Dim; d++) dst[d] = pp[d];
                }
        }

        // Dequantize a 1D quantized weight into float[ne1]. Used for x_pad_token etc.
        private static unsafe float[] DequantizeWeight1d(QuantizedWeight qw, int dim)
        {
            float[] result = new float[dim];
            fixed (float* dst = result)
            {
                NativeDequant.DequantizeToFloat32Native(qw.GgmlType, qw.Data, new IntPtr(dst), dim);
            }
            return result;
        }

        // cap_embedder = Sequential(RMSNorm(CapFeatDim), Linear(CapFeatDim -> Dim))
        private unsafe void CapEmbedderInPlace(float[] capProj, int tokenCount)
        {
            // RMSNorm over CapFeatDim
            Tensor wnT = _fw["cap_embedder.0.weight"];   // RMSNorm weight [CapFeatDim]
            float* wp = GetFloatPtr(wnT);
            fixed (float* cp = capProj)
            {
                for (int t = 0; t < tokenCount; t++)
                {
                    float* row = cp + (long)t * CapFeatDim;
                    double sumsq = 0;
                    for (int d = 0; d < CapFeatDim; d++) sumsq += (double)row[d] * row[d];
                    double inv = 1.0 / Math.Sqrt(sumsq / CapFeatDim + NormEps);
                    for (int d = 0; d < CapFeatDim; d++) row[d] = (float)(row[d] * inv * wp[d]);
                }
            }
            // Linear(CapFeatDim -> Dim) into a new buffer, copy back (capProj is sized [tokenCount*Dim])
            using Tensor ct = ToTensor(capProj, tokenCount, CapFeatDim);
            using Tensor y = LinearForward(ct, "cap_embedder.1.weight");  // [tokenCount, Dim]
            // bias
            if (_fw.TryGetValue("cap_embedder.1.bias", out var capBias))
            {
                int outDim2 = (int)y.Sizes[1];
                float* yp = GetFloatPtr(y), bp = GetFloatPtr(capBias);
                for (int r = 0; r < tokenCount; r++)
                    for (int d = 0; d < outDim2; d++) yp[(long)r * outDim2 + d] += bp[d];
            }
            fixed (float* dst = capProj)
            {
                float* yp = TensorComputePrimitives.GetFloatPointer(y);
                long n = (long)tokenCount * Dim;
                for (long i = 0; i < n; i++) dst[i] = yp[i];
            }
        }

        // RMSNorm over the last (Dim) axis, with learnable weight. x: [tokenCount, Dim].
        private unsafe void RmsNormInPlace(float[] x, int tokenCount, string weightName)
        {
            Tensor wt = _fw[weightName];
            float* wp = GetFloatPtr(wt);
            fixed (float* xp = x)
            {
                for (int t = 0; t < tokenCount; t++)
                {
                    float* row = xp + (long)t * Dim;
                    double sumsq = 0;
                    for (int d = 0; d < Dim; d++) sumsq += (double)row[d] * row[d];
                    double inv = 1.0 / Math.Sqrt(sumsq / Dim + NormEps);
                    for (int d = 0; d < Dim; d++) row[d] = (float)(row[d] * inv * wp[d]);
                }
            }
        }

        private unsafe void SiluInPlace(Tensor t)
        {
            float* p = TensorComputePrimitives.GetFloatPointer(t);
            long n = t.ElementCount();
            for (long i = 0; i < n; i++) p[i] = p[i] / (1f + MathF.Exp(-p[i]));
        }

        // =====================================================================================
        // Transformer block (modulated / plain)
        // =====================================================================================

        // Modulated block (noise_refiner, main layers): AdaLN-zero. Tensor-internal: RMSNorm via
        // Ops.RMSNorm, SwiGLU via Ops.SiLUMul, modulation via Ops Mul/Tanh/Add — all dispatch to the
        // native CUDA kernels on GPU (and CPU handlers otherwise). RoPE/attention QKV-extract stays host.
        private unsafe void TransformerBlockModulated(float[] x, int tokenCount, float[] mask, float[,] cosSin, int[,] posIds, float[] adalnInput, string prefix)
        {
            // mod = Linear(256 -> 4*Dim) directly on adaln_input (no SiLU inside block adaLN).
            using Tensor adT = ToTensor(adalnInput, 1, AdalnEmbedDim);
            using Tensor modT = Linear(adT, prefix + ".adaLN_modulation.0.weight", prefix + ".adaLN_modulation.0.bias"); // [1, 4*Dim]
            float[] mod = FromTensor(modT, 4 * Dim);

            using Tensor xT = ToTensor(x, tokenCount, Dim);

            // ---- attention sub-layer ----
            using Tensor n1 = RmsNormTensor(xT, tokenCount, Dim, prefix + ".attention_norm1");
            using Tensor scaled = ModScale(n1, tokenCount, mod, 0);   // normed * (1 + scale_msa)
            using Tensor attnOut = AttentionT(scaled, tokenCount, mask, cosSin, posIds, prefix + ".attention");
            using Tensor n2 = RmsNormTensor(attnOut, tokenCount, Dim, prefix + ".attention_norm2");
            using Tensor x1 = ModGatedAdd(xT, n2, tokenCount, mod, Dim);  // x + tanh(gate_msa)*n2

            // ---- mlp sub-layer ----
            using Tensor n3 = RmsNormTensor(x1, tokenCount, Dim, prefix + ".ffn_norm1");
            using Tensor scaled2 = ModScale(n3, tokenCount, mod, 2 * Dim);
            // Use float[] FeedForward (managed SiLU) to avoid GGML SiLUMul Inf issue
            float[] ffFlat = FromTensor(scaled2, Dim);
            float[] ffOut = FeedForward(ffFlat, tokenCount, prefix + ".feed_forward");
            using Tensor mlp = ToTensor(ffOut, tokenCount, Dim);
            using Tensor n4 = RmsNormTensor(mlp, tokenCount, Dim, prefix + ".ffn_norm2");
            using Tensor x2 = ModGatedAdd(x1, n4, tokenCount, mod, 3 * Dim);

            CopyTo(x2, x, tokenCount * Dim);
        }

        // Non-modulated block (context_refiner). Tensor-internal like the modulated block.
        private unsafe void TransformerBlockPlain(float[] x, int tokenCount, float[] mask, float[,] cosSin, int[,] posIds, string prefix)
        {
            using Tensor xT = ToTensor(x, tokenCount, Dim);

            using Tensor n1 = RmsNormTensor(xT, tokenCount, Dim, prefix + ".attention_norm1");
            using Tensor attnOut = AttentionT(n1, tokenCount, mask, cosSin, posIds, prefix + ".attention");
            using Tensor n2 = RmsNormTensor(attnOut, tokenCount, Dim, prefix + ".attention_norm2");
            using Tensor x1 = ModPlainAdd(xT, n2, tokenCount);

            using Tensor n3 = RmsNormTensor(x1, tokenCount, Dim, prefix + ".ffn_norm1");
            using Tensor mlp = FeedForwardTensor(n3, tokenCount, prefix + ".feed_forward");
            using Tensor n4 = RmsNormTensor(mlp, tokenCount, Dim, prefix + ".ffn_norm2");
            using Tensor x2 = ModPlainAdd(x1, n4, tokenCount);

            CopyTo(x2, x, tokenCount * Dim);
        }

        private static unsafe void CopyTo(Tensor src, float[] dst, int count)
        {
            float* p = TensorComputePrimitives.GetFloatPointer(src);
            fixed (float* d = dst)
                for (int i = 0; i < count; i++) d[i] = p[i];
        }

        // NOTE: RMSNorm and SwiGLU remain host float[] kernels for now. Making them run on the GPU
        // requires tensor-ifying the whole block (RmsNormTensor/FeedForwardTensor + GetWeightTensor
        // helpers below) so the activations stay on-device across the block — a per-call tensor wrap
        // around the existing float[] path would ADD a host round-trip and be slower. The helpers are
        // kept here as the starting point for that follow-up; they are unused until the block is
        // converted. See the plan's "Item 3" follow-up note.
        private Tensor RmsNormTensor(Tensor src, int tokenCount, int dim, string weightName)
        {
            Tensor alpha = GetWeightTensor(weightName, dim);
            // Alpha may be on a different allocator (CpuAllocator inside ModelBase weights).
            // If it's not on this allocator, copy the F32 data via direct pointer access.
            if (!ReferenceEquals(alpha.Allocator, _allocator))
            {
                Tensor alphaCopy = new Tensor(_allocator, DType.Float32, dim);
                unsafe
                {
                    float* dst = TensorComputePrimitives.GetFloatPointer(alphaCopy);
                    float* srcP = TensorComputePrimitives.GetFloatPointer(alpha);
                    Buffer.MemoryCopy(srcP, dst, dim * 4, dim * 4);
                }
                alpha = alphaCopy;
            }
            Tensor result = new Tensor(_allocator, DType.Float32, tokenCount, dim);
            return Ops.RMSNorm(result, src, alpha, null, NormEps);
        }

        private Tensor FeedForwardTensor(Tensor x, int tokenCount, string prefix)
        {
            using Tensor a = Linear(x, prefix + ".w1.weight", null);
            using Tensor b = Linear(x, prefix + ".w3.weight", null);
            Tensor gate = new Tensor(_allocator, DType.Float32, tokenCount, FfnHidden);
            Ops.SiLUMul(gate, a, b);
            using Tensor g = gate;
            return Linear(g, prefix + ".w2.weight", null);
        }

        private readonly Dictionary<string, Tensor> _weightTensorCache = new();

        private Tensor GetWeightTensor(string name, int dim)
        {
            // Keys in _fw include ".weight" suffix (e.g. "noise_refiner.0.attention_norm1.weight").
            // If caller passed bare name without ".weight", append it.
            string lookupKey = name.EndsWith(".weight") ? name : name + ".weight";
            if (!_weightTensorCache.TryGetValue(lookupKey, out Tensor t))
            {
                t = _fw[lookupKey];
                _weightTensorCache[lookupKey] = t;
            }
            return t;
        }

        // If the tensor's allocator differs from _allocator (e.g. a CPU F32 weight with a GgmlAllocator),
        // copy it onto the target allocator using raw pointer access. Otherwise return the same tensor
        // (caller must dispose the returned reference — use "using var x = RefOrCopy(t);" pattern).
        private Tensor RefOrCopy(Tensor t)
        {
            if (!ReferenceEquals(t.Allocator, _allocator))
            {
                Tensor copy = new Tensor(_allocator, DType.Float32, t.Sizes);
                unsafe
                {
                    float* dst = TensorComputePrimitives.GetFloatPointer(copy);
                    float* src = TensorComputePrimitives.GetFloatPointer(t);
                    long byteCount = t.ElementCount() * 4;
                    Buffer.MemoryCopy(src, dst, byteCount, byteCount);
                }
                return copy;
            }
            return t;
        }

        // ---- tensor modulation helpers (run on-device via Ops.* on both backends) ----

        // result [tokenCount, Dim] = normed * (1 + scale[off..off+Dim])  (scale broadcast across rows)
        private unsafe Tensor ModScale(Tensor normed, int tokenCount, float[] mod, int off)
        {
            Tensor result = new Tensor(_allocator, DType.Float32, tokenCount, Dim);
            using Tensor scaleT = RepeatRow(mod, off, Dim, tokenCount);   // [tokenCount, Dim] = 1+scale per row
            Ops.Mul(result, normed, scaleT);
            return result;
        }

        // x += tanh(gate[off..]) * y  ->  x + Tanh(gateExpanded) * y, all tensor ops.
        private unsafe Tensor ModGatedAdd(Tensor x, Tensor y, int tokenCount, float[] mod, int off)
        {
            using Tensor gateExp = RepeatRow(mod, off, Dim, tokenCount);   // raw gate
            Tensor tanhGate = new Tensor(_allocator, DType.Float32, tokenCount, Dim);
            Ops.Tanh(tanhGate, gateExp);
            using Tensor tg = tanhGate;
            Tensor gy = new Tensor(_allocator, DType.Float32, tokenCount, Dim);
            Ops.Mul(gy, tg, y);
            using Tensor g = gy;
            Tensor result = new Tensor(_allocator, DType.Float32, tokenCount, Dim);
            Ops.Add(result, x, g);
            return result;
        }

        private unsafe Tensor ModPlainAdd(Tensor x, Tensor y, int tokenCount)
        {
            Tensor result = new Tensor(_allocator, DType.Float32, tokenCount, Dim);
            Ops.Add(result, x, y);
            return result;
        }

        // Build [rows, width] where every row = baseAdd + src[off..off+width]. Used to broadcast
        // AdaLN scale/gate per-feature across all tokens.
        private unsafe Tensor RepeatRow(float[] src, int off, int width, int rows)
        {
            float[] row = new float[width];
            for (int d = 0; d < width; d++) row[d] = src[off + d];
            Tensor t = new Tensor(_allocator, DType.Float32, rows, width);
            float* p = TensorComputePrimitives.GetFloatPointer(t);
            for (int r = 0; r < rows; r++)
            {
                float* dst = p + (long)r * width;
                fixed (float* s = row) Buffer.MemoryCopy(s, dst, width * 4, width * 4);
            }
            return t;
        }

        private static unsafe void ScaleRows(float[] x, int tokenCount, float[] scale, int off, float baseAdd)
        {
            fixed (float* xp = x, sp = scale)
                for (int t = 0; t < tokenCount; t++)
                {
                    float* row = xp + (long)t * Dim;
                    for (int d = 0; d < Dim; d++) row[d] = row[d] * (baseAdd + sp[off + d]);
                }
        }

        // x += tanh(gate[off+d]) * y   (gate applied per-feature)
        private static unsafe void AxpyGated(float[] x, float[] y, int tokenCount, float[] gate, int off)
        {
            fixed (float* xp = x, yp = y, gp = gate)
                for (int t = 0; t < tokenCount; t++)
                {
                    float* xr = xp + (long)t * Dim;
                    float* yr = yp + (long)t * Dim;
                    for (int d = 0; d < Dim; d++) xr[d] += MathF.Tanh(gp[off + d]) * yr[d];
                }
        }

        private static unsafe void AxpyPlain(float[] x, float[] y, int tokenCount)
        {
            fixed (float* xp = x, yp = y)
            {
                long n = (long)tokenCount * Dim;
                for (long i = 0; i < n; i++) xp[i] += yp[i];
            }
        }

        // GQA + QK-RMSNorm + 3-axis RoPE + SDPA(additive mask). Returns [tokenCount, Dim].
        // Tensor-in/tensor-out attention (keeps QKV projection + to_out on-device; RoPE on host).
        private unsafe Tensor AttentionT(Tensor ht, int tokenCount, float[] mask, float[,] cosSin, int[,] posIds, string prefix)
        {
            using Tensor q = Linear(ht, prefix + ".to_q.weight", null);    // [N, Dim]
            using Tensor k = Linear(ht, prefix + ".to_k.weight", null);
            using Tensor v = Linear(ht, prefix + ".to_v.weight", null);

            bool isCuda = _allocator is TensorSharp.Cuda.CudaAllocator;
            float[] outArr;
            if (isCuda)
            {
                // Q/K as [N, heads, headDim]; apply fused QK-RMSNorm + 3-axis RoPE on-device (in place).
                EnsureRopeDeviceTables();
                using Tensor qR = q.View(tokenCount, NumHeads, HeadDim);
                using Tensor kR = k.View(tokenCount, NumHeads, HeadDim);
                using Tensor nqW = GetWeightTensor(prefix + ".norm_q.weight", HeadDim);
                using Tensor nkW = GetWeightTensor(prefix + ".norm_k.weight", HeadDim);
                // Ensure weight tensors live on the target allocator (GgmlAllocator)
                Tensor qwNorm = RefOrCopy(nqW);
                Tensor kwNorm = RefOrCopy(nkW);
                using (qwNorm) using (kwNorm)
                {
                    using Tensor posT = ToPosIdsTensor(posIds, tokenCount);
                    TensorSharp.Cuda.CudaFusedOps.TryQkNormRope3axis(qR, qwNorm,
                        _ropeCosT[0], _ropeSinT[0], RopeAxesLens[0],
                        _ropeCosT[1], _ropeSinT[1], RopeAxesLens[1],
                        _ropeCosT[2], _ropeSinT[2], RopeAxesLens[2],
                        posT, HeadDim, NormEps);
                    TensorSharp.Cuda.CudaFusedOps.TryQkNormRope3axis(kR, kwNorm,
                        _ropeCosT[0], _ropeSinT[0], RopeAxesLens[0],
                        _ropeCosT[1], _ropeSinT[1], RopeAxesLens[1],
                        _ropeCosT[2], _ropeSinT[2], RopeAxesLens[2],
                        posT, HeadDim, NormEps);
                }

                // qR/kR now hold [N, heads, headDim] post-RoPE; view as [1,N,heads,headDim] for SDPA.
                using Tensor qt = qR.View(1L, tokenCount, NumHeads, HeadDim);
                using Tensor kt = kR.View(1L, tokenCount, NumHeads, HeadDim);
                using Tensor vt = v.View(1L, tokenCount, NumHeads, HeadDim);
                using Tensor maskT = BuildSdpaMask(tokenCount, mask);
                using Tensor attn = Ops.ScaledDotProductAttention(null, qt, kt, vt, maskT, 1f / MathF.Sqrt(HeadDim));
                outArr = FromTensor(attn, Dim);
            }
            else
            {
                float[] qArr = FromTensor(q, Dim);
                float[] kArr = FromTensor(k, Dim);
                float[] vArr = FromTensor(v, Dim);
                // GGUF uses q_norm/k_norm naming; code uses norm_q/norm_k. Try both.
                string qNormKey = prefix + ".norm_q.weight";
                if (!_fw.ContainsKey(qNormKey)) qNormKey = prefix + ".q_norm.weight";
                string kNormKey = prefix + ".norm_k.weight";
                if (!_fw.ContainsKey(kNormKey)) kNormKey = prefix + ".k_norm.weight";
                QkRmsNormRope(qArr, tokenCount, cosSin, qNormKey);
                QkRmsNormRope(kArr, tokenCount, cosSin, kNormKey);
                outArr = SdpaForward(qArr, kArr, vArr, tokenCount, mask);
            }

            using Tensor ot = ToTensor(outArr, tokenCount, Dim);
            // GGUF uses "out.weight" for the attention output projection (not "to_out.0.weight").
            string outWeightName = prefix + ".out.weight";
            if (!_quantWeights.ContainsKey(outWeightName) && !_weights.ContainsKey(outWeightName))
                outWeightName = prefix + ".to_out.0.weight";
            return Linear(ot, outWeightName, null);   // [N, Dim]
        }

        private unsafe Tensor ToPosIdsTensor(int[,] posIds, int tokenCount)
        {
            // flatten [tokenCount,3] row-major into an int32 tensor [tokenCount*3]
            int[] flat = new int[tokenCount * 3];
            for (int t = 0; t < tokenCount; t++) { flat[t * 3] = posIds[t, 0]; flat[t * 3 + 1] = posIds[t, 1]; flat[t * 3 + 2] = posIds[t, 2]; }
            Tensor t_ = new Tensor(_allocator, DType.Int32, (long)tokenCount * 3);
            int* p = (int*)TensorComputePrimitives.GetStoragePointer(t_);
            fixed (int* s = flat) Buffer.MemoryCopy(s, p, flat.Length * 4, flat.Length * 4);
            return t_;
        }

        // Build the additive SDPA mask [1, heads, seq, seq]: 0 at real (key/query) positions,
        // -inf where either query or key is a pad token. Replaces the per-head broadcast the host
        // SdpaForward applied via the mask[k]==0 / mask[i]==0 guards.
        private unsafe Tensor BuildSdpaMask(int tokenCount, float[] mask)
        {
            Tensor m = new Tensor(_allocator, DType.Float32, 1, NumHeads, tokenCount, tokenCount);
            float* p = TensorComputePrimitives.GetFloatPointer(m);
            const float negInf = -3.0e38f;   // CUDA softmax safe lower bound (>-FLT_MAX)
            for (int h = 0; h < NumHeads; h++)
            {
                float* hm = p + (long)h * tokenCount * tokenCount;
                for (int i = 0; i < tokenCount; i++)
                {
                    float* row = hm + (long)i * tokenCount;
                    float baseVal = mask[i] > 0f ? 0f : negInf;
                    for (int j = 0; j < tokenCount; j++)
                        row[j] = (mask[j] > 0f) ? baseVal : negInf;
                }
            }
            return m;
        }

        // reshape q to [N, heads, headDim]; per-head RMSNorm; apply 3-axis RoPE using cosSin[token].
        private unsafe void QkRmsNormRope(float[] qkv, int tokenCount, float[,] cosSin, string weightName)
        {
            Tensor wT = _fw[weightName];   // [headDim]
            float* wp = GetFloatPtr(wT);
            int half = HeadDim / 2;
            fixed (float* qp = qkv)
            {
                for (int t = 0; t < tokenCount; t++)
                {
                    float* tokenBase = qp + (long)t * Dim;   // [heads*headDim]
                    for (int h = 0; h < NumHeads; h++)
                    {
                        float* hd = tokenBase + (long)h * HeadDim;
                        // RMSNorm over headDim
                        double sumsq = 0;
                        for (int d = 0; d < HeadDim; d++) sumsq += (double)hd[d] * hd[d];
                        double inv = 1.0 / Math.Sqrt(sumsq / HeadDim + NormEps);
                        for (int d = 0; d < HeadDim; d++) hd[d] = (float)(hd[d] * inv * wp[d]);

                        // RoPE: pair (hd[2j], hd[2j+1]) as complex, multiply by (cos+j sin) from cosSin[t].
                        // cosSin layout: [t, 0..half)=cos, [t, half..2half)=sin (matches the [cos,sin] freq embed order? — see BuildCosSinForIds).
                        for (int j = 0; j < half; j++)
                        {
                            float re = hd[2 * j], im = hd[2 * j + 1];
                            float c = cosSin[t, j];
                            float s = cosSin[t, half + j];
                            hd[2 * j] = re * c - im * s;
                            hd[2 * j + 1] = re * s + im * c;
                        }
                    }
                }
            }
        }

        // Scaled dot-product attention with additive -inf mask. q,k,v: [N, heads, headDim] (heads*headDim contiguous per token).
        private unsafe float[] SdpaForward(float[] qArr, float[] kArr, float[] vArr, int tokenCount, float[] mask)
        {
            float scale = 1f / MathF.Sqrt(HeadDim);
            float[] outArr = new float[tokenCount * Dim];
            // For each head, compute scores[N,N] with masking, softmax row-wise, then attn @ v.
            // mask[k]=0 -> key k is padding -> set score column to -inf.
            float[] scores = new float[tokenCount * tokenCount];
            fixed (float* qp = qArr, kp = kArr, vp = vArr, sp = scores, op = outArr, mp = mask)
            {
                for (int h = 0; h < NumHeads; h++)
                {
                    int headOff = h * HeadDim;
                    // scores[i,j] = sum_d q[i,h,d]*k[j,h,d]*scale
                    for (int i = 0; i < tokenCount; i++)
                    {
                        float* qi = qp + (long)i * Dim + headOff;
                        float* srow = sp + (long)i * tokenCount;
                        for (int j = 0; j < tokenCount; j++)
                        {
                            if (mp[j] == 0f) { srow[j] = float.NegativeInfinity; continue; }
                            float* kj = kp + (long)j * Dim + headOff;
                            float dot = 0;
                            for (int d = 0; d < HeadDim; d++) dot += qi[d] * kj[d];
                            srow[j] = dot * scale;
                        }
                    }
                    // softmax over j (row), also skip rows where query i is padding (output stays 0)
                    for (int i = 0; i < tokenCount; i++)
                    {
                        if (mp[i] == 0f) continue;   // padding query row: leave output 0
                        float* srow = sp + (long)i * tokenCount;
                        float mx = float.NegativeInfinity;
                        for (int j = 0; j < tokenCount; j++) if (srow[j] > mx) mx = srow[j];
                        if (float.IsNegativeInfinity(mx)) continue;
                        float sum = 0;
                        for (int j = 0; j < tokenCount; j++) { float e = MathF.Exp(srow[j] - mx); srow[j] = e; sum += e; }
                        float inv = sum > 0 ? 1f / sum : 0f;
                        for (int j = 0; j < tokenCount; j++) srow[j] *= inv;
                    }
                    // out[i,h,:] = sum_j scores[i,j] * v[j,h,:]
                    for (int i = 0; i < tokenCount; i++)
                    {
                        float* srow = sp + (long)i * tokenCount;
                        float* oi = op + (long)i * Dim + headOff;
                        for (int j = 0; j < tokenCount; j++)
                        {
                            float a = srow[j];
                            if (a == 0f) continue;
                            float* vj = vp + (long)j * Dim + headOff;
                            for (int d = 0; d < HeadDim; d++) oi[d] += a * vj[d];
                        }
                    }
                }
            }
            return outArr;
        }

        // SwiGLU FFN: w2( silu(w1(x)) * w3(x) ). x: [tokenCount, Dim] -> [tokenCount, Dim].
        private unsafe float[] FeedForward(float[] x, int tokenCount, string prefix)
        {
            using Tensor xt = ToTensor(x, tokenCount, Dim);
            using Tensor a = Linear(xt, prefix + ".w1.weight", null);   // [N, FfnHidden]
            using Tensor b = Linear(xt, prefix + ".w3.weight", null);
            float[] aArr = FromTensor(a, FfnHidden);
            float[] bArr = FromTensor(b, FfnHidden);
            // gate = silu(a) * b
            fixed (float* ap = aArr, bp = bArr)
            {
                long n = (long)tokenCount * FfnHidden;
                for (long i = 0; i < n; i++) ap[i] = (ap[i] / (1f + MathF.Exp(-ap[i]))) * bp[i];
            }
            using Tensor gt = ToTensor(aArr, tokenCount, FfnHidden);
            using Tensor y = Linear(gt, prefix + ".w2.weight", null);   // [N, Dim]
            return FromTensor(y, Dim);
        }

        // FinalLayer: scale = 1 + (SiLU -> Linear(256 -> Dim))(adaln); norm_final(no-affine, eps 1e-6)*scale; linear(Dim -> 16).
        private unsafe void FinalLayerInPlace(float[] x, int tokenCount, float[] adalnInput)
        {
            // scale vector
            float[] adSilu = (float[])adalnInput.Clone();
            for (int i = 0; i < adSilu.Length; i++) adSilu[i] = adSilu[i] / (1f + MathF.Exp(-adSilu[i]));
            using Tensor adT = ToTensor(adSilu, 1, AdalnEmbedDim);
            using Tensor scT = Linear(adT, "all_final_layer." + PatchKey + ".adaLN_modulation.1.weight",
                                       "all_final_layer." + PatchKey + ".adaLN_modulation.1.bias"); // [1, Dim]
            float[] scale = FromTensor(scT, Dim);
            for (int d = 0; d < Dim; d++) scale[d] = 1f + scale[d];

            // LayerNorm no-affine, eps 1e-6, over Dim; multiply by scale
            fixed (float* xp = x, sp = scale)
            {
                for (int t = 0; t < tokenCount; t++)
                {
                    float* row = xp + (long)t * Dim;
                    double mean = 0;
                    for (int d = 0; d < Dim; d++) mean += row[d];
                    mean /= Dim;
                    double var = 0;
                    for (int d = 0; d < Dim; d++) { double v = row[d] - mean; var += v * v; }
                    var /= Dim;
                    double inv = 1.0 / Math.Sqrt(var + 1e-6);
                    for (int d = 0; d < Dim; d++) row[d] = (float)((row[d] - mean) * inv * sp[d]);
                }
            }

            // linear (Dim -> 16) per token, then keep only the real image tokens in unpatchify.
            // x currently [tokenCount, Dim]; produce [tokenCount, InChannels=16] in place is impossible (size shrinks).
            // We project into a fresh buffer; caller (Unpatchify) reads from `x` via the projected result.
            // To keep the signature simple, project into a temporary and copy first tokenCount*InChannels into x's head.
            using Tensor xt = ToTensor(x, tokenCount, Dim);
            using Tensor y = Linear(xt, "all_final_layer." + PatchKey + ".linear.weight",
                                    "all_final_layer." + PatchKey + ".linear.bias");  // [tokenCount, 16]
            fixed (float* dst = x)
            {
                float* yp = TensorComputePrimitives.GetFloatPointer(y);
                long n = (long)tokenCount * InChannels;
                for (long i = 0; i < n; i++) dst[i] = yp[i];
            }
        }

        // =====================================================================================
        // 3-axis RoPE table precompute + per-token cos/sin gather
        // =====================================================================================

        // Returns (cos[axis], sin[axis]); each axis i: [axisLen_i, axisDims_i/2].
        private static (float[][], float[][]) PrecomputeRope()
        {
            int axes = RopeAxesDims.Length;
            var cos = new float[axes][];
            var sin = new float[axes][];
            for (int i = 0; i < axes; i++)
            {
                int d = RopeAxesDims[i];
                int e = RopeAxesLens[i];
                int half = d / 2;
                cos[i] = new float[e * half];
                sin[i] = new float[e * half];
                for (int pos = 0; pos < e; pos++)
                {
                    for (int j = 0; j < half; j++)
                    {
                        // freq = theta^(-2j/d), angle = pos*freq. Computed in float64 then cast.
                        double freq = Math.Pow(RopeTheta, -2.0 * j / d);
                        double angle = pos * freq;
                        cos[i][pos * half + j] = (float)Math.Cos(angle);
                        sin[i][pos * half + j] = (float)Math.Sin(angle);
                    }
                }
            }
            return (cos, sin);
        }

        // For each token, gather its [N,3] pos id across the 3 axes and concat into [2*half_total]
        // where half_total = sum(axisDims/2) = 64 = head_dim/2. Layout: [cos(all axes), sin(all axes)].
        // NOTE: this matches the [cos, sin] concatenation the QK-RoPE kernel expects.
        private float[,] BuildCosSinForIds(int[,] posIds, int tokenCount)
        {
            int[] halfPer = { RopeAxesDims[0] / 2, RopeAxesDims[1] / 2, RopeAxesDims[2] / 2 };  // 16,24,24
            int halfTotal = halfPer[0] + halfPer[1] + halfPer[2];   // 64
            float[,] cs = new float[tokenCount, 2 * halfTotal];
            for (int t = 0; t < tokenCount; t++)
            {
                int w = 0;
                // cos half
                for (int a = 0; a < 3; a++)
                {
                    int pos = posIds[t, a];
                    int half = halfPer[a];
                    int len = RopeAxesLens[a];
                    int p = pos < 0 ? 0 : (pos >= len ? len - 1 : pos);
                    for (int j = 0; j < half; j++) cs[t, w++] = _ropeCos[a][p * half + j];
                }
                // sin half
                for (int a = 0; a < 3; a++)
                {
                    int pos = posIds[t, a];
                    int half = halfPer[a];
                    int len = RopeAxesLens[a];
                    int p = pos < 0 ? 0 : (pos >= len ? len - 1 : pos);
                    for (int j = 0; j < half; j++) cs[t, w++] = _ropeSin[a][p * half + j];
                }
            }
            return cs;
        }

        private static void CopyCosSinRange(float[,] src, int srcStart, float[,] dst, int dstStart, int count)
        {
            int cols = dst.GetLength(1);
            for (int t = 0; t < count; t++)
            for (int c = 0; c < cols; c++)
                dst[dstStart + t, c] = src[srcStart + t, c];
        }

        private static float[] BuildPadMask(int tokenCount, int realLen)
        {
            float[] m = new float[tokenCount];
            for (int i = 0; i < realLen; i++) m[i] = 1f;
            return m;
        }

        // =====================================================================================
        // Tensor <-> float[] bridges
        // =====================================================================================
        private unsafe Tensor ToTensor(float[] data, int rows, int cols)
        {
            var t = new Tensor(_allocator, DType.Float32, rows, cols);
            float* p = TensorComputePrimitives.GetFloatPointer(t);
            long nBytes = Math.Min((long)data.Length * 4, (long)rows * cols * 4);
            fixed (float* s = data) Buffer.MemoryCopy(s, p, nBytes, nBytes);
            return t;
        }

        private unsafe Tensor ToTensor(float[] data, params long[] shape)
        {
            var t = new Tensor(_allocator, DType.Float32, shape);
            float* p = TensorComputePrimitives.GetFloatPointer(t);
            fixed (float* s = data) Buffer.MemoryCopy(s, p, t.ElementCount() * 4, data.Length * 4);
            return t;
        }

        private unsafe float[] FromTensor(Tensor t, int cols)
        {
            int rows = (int)t.Sizes[0];
            var dst = new float[rows * cols];
            float* p = TensorComputePrimitives.GetFloatPointer(t);
            fixed (float* d = dst) Buffer.MemoryCopy(p, d, dst.Length * 4, dst.Length * 4);
            return dst;
        }
    }
}
