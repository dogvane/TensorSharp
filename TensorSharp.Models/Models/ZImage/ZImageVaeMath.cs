// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// Z-Image VAE (Flux/SD-style AutoencoderKL) decode math, ported from src/zimage/autoencoder.py.
// Decode-only. Convolutions via Ops.Conv2d (im2col+GEMM), GroupNorm/SiLU as host-pointer kernels,
// upsample via Ops.InterpolateNearest. All tensors are NCHW float32 [1, C, H, W].
using System;
using System.Threading.Tasks;

namespace TensorSharp.Models.ZImage
{
    /// <summary>
    /// Stateless VAE decode math. Operates on Tensor (NCHW) on the given allocator; weights come from
    /// a <see cref="ZImageWeights"/> by name (diffusers key convention).
    /// </summary>
    internal static class ZImageVaeMath
    {
        private const float NormEps = 1e-6f;
        private const int NormGroups = 32;

        // ---- Conv2d (3x3 pad 1, or 1x1) ----
        // Pure C# im2col + tensor-backed GEMM. im2col is a fast CPU data-reshape; GEMM uses cuBLAS
        // (via Ops.Addmm) on a CUDA allocator or the CPU DotNet BLAS. Avoids CpuOps.dll dependency.
        public static Tensor Conv2d(IAllocator allocator, Tensor x, ZImageWeights w, string prefix)
        {
            long[] ws = w.Shape(prefix + ".weight");
            int outCh = (int)ws[0], inCh = (int)ws[1], kH = (int)ws[2], kW = (int)ws[3];
            float[] weight = w.Get(prefix + ".weight");
            float[] bias = w.Has(prefix + ".bias") ? w.Get(prefix + ".bias") : null;

            int n = (int)x.Sizes[0], h = (int)x.Sizes[2], wd = (int)x.Sizes[3];
            int pH = kH / 2, pW = kW / 2;
            int oH = (h + 2 * pH - kH) / 1 + 1;
            int oW = (wd + 2 * pW - kW) / 1 + 1;
            int colLen = inCh * kH * kW;
            int spat = oH * oW;

            // Read input from possibly-GPU tensor into CPU float[] for im2col
            int inElems = n * inCh * h * wd;
            float[] xCpu = new float[inElems];
            x.CopyToArray(xCpu);

            // im2col on CPU: [N, inCh*kH*kW, OH*OW]
            long colTotal = (long)n * colLen * spat;
            float[] col = new float[colTotal];
            unsafe
            {
                fixed (float* cp = col, xp = xCpu)
                {
                    for (int bi = 0; bi < n; bi++)
                    {
                        float* xb = xp + (long)bi * inCh * h * wd;
                        long colBatchOff = (long)bi * colLen * spat;
                        for (int ci = 0; ci < inCh; ci++)
                        {
                            float* xc = xb + (long)ci * h * wd;
                            int rowBase = ci * kH * kW;
                            for (int oyi = 0; oyi < oH; oyi++)
                                for (int oxi = 0; oxi < oW; oxi++)
                                {
                                    int colIdx = oyi * oW + oxi;
                                    for (int ky = 0; ky < kH; ky++)
                                    {
                                        int iy = oyi + ky - pH;
                                        if ((uint)iy >= (uint)h) continue;
                                        for (int kx = 0; kx < kW; kx++)
                                        {
                                            int ix = oxi + kx - pW;
                                            if ((uint)ix >= (uint)wd) continue;
                                            int rowIdx = (rowBase + ky * kW + kx);
                                            cp[colBatchOff + (long)rowIdx * spat + colIdx] = xc[(long)iy * wd + ix];
                                        }
                                    }
                                }
                        }
                    }
                }
            }

            // GEMM: weight [outCh, colLen] x col [colLen, spat] on the target allocator (GPU or CPU)
            using Tensor colT = BatchToTensor(allocator, col, n, colLen, spat);
            using Tensor wtT = ToTensor(allocator, weight, outCh, colLen);
            var resultT = new Tensor(allocator, DType.Float32, n, outCh, spat);
            for (int bi = 0; bi < n; bi++)
            {
                using Tensor colI = colT.Select(0, bi);
                using Tensor outI = resultT.Select(0, bi);
                Ops.Addmm(outI, 0, outI, 1.0f, wtT, colI);
            }

            // bias add: copy-back-to-CPU, add, copy-back-to-GPU
            if (bias != null)
            {
                int outElems = n * outCh * spat;
                float[] resultCpu = new float[outElems];
                resultT.CopyToArray(resultCpu);
                unsafe
                {
                    fixed (float* rp = resultCpu, bp = bias)
                    {
                        for (int bi = 0; bi < n; bi++)
                        {
                            float* rb = rp + (long)bi * outCh * spat;
                            for (int oc = 0; oc < outCh; oc++)
                            {
                                float b = bp[oc];
                                float* roc = rb + (long)oc * spat;
                                for (int s = 0; s < spat; s++)
                                    roc[s] += b;
                            }
                        }
                    }
                }
                // Overwrite resultT with biased data by creating a new tensor
                resultT.Dispose();
                resultT = BatchToTensor(allocator, resultCpu, n, outCh, spat);
            }

            return resultT.View(n, outCh, oH, oW);
        }

        // ---- GroupNorm (32 groups, affine, eps 1e-6) over NCHW ----
        public static unsafe Tensor GroupNorm(IAllocator allocator, Tensor x, ZImageWeights w, string prefix)
        {
            int b = (int)x.Sizes[0], c = (int)x.Sizes[1], h = (int)x.Sizes[2], wd = (int)x.Sizes[3];
            int groups = NormGroups;
            if (c % groups != 0) groups = c;
            int groupCh = c / groups;
            int spatial = h * wd;
            float[] gamma = w.Get(prefix + ".weight");
            float[] beta = w.Get(prefix + ".bias");
            Tensor result = new Tensor(allocator, DType.Float32, b, c, h, wd);
            float* xp = TensorComputePrimitives.GetFloatPointer(x);
            float* op = TensorComputePrimitives.GetFloatPointer(result);

            Parallel.For(0, b * groups, bg =>
            {
                int bi = bg / groups, gi = bg % groups;
                long baseOff = ((long)bi * c + (long)gi * groupCh) * spatial;
                long groupElems = (long)groupCh * spatial;
                double mean = 0;
                for (long i = 0; i < groupElems; i++) mean += xp[baseOff + i];
                mean /= groupElems;
                double var = 0;
                for (long i = 0; i < groupElems; i++) { double d = xp[baseOff + i] - mean; var += d * d; }
                var /= groupElems;
                double inv = 1.0 / Math.Sqrt(var + NormEps);
                for (int ch = 0; ch < groupCh; ch++)
                {
                    int cIdx = gi * groupCh + ch;
                    float g = gamma[cIdx], be = beta[cIdx];
                    long off = baseOff + (long)ch * spatial;
                    for (int s = 0; s < spatial; s++) op[off + s] = (float)((xp[off + s] - mean) * inv * g + be);
                }
            });
            return result;
        }

        public static Tensor SiLU(IAllocator allocator, Tensor x)
            => Ops.SiLU(null, x);

        // residual add
        public static Tensor Add(IAllocator allocator, Tensor a, Tensor b)
            => Ops.Add(null, a, b);

        // nearest-neighbor 2x upsample (NCHW)
        public static Tensor UpsampleNearest(IAllocator allocator, Tensor x)
            => Ops.InterpolateNearest(null, x, 2, 2);

        // ---- composite blocks ----
        // ResnetBlock2D: GroupNorm→SiLU→conv1; GroupNorm→SiLU→conv2; (+conv_shortcut if channels change); residual.
        public static Tensor ResnetBlock(IAllocator allocator, Tensor x, ZImageWeights w, string prefix)
        {
            using Tensor n1 = GroupNorm(allocator, x, w, prefix + ".norm1");
            using Tensor a1 = SiLU(allocator, n1);
            using Tensor c1 = Conv2d(allocator, a1, w, prefix + ".conv1");
            using Tensor n2 = GroupNorm(allocator, c1, w, prefix + ".norm2");
            using Tensor a2 = SiLU(allocator, n2);
            using Tensor c2 = Conv2d(allocator, a2, w, prefix + ".conv2");

            if ((int)x.Sizes[1] != (int)c2.Sizes[1])
            {
                using Tensor sc = Conv2d(allocator, x, w, prefix + ".conv_shortcut");
                return Add(allocator, sc, c2);
            }
            return Add(allocator, x, c2);
        }

        // mid-block self-attention (1 head, full dim). GroupNorm → to_q/k/v → SDPA → to_out → residual.
        // On CUDA: 1x1-conv Q/K/V projections + NCHW-native flash kernel + 1x1-conv to_out — zero host
        // NCHW<->NHWC transpose. On CPU: the [B,HW,C] path with host single-head attention.
        public static Tensor MidAttention(IAllocator allocator, Tensor x, ZImageWeights w, string prefix)
        {
            int b = (int)x.Sizes[0], c = (int)x.Sizes[1], h = (int)x.Sizes[2], wd = (int)x.Sizes[3];
            int seq = h * wd;
            using Tensor gn = GroupNorm(allocator, x, w, prefix + ".group_norm");

            if (allocator is TensorSharp.Cuda.CudaAllocator)
            {
                // Q/K/V as NCHW via 1x1 conv (per-pixel Linear), no transpose.
                using Tensor q = Conv1x1(allocator, gn, w, prefix + ".to_q");   // [B,C,H,W]
                using Tensor k = Conv1x1(allocator, gn, w, prefix + ".to_k");
                using Tensor v = Conv1x1(allocator, gn, w, prefix + ".to_v");
                Tensor attn = new Tensor(allocator, DType.Float32, b, c, h, wd);
                float scale = 1f / MathF.Sqrt(c);
                if (!TensorSharp.Cuda.CudaFusedOps.TryVaeMidAttentionNchw(attn, q, k, v, scale))
                {
                    attn.Dispose();
                    // fallback: transpose path + flash/host attention
                    return MidAttentionHostPath(allocator, x, gn, w, prefix, b, c, h, wd, seq);
                }
                using Tensor attnD = attn;
                using Tensor outp = Conv1x1(allocator, attnD, w, prefix + ".to_out.0");   // [B,C,H,W]
                return Add(allocator, x, outp);
            }

            return MidAttentionHostPath(allocator, x, gn, w, prefix, b, c, h, wd, seq);
        }

        // CPU / fallback path: transpose to [B,HW,C], LinearOverLast projections, host single-head attn.
        private static Tensor MidAttentionHostPath(IAllocator allocator, Tensor x, Tensor gn, ZImageWeights w, string prefix, int b, int c, int h, int wd, int seq)
        {
            using Tensor flat = ToBshwToBhwc(allocator, gn, b, c, h, wd);   // [B, HW, C]
            using Tensor q = LinearOverLast(allocator, flat, w, prefix + ".to_q");
            using Tensor k = LinearOverLast(allocator, flat, w, prefix + ".to_k");
            using Tensor v = LinearOverLast(allocator, flat, w, prefix + ".to_v");
            Tensor attn = SelfAttentionSingleHead(allocator, q, k, v, b, seq, c);
            using Tensor attnD = attn;
            using Tensor outp = LinearOverLast(allocator, attnD, w, prefix + ".to_out.0");
            using Tensor back = BhwcToBchw(allocator, outp, b, c, h, wd);
            return Add(allocator, x, back);
        }

        // 1x1 conv = per-pixel Linear over NCHW. weight stored as Linear [outCh, inCh] -> view [outCh, inCh, 1, 1].
        private static Tensor Conv1x1(IAllocator allocator, Tensor x, ZImageWeights w, string prefix)
        {
            // Reuse the pure-C# Conv2d path (im2col+GEMM). For 1x1 kH=kW=1 pad=0 this is just
            // weight [outCh,inCh] * x [inCh,HW] + bias, which the GEMM handles efficiently.
            return Conv2d(allocator, x, w, prefix);
        }

        // ---- attention helpers ----
        private static unsafe Tensor SelfAttentionSingleHead(IAllocator allocator, Tensor q, Tensor k, Tensor v, int b, int seq, int dim)
        {
            // q,k,v: [b, seq, dim]. SDPA single head: softmax(q k^T / sqrt(dim)) v.
            var result = new Tensor(allocator, DType.Float32, b, seq, dim);
            float scale = 1f / MathF.Sqrt(dim);
            float[] scores = new float[seq * seq];
            float* qp = TensorComputePrimitives.GetFloatPointer(q);
            float* kp = TensorComputePrimitives.GetFloatPointer(k);
            float* vp = TensorComputePrimitives.GetFloatPointer(v);
            float* op = TensorComputePrimitives.GetFloatPointer(result);
            for (int bi = 0; bi < b; bi++)
            {
                float* qb = qp + (long)bi * seq * dim;
                float* kb = kp + (long)bi * seq * dim;
                float* vb = vp + (long)bi * seq * dim;
                float* ob = op + (long)bi * seq * dim;
                for (int i = 0; i < seq; i++)
                {
                    float* qi = qb + (long)i * dim;
                    for (int j = 0; j < seq; j++)
                    {
                        float* kj = kb + (long)j * dim;
                        float dot = 0;
                        for (int d = 0; d < dim; d++) dot += qi[d] * kj[d];
                        scores[i * seq + j] = dot * scale;
                    }
                }
                // softmax row-wise
                for (int i = 0; i < seq; i++)
                {
                    float mx = scores[i * seq];
                    for (int j = 1; j < seq; j++) { float e = scores[i * seq + j]; if (e > mx) mx = e; }
                    float sum = 0;
                    for (int j = 0; j < seq; j++) { float e = MathF.Exp(scores[i * seq + j] - mx); scores[i * seq + j] = e; sum += e; }
                    float inv = sum > 0 ? 1f / sum : 0f;
                    for (int j = 0; j < seq; j++) scores[i * seq + j] *= inv;
                }
                for (int i = 0; i < seq; i++)
                {
                    float* oi = ob + (long)i * dim;
                    for (int j = 0; j < seq; j++)
                    {
                        float a = scores[i * seq + j];
                        if (a == 0f) continue;
                        float* vj = vb + (long)j * dim;
                        for (int d = 0; d < dim; d++) oi[d] += a * vj[d];
                    }
                }
            }
            return result;
        }

        // Linear applied over the last dim of a [b, seq, dim] tensor (PyTorch Linear on last dim).
        private static Tensor LinearOverLast(IAllocator allocator, Tensor x, ZImageWeights w, string prefix)
        {
            long[] ws = w.Shape(prefix + ".weight");
            int outDim = (int)ws[0], inDim = (int)ws[1];
            int b = (int)x.Sizes[0], seq = (int)x.Sizes[1];
            // view as [b*seq, inDim] -> linear -> [b*seq, outDim] -> view [b, seq, outDim]
            using Tensor x2 = x.View(b * seq, inDim);
            float[] weight = w.Get(prefix + ".weight");
            using Tensor wt = ToTensor(allocator, weight, outDim, inDim);
            using Tensor wT = wt.Transpose();
            var y = new Tensor(allocator, DType.Float32, b * seq, outDim);
            Ops.Addmm(y, 0, y, 1f, x2, wT);
            if (w.Has(prefix + ".bias"))
            {
                if (allocator is TensorSharp.Cuda.CudaAllocator)
                {
                    using Tensor biasT = ToTensor(allocator, w.Get(prefix + ".bias"), outDim);
                    TensorSharp.Cuda.CudaFusedOps.TryAddBiasRows(y, biasT);
                }
                else
                {
                    float[] bias = w.Get(prefix + ".bias");
                    unsafe
                    {
                        fixed (float* bp = bias)
                        {
                            float* yp = TensorComputePrimitives.GetFloatPointer(y);
                            for (int r = 0; r < b * seq; r++)
                            {
                                float* row = yp + (long)r * outDim;
                                for (int d = 0; d < outDim; d++) row[d] += bp[d];
                            }
                        }
                    }
                }
            }
            return y.View(b, seq, outDim);
        }

        // (B,C,H,W) -> (B, H*W, C)
        private static unsafe Tensor ToBshwToBhwc(IAllocator allocator, Tensor x, int b, int c, int h, int wd)
        {
            var result = new Tensor(allocator, DType.Float32, b, h * wd, c);
            float* xp = TensorComputePrimitives.GetFloatPointer(x);
            float* op = TensorComputePrimitives.GetFloatPointer(result);
            for (int bi = 0; bi < b; bi++)
            {
                float* xb = xp + (long)bi * c * h * wd;
                float* ob = op + (long)bi * h * wd * c;
                for (int ci = 0; ci < c; ci++)
                {
                    float* inCh = xb + (long)ci * h * wd;
                    for (int s = 0; s < h * wd; s++)
                        ob[(long)s * c + ci] = inCh[s];
                }
            }
            return result;
        }

        // (B, HW, C) -> (B, C, H, W)
        private static unsafe Tensor BhwcToBchw(IAllocator allocator, Tensor x, int b, int c, int h, int wd)
        {
            var result = new Tensor(allocator, DType.Float32, b, c, h, wd);
            float* xp = TensorComputePrimitives.GetFloatPointer(x);
            float* op = TensorComputePrimitives.GetFloatPointer(result);
            for (int bi = 0; bi < b; bi++)
            {
                float* xb = xp + (long)bi * h * wd * c;
                float* ob = op + (long)bi * c * h * wd;
                for (int ci = 0; ci < c; ci++)
                {
                    float* outCh = ob + (long)ci * h * wd;
                    for (int s = 0; s < h * wd; s++)
                        outCh[s] = xb[(long)s * c + ci];
                }
            }
            return result;
        }

        // ---- Tensor <-> float[] ----
        private static unsafe Tensor ToTensor(IAllocator allocator, float[] data, params long[] shape)
        {
            var t = new Tensor(allocator, DType.Float32, shape);
            float* p = TensorComputePrimitives.GetFloatPointer(t);
            fixed (float* s = data) Buffer.MemoryCopy(s, p, t.ElementCount() * 4, data.Length * 4L);
            return t;
        }

        // Copy a large float[] in int-sized chunks to avoid Buffer.MemoryCopy int-overflow on large arrays.
        private static unsafe Tensor BatchToTensor(IAllocator allocator, float[] data, int n, int rows, int cols)
        {
            var t = new Tensor(allocator, DType.Float32, n, rows, cols);
            float* dst = TensorComputePrimitives.GetFloatPointer(t);
            long totalElems = (long)n * rows * cols;
            fixed (float* src = data)
            {
                int offset = 0;
                const int chunk = 256 * 1024 * 1024; // 256M floats = 1GB per chunk
                while (offset < totalElems)
                {
                    long copyNow = Math.Min(chunk, totalElems - offset);
                    Buffer.MemoryCopy(src + offset, dst + offset, copyNow * 4, copyNow * 4);
                    offset += (int)copyNow;
                }
            }
            return t;
        }
    }
}
