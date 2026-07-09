// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using TensorSharp.Runtime;

namespace TensorSharp.Models.ZImage
{
    /// <summary>
    /// Wraps a ComfyUI/lumina2 Z-Image DiT GGUF and presents the tensors under the diffusers-style
    /// names + PyTorch [out,in] layout that <see cref="ZImageDiT"/> expects. Applies:
    ///   1. key rename + QKV split;
    ///   2. transpose every Linear weight from GGUF's [in,out] to PyTorch [out,in];
    ///   3. dequantize F16 / Q8_0 tensors to F32.
    /// </summary>
    internal sealed class ComfyDiTWeightStore : IFloatTensorStore
    {
        private readonly GgufFile _gf;
        private readonly int _dim;   // model hidden (3840)

        public ComfyDiTWeightStore(GgufFile gf, int dim = 3840) { _gf = gf; _dim = dim; }

        public bool HasTensor(string name)
        {
            try { Resolve(name, out var rawKey, out _, out _); return _gf.Tensors.ContainsKey(rawKey); }
            catch { return false; }
        }

        public long[] TensorShape(string name)
        {
            Resolve(name, out var rawKey, out var kind, out var qp);
            if (!_gf.Tensors.TryGetValue(rawKey, out var info))
                return Array.Empty<long>();
            // Compute [outDim, inDim] = PyTorch. GGUF ne=[ne0,ne1] stores weight in [ne1,ne0] row-major = [out,in].
            // No transpose needed: the raw layout matches PyTorch.
            if (kind == TransKind.None)
            {
                var ne = info.Shape;
                var s = new long[ne.Length];
                for (int i = 0; i < ne.Length; i++) s[i] = (long)ne[ne.Length - 1 - i];
                return s;
            }
            long[] rawShape = new long[2];
            var ne2 = info.Shape;  // [ne0,ne1] = [inDim, outDim]
            rawShape[0] = (long)ne2[1];  // outDim
            rawShape[1] = (long)ne2[0];  // inDim

            if (kind == TransKind.Transpose)
                return rawShape;  // already [out,in]
            // QKV split: raw [out=3*dim, in=dim] -> [dim, dim]
            if (rawShape[0] != 3 * _dim || rawShape[1] != _dim) throw new InvalidOperationException($"QKV shape mismatch");
            return new long[] { _dim, _dim };
        }

        public float[] ReadFloat32(string name)
        {
            Resolve(name, out var rawKey, out var kind, out var qp);
            if (!_gf.Tensors.TryGetValue(rawKey, out var info))
                throw new KeyNotFoundException($"GGUF tensor not found: {rawKey}");

            byte[] rawBytes = _gf.ReadTensorData(info);  // ne0-fastest row-major
            long totalElems = info.NumElements;

            float[] f32 = Dequantize(rawBytes, totalElems, info.Type);

            if (kind == TransKind.QkvSplit)
            {
                var ne = info.Shape;
                int ne0 = (int)ne[0];  // in = dim
                int ne1 = (int)ne[1];  // out = 3*dim
                int dim = _dim;
                if (ne0 != dim || ne1 != 3 * dim) throw new InvalidOperationException($"QKV shape mismatch: ne=[{ne0},{ne1}] expected=[{dim},{3*dim}]");
                int part = qp;  // 0=q,1=k,2=v
                float[] r = new float[(long)dim * dim];
                // f32 layout: [3*dim, dim] row-major -> f32[row*dim + col]
                // row = part*dim + o, col = i -> result[o*dim + i]
                for (int o = 0; o < dim; o++)
                    for (int i = 0; i < dim; i++)
                        r[(long)o * dim + i] = f32[(long)(part * dim + o) * dim + i];
                return r;
            }

            // kind=None: f32 element order is [ne1][ne0] row-major (ne0 fastest), which equals [out][in] = PyTorch layout.
            return f32;
        }

        private static unsafe float[] Dequantize(byte[] raw, long count, GgmlTensorType type)
        {
            int n = (int)count;
            float[] dst = new float[n];
            fixed (byte* p = raw)
            fixed (float* d = dst)
            {
                if (type == GgmlTensorType.F32)
                {
                    Buffer.MemoryCopy(p, d, n * 4, n * 4);
                }
                else if (type == GgmlTensorType.F16)
                {
                    ushort* src = (ushort*)p;
                    for (int i = 0; i < n; i++)
                        d[i] = Float16ToFloat32(src[i]);
                }
                else if (type == GgmlTensorType.Q8_0)
                {
                    // Q8_0 block: 32 values, 2 bytes half(d) + 32 bytes int8.
                    const int blockSize = 32;
                    const int blockBytes = 2 + blockSize; // 34
                    int nBlocks = n / blockSize;
                    byte* src = p;
                    int idx = 0;
                    for (int b = 0; b < nBlocks; b++)
                    {
                        ushort d16 = *(ushort*)src;  src += 2;  // fp16 scale
                        float dd = Float16ToFloat32(d16);
                        for (int j = 0; j < blockSize; j++)
                            d[idx++] = dd * (sbyte)*src++;
                    }
                    // remaining odd elements (if any) — typically none for Q8_0 tensors
                    while (idx < n) d[idx++] = 0f;
                }
                else
                    throw new NotSupportedException($"GGUF dequantize type {type} not supported");
            }
            return dst;
        }

        private static unsafe float Float16ToFloat32(ushort h)
        {
            // IEEE 754 fp16 -> fp32
            uint sign = (uint)(h >> 15) & 1;
            uint exp = (uint)(h >> 10) & 0x1F;
            uint mant = (uint)h & 0x3FF;
            uint f;
            if (exp == 0)
                f = (sign << 31) | (uint)((int)mant + 112 << 23);
            else if (exp == 31)
                f = (sign << 31) | 0x7F800000 | (mant << 13);
            else
                f = (sign << 31) | ((exp + 112) << 23) | (mant << 13);
            return *(float*)&f;
        }

        private enum TransKind { None, Transpose, QkvSplit }

        /// <summary>Map a requested (diffusers/pytorch-style) name to the GGUF raw key + transform.</summary>
        private void Resolve(string name, out string rawKey, out TransKind kind, out int qkvPart)
        {
            kind = TransKind.None; qkvPart = 0; rawKey = null;

            if (name == "all_x_embedder.2-1.weight") rawKey = "x_embedder.weight";
            else if (name == "all_x_embedder.2-1.bias") rawKey = "x_embedder.bias";
            else if (name.StartsWith("all_final_layer.2-1.", StringComparison.Ordinal))
                rawKey = "final_layer." + name.Substring("all_final_layer.2-1.".Length);
            else if (name == "final_layer.linear.weight") rawKey = "final_layer.linear.weight";
            else if (name == "final_layer.norm_final.weight" || name == "final_layer.norm_final.bias") rawKey = name;
            else if (name == "t_embedder.mlp.0.weight" || name == "t_embedder.mlp.2.weight"
                  || name == "cap_embedder.1.weight") rawKey = name;
            else if (name == "cap_embedder.0.weight") rawKey = name;
            else if (name.EndsWith(".attention.norm_q.weight", StringComparison.Ordinal))
                rawKey = name.Substring(0, name.LastIndexOf(".attention.norm_q.weight", StringComparison.Ordinal)) + ".attention.q_norm.weight";
            else if (name.EndsWith(".attention.norm_k.weight", StringComparison.Ordinal))
                rawKey = name.Substring(0, name.LastIndexOf(".attention.norm_k.weight", StringComparison.Ordinal)) + ".attention.k_norm.weight";
            else if (name.EndsWith(".attention.to_q.weight", StringComparison.Ordinal))
            { rawKey = name.Substring(0, name.LastIndexOf(".attention.to_q.weight", StringComparison.Ordinal)) + ".attention.qkv.weight"; kind = TransKind.QkvSplit; qkvPart = 0; }
            else if (name.EndsWith(".attention.to_k.weight", StringComparison.Ordinal))
            { rawKey = name.Substring(0, name.LastIndexOf(".attention.to_k.weight", StringComparison.Ordinal)) + ".attention.qkv.weight"; kind = TransKind.QkvSplit; qkvPart = 1; }
            else if (name.EndsWith(".attention.to_v.weight", StringComparison.Ordinal))
            { rawKey = name.Substring(0, name.LastIndexOf(".attention.to_v.weight", StringComparison.Ordinal)) + ".attention.qkv.weight"; kind = TransKind.QkvSplit; qkvPart = 2; }
            else if (name.EndsWith(".attention.to_out.0.weight", StringComparison.Ordinal))
                rawKey = name.Substring(0, name.LastIndexOf(".attention.to_out.0.weight", StringComparison.Ordinal)) + ".attention.out.weight";
            else if (name.EndsWith(".feed_forward.w1.weight", StringComparison.Ordinal)
                  || name.EndsWith(".feed_forward.w3.weight", StringComparison.Ordinal))
                rawKey = name;
            else if (name.EndsWith(".adaLN_modulation.0.weight", StringComparison.Ordinal)
                  || name.EndsWith(".adaLN_modulation.1.weight", StringComparison.Ordinal))
                rawKey = name;
            else
                rawKey = name;

            // If the resolved raw key doesn't exist in the GGUF but *name.weight does, append .weight.
            // GGUF appends ".weight" to every parameter (norms, biases, etc.) while safetensors stores
            // RMSNorm/biases directly under the bare name.
            if (!_gf.Tensors.ContainsKey(rawKey) && _gf.Tensors.ContainsKey(rawKey + ".weight"))
                rawKey = rawKey + ".weight";

            // All transposable/quantized 2D weights are handled above with kind=None (rawKey already mapped).
            // For QKV we set kind=QkvSplit; for all others the raw GGUF layout is already [out,in], so
            // TransKind.None matches that path in ReadFloat32.
        }
    }
}
