// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// Z-Image port from the reference Python implementation (src/zimage/). This is the managed per-op
// path: weights load from sharded safetensors (BF16 upcast to F32 on read) and run through the
// Ops.* facade on the device allocator.
using System;
using System.Collections.Generic;
using TensorSharp.Runtime;

namespace TensorSharp.Models.ZImage
{
    /// <summary>
    /// Lazily fetches Z-Image tensors by name into managed <c>float[]</c> buffers, in their
    /// original PyTorch row-major order. Weights come from an <see cref="IFloatTensorStore"/>
    /// (the sharded <c>.safetensors</c> transformer weights, BF16 upcast to F32 on read, or the
    /// single-file VAE safetensors). Both the DiT and VAE use this same loader.
    /// </summary>
    internal sealed class ZImageWeights
    {
        private readonly IFloatTensorStore _src;
        private readonly Dictionary<string, float[]> _cache = new();

        private ZImageWeights(IFloatTensorStore src) { _src = src; }

        public static ZImageWeights Load(IFloatTensorStore src) => new ZImageWeights(src);

        public bool Has(string name) => _src.HasTensor(name);

        /// <summary>Fetch a tensor by name as a flat F32 array (cached). Throws if absent.</summary>
        public float[] Get(string name)
        {
            if (_cache.TryGetValue(name, out var cached)) return cached;
            var dst = _src.ReadFloat32(name);
            _cache[name] = dst;
            return dst;
        }

        public float[] TryGet(string name) => Has(name) ? Get(name) : null;

        /// <summary>Logical row-major shape (outermost dim first) of a named tensor.</summary>
        public long[] Shape(string name) => _src.TensorShape(name);
    }
}
