// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// Z-Image model holder + public entry point. The DiT is loaded as a Q8_0/Q4_0 GGUF via ModelBase
// (GGML quantized matmul on GPU), VAE from a ComfyUI/raw-SD safetensors (key-remapped), and an
// optional Qwen3-4B text encoder (GGUF). The VAE allocator defaults to CPU but runs on CUDA when
// the DiT backend is GGML CUDA (the Ops.* dispatch picks up the GPU path automatically).
using System;
using System.IO;
using TensorSharp.Cpu;
using TensorSharp.Models.QwenImage;
using TensorSharp.Runtime;

namespace TensorSharp.Models.ZImage
{
    /// <summary>
    /// Entry point for Z-Image text-to-image generation.
    /// </summary>
    public sealed class ZImageModel : IDisposable
    {
        private readonly ZImageDiT _dit;
        private readonly ZImageVae _vae;
        private readonly SafetensorsModel _vaeStore;
        private readonly Qwen3Model _textEncoder;
        private readonly IAllocator _allocator;

        public int TextEncoderHiddenSize => _textEncoder?.Config.HiddenSize ?? 0;

        /// <param name="ditGgufPath">Path to the DiT GGUF (ComfyUI/lumina2 format, Q8_0 or Q4_0).</param>
        /// <param name="vaeSafetensorsPath">Path to a ComfyUI/raw-SD VAE safetensors.</param>
        /// <param name="ditBackend">Backend for the DiT (GgmlCuda recommended for GPU).</param>
        /// <param name="textEncoderGgufPath">Optional Qwen3-4B GGUF. Env var TS_ZIMAGE_TE overrides.</param>
        /// <param name="textEncoderBackend">Backend for the text encoder (GgmlCuda recommended).</param>
        public ZImageModel(string ditGgufPath, string vaeSafetensorsPath,
            BackendType ditBackend = BackendType.GgmlCuda,
            string textEncoderGgufPath = null,
            BackendType textEncoderBackend = BackendType.GgmlCuda)
        {
            // DiT
            _dit = new ZImageDiT(ditGgufPath, ditBackend);

            // VAE — create a CPU allocator; Ops dispatch handles GPU for conv2d etc. automatically
            _allocator = new CpuAllocator(BlasEnum.DotNet);
            _vaeStore = SafetensorsModel.Open(vaeSafetensorsPath);
            var comfyVaeStore = new ComfyVaeWeightStore(_vaeStore);
            var vaeWeights = ZImageWeights.Load(comfyVaeStore);
            _vae = new ZImageVae(_allocator, vaeWeights);

            // Text encoder
            string tePath = textEncoderGgufPath ?? Environment.GetEnvironmentVariable("TS_ZIMAGE_TE");
            if (!string.IsNullOrEmpty(tePath))
            {
                _textEncoder = new Qwen3Model(tePath, textEncoderBackend);
                if (_textEncoder.Config.HiddenSize != ZImageDiT.CapFeatDim)
                    throw new InvalidOperationException(
                        $"Text encoder hidden size {_textEncoder.Config.HiddenSize} != Z-Image cap_feat_dim {ZImageDiT.CapFeatDim}. "
                        + "Ensure the text-encoder GGUF is Qwen3-4B (hidden_size=2560).");
            }
        }

        public RgbImage Generate(ZImageParams p)
        {
            using var pipe = new ZImagePipeline(_allocator, _dit, _vae, _textEncoder);
            return pipe.Generate(p);
        }

        public void Dispose()
        {
            _textEncoder?.Dispose();
            _vae?.Dispose();
            _dit?.Dispose();
            _vaeStore?.Dispose();
        }
    }
}
