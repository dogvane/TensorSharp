// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// Z-Image VAE (AutoencoderKL), decode-only. Mirrors src/zimage/autoencoder.py Decoder topology.
// VAE config (block_out_channels, layers_per_block, latent_channels) is DERIVED from the VAE
// safetensors at load time rather than hardcoded, because the DiT operates on 16-channel latents
// while the Python VAE code default is 4 (see memory zimage-vae-latent-channels-ambiguous).
using System;
using System.Collections.Generic;

namespace TensorSharp.Models.ZImage
{
    internal sealed class ZImageVae : IDisposable
    {
        public const float ScalingFactor = 0.18215f;
        public const float ShiftFactor = 0.0f;

        private readonly IAllocator _allocator;
        private readonly ZImageWeights _w;
        // derived topology
        private readonly int _latentChannels;
        private readonly bool _hasPostQuantConv;
        private readonly int[] _blockOutChannels;     // e.g. [128,256,512,512]
        private readonly int _layersPerBlock;          // diffusers default 2

        public ZImageVae(IAllocator allocator, ZImageWeights weights)
        {
            _allocator = allocator;
            _w = weights;
            // latent channels from post_quant_conv (latent->latent, 1x1) if present, else decoder.conv_in cin.
            if (_w.Has("post_quant_conv.weight"))
                _latentChannels = (int)_w.Shape("post_quant_conv.weight")[0];
            else
                _latentChannels = (int)_w.Shape("decoder.conv_in.weight")[1];   // [outCh, latentCh, kH, kW]
            _hasPostQuantConv = _w.Has("post_quant_conv.weight");
            _blockOutChannels = InferBlockOutChannels();
            _layersPerBlock = InferLayersPerBlock();
        }

        // Infer block_out_channels from decoder.up_blocks.{i}.resnets.0.conv1.weight out channels,
        // in reversed order (diffusers decoder reverses). The last up_block outputs block_out_channels[0].
        private int[] InferBlockOutChannels()
        {
            var list = new List<int>();
            for (int i = 0; ; i++)
            {
                string k = $"decoder.up_blocks.{i}.resnets.0.conv1.weight";
                if (!_w.Has(k)) break;
                list.Add((int)_w.Shape(k)[0]);
            }
            if (list.Count == 0) list.AddRange(new[] { 128, 256, 512, 512 }); // safe Flux default
            return list.ToArray();
        }

        private int InferLayersPerBlock()
        {
            // diffusers decoder up_block has layers_per_block+1 resnets. Count resnets in up_blocks.0.
            int n = 0;
            while (_w.Has($"decoder.up_blocks.0.resnets.{n}.conv1.weight")) n++;
            int lpb = n > 0 ? n - 1 : 2;
            return lpb < 1 ? 1 : lpb;
        }

        /// <summary>Decode a latent tensor [1, latentChannels, H, W] into an image tensor [1, 3, H*8, W*8].</summary>
        public Tensor Decode(Tensor z)
        {
            // post_quant_conv (1x1) — optional (ComfyUI/raw-SD VAEs omit it).
            Tensor zIn = z;
            IDisposable z2Disp = null;
            if (_hasPostQuantConv)
            {
                var z2 = ZImageVaeMath.Conv2d(_allocator, z, _w, "post_quant_conv");
                zIn = z2; z2Disp = z2;
            }
            using (z2Disp)
            {
                Tensor x = ZImageVaeMath.Conv2d(_allocator, zIn, _w, "decoder.conv_in");

                // mid block: resnet[0], attention[0], resnet[1]
                x = ZImageVaeMath.ResnetBlock(_allocator, x, _w, "decoder.mid_block.resnets.0");
                {
                    Tensor mid = ZImageVaeMath.MidAttention(_allocator, x, _w, "decoder.mid_block.attentions.0");
                    x.Dispose(); x = mid;   // mid stays alive (owned by x)
                }
                x = ZImageVaeMath.ResnetBlock(_allocator, x, _w, "decoder.mid_block.resnets.1");

                // up blocks: deepest first. _blockOutChannels is ordered shallow->deep (up_blocks.0 is the
                // shallowest, nearest the image), so iterate i = N-1 .. 0. The shallowest block (i=0) is the
                // final one and has no upsampler (matches raw-SD/Flux layout: up.0 has no upsample).
                int nBlocks = _blockOutChannels.Length;
                for (int i = nBlocks - 1; i >= 0; i--)
                {
                    bool isFinal = i == 0;
                    int numRes = _layersPerBlock + 1;
                    for (int r = 0; r < numRes; r++)
                    {
                        string prefix = $"decoder.up_blocks.{i}.resnets.{r}";
                        if (!_w.Has(prefix + ".conv1.weight")) break;
                        var nx = ZImageVaeMath.ResnetBlock(_allocator, x, _w, prefix);
                        x.Dispose(); x = nx;
                    }
                    if (!isFinal)
                    {
                        // Upsample2D: nearest 2x then conv 3x3
                        using Tensor up = ZImageVaeMath.UpsampleNearest(_allocator, x);
                        var cx = ZImageVaeMath.Conv2d(_allocator, up, _w, $"decoder.up_blocks.{i}.upsamplers.0.conv");
                        x.Dispose(); x = cx;
                    }
                }

                // conv_norm_out (GroupNorm) -> SiLU -> conv_out
                using Tensor norm = ZImageVaeMath.GroupNorm(_allocator, x, _w, "decoder.conv_norm_out");
                using Tensor act = ZImageVaeMath.SiLU(_allocator, norm);
                x.Dispose();
                return ZImageVaeMath.Conv2d(_allocator, act, _w, "decoder.conv_out");
            }
        }

        public void Dispose() { }

        /// <summary>Latent channel count (derived from post_quant_conv or decoder.conv_in).</summary>
        public int LatentChannels => _latentChannels;
        public int[] BlockOutChannels => _blockOutChannels;
        public int LayersPerBlock => _layersPerBlock;
    }
}
