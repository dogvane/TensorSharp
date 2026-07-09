// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using TensorSharp.Runtime;

namespace TensorSharp.Models.ZImage
{
    /// <summary>
    /// Wraps a raw-SD / Flux / ComfyUI AutoencoderKL <c>.safetensors</c> store and presents it under the
    /// diffusers key names that <see cref="ZImageVae"/>/<see cref="ZImageVaeMath"/> expect. The raw layout:
    /// <code>
    /// decoder.conv_in / conv_out
    /// decoder.mid.block_1|block_2.{norm1,conv1,norm2,conv2}
    /// decoder.mid.attn_1.{norm, q, k, v, proj_out}.{weight,bias}
    /// decoder.up.{i}.block.{j}.{norm1,conv1,norm2,conv2,nin_shortcut?}
    /// decoder.up.{i}.upsample.conv.{weight,bias}
    /// decoder.norm_out.{weight,bias}
    /// </code>
    /// maps to diffusers:
    /// <code>
    /// decoder.mid_block.resnets.0|1.*, decoder.mid_block.attentions.0.{group_norm,to_q,to_k,to_v,to_out.0}
    /// decoder.up_blocks.{i}.resnets.{j}.* (nin_shortcut -> conv_shortcut)
    /// decoder.up_blocks.{i}.upsamplers.0.conv.*, decoder.conv_norm_out.*
    /// </code>
    /// conv_in / conv_out are identical in both schemes. Decode-only (encoder keys ignored).
    /// </summary>
    internal sealed class ComfyVaeWeightStore : IFloatTensorStore
    {
        private readonly IFloatTensorStore _src;

        public ComfyVaeWeightStore(IFloatTensorStore src) { _src = src; }

        public bool HasTensor(string name) => _src.HasTensor(MapToRaw(name));

        public float[] ReadFloat32(string name) => _src.ReadFloat32(MapToRaw(name));

        public long[] TensorShape(string name) => _src.TensorShape(MapToRaw(name));

        /// <summary>Translate a diffusers key (what ZImageVae asks for) to the raw-SD key in the file.</summary>
        private static string MapToRaw(string diffusers)
        {
            // decoder.conv_in / decoder.conv_out — identical
            if (diffusers == "decoder.conv_in.weight" || diffusers == "decoder.conv_in.bias") return diffusers;
            if (diffusers == "decoder.conv_out.weight" || diffusers == "decoder.conv_out.bias") return diffusers;

            // decoder.conv_norm_out -> decoder.norm_out
            if (diffusers.StartsWith("decoder.conv_norm_out.", StringComparison.Ordinal))
                return "decoder.norm_out." + diffusers.Substring("decoder.conv_norm_out.".Length);

            // decoder.mid_block.resnets.{0|1}.field -> decoder.mid.block_{1|2}.field
            if (diffusers.StartsWith("decoder.mid_block.resnets.", StringComparison.Ordinal))
            {
                string tail = diffusers.Substring("decoder.mid_block.resnets.".Length); // "0.conv1.weight"
                int dot = tail.IndexOf('.');
                int idx = int.Parse(tail.Substring(0, dot));
                string field = tail.Substring(dot + 1);
                return $"decoder.mid.block_{idx + 1}.{field}";
            }

            // decoder.mid_block.attentions.0.{group_norm|to_q|to_k|to_v|to_out.0} -> decoder.mid.attn_1.{norm|q|k|v|proj_out}
            if (diffusers.StartsWith("decoder.mid_block.attentions.0.", StringComparison.Ordinal))
            {
                string tail = diffusers.Substring("decoder.mid_block.attentions.0.".Length);
                string attn = tail switch
                {
                    var t when t.StartsWith("group_norm.", StringComparison.Ordinal) => "norm." + t.Substring("group_norm.".Length),
                    var t when t.StartsWith("to_q.", StringComparison.Ordinal) => "q." + t.Substring("to_q.".Length),
                    var t when t.StartsWith("to_k.", StringComparison.Ordinal) => "k." + t.Substring("to_k.".Length),
                    var t when t.StartsWith("to_v.", StringComparison.Ordinal) => "v." + t.Substring("to_v.".Length),
                    var t when t.StartsWith("to_out.0.", StringComparison.Ordinal) => "proj_out." + t.Substring("to_out.0.".Length),
                    _ => null
                };
                if (attn != null) return "decoder.mid.attn_1." + attn;
            }

            // decoder.up_blocks.{i}.resnets.{j}.field  -> decoder.up.{i}.block.{j}.field
            // decoder.up_blocks.{i}.upsamplers.0.conv.field -> decoder.up.{i}.upsample.conv.field
            if (diffusers.StartsWith("decoder.up_blocks.", StringComparison.Ordinal))
            {
                string tail = diffusers.Substring("decoder.up_blocks.".Length); // "{i}.resnets.{j}.field" or "{i}.upsamplers.0.conv.field"
                int d1 = tail.IndexOf('.');
                string iStr = tail.Substring(0, d1);
                string rest = tail.Substring(d1 + 1);

                if (rest.StartsWith("upsamplers.0.conv.", StringComparison.Ordinal))
                    return $"decoder.up.{iStr}.upsample.conv." + rest.Substring("upsamplers.0.conv.".Length);

                if (rest.StartsWith("resnets.", StringComparison.Ordinal))
                {
                    string rf = rest.Substring("resnets.".Length); // "{j}.field"
                    int d2 = rf.IndexOf('.');
                    string jStr = rf.Substring(0, d2);
                    string field = rf.Substring(d2 + 1);
                    if (field.StartsWith("conv_shortcut.", StringComparison.Ordinal))
                        field = "nin_shortcut." + field.Substring("conv_shortcut.".Length);
                    return $"decoder.up.{iStr}.block.{jStr}.{field}";
                }
            }

            // unknown — return as-is so the caller's HasTensor() yields false clearly
            return diffusers;
        }
    }
}
