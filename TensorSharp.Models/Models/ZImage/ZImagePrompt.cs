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
    /// Builds the Qwen3 chat-template prompt string for Z-Image. Mirrors the reference Python
    /// <c>tokenizer.apply_chat_template(messages=[{"role":"user","content":prompt}],
    /// add_generation_prompt=True, enable_thinking=True)</c> — Qwen3 ChatML form. The Z-Image text
    /// encoder is Qwen3-4B (<c>cap_feat_dim == HiddenSize == 2560</c>).
    /// </summary>
    internal static class ZImagePrompt
    {
        // Qwen3 ChatML template (add_generation_prompt=True). With enable_thinking=True the assistant
        // turn is opened and the model would emit <think>...</think> during generation; as an encoder we
        // only need the prompt up to the assistant prefix, matching the reference's tokenization.
        public static string Build(string prompt)
        {
            return $"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n";
        }

        public static string BuildNegative(string negativePrompt)
        {
            if (string.IsNullOrEmpty(negativePrompt)) negativePrompt = "";
            return Build(negativePrompt);
        }
    }
}
