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
    /// FlowMatch Euler discrete scheduler for Z-Image, mirroring the reference Python
    /// <c>FlowMatchEulerDiscreteScheduler</c> (<c>src/zimage/scheduler.py</c>).
    ///
    /// The reference scheduler_config sets <c>use_dynamic_shifting=False</c> and <c>shift=3.0</c>
    /// (DEFAULT_SCHEDULER_SHIFT). Although the pipeline computes <c>mu = calculate_shift(...)</c>,
    /// <c>set_timesteps</c> takes the static-shift branch (the else at scheduler.py:88) which uses
    /// <c>self.shift</c>, NOT <c>mu</c> — so <c>mu</c> is effectively ignored. The pipeline also
    /// forces <c>sigma_min = 0.0</c> before <c>set_timesteps</c>, so the sigma grid is
    /// <c>linspace(1.0, 0, N+1)[:-1]</c> = {1.0, (N-1)/N, ..., 1/N}, then the static shift, then a
    /// trailing 0 is appended.
    /// </summary>
    internal sealed class ZImageScheduler
    {
        private const int NumTrainTimesteps = 1000;

        public float[] Sigmas { get; }      // length steps+1, ending at 0 (appended terminal)
        public float[] Timesteps { get; }   // length steps, = sigma*1000

        public int Steps => Timesteps.Length;

        /// <param name="shift">Static shift from scheduler_config (DEFAULT_SCHEDULER_SHIFT=3.0).</param>
        public ZImageScheduler(int numSteps, float shift = 3.0f)
        {
            var sigmas = new float[numSteps + 1];
            for (int i = 0; i < numSteps; i++)
            {
                // linspace(1.0, 0, N+1)[:-1] -> s = 1.0 - i/N
                double s = numSteps == 0 ? 1.0 : 1.0 - (double)i / numSteps;
                sigmas[i] = (float)(shift * s / (1.0 + (shift - 1.0) * s));
            }
            sigmas[numSteps] = 0f;
            Sigmas = sigmas;
            Timesteps = new float[numSteps];
            for (int i = 0; i < numSteps; i++) Timesteps[i] = sigmas[i] * NumTrainTimesteps;
        }

        /// <summary>Euler step: <c>x_next = x + (sigma_next - sigma) * velocity</c>.
        /// Note the pipeline negates the model output before calling this, so <paramref name="velocity"/>
        /// here is <c>-model_out</c>.</summary>
        public void Step(float[] latents, float[] velocity, int stepIndex)
        {
            float dt = Sigmas[stepIndex + 1] - Sigmas[stepIndex];
            for (long i = 0; i < latents.Length; i++)
                latents[i] += dt * velocity[i];
        }
    }
}
