// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Linq;
using TensorSharp;
using TensorSharp.Cpu;
using TensorSharp.Cuda;
using TensorSharp.GGML;
using TensorSharp.Runtime;
using Xunit;

namespace InferenceWeb.Tests;

/// <summary>
/// The TTS/ASR custom op set (sqrt, gelu_erf, GPU-routed exp/log/cos, dim-0
/// reduction, argmax facade, F16/BF16 resident-weight helpers) must behave the
/// same on every backend: CPU as the always-available reference, CUDA and GGML
/// gated on their native libraries.
/// </summary>
public sealed class TtsAsrCustomOpTests
{
    private const float PiOver2 = 1.5707963267948966f;

    // erf in double precision via Abramowitz & Stegun 7.1.26 (|error| <= 1.5e-7);
    // .NET has no built-in erf. Accurate enough to validate every backend's
    // single-precision gelu_erf against.
    private static double Erf(double x)
    {
        bool neg = x < 0;
        double ax = Math.Abs(x);
        double t = 1.0 / (1.0 + 0.3275911 * ax);
        double y = 1.0 - ((((1.061405429 * t + -1.453152027) * t + 1.421413741) * t + -0.284496736) * t + 0.254829592) * t
            * Math.Exp(-ax * ax);
        return neg ? -y : y;
    }

    private static float GeluErfReference(float x)
        => 0.5f * x * (1.0f + (float)Erf(x * 0.70710678118));

    // ------------------------------------------------------------------ CPU

    private readonly IAllocator _cpu = new CpuAllocator(BlasEnum.DotNet);

    private static Tensor CpuTensor(IAllocator alloc, float[] values, params long[] sizes)
    {
        var t = new Tensor(alloc, DType.Float32, sizes);
        t.SetElementsAsFloat(values);
        return t;
    }

    private static void AssertClose(float[] expected, float[] observed, float tolerance = 1e-6f)
    {
        Assert.Equal(expected.Length, observed.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(MathF.Abs(expected[i] - observed[i]) <= tolerance,
                $"index {i}: expected {expected[i]}, observed {observed[i]}");
    }

    [Fact]
    public void CpuSqrtMatchesMathSqrtInPlaceAndSeparate()
    {
        float[] input = { 0f, 1f, 2.25f, 4f, 0.0625f, 1234.5f };
        using var src = CpuTensor(_cpu, input, 2, 3);
        using var dst = Ops.Sqrt(null, src);
        AssertClose(input.Select(MathF.Sqrt).ToArray(), dst.GetElementsAsFloat(input.Length));
        // in-place: the source must be unchanged, then overwritten on demand
        using var inplace = CpuTensor(_cpu, input, 2, 3);
        Ops.Sqrt(inplace, inplace);
        AssertClose(input.Select(MathF.Sqrt).ToArray(), inplace.GetElementsAsFloat(input.Length));
    }

    [Fact]
    public void CpuGeluErfMatchesErfReferenceAndDiffersFromTanhGelu()
    {
        float[] input = { -3f, -0.5f, 0f, 0.5f, 1f, 3f, 17f };
        using var src = CpuTensor(_cpu, input, input.Length);
        using var dst = Ops.GeluErf(null, src);
        AssertClose(input.Select(GeluErfReference).ToArray(), dst.GetElementsAsFloat(input.Length), 1e-6f);

        // the erf variant is a different activation from the tanh approximation
        using var tanhGelu = Ops.GELU(null, CpuTensor(_cpu, input, input.Length));
        float[] erfOut = dst.GetElementsAsFloat(input.Length);
        float[] tanhOut = tanhGelu.GetElementsAsFloat(input.Length);
        Assert.True(Enumerable.Range(0, input.Length).Any(i => MathF.Abs(erfOut[i] - tanhOut[i]) > 1e-4f),
            "gelu_erf must not silently alias the tanh-approximate GELU");
        // saturations: gelu_erf(-3) is slightly negative, gelu_erf(17) == 17
        Assert.True(erfOut[0] < 0f && erfOut[0] > -0.05f);
        Assert.Equal(17f, erfOut[^1], 3f);
    }

    [Fact]
    public void CpuMeanOverDim0MatchesColumnAverage()
    {
        float[,] m = { { 1, 2, 3 }, { 4, 5, 6 }, { 7, 8, 9 } };
        using var src = Tensor.FromArray(_cpu, m);
        using var mean = Ops.Mean(null, src, 0);
        AssertClose(new float[] { 4, 5, 6 }, mean.GetElementsAsFloat(3));
        using var sum = Ops.Sum(null, src, 0);
        AssertClose(new float[] { 12, 15, 18 }, sum.GetElementsAsFloat(3));
    }

    // ---------------------------------------------------------------- CUDA

    private static float[] ReadCuda(Tensor t)
    {
        var storage = (CudaStorage)t.Storage;
        storage.EnsureDeviceCurrent();
        storage.MarkDeviceModified();
        return t.GetElementsAsFloat((int)t.ElementCount());
    }

    private static Tensor CudaFloat(CudaAllocator allocator, float[] values, params long[] sizes)
    {
        var t = new Tensor(allocator, DType.Float32, sizes);
        t.SetElementsAsFloat(values);
        ((CudaStorage)t.Storage).EnsureDeviceCurrent();
        return t;
    }

    [CudaFact]
    public void CudaUnarySqrtExpLogCosGeluErfMatchCpuReference()
    {
        float[] input = { 0.25f, 1f, 2f, 2.25f, 4f, 0.5f, 3f, 0.0625f };
        using var allocator = new CudaAllocator();
        allocator.Context.MakeCurrent();
        using var src = CudaFloat(allocator, input, input.Length);

        using var sqrt = Ops.Sqrt(null, src);
        AssertClose(input.Select(MathF.Sqrt).ToArray(), ReadCuda(sqrt));

        using var exp = Ops.Exp(null, src);
        AssertClose(input.Select(MathF.Exp).ToArray(), ReadCuda(exp), 1e-5f);

        using var log = Ops.Log(null, CudaFloat(allocator, input.Skip(2).ToArray(), input.Length - 2));
        AssertClose(input.Skip(2).Select(x => MathF.Log(x)).ToArray(), ReadCuda(log), 1e-5f);

        using var cos = Ops.Cos(null, src);
        AssertClose(input.Select(MathF.Cos).ToArray(), ReadCuda(cos), 1e-5f);

        using var geluErf = Ops.GeluErf(null, src);
        AssertClose(input.Select(GeluErfReference).ToArray(), ReadCuda(geluErf), 1e-5f);
    }

    [CudaFact]
    public void CudaReduceDim0SumAndMeanMatchCpuAndNonFastPathShapeStillWorks()
    {
        var rng = new Random(42);
        float[] flat = Enumerable.Range(0, 37 * 11).Select(i => (float)(rng.NextDouble() * 4 - 2)).ToArray();
        float[] columnSums = new float[11];
        for (int r = 0; r < 37; r++)
            for (int c = 0; c < 11; c++)
                columnSums[c] += flat[r * 11 + c];

        using var allocator = new CudaAllocator();
        allocator.Context.MakeCurrent();
        using var src = CudaFloat(allocator, flat, 37, 11);

        using var sum = Ops.Sum(null, src, 0);
        AssertClose(columnSums, ReadCuda(sum), 1e-3f);

        using var mean = Ops.Mean(null, src, 0);
        AssertClose(columnSums.Select(v => v / 37).ToArray(), ReadCuda(mean), 1e-4f);

        // shapes outside the fast path (3-D, non-dim-0) still reduce correctly:
        // dim 0 of [2,3,5] sums the two planes into [3,5].
        using var small = CudaFloat(allocator, flat.Take(2 * 3 * 5).ToArray(), 2, 3, 5);
        float[] refSum = new float[3 * 5];
        for (int plane = 0; plane < 2; plane++)
            for (int i = 0; i < 3 * 5; i++)
                refSum[i] += flat[plane * 3 * 5 + i];
        using var sumDim0 = Ops.Sum(null, small, 0);
        AssertClose(refSum, ReadCuda(sumDim0), 1e-4f);
    }

    [CudaFact]
    public void CudaArgmaxFacadeMatchesReferenceIncludingFirstMaxTieBreak()
    {
        // row 0 has an exact tie on the max: the first occurrence must win,
        // row 1 exercises a strided reduce over 128 threads, row 2 a single row.
        float[] logits =
        {
            1, 9, 3, 9, 2, 9, 0, 4,             // max = 9, first at index 1
            -1, -2, -3, -4, -5, -6, -7, 128,    // max at the last index
            0.5f, 0.25f, 0.125f, 0.0625f, 3, 2, 1, 0,
        };
        int[] expected = { 1, 7, 4 };

        using var allocator = new CudaAllocator();
        allocator.Context.MakeCurrent();
        using var src = CudaFloat(allocator, logits, 3, 8);
        using var idx = new Tensor(allocator, DType.Int32, 3);
        ((CudaStorage)idx.Storage).EnsureDeviceCurrent();

        Assert.True(CudaReduceOps.TryArgmaxLastDim(idx, src), "the device argmax facade must handle contiguous f32 rows");
        ((CudaStorage)idx.Storage).MarkDeviceModified();
        Assert.Equal(expected, idx.GetElementsAsInt(3));
    }

    [CudaFact]
    public void CudaHalfCastsRoundTripAndHalfLinearMatchesReference()
    {
        var rng = new Random(7);
        float[] weight = Enumerable.Range(0, 8 * 16).Select(i => (float)(rng.NextDouble() * 2 - 1)).ToArray();
        float[] input = Enumerable.Range(0, 5 * 16).Select(i => (float)(rng.NextDouble() * 2 - 1)).ToArray();

        using var allocator = new CudaAllocator();
        allocator.Context.MakeCurrent();

        // F32 -> F16 -> F32 round trip through the resident-weight cast kernels
        using var f32 = CudaFloat(allocator, weight, 8, 16);
        using var f16 = new Tensor(allocator, DType.Float16, 8, 16);
        CudaHalfOps.CastF32ToF16(f16, f32);
        ((CudaStorage)f16.Storage).MarkDeviceModified();
        using var back = new Tensor(allocator, DType.Float32, 8, 16);
        CudaHalfOps.CastF16ToF32(back, f16);
        float[] roundTripped = ReadCuda(back);
        Assert.Equal(weight.Length, roundTripped.Length);
        for (int i = 0; i < weight.Length; i++)
            Assert.True(MathF.Abs(roundTripped[i] - weight[i]) <= 1e-3f * MathF.Max(1f, MathF.Abs(weight[i])),
                $"index {i}: expected {weight[i]}, observed {roundTripped[i]}");

        // result = input @ weight^T, F16 operands with F32 accumulation
        using var weightF16 = new Tensor(allocator, DType.Float16, 8, 16);
        CudaHalfOps.CastF32ToF16(weightF16, f32);
        using var inputF32 = CudaFloat(allocator, input, 5, 16);
        using var inputF16 = new Tensor(allocator, DType.Float16, 5, 16);
        CudaHalfOps.CastF32ToF16(inputF16, inputF32);
        using var result = new Tensor(allocator, DType.Float32, 5, 8);
        Assert.True(CudaHalfOps.TryHalfLinear(result, inputF16, weightF16), "TryHalfLinear must accept contiguous (rows,k)@(cols,k)^T");

        ((CudaStorage)result.Storage).MarkDeviceModified();
        float[] got = result.GetElementsAsFloat(5 * 8);
        for (int r = 0; r < 5; r++)
            for (int c = 0; c < 8; c++)
            {
                float want = 0f;
                for (int k = 0; k < 16; k++)
                    want += input[r * 16 + k] * weight[c * 16 + k];
                Assert.True(MathF.Abs(got[r * 8 + c] - want) <= 1e-2f * MathF.Max(1f, MathF.Abs(want)),
                    $"({r},{c}): expected {want}, observed {got[r * 8 + c]}");
            }
    }

    [CudaFact]
    public void CudaBf16CastsRoundTripWhenKernelPresent()
    {
        using var allocator = new CudaAllocator();
        allocator.Context.MakeCurrent();
        var kernels = allocator.Kernels;
        if (kernels == null || !kernels.HasBf16Casts)
            return; // PTX built for a pre-sm_80 target: bf16 casts are optional

        var rng = new Random(11);
        float[] values = Enumerable.Range(0, 64).Select(i => (float)(rng.NextDouble() * 200 - 100)).ToArray();

        using var f32 = CudaFloat(allocator, values, values.Length);
        using var bf16 = new Tensor(allocator, DType.BFloat16, values.Length);
        CudaBf16Ops.CastF32ToBf16(bf16, f32);
        ((CudaStorage)bf16.Storage).MarkDeviceModified();
        using var back = new Tensor(allocator, DType.Float32, values.Length);
        CudaBf16Ops.CastBf16ToF32(back, bf16);
        float[] roundTripped = ReadCuda(back);

        for (int i = 0; i < values.Length; i++)
        {
            // bf16 keeps the fp32 exponent range but only 8 mantissa bits:
            // relative round-trip error stays under 2^-9, and no overflow.
            float want = Bf16RoundTrip(values[i]);
            Assert.Equal(want, roundTripped[i], 3f);
            Assert.True(float.IsFinite(roundTripped[i]));
        }
    }

    private static float Bf16RoundTrip(float v)
    {
        // reference: round-to-nearest-even truncation to 8 mantissa bits
        uint bits = (uint)BitConverter.SingleToInt32Bits(v);
        uint lsb = (bits >> 16) & 1;
        uint rounded = (bits + 0x7fffu + lsb) & 0xffff0000u;
        return BitConverter.Int32BitsToSingle((int)rounded);
    }

    [CudaFact]
    public void CudaDiagnosticsReportsVramOccupancy()
    {
        // cuMemGetInfo reports for the current context; create one first.
        using var allocator = new CudaAllocator();
        allocator.Context.MakeCurrent();
        Assert.True(CudaDiagnostics.TryGetVramInfo(out long used, out long total));
        Assert.True(total > 0, "a live CUDA context must report a positive total VRAM");
        Assert.InRange(used, 0, total);
    }

    // ---------------------------------------------------------------- GGML

    private static void RunGgml(GgmlBackendType backend, Action<GgmlAllocator> test)
    {
        var allocator = new GgmlAllocator(new GgmlContext([0], backend), 0);
        try
        {
            test(allocator);
        }
        finally
        {
            GgmlBasicOps.ReleaseReuseComputeBuffers();
            GgmlBasicOps.ClearHostBufferCache();
        }
    }

    [GgmlFact(BackendType.GgmlCpu)]
    public void GgmlCpuSqrtCosGeluErfMatchReference() => RunGgml(GgmlBackendType.Cpu, GgmlUnarySuite);

    [GgmlFact(BackendType.GgmlCuda)]
    public void GgmlCudaSqrtCosGeluErfMatchReference() => RunGgml(GgmlBackendType.Cuda, GgmlUnarySuite);

    private static void GgmlUnarySuite(GgmlAllocator allocator)
    {
        float[] input = { 0.25f, 1f, 2.25f, 4f, 0.5f, 3f };
        using var src = CpuTensor(allocator, input, input.Length);

        using var sqrt = Ops.Sqrt(null, src);
        AssertClose(input.Select(MathF.Sqrt).ToArray(), sqrt.GetElementsAsFloat(input.Length));

        using var cos = Ops.Cos(null, src);
        AssertClose(input.Select(MathF.Cos).ToArray(), cos.GetElementsAsFloat(input.Length), 1e-5f);

        using var geluErf = Ops.GeluErf(null, src);
        AssertClose(input.Select(GeluErfReference).ToArray(), geluErf.GetElementsAsFloat(input.Length), 1e-5f);
    }
}
