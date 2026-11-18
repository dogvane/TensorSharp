// Public facade over CudaQuantizedOps for hosts that keep raw ggml-quant
// weights resident on the device (GGUF checkpoints) instead of dequantizing
// at load time. CudaStorage.DeviceBuffer is internal, so external assemblies
// cannot reach the device pointer on their own; this exposes just the two
// operations they need: upload raw quant bytes, and run the resident-weight
// quantized GEMM (no host copy, no upload cache — the caller owns residency).
using System;
using TensorSharp;

namespace TensorSharp.Cuda;

public static class QuantizedGemmAccess
{
    /// <summary>
    /// Upload raw ggml-quant tensor bytes to the device. The returned tensor
    /// is an opaque byte container (allocated as Float32 elements for the
    /// allocator); pass it back to <see cref="TryAddmmQuantized"/> unchanged.
    /// </summary>
    public static Tensor UploadRaw(IAllocator allocator, byte[] data)
    {
        int floats = (data.Length + 3) / 4;
        var host = new float[floats];
        System.Buffer.BlockCopy(data, 0, host, 0, data.Length);
        var t = new Tensor(allocator, DType.Float32, floats);
        t.CopyFrom(host);
        return t;
    }

    /// <summary>
    /// y[rows, ne1] = input[rows, ne0] @ W, where W is the raw ggml-quant
    /// weight in gguf layout (ne0 = in-features, fastest; ne1 = out-features)
    /// previously uploaded via <see cref="UploadRaw"/>. Computes with the
    /// ggml-MMQ-style kernels (Q4_K/Q5_K/Q6_K dp4a, Q8_0 int8-MMA) without
    /// dequantizing. Returns false when the type/dimensions have no quantized
    /// kernel (caller should fall back to a dequantized F32 GEMM).
    /// </summary>
    public static bool TryAddmmQuantized(Tensor result, Tensor input, Tensor weightDeviceBytes,
        int ggmlType, long ne0, long ne1)
    {
        if (weightDeviceBytes.Storage is not CudaStorage cs)
            return false;
        // the byte container was filled via CopyFrom, which lands in the host
        // shadow and defers the upload to the next dispatch — force it now,
        // because the resident GEMM below reads the device pointer directly
        cs.EnsureDeviceCurrent();
        IntPtr devPtr = cs.DeviceBuffer;
        try
        {
            CudaQuantizedOps.AddmmResidentToFloat32(result, input, devPtr, ggmlType, ne0, ne1);
            return true;
        }
        catch (NotSupportedException)
        {
            return false;   // no kernel for this type/dims — caller falls back
        }
    }
}
