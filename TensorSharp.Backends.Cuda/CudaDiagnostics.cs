// Public diagnostics facade: device VRAM occupancy for external hosts
// (eval harnesses). CudaDriverApi is internal to this assembly.
using System;
using TensorSharp.Cuda.Interop;

namespace TensorSharp.Cuda;

public static class CudaDiagnostics
{
    /// <summary>Device VRAM occupancy in bytes. False when no CUDA context exists.</summary>
    public static bool TryGetVramInfo(out long usedBytes, out long totalBytes)
    {
        try
        {
            int rc = CudaDriverApi.cuMemGetInfo(out UIntPtr free, out UIntPtr total);
            if (rc != 0)
            {
                usedBytes = totalBytes = 0;
                return false;
            }
            totalBytes = (long)total;
            usedBytes = (long)total - (long)free;
            return true;
        }
        catch
        {
            usedBytes = totalBytes = 0;
            return false;
        }
    }
}
