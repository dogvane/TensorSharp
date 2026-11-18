// Public facade for row-wise argmax over the last dimension (the greedy-decode
// sampling step). The registered "argmax" registry op falls back to the CPU for
// dimension-1 reductions; this kernel keeps the whole vocab-size scan on device,
// which is what makes an argmax node legal inside a captured decode graph.
using System;
using TensorSharp;

namespace TensorSharp.Cuda
{
    public static class CudaReduceOps
    {
        /// <summary>
        /// resultIdx[row] = index of the maximum value in src[row, *] (first-maximum
        /// tie-break, matching numpy/torch). src: contiguous F32 (rows, cols);
        /// resultIdx: contiguous Int32 with at least <paramref name="rows"/> elements.
        /// </summary>
        public static bool TryArgmaxLastDim(Tensor resultIdx, Tensor src)
        {
            if (resultIdx?.Storage is not CudaStorage resultStorage ||
                src?.Storage is not CudaStorage srcStorage ||
                src.ElementType != DType.Float32 || resultIdx.ElementType != DType.Int32 ||
                src.DimensionCount < 1 || !src.IsContiguous() || !resultIdx.IsContiguous())
            {
                return false;
            }

            int cols = checked((int)src.Sizes[^1]);
            long rows = src.ElementCount() / cols;
            if (rows <= 0 || cols <= 0 || resultIdx.ElementCount() < rows)
                return false;

            CudaAllocator allocator = resultStorage.AllocatorImpl;
            CudaKernels? kernels = allocator.Kernels;
            if (kernels == null || !kernels.HasArgmaxLastDim)
                return false;

            srcStorage.EnsureDeviceCurrent();
            allocator.Context.MakeCurrent();
            kernels.LaunchArgmaxLastDimF32(
                srcStorage.DevicePtrAtElement(src.StorageOffset),
                resultStorage.DevicePtrAtElement(resultIdx.StorageOffset),
                checked((int)rows),
                cols,
                allocator.Stream.Handle);
            resultStorage.MarkDeviceModified();
            return true;
        }
    }
}
