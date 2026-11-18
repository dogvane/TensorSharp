// Public facade over half-precision compute for hosts that keep F16 weights
// resident on the device (e.g. fp16 safetensors checkpoints): elementwise
// F32<->F16 casts (ts_cast_*_f16 kernels) and a cuBLAS GemmEx path that
// multiplies F16 weight x F16 input with F32 accumulation and F32 output.
using System;
using TensorSharp.Cuda.Interop;
using TensorSharp;

namespace TensorSharp.Cuda
{
    /// <summary>
    /// Half-precision helpers. Weights stay CUDA_R_16F in device memory;
    /// activations are cast to F16 for the GEMM only and accumulated/output in
    /// F32, so norms/softmax/attention kernels continue to run on F32 tensors.
    /// </summary>
    public static class CudaHalfOps
    {
        /// <summary>Cast a contiguous F32 tensor to a contiguous F16 tensor (same element count).</summary>
        public static void CastF32ToF16(Tensor resultF16, Tensor srcF32)
        {
            if (!TryCast(resultF16, srcF32, halfToF32: false))
                throw new InvalidOperationException("CastF32ToF16 requires contiguous F32 source and F16 result of equal length.");
        }

        /// <summary>Cast a contiguous F16 tensor to a contiguous F32 tensor (same element count).</summary>
        public static void CastF16ToF32(Tensor resultF32, Tensor srcF16)
        {
            if (!TryCast(resultF32, srcF16, halfToF32: true))
                throw new InvalidOperationException("CastF16ToF32 requires contiguous F16 source and F32 result of equal length.");
        }

        private static bool TryCast(Tensor result, Tensor src, bool halfToF32)
        {
            if (result?.Storage is not CudaStorage resultStorage ||
                src?.Storage is not CudaStorage srcStorage ||
                result.ElementCount() != src.ElementCount() ||
                !result.IsContiguous() || !src.IsContiguous())
            {
                return false;
            }

            CudaAllocator allocator = resultStorage.AllocatorImpl;
            CudaKernels? kernels = allocator.Kernels;
            if (kernels == null)
                return false;

            IntPtr stream = allocator.Stream.Handle;
            srcStorage.EnsureDeviceCurrent();
            int count = checked((int)src.ElementCount());
            if (halfToF32)
            {
                kernels.LaunchCastF16ToF32(
                    srcStorage.DevicePtrAtElement(src.StorageOffset),
                    resultStorage.DevicePtrAtElement(result.StorageOffset),
                    count, stream);
            }
            else
            {
                kernels.LaunchCastF32ToF16(
                    srcStorage.DevicePtrAtElement(src.StorageOffset),
                    resultStorage.DevicePtrAtElement(result.StorageOffset),
                    count, stream);
            }
            resultStorage.MarkDeviceModified();
            return true;
        }

        /// <summary>
        /// result[rows, cols] = input[rows, k] @ weight[cols, k]^T with F16 weight and
        /// F16 input, F32 accumulation and F32 output (cuBLAS GemmEx, CUBLAS_COMPUTE_32F).
        /// </summary>
        public static bool TryHalfLinear(Tensor resultF32, Tensor inputF16, Tensor weightF16)
        {
            if (resultF32?.Storage is not CudaStorage resultStorage ||
                inputF16?.Storage is not CudaStorage inputStorage ||
                weightF16?.Storage is not CudaStorage weightStorage ||
                inputF16.ElementType != DType.Float16 || weightF16.ElementType != DType.Float16 ||
                resultF32.ElementType != DType.Float32 ||
                inputF16.DimensionCount != 2 || weightF16.DimensionCount != 2 ||
                resultF32.DimensionCount != 2 ||
                weightF16.Sizes[1] != inputF16.Sizes[1] ||
                resultF32.Sizes[0] != inputF16.Sizes[0] ||
                resultF32.Sizes[1] != weightF16.Sizes[0] ||
                !inputF16.IsContiguous() || !weightF16.IsContiguous() || !resultF32.IsContiguous())
            {
                return false;
            }

            CudaAllocator allocator = resultStorage.AllocatorImpl;
            CudaCublasHandle blas = allocator.Blas;
            if (blas == null)
                return false;

            long rows = inputF16.Sizes[0];
            long shared = inputF16.Sizes[1];
            long cols = weightF16.Sizes[0];
            if (rows == 0 || shared == 0 || cols == 0 || rows * shared > int.MaxValue)
                return false;

            // cublas is column-major: C^T = W @ input^T, with C^T (cols x rows) covering
            // result's row-major (rows x cols). A = weight (cols x k) row-major => opA = T,
            // lda = k; B = input (rows x k) row-major viewed as (k x rows) col-major => opB = N,
            // ldb = k; C = result viewed col-major (cols x rows), ldc = cols.
            float alpha = 1f;
            float beta = 0f;
            inputStorage.EnsureDeviceCurrent();
            weightStorage.EnsureDeviceCurrent();
            blas.SetStream(allocator.Stream.Handle);
            CublasApi.cublasGemmEx(
                blas.Handle,
                CublasApi.CUBLAS_OP_T,
                CublasApi.CUBLAS_OP_N,
                (int)cols,
                (int)rows,
                (int)shared,
                ref alpha,
                weightStorage.DevicePtrAtElement(weightF16.StorageOffset),
                CublasApi.CUDA_R_16F,
                (int)shared,
                inputStorage.DevicePtrAtElement(inputF16.StorageOffset),
                CublasApi.CUDA_R_16F,
                (int)shared,
                ref beta,
                resultStorage.DevicePtrAtElement(resultF32.StorageOffset),
                CublasApi.CUDA_R_32F,
                (int)cols,
                CublasApi.CUBLAS_COMPUTE_32F,
                CublasApi.CUBLAS_GEMM_DEFAULT).ThrowOnCublasError();
            resultStorage.MarkDeviceModified();
            return true;
        }
    }
}
