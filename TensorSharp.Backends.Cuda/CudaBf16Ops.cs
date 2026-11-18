// Public facade over bfloat16 compute for hosts that keep BF16 weights
// resident on the device (bf16 safetensors/GGUF checkpoints): elementwise
// F32<->BF16 casts (ts_cast_*_bf16 kernels, sm_80+) and a cuBLAS GemmEx path
// that multiplies BF16 weight x BF16 input with F32 accumulation and F32
// output. bf16 keeps the fp32 exponent range, so bf16 weights only lose
// mantissa bits (never overflow), unlike fp16 weight storage.
using System;
using TensorSharp;
using TensorSharp.Cuda.Interop;

namespace TensorSharp.Cuda
{
    /// <summary>
    /// BFloat16 helpers. Weights stay CUDA_R_16BF in device memory; activations
    /// are cast to BF16 for the GEMM only and accumulated/output in F32, so the
    /// F32 norm/softmax/attention kernels keep operating unchanged.
    /// </summary>
    public static class CudaBf16Ops
    {
        public const int CudaR16Bf = 14; // CUDA_R_16BF

        /// <summary>Cast a contiguous F32 tensor to a contiguous BF16 tensor (same element count).</summary>
        public static void CastF32ToBf16(Tensor resultBf16, Tensor srcF32)
        {
            if (!TryCast(resultBf16, srcF32, bf16ToF32: false))
                throw new InvalidOperationException("CastF32ToBf16 requires contiguous F32 source and BF16 result of equal length.");
        }

        /// <summary>Cast a contiguous BF16 tensor to a contiguous F32 tensor (same element count).</summary>
        public static void CastBf16ToF32(Tensor resultF32, Tensor srcBf16)
        {
            if (!TryCast(resultF32, srcBf16, bf16ToF32: true))
                throw new InvalidOperationException("CastBf16ToF32 requires contiguous BF16 source and F32 result of equal length.");
        }

        private static bool TryCast(Tensor result, Tensor src, bool bf16ToF32)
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
            if (kernels == null || !kernels.HasBf16Casts)
                return false;

            IntPtr stream = allocator.Stream.Handle;
            srcStorage.EnsureDeviceCurrent();
            int count = checked((int)src.ElementCount());
            if (bf16ToF32)
            {
                kernels.LaunchCastBf16ToF32(
                    srcStorage.DevicePtrAtElement(src.StorageOffset),
                    resultStorage.DevicePtrAtElement(result.StorageOffset),
                    count, stream);
            }
            else
            {
                kernels.LaunchCastF32ToBf16(
                    srcStorage.DevicePtrAtElement(src.StorageOffset),
                    resultStorage.DevicePtrAtElement(result.StorageOffset),
                    count, stream);
            }
            resultStorage.MarkDeviceModified();
            return true;
        }

        /// <summary>
        /// result[rows, cols] = input[rows, k] @ weight[cols, k]^T with BF16 weight and
        /// BF16 input, F32 accumulation and F32 output (cuBLAS GemmEx, CUBLAS_COMPUTE_32F).
        /// </summary>
        public static bool TryBf16Linear(Tensor resultF32, Tensor inputBf16, Tensor weightBf16)
        {
            if (resultF32?.Storage is not CudaStorage resultStorage ||
                inputBf16?.Storage is not CudaStorage inputStorage ||
                weightBf16?.Storage is not CudaStorage weightStorage ||
                inputBf16.ElementType != DType.BFloat16 || weightBf16.ElementType != DType.BFloat16 ||
                resultF32.ElementType != DType.Float32 ||
                inputBf16.DimensionCount != 2 || weightBf16.DimensionCount != 2 ||
                resultF32.DimensionCount != 2 ||
                weightBf16.Sizes[1] != inputBf16.Sizes[1] ||
                resultF32.Sizes[0] != inputBf16.Sizes[0] ||
                resultF32.Sizes[1] != weightBf16.Sizes[0] ||
                !inputBf16.IsContiguous() || !weightBf16.IsContiguous() || !resultF32.IsContiguous())
            {
                return false;
            }

            CudaAllocator allocator = resultStorage.AllocatorImpl;
            CudaCublasHandle blas = allocator.Blas;
            if (blas == null)
                return false;

            long rows = inputBf16.Sizes[0];
            long shared = inputBf16.Sizes[1];
            long cols = weightBf16.Sizes[0];
            if (rows == 0 || shared == 0 || cols == 0 || rows * shared > int.MaxValue)
                return false;

            // Same column-major mapping as CudaHalfOps.TryHalfLinear:
            // A = weight (cols x k) row-major => opA = T, lda = k;
            // B = input (rows x k) row-major viewed as (k x rows) col-major => opB = N, ldb = k;
            // C = result viewed col-major (cols x rows), ldc = cols.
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
                weightStorage.DevicePtrAtElement(weightBf16.StorageOffset),
                CudaR16Bf,
                (int)shared,
                inputStorage.DevicePtrAtElement(inputBf16.StorageOffset),
                CudaR16Bf,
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
