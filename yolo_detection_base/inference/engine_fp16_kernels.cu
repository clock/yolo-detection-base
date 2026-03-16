#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <device_launch_parameters.h>

// convert a float32 array to float16 on the gpu
// used when the tensorrt engine expects fp16 input but opencv produces fp32 blobs
// each thread converts one element
__global__ void fp32_to_fp16_kernel(const float* __restrict__ src,
                                     __half*      __restrict__ dst,
                                     int          count)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        dst[i] = __float2half(src[i]);
    }
}

// launch wrapper called from the trt_engine host code
void launch_fp32_to_fp16(const float* src, __half* dst, int count, cudaStream_t stream) {
    constexpr int block_size = 256;
    const     int grid_size  = (count + block_size - 1) / block_size;
    fp32_to_fp16_kernel<<<grid_size, block_size, 0, stream>>>(src, dst, count);
}
