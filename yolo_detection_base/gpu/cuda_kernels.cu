#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include "cuda_kernels.h"

// -------------------------------------------------------------------
// nv12 to bgr
// uses bt.601 coefficients - standard for sd and most capture card output
// each thread handles one pixel
// -------------------------------------------------------------------

__global__ void nv12_to_bgr_kernel(const unsigned char* __restrict__ nv12,
                                    unsigned char*       __restrict__ bgr,
                                    int width, int height)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    const unsigned char* y_plane  = nv12;
    const unsigned char* uv_plane = nv12 + width * height;

    // luma sample
    const int yv = y_plane[y * width + x];

    // chroma sample - uv is at half resolution, bilinear would be better
    // but nearest neighbor is much faster and sufficient for detection
    const int uv_idx = (y / 2) * width + (x & ~1);
    const int u = static_cast<int>(uv_plane[uv_idx])     - 128;
    const int v = static_cast<int>(uv_plane[uv_idx + 1]) - 128;

    // bt.601 full range conversion
    const int c = yv - 16;
    int r = (298 * c + 409 * v + 128) >> 8;
    int g = (298 * c - 100 * u - 208 * v + 128) >> 8;
    int b = (298 * c + 516 * u + 128) >> 8;

    // clamp to [0, 255]
    r = r < 0 ? 0 : (r > 255 ? 255 : r);
    g = g < 0 ? 0 : (g > 255 ? 255 : g);
    b = b < 0 ? 0 : (b > 255 ? 255 : b);

    // opencv convention is bgr
    const int out = (y * width + x) * 3;
    bgr[out + 0] = static_cast<unsigned char>(b);
    bgr[out + 1] = static_cast<unsigned char>(g);
    bgr[out + 2] = static_cast<unsigned char>(r);
}

// -------------------------------------------------------------------
// bgra to bgr - strips the alpha channel
// each thread handles one pixel
// -------------------------------------------------------------------

__global__ void bgra_to_bgr_kernel(const unsigned char* __restrict__ bgra,
                                    unsigned char*       __restrict__ bgr,
                                    int width, int height)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    const int src = (y * width + x) * 4;
    const int dst = (y * width + x) * 3;

    bgr[dst + 0] = bgra[src + 0];   // b
    bgr[dst + 1] = bgra[src + 1];   // g
    bgr[dst + 2] = bgra[src + 2];   // r
    // alpha channel discarded
}

// -------------------------------------------------------------------
// host wrappers
// -------------------------------------------------------------------

extern "C" {

cudaError_t convert_nv12_to_bgr(const unsigned char* nv12_device,
                                  unsigned char*       bgr_device,
                                  int                  width,
                                  int                  height,
                                  cudaStream_t         stream)
{
    const dim3 block(16, 16);
    const dim3 grid((width  + block.x - 1) / block.x,
                    (height + block.y - 1) / block.y);
    nv12_to_bgr_kernel<<<grid, block, 0, stream>>>(nv12_device, bgr_device, width, height);
    return cudaGetLastError();
}

cudaError_t convert_bgra_to_bgr(const unsigned char* bgra_device,
                                  unsigned char*       bgr_device,
                                  int                  width,
                                  int                  height,
                                  cudaStream_t         stream)
{
    const dim3 block(16, 16);
    const dim3 grid((width  + block.x - 1) / block.x,
                    (height + block.y - 1) / block.y);
    bgra_to_bgr_kernel<<<grid, block, 0, stream>>>(bgra_device, bgr_device, width, height);
    return cudaGetLastError();
}

} // extern "C"
