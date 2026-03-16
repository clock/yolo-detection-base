#pragma once

#include <cuda_runtime.h>

// nv12 to bgr conversion
// nv12 is a yuv 4:2:0 semi-planar format used by most capture cards
// the y plane is full resolution followed by an interleaved uv plane at half resolution
cudaError_t convert_nv12_to_bgr(const unsigned char* nv12_device,
                                 unsigned char*       bgr_device,
                                 int                  width,
                                 int                  height,
                                 cudaStream_t         stream);

// bgra to bgr conversion (strips alpha channel)
// dxgi desktop duplication delivers bgra so we strip the alpha before inference
cudaError_t convert_bgra_to_bgr(const unsigned char* bgra_device,
                                 unsigned char*       bgr_device,
                                 int                  width,
                                 int                  height,
                                 cudaStream_t         stream);
