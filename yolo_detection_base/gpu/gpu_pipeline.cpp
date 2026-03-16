#define NOMINMAX
#include "gpu_pipeline.h"
#include "cuda_kernels.h"
#include <cstdio>
#include <algorithm>
#include <stdexcept>

// forward declare the cuda entry points from cuda_kernels.cu
extern "C" cudaError_t convert_nv12_to_bgr(const unsigned char*, unsigned char*, int, int, cudaStream_t);
extern "C" cudaError_t convert_bgra_to_bgr(const unsigned char*, unsigned char*, int, int, cudaStream_t);

gpu_pipeline::~gpu_pipeline() {
    shutdown();
}

bool gpu_pipeline::initialize(int width, int height) {
    if (initialized_.load(std::memory_order_acquire)) shutdown();

    width_     = width;
    height_    = height;
    nv12_size_ = static_cast<size_t>(width) * height * 3 / 2;
    bgr_size_  = static_cast<size_t>(width) * height * 3;

    // allocate nv12 staging buffer on gpu
    if (cudaMalloc(&gpu_nv12_, nv12_size_) != cudaSuccess) {
        fprintf(stderr, "gpu_pipeline: failed to alloc nv12 buffer (%zu bytes)\n", nv12_size_);
        return false;
    }

    // allocate ping-pong bgr output buffers
    for (int i = 0; i < 2; ++i) {
        if (cudaMalloc(&gpu_bgr_[i], bgr_size_) != cudaSuccess) {
            fprintf(stderr, "gpu_pipeline: failed to alloc bgr buffer %d\n", i);
            return false;
        }
        if (cudaEventCreate(&done_event_[i]) != cudaSuccess) {
            fprintf(stderr, "gpu_pipeline: failed to create sync event %d\n", i);
            return false;
        }
    }

    // two independent streams let conversion and inference overlap
    if (cudaStreamCreate(&conversion_stream_) != cudaSuccess) return false;
    if (cudaStreamCreate(&inference_stream_)  != cudaSuccess) return false;

    // prefer l1 cache for kernel code - helps the color conversion kernels
    cudaDeviceSetCacheConfig(cudaFuncCachePreferL1);

    initialized_.store(true, std::memory_order_release);
    printf("gpu_pipeline: initialized %dx%d (nv12=%zu bgr=%zu bytes per buffer)\n",
           width, height, nv12_size_, bgr_size_);
    return true;
}

void gpu_pipeline::shutdown() {
    if (!initialized_.load(std::memory_order_acquire)) return;

    if (gpu_nv12_)   { cudaFree(gpu_nv12_);   gpu_nv12_ = nullptr; }
    for (int i = 0; i < 2; ++i) {
        if (gpu_bgr_[i])    { cudaFree(gpu_bgr_[i]);          gpu_bgr_[i]    = nullptr; }
        if (done_event_[i]) { cudaEventDestroy(done_event_[i]); done_event_[i] = nullptr; }
    }
    if (conversion_stream_) { cudaStreamDestroy(conversion_stream_); conversion_stream_ = nullptr; }
    if (inference_stream_)  { cudaStreamDestroy(inference_stream_);  inference_stream_  = nullptr; }

    initialized_.store(false, std::memory_order_release);
}

cv::cuda::GpuMat gpu_pipeline::process_frame(const raw_frame& frame) {
    if (!initialized_.load(std::memory_order_acquire)) {
        return cv::cuda::GpuMat();
    }
    if (!frame.data || frame.width != width_ || frame.height != height_) {
        return cv::cuda::GpuMat();
    }

    // select which ping-pong buffer to write into
    const bool use0  = use_buf0_.load();
    const int  idx   = use0 ? 0 : 1;
    unsigned char* dst = gpu_bgr_[idx];

    // wait for the previous operation on this buffer to finish
    cudaEventSynchronize(done_event_[idx]);

    // dispatch based on pixel format
    switch (frame.format) {
        case pixel_format::nv12: upload_nv12(frame, dst); break;
        case pixel_format::bgra: upload_bgra(frame, dst); break;
        case pixel_format::bgr:  upload_bgr (frame, dst); break;
    }

    // record a completion event on the conversion stream
    cudaEventRecord(done_event_[idx], conversion_stream_);

    // build a GpuMat header that points into our gpu buffer
    cv::cuda::GpuMat out(height_, width_, CV_8UC3, dst);

    // flip the ping-pong selection for the next frame
    use_buf0_.store(!use0);

    return out;
}

void gpu_pipeline::upload_nv12(const raw_frame& f, unsigned char* bgr_buf) {
    // copy nv12 host data to gpu staging buffer, then run color conversion kernel
    cudaMemcpyAsync(gpu_nv12_, f.data, nv12_size_, cudaMemcpyHostToDevice, conversion_stream_);
    convert_nv12_to_bgr(gpu_nv12_, bgr_buf, width_, height_, conversion_stream_);
}

void gpu_pipeline::upload_bgra(const raw_frame& f, unsigned char* bgr_buf) {
    // dxgi frames are bgra - we need a temporary gpu buffer for the raw data
    // allocate inline using cuda async malloc to avoid extra member variables
    unsigned char* gpu_bgra = nullptr;
    const size_t   bgra_sz  = static_cast<size_t>(width_) * height_ * 4;
    cudaMalloc(&gpu_bgra, bgra_sz);
    cudaMemcpyAsync(gpu_bgra, f.data, bgra_sz, cudaMemcpyHostToDevice, conversion_stream_);
    convert_bgra_to_bgr(gpu_bgra, bgr_buf, width_, height_, conversion_stream_);
    // schedule the free on the same stream so it happens after the kernel finishes
    cudaFreeAsync(gpu_bgra, conversion_stream_);
}

void gpu_pipeline::upload_bgr(const raw_frame& f, unsigned char* bgr_buf) {
    // bgr is already the correct format - just copy to gpu
    cudaMemcpyAsync(bgr_buf, f.data, bgr_size_, cudaMemcpyHostToDevice, conversion_stream_);
}

cv::cuda::GpuMat gpu_pipeline::center_crop(const cv::cuda::GpuMat& frame,
                                             int crop_size,
                                             int& offset_x, int& offset_y)
{
    // clamp crop size so it fits within the frame
    const int clamped = std::min(crop_size, std::min(frame.cols, frame.rows));
    offset_x = (frame.cols - clamped) / 2;
    offset_y = (frame.rows - clamped) / 2;

    return frame(cv::Rect(offset_x, offset_y, clamped, clamped));
}
