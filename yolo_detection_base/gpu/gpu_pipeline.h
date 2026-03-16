#pragma once

// gpu pipeline manages cuda resources for high-speed frame processing
// it receives raw frames from any capture source (nv12, bgra, or bgr)
// and converts them to bgr on the gpu using ping-pong double buffering
// ping-pong lets the cpu upload the next frame while inference runs on the current one

#include "../capture/capture_source.h"
#include <opencv2/core/cuda.hpp>
#include <cuda_runtime.h>
#include <atomic>

class gpu_pipeline {
public:
    gpu_pipeline()  = default;
    ~gpu_pipeline();

    gpu_pipeline(const gpu_pipeline&)            = delete;
    gpu_pipeline& operator=(const gpu_pipeline&) = delete;

    // allocate gpu buffers and cuda streams for the given frame dimensions
    bool initialize(int width, int height);

    // release all gpu resources
    void shutdown();

    // upload a raw frame from any capture source and convert it to bgr on the gpu
    // returns a cv::cuda::GpuMat (CV_8UC3 bgr) pointing into the current ping-pong buffer
    // the returned mat is valid until the next call to process_frame on the same buffer slot
    cv::cuda::GpuMat process_frame(const raw_frame& frame);

    // extract a square center crop from a bgr gpu frame
    // offset_x and offset_y receive the pixel offset of the crop within the full frame
    static cv::cuda::GpuMat center_crop(const cv::cuda::GpuMat& frame,
                                         int crop_size,
                                         int& offset_x, int& offset_y);

    [[nodiscard]] cudaStream_t conversion_stream() const { return conversion_stream_; }
    [[nodiscard]] cudaStream_t inference_stream()  const { return inference_stream_; }
    [[nodiscard]] int  width()          const { return width_; }
    [[nodiscard]] int  height()         const { return height_; }
    [[nodiscard]] bool is_initialized() const { return initialized_.load(std::memory_order_acquire); }

private:
    void upload_nv12 (const raw_frame& f, unsigned char* bgr_buf);
    void upload_bgra (const raw_frame& f, unsigned char* bgr_buf);
    void upload_bgr  (const raw_frame& f, unsigned char* bgr_buf);

    // gpu nv12 staging buffer (only used for nv12 input)
    unsigned char* gpu_nv12_     = nullptr;

    // ping-pong bgr output buffers
    unsigned char* gpu_bgr_[2]   = { nullptr, nullptr };
    cudaEvent_t    done_event_[2] = { nullptr, nullptr };
    std::atomic<bool> use_buf0_  { true };

    cudaStream_t conversion_stream_ = nullptr;
    cudaStream_t inference_stream_  = nullptr;

    int    width_     = 0;
    int    height_    = 0;
    size_t nv12_size_ = 0;
    size_t bgr_size_  = 0;

    std::atomic<bool> initialized_{ false };
};
