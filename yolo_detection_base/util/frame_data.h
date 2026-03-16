#pragma once

#include <opencv2/core/cuda.hpp>
#include <chrono>

// gpu-resident frame with metadata
struct frame_data {
    cv::cuda::GpuMat gpu_frame;    // bgr frame in gpu memory
    std::chrono::steady_clock::time_point timestamp;
    int frame_id = 0;
};
