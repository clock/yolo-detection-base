#pragma once

// shared utilities and types used by the tensorrt engine

#include <NvInfer.h>
#include <array>
#include <cuda_runtime.h>
#include <memory>
#include <string>
#include <vector>
#include <stdexcept>
#include <iostream>
#include <fstream>
#include <filesystem>
#include <opencv2/core/cuda.hpp>
#include <opencv2/cudaarithm.hpp>
#include <opencv2/cudaimgproc.hpp>
#include <opencv2/cudawarping.hpp>

// -------------------------------------------------------------------
// precision enum
// -------------------------------------------------------------------

enum class trt_precision { fp16, fp32 };

// -------------------------------------------------------------------
// options passed to trt_engine at construction
// -------------------------------------------------------------------

struct trt_engine_options {
    trt_precision precision     = trt_precision::fp16;
    int           device_index  = 0;
    int32_t       opt_batch     = 1;
    int32_t       max_batch     = 1;
};

// -------------------------------------------------------------------
// tensorrt logger - only prints warnings and above
// -------------------------------------------------------------------

class trt_logger : public nvinfer1::ILogger {
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING) {
            std::cout << "[trt] " << msg << "\n";
        }
    }
};

// -------------------------------------------------------------------
// small utilities
// -------------------------------------------------------------------

namespace trt_util {

inline bool file_exists(const std::string& path) {
    return std::filesystem::exists(path);
}

inline void check_cuda(cudaError_t err) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("cuda error: ") + cudaGetErrorString(err));
    }
}

// returns all device names enumerated by cuda
inline std::vector<std::string> device_names() {
    int count = 0;
    cudaGetDeviceCount(&count);
    std::vector<std::string> names;
    names.reserve(count);
    for (int i = 0; i < count; ++i) {
        cudaDeviceProp prop{};
        cudaGetDeviceProperties(&prop, i);
        names.emplace_back(prop.name);
    }
    return names;
}

// derive a cache filename for a tensorrt engine given an onnx path and options
inline std::string engine_cache_name(const std::string& onnx_path,
                                      const trt_engine_options& opts)
{
    namespace fs = std::filesystem;
    fs::path p(onnx_path);
    // stem is just the filename without extension
    std::string base = (p.parent_path() / p.stem()).string();

    auto names = device_names();
    if (static_cast<size_t>(opts.device_index) >= names.size()) {
        throw std::runtime_error("device index out of range");
    }
    // strip spaces from device name so the filename is clean
    std::string dev = names[opts.device_index];
    dev.erase(std::remove_if(dev.begin(), dev.end(), ::isspace), dev.end());

    return base + ".engine." + dev
         + (opts.precision == trt_precision::fp16 ? ".fp16" : ".fp32")
         + "." + std::to_string(opts.max_batch)
         + "." + std::to_string(opts.opt_batch);
}

// resize an image to a target size while preserving aspect ratio
// padding is added to the bottom and right with bgcolor
inline cv::cuda::GpuMat letterbox(const cv::cuda::GpuMat& src,
                                   int target_h, int target_w,
                                   const cv::Scalar& bgcolor = {0, 0, 0})
{
    const float scale = std::min(target_w / static_cast<float>(src.cols),
                                 target_h / static_cast<float>(src.rows));
    const int unpad_w = static_cast<int>(src.cols * scale);
    const int unpad_h = static_cast<int>(src.rows * scale);

    cv::cuda::GpuMat resized(unpad_h, unpad_w, CV_8UC3);
    cv::cuda::resize(src, resized, resized.size());

    cv::cuda::GpuMat out(target_h, target_w, CV_8UC3, bgcolor);
    resized.copyTo(out(cv::Rect(0, 0, resized.cols, resized.rows)));
    return out;
}

// convert a batch of bgr gpu mats to a normalized fp32 nchw blob for tensorrt
// sub_vals and div_vals apply channel-wise normalization after /255
inline cv::cuda::GpuMat make_fp32_blob(const std::vector<cv::cuda::GpuMat>& batch,
                                        const std::array<float, 3>& sub_vals,
                                        const std::array<float, 3>& div_vals,
                                        bool normalize)
{
    const int n   = static_cast<int>(batch.size());
    const int h   = batch[0].rows;
    const int w   = batch[0].cols;
    const size_t px = static_cast<size_t>(h) * w;

    // layout: all channels of all images in chw order
    cv::cuda::GpuMat flat(1, static_cast<int>(n * px * 3), CV_8UC1);

    for (int img = 0; img < n; ++img) {
        std::vector<cv::cuda::GpuMat> channels{
            cv::cuda::GpuMat(h, w, CV_8U, flat.ptr() + (0 + 3 * img) * px),
            cv::cuda::GpuMat(h, w, CV_8U, flat.ptr() + (1 + 3 * img) * px),
            cv::cuda::GpuMat(h, w, CV_8U, flat.ptr() + (2 + 3 * img) * px),
        };
        // split bgr channels into the pre-allocated planes
        cv::cuda::split(batch[img], channels);
    }

    cv::cuda::GpuMat fp;
    if (normalize) {
        flat.convertTo(fp, CV_32FC3, 1.0f / 255.0f);
    } else {
        flat.convertTo(fp, CV_32FC3);
    }

    cv::cuda::subtract(fp, cv::Scalar(sub_vals[0], sub_vals[1], sub_vals[2]), fp, cv::noArray(), -1);
    cv::cuda::divide(fp, cv::Scalar(div_vals[0], div_vals[1], div_vals[2]), fp, 1.0, -1);

    return fp;
}

} // namespace trt_util
