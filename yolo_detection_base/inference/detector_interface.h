#pragma once

// abstract interface for all object detectors
// implementations: yolo_trt_detector (tensorrt gpu), yolo_cpu_detector (opencv dnn cpu)

#include <vector>
#include <string>
#include <opencv2/core.hpp>
#include <opencv2/core/cuda.hpp>

// result of a single detected object
struct detection_result {
    int         label      = 0;
    float       confidence = 0.0f;
    cv::Rect    bbox;           // in full frame pixel coordinates
    std::string label_name;
};

class detector_interface {
public:
    virtual ~detector_interface() = default;

    // detect objects in a bgr frame already on the gpu
    // returns detections in full frame coordinates
    [[nodiscard]] virtual std::vector<detection_result>
        detect(const cv::cuda::GpuMat& frame) = 0;

    // detect objects in a cpu bgr frame (for the cpu fallback path)
    [[nodiscard]] virtual std::vector<detection_result>
        detect_cpu(const cv::Mat& frame) = 0;

    // human-readable name for logging
    [[nodiscard]] virtual std::string name() const = 0;
};
