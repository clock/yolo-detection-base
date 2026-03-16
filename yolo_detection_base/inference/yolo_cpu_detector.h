#pragma once

// cpu-based yolo detector using opencv dnn
// no cuda required - useful as a fallback or for debugging
// slower than the tensorrt path but works on any machine with opencv

#include "detector_interface.h"
#include <opencv2/dnn.hpp>
#include <string>
#include <vector>

struct yolo_cpu_config {
    float confidence_threshold = 0.5f;
    float nms_threshold        = 0.45f;
    int   top_k                = 100;
    int   input_size           = 640;    // model expects this square size
    std::vector<std::string> class_names = {
        "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
        "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog"
    };
};

class yolo_cpu_detector : public detector_interface {
public:
    // model_path should be a .onnx file
    explicit yolo_cpu_detector(const std::string& model_path,
                                const yolo_cpu_config& cfg = {});

    ~yolo_cpu_detector() override = default;

    // detect on a gpu frame - downloads to cpu then runs inference
    [[nodiscard]] std::vector<detection_result> detect(const cv::cuda::GpuMat& frame) override;

    // detect directly on a cpu frame
    [[nodiscard]] std::vector<detection_result> detect_cpu(const cv::Mat& frame) override;

    [[nodiscard]] std::string name() const override { return "yolo_cpu_detector"; }

private:
    std::vector<detection_result> run_inference(const cv::Mat& frame);

    yolo_cpu_config cfg_;
    cv::dnn::Net    net_;
    bool            initialized_ = false;
};
