#pragma once

// tensorrt-accelerated yolo detector
// auto-selects fp16 or fp32 precision based on what the gpu supports
// caches compiled engines on disk by device name so subsequent runs are fast
// supports yolov5/v8/v11 and any yolo variant with the standard [x y w h cls...] output format

#include "detector_interface.h"
#include "engine_factory.hpp"
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

struct yolo_trt_config {
    float       confidence_threshold = 0.5f;
    float       nms_threshold        = 0.45f;
    int         top_k                = 100;
    int         crop_size            = 640;    // size of center crop sent to the model
    int         device_index         = 0;      // which cuda gpu to use
    trt_precision precision          = trt_precision::fp16;  // fp16 preferred
    std::vector<std::string> class_names = {
        "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
        "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
        "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
        "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
        "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
        "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich",
        "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
        "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
        "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator",
        "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
    };
};

class yolo_trt_detector : public detector_interface {
public:
    // model_path can be a .onnx file (engine will be built and cached)
    // or a .engine file (loaded directly without building)
    explicit yolo_trt_detector(const std::string& model_path,
                                const yolo_trt_config& cfg = {});

    ~yolo_trt_detector() override = default;

    [[nodiscard]] std::vector<detection_result> detect(const cv::cuda::GpuMat& frame) override;
    [[nodiscard]] std::vector<detection_result> detect_cpu(const cv::Mat& frame) override;
    [[nodiscard]] std::string name() const override { return "yolo_trt_detector"; }

    void set_crop_size(int new_size);
    [[nodiscard]] int crop_size() const { return cfg_.crop_size; }
    [[nodiscard]] trt_precision active_precision() const { return active_precision_; }

private:
    bool init(const std::string& model_path);

    // try to load an existing cached engine, then fall back to building from onnx
    // tries fp16 first, then fp32 if fp16 fails
    bool find_or_build_engine(const std::string& onnx_path);

    // postprocess raw model output into detection_result list
    std::vector<detection_result> postprocess(std::vector<float>& raw,
                                               int frame_w, int frame_h,
                                               int crop_x, int crop_y) const;

    yolo_trt_config            cfg_;
    trt_precision              active_precision_ = trt_precision::fp16;
    std::unique_ptr<trt_engine> engine_;

    // scaling state set during preprocessing, used in postprocessing
    mutable float img_scale_  = 1.0f;
    mutable int   img_h_      = 0;
    mutable int   img_w_      = 0;
};
