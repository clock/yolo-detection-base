#include "yolo_cpu_detector.h"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cstdio>
#include <stdexcept>

yolo_cpu_detector::yolo_cpu_detector(const std::string& model_path,
                                      const yolo_cpu_config& cfg)
    : cfg_(cfg)
{
    printf("yolo_cpu_detector: loading %s (input size %d)\n",
           model_path.c_str(), cfg_.input_size);

    net_ = cv::dnn::readNetFromONNX(model_path);
    if (net_.empty()) {
        throw std::runtime_error("yolo_cpu_detector: failed to load " + model_path);
    }

    // run on cpu
    net_.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
    net_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);

    initialized_ = true;
    printf("yolo_cpu_detector: ready\n");
}

std::vector<detection_result>
yolo_cpu_detector::detect(const cv::cuda::GpuMat& frame) {
    cv::Mat cpu;
    frame.download(cpu);
    return run_inference(cpu);
}

std::vector<detection_result>
yolo_cpu_detector::detect_cpu(const cv::Mat& frame) {
    return run_inference(frame);
}

std::vector<detection_result>
yolo_cpu_detector::run_inference(const cv::Mat& frame) {
    if (!initialized_) return {};

    const int in_size = cfg_.input_size;

    // letterbox resize to model input size
    const float scale = std::min(static_cast<float>(in_size) / frame.cols,
                                  static_cast<float>(in_size) / frame.rows);
    const int   resized_w = static_cast<int>(frame.cols * scale);
    const int   resized_h = static_cast<int>(frame.rows * scale);
    const float inv_scale = 1.0f / scale;

    cv::Mat resized;
    cv::resize(frame, resized, cv::Size(resized_w, resized_h));

    // pad to square with black
    cv::Mat padded(in_size, in_size, CV_8UC3, cv::Scalar(0, 0, 0));
    resized.copyTo(padded(cv::Rect(0, 0, resized_w, resized_h)));

    // yolo expects rgb not bgr
    cv::Mat rgb;
    cv::cvtColor(padded, rgb, cv::COLOR_BGR2RGB);

    // create nchw blob normalized to [0, 1]
    cv::Mat blob = cv::dnn::blobFromImage(rgb, 1.0f / 255.0f,
                                           cv::Size(in_size, in_size),
                                           cv::Scalar(), false, false, CV_32F);
    net_.setInput(blob);

    // forward pass
    std::vector<cv::Mat> outs;
    net_.forward(outs);

    if (outs.empty()) return {};

    // output shape is typically [1 x (4+num_classes) x num_anchors]
    cv::Mat& out = outs[0];
    // reshape to [num_anchors x (4+num_classes)]
    if (out.dims == 3) {
        out = out.reshape(1, out.size[1]).t();
    }

    const int num_classes = out.cols - 4;
    if (num_classes <= 0) return {};

    std::vector<cv::Rect> bboxes;
    std::vector<float>    scores;
    std::vector<int>      labels;

    for (int i = 0; i < out.rows; ++i) {
        const float* row    = out.ptr<float>(i);
        const float* cls    = row + 4;

        int   best_cls   = 0;
        float best_score = 0.0f;
        for (int c = 0; c < num_classes; ++c) {
            if (cls[c] > best_score) { best_score = cls[c]; best_cls = c; }
        }
        if (best_score <= cfg_.confidence_threshold) continue;

        // decode xywh -> x1y1x2y2 in original frame coords
        const float cx = row[0] * inv_scale;
        const float cy = row[1] * inv_scale;
        const float bw = row[2] * inv_scale;
        const float bh = row[3] * inv_scale;

        int x0 = static_cast<int>(cx - bw * 0.5f);
        int y0 = static_cast<int>(cy - bh * 0.5f);
        int w  = static_cast<int>(bw);
        int h  = static_cast<int>(bh);

        x0 = std::clamp(x0, 0, frame.cols - 1);
        y0 = std::clamp(y0, 0, frame.rows - 1);
        w  = std::clamp(w,  1, frame.cols - x0);
        h  = std::clamp(h,  1, frame.rows - y0);

        bboxes.emplace_back(x0, y0, w, h);
        scores.push_back(best_score);
        labels.push_back(best_cls);
    }

    if (bboxes.empty()) return {};

    std::vector<int> indices;
    cv::dnn::NMSBoxesBatched(bboxes, scores, labels,
                              cfg_.confidence_threshold, cfg_.nms_threshold, indices);

    std::vector<detection_result> results;
    int count = 0;
    for (int idx : indices) {
        if (count >= cfg_.top_k) break;

        detection_result r{};
        r.confidence = scores[idx];
        r.label      = labels[idx];
        r.bbox       = bboxes[idx];
        if (r.label >= 0 && r.label < static_cast<int>(cfg_.class_names.size())) {
            r.label_name = cfg_.class_names[r.label];
        } else {
            r.label_name = "cls_" + std::to_string(r.label);
        }
        results.push_back(std::move(r));
        ++count;
    }

    return results;
}
