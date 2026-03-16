#include "yolo_trt_detector.h"
#include <opencv2/cudaimgproc.hpp>
#include <opencv2/dnn.hpp>
#include <algorithm>
#include <cstdio>
#include <stdexcept>

namespace {

// check if a path points directly to a serialized tensorrt engine
bool is_engine_file(const std::string& path) {
    std::string lower = path;
    std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);
    return lower.find(".engine") != std::string::npos ||
           lower.find(".plan")   != std::string::npos;
}

// resolve path to fp32 onnx - some export workflows produce model_fp32.onnx
// tensorrt can build both fp16 and fp32 engines from an fp32 onnx
std::string resolve_onnx(const std::string& path, trt_precision /*prec*/) {
    namespace fs = std::filesystem;
    fs::path p(path);
    fs::path fp32 = p.parent_path() / "model_fp32.onnx";
    if (fs::exists(fp32)) return fp32.string();
    return path;
}

} // namespace

yolo_trt_detector::yolo_trt_detector(const std::string& model_path,
                                      const yolo_trt_config& cfg)
    : cfg_(cfg)
{
    printf("yolo_trt_detector: initializing  crop=%d  device=%d\n",
           cfg_.crop_size, cfg_.device_index);

    if (!init(model_path)) {
        throw std::runtime_error("yolo_trt_detector: initialization failed for " + model_path);
    }
}

bool yolo_trt_detector::init(const std::string& model_path) {
    if (is_engine_file(model_path)) {
        // user gave us a pre-built engine - load it directly
        // detect precision from filename convention
        active_precision_ = (model_path.find(".fp16.") != std::string::npos)
                            ? trt_precision::fp16 : trt_precision::fp32;

        trt_engine_options opts{};
        opts.precision    = active_precision_;
        opts.device_index = cfg_.device_index;
        engine_ = std::make_unique<trt_engine>(opts);
        return engine_->load(model_path);
    }

    return find_or_build_engine(model_path);
}

bool yolo_trt_detector::find_or_build_engine(const std::string& onnx_path) {
    // try precision preferences in order: user-specified first, then fallback
    const auto first  = cfg_.precision;
    const auto second = (first == trt_precision::fp16)
                        ? trt_precision::fp32 : trt_precision::fp16;

    for (const auto prec : { first, second }) {
        trt_engine_options opts{};
        opts.precision    = prec;
        opts.device_index = cfg_.device_index;
        opts.opt_batch    = 1;
        opts.max_batch    = 1;

        auto candidate = std::make_unique<trt_engine>(opts);
        const std::string resolved_onnx = resolve_onnx(onnx_path, prec);

        if (candidate->build_and_load(resolved_onnx)) {
            active_precision_ = prec;
            engine_ = std::move(candidate);
            printf("yolo_trt_detector: engine ready  precision=%s\n",
                   prec == trt_precision::fp16 ? "fp16" : "fp32");
            return true;
        }
        printf("yolo_trt_detector: %s failed, trying next precision\n",
               prec == trt_precision::fp16 ? "fp16" : "fp32");
    }
    return false;
}

std::vector<detection_result>
yolo_trt_detector::detect(const cv::cuda::GpuMat& frame) {
    if (!engine_) return {};

    // extract a center crop from the full frame
    int crop_x = 0, crop_y = 0;
    const int clamped = std::min(cfg_.crop_size, std::min(frame.cols, frame.rows));
    crop_x = (frame.cols - clamped) / 2;
    crop_y = (frame.rows - clamped) / 2;
    cv::cuda::GpuMat crop = frame(cv::Rect(crop_x, crop_y, clamped, clamped));

    // get model input dimensions for scaling
    const auto& in = engine_->input_dims();
    if (in.empty()) return {};

    const int model_h = in[0].d[1];
    const int model_w = in[0].d[2];

    // store scaling info for postprocessing
    img_h_ = crop.rows;
    img_w_ = crop.cols;
    img_scale_ = 1.0f / std::min(static_cast<float>(model_w) / img_w_,
                                   static_cast<float>(model_h) / img_h_);

    // convert bgr to rgb - yolo models expect rgb input
    cv::cuda::GpuMat rgb;
    cv::cuda::cvtColor(crop, rgb, cv::COLOR_BGR2RGB);

    std::vector<float> raw;
    if (!engine_->run_single(rgb, raw)) return {};

    return postprocess(raw, frame.cols, frame.rows, crop_x, crop_y);
}

std::vector<detection_result>
yolo_trt_detector::detect_cpu(const cv::Mat& frame) {
    cv::cuda::GpuMat gpu;
    gpu.upload(frame);
    return detect(gpu);
}

std::vector<detection_result>
yolo_trt_detector::postprocess(std::vector<float>& raw,
                                 int frame_w, int frame_h,
                                 int crop_x, int crop_y) const
{
    const auto& out_dims = engine_->output_dims();
    if (out_dims.empty()) return {};

    const int num_channels = out_dims[0].d[1];
    const int num_anchors  = out_dims[0].d[2];

    if (num_channels <= 4 || num_anchors <= 0) return {};
    const int num_classes = num_channels - 4;

    // output layout from yolo models: [channels x anchors] transposed to [anchors x channels]
    cv::Mat output(num_channels, num_anchors, CV_32F, raw.data());
    cv::Mat output_t = output.t();   // now [anchors x channels]

    struct candidate {
        cv::Rect bbox;
        float    score;
        int      label;
    };

    std::vector<candidate> cands;
    cands.reserve(64);

    for (int i = 0; i < output_t.rows; ++i) {
        const float* row    = output_t.ptr<float>(i);
        const float* scores = row + 4;

        // find highest class score
        int   best_cls   = 0;
        float best_score = 0.0f;
        for (int c = 0; c < num_classes; ++c) {
            if (scores[c] > best_score) {
                best_score = scores[c];
                best_cls   = c;
            }
        }
        if (best_score <= cfg_.confidence_threshold) continue;

        // decode xywh in crop space, scale back to crop pixel coords
        const float cx = row[0] * img_scale_;
        const float cy = row[1] * img_scale_;
        const float bw = row[2] * img_scale_;
        const float bh = row[3] * img_scale_;

        float x0 = cx - bw * 0.5f;
        float y0 = cy - bh * 0.5f;
        float x1 = cx + bw * 0.5f;
        float y1 = cy + bh * 0.5f;

        // clamp to crop dimensions
        x0 = std::clamp(x0, 0.0f, static_cast<float>(img_w_));
        y0 = std::clamp(y0, 0.0f, static_cast<float>(img_h_));
        x1 = std::clamp(x1, 0.0f, static_cast<float>(img_w_));
        y1 = std::clamp(y1, 0.0f, static_cast<float>(img_h_));

        if ((x1 - x0) < 2.0f || (y1 - y0) < 2.0f) continue;

        cands.push_back({
            cv::Rect(static_cast<int>(x0), static_cast<int>(y0),
                     static_cast<int>(x1 - x0), static_cast<int>(y1 - y0)),
            best_score,
            best_cls
        });
    }

    if (cands.empty()) return {};

    // class-aware nms
    std::vector<cv::Rect> bboxes;
    std::vector<float>    scores;
    std::vector<int>      labels;
    bboxes.reserve(cands.size());
    scores.reserve(cands.size());
    labels.reserve(cands.size());

    for (const auto& c : cands) {
        bboxes.push_back(c.bbox);
        scores.push_back(c.score);
        labels.push_back(c.label);
    }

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
        // translate from crop coordinates to full frame coordinates
        r.bbox = cv::Rect(bboxes[idx].x + crop_x, bboxes[idx].y + crop_y,
                          bboxes[idx].width, bboxes[idx].height);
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

void yolo_trt_detector::set_crop_size(int new_size) {
    if (new_size != cfg_.crop_size) {
        cfg_.crop_size = new_size;
        printf("yolo_trt_detector: crop size updated to %d\n", new_size);
    }
}
