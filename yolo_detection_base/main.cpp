#include <windows.h>
#include <cstdio>
#include <atomic>
#include <chrono>
#include <memory>
#include <string>

// -----------------------------------------------------------------------
// select capture source - uncomment exactly one
// -----------------------------------------------------------------------
#define CAPTURE_DIRECTSHOW     // usb capture card via directshow (nv12 high fps)
// #define CAPTURE_WEBCAM      // webcam via directshow (auto nv12 or bgr)
// #define CAPTURE_DXGI        // desktop duplication (bgra - same as obs)

// -----------------------------------------------------------------------
// select inference backend - uncomment exactly one
// -----------------------------------------------------------------------
#define INFERENCE_GPU          // tensorrt (fp16/fp32 auto, requires cuda + tensorrt)
// #define INFERENCE_CPU       // opencv dnn (cpu only, no tensorrt required)

// -----------------------------------------------------------------------
// configuration
// -----------------------------------------------------------------------
static constexpr int   DEVICE_INDEX  = 0;      // which cuda gpu to use
static constexpr int   CROP_SIZE     = 640;    // center crop sent to the model
static constexpr float CONFIDENCE    = 0.5f;   // minimum detection confidence
static constexpr int   CAPTURE_IDX   = 0;      // device/monitor index for capture

static const std::string MODEL_PATH  = "model.onnx";   // onnx model file

// -----------------------------------------------------------------------
// includes based on selection
// -----------------------------------------------------------------------

#if defined(CAPTURE_DIRECTSHOW)
  #include "capture/directshow_capture.h"
#elif defined(CAPTURE_WEBCAM)
  #include "capture/webcam_capture.h"
#elif defined(CAPTURE_DXGI)
  #include "capture/dxgi_capture.h"
#endif

#if defined(INFERENCE_GPU)
  #include "inference/yolo_trt_detector.h"
#elif defined(INFERENCE_CPU)
  #include "inference/yolo_cpu_detector.h"
#endif

#include "gpu/gpu_pipeline.h"
#include "util/frame_data.h"
#include "util/thread_safe_queue.hpp"

// -----------------------------------------------------------------------
// fps counter
// -----------------------------------------------------------------------

struct fps_counter {
    void tick() {
        const auto now = std::chrono::steady_clock::now();
        if (last_tick_.time_since_epoch().count() == 0) { last_tick_ = now; return; }
        const double dt = std::chrono::duration<double>(now - last_tick_).count();
        fps_ = fps_ * 0.9 + (1.0 / dt) * 0.1;
        last_tick_ = now;
    }
    [[nodiscard]] double get() const { return fps_; }

private:
    std::chrono::steady_clock::time_point last_tick_;
    double fps_ = 0.0;
};

// -----------------------------------------------------------------------
// main
// -----------------------------------------------------------------------

int main() {
    // allocate a console window so printf output is visible
    AllocConsole();
    FILE* fp;
    freopen_s(&fp, "CONOUT$", "w", stdout);
    freopen_s(&fp, "CONOUT$", "w", stderr);

    printf("yolo detection base starting\n");

    // ---- print cuda device info ----
    {
        const auto names = trt_util::device_names();
        printf("cuda devices:\n");
        for (int i = 0; i < static_cast<int>(names.size()); ++i) {
            printf("  [%d] %s%s\n", i, names[i].c_str(),
                   i == DEVICE_INDEX ? "  <-- active" : "");
        }
    }

    // ---- create capture source ----

#if defined(CAPTURE_DIRECTSHOW)
    auto cap = std::make_unique<directshow_capture>();
    cap->initialize();
    cap->get_devices();
    cap->print_devices();
    const int fmt = cap->find_best_nv12_format(CAPTURE_IDX);
    if (fmt < 0) { printf("no nv12 format found\n"); return 1; }

#elif defined(CAPTURE_WEBCAM)
    auto cap = std::make_unique<webcam_capture>(CAPTURE_IDX);
    cap->initialize();

#elif defined(CAPTURE_DXGI)
    auto cap = std::make_unique<dxgi_capture>(0, CAPTURE_IDX);  // adapter 0, monitor index
    cap->initialize();
#endif

    // ---- create detector ----

#if defined(INFERENCE_GPU)
    yolo_trt_config det_cfg{};
    det_cfg.confidence_threshold = CONFIDENCE;
    det_cfg.crop_size            = CROP_SIZE;
    det_cfg.device_index         = DEVICE_INDEX;
    auto detector = std::make_unique<yolo_trt_detector>(MODEL_PATH, det_cfg);

#elif defined(INFERENCE_CPU)
    yolo_cpu_config det_cfg{};
    det_cfg.confidence_threshold = CONFIDENCE;
    auto detector = std::make_unique<yolo_cpu_detector>(MODEL_PATH, det_cfg);
#endif

    // ---- gpu pipeline ----

    // dimensions will be set when the first frame arrives
    gpu_pipeline pipeline;
    std::atomic<bool>   pipeline_ready{ false };
    std::atomic<bool>   running{ true };

    // small queue to pass frames from the capture callback to the inference loop
    thread_safe_queue<frame_data> frame_queue(2);
    std::atomic<int> frame_id{ 0 };

    fps_counter capture_fps;
    fps_counter inference_fps;

    // ---- start capture ----

    auto on_frame = [&](const raw_frame& raw) {
        // initialize gpu pipeline on the first frame
        if (!pipeline_ready.load()) {
            if (!pipeline.initialize(raw.width, raw.height)) {
                printf("gpu pipeline init failed\n");
                running = false;
                return;
            }
            pipeline_ready.store(true);
            printf("pipeline ready  %dx%d\n", raw.width, raw.height);
        }

        capture_fps.tick();

        // convert to bgr on gpu
        cv::cuda::GpuMat gpu_frame = pipeline.process_frame(raw);
        if (gpu_frame.empty()) return;

        frame_data fd{};
        fd.gpu_frame = gpu_frame;
        fd.timestamp = std::chrono::steady_clock::now();
        fd.frame_id  = frame_id.fetch_add(1);
        frame_queue.push(std::move(fd));
    };

#if defined(CAPTURE_DIRECTSHOW)
    if (!cap->start_capture(CAPTURE_IDX, fmt, on_frame)) {
        printf("failed to start capture\n");
        return 1;
    }
#else
    if (!cap->start(on_frame)) {
        printf("failed to start capture\n");
        return 1;
    }
#endif

    printf("capture started  press ctrl+c or close the console to stop\n\n");

    // ---- inference loop ----

    while (running) {
        frame_data fd;
        if (!frame_queue.pop(fd, 100)) continue;

        const auto detections = detector->detect(fd.gpu_frame);
        inference_fps.tick();

        // print fps and detections
        printf("\r  cap %.0f fps  inf %.0f fps  detections: %d   ",
               capture_fps.get(), inference_fps.get(),
               static_cast<int>(detections.size()));

        for (const auto& d : detections) {
            printf("\n    [%s] %.0f%%  bbox=(%d,%d,%d,%d)",
                   d.label_name.c_str(),
                   d.confidence * 100.0f,
                   d.bbox.x, d.bbox.y, d.bbox.width, d.bbox.height);
        }
        fflush(stdout);
    }

    cap->stop();
    pipeline.shutdown();
    printf("\nyolo detection base stopped\n");
    return 0;
}
