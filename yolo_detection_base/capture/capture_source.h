#pragma once

#include <functional>
#include <string>
#include <vector>

// pixel format of the raw frame delivered by capture sources
enum class pixel_format {
    nv12,   // yuv 4:2:0 semi-planar - typical from capture cards via directshow
    bgr,    // 8-bit bgr packed - typical from webcams and opencv
    bgra,   // 8-bit bgra packed - typical from dxgi desktop duplication
};

// raw frame delivered by a capture source before gpu processing
struct raw_frame {
    unsigned char* data = nullptr;
    int width            = 0;
    int height           = 0;
    int data_size        = 0;
    pixel_format format  = pixel_format::bgr;
};

using frame_callback = std::function<void(const raw_frame&)>;

// abstract base class for all capture sources
// implementations: directshow_capture, webcam_capture, dxgi_capture
class capture_source {
public:
    virtual ~capture_source() = default;

    // start capturing and invoke cb on each frame
    // returns false if capture could not be started
    virtual bool start(frame_callback cb) = 0;

    // stop capturing and release all resources
    virtual void stop() = 0;

    [[nodiscard]] virtual bool is_running() const = 0;

    // human-readable name for logging
    [[nodiscard]] virtual std::string name() const = 0;
};
