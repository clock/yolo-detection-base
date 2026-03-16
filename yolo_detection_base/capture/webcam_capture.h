#pragma once

// webcam capture via directshow
// automatically detects the pixel format offered by the webcam
// nv12 frames are preferred so they can go through the gpu pipeline
// mjpg or rgb frames fall back to bgr delivery

#include "capture_source.h"
#include "sample_grabber.h"
#include <windows.h>
#include <dshow.h>
#include <string>
#include <vector>

class webcam_capture : public capture_source {
public:
    // device_index: which webcam to open (0 = first in the system)
    explicit webcam_capture(int device_index = 0);
    ~webcam_capture() override;

    webcam_capture(const webcam_capture&)            = delete;
    webcam_capture& operator=(const webcam_capture&) = delete;

    bool initialize();

    // capture_source interface
    bool start(frame_callback cb) override;
    void stop() override;
    [[nodiscard]] bool is_running() const override;
    [[nodiscard]] std::string name() const override { return "webcam_capture"; }

    // returns the format that was selected when capture started
    [[nodiscard]] pixel_format active_format() const { return active_format_; }

    // print available webcam devices to console
    static void print_devices();

private:
    bool start_directshow(int device_index, frame_callback cb);
    void cleanup_graph();
    static void free_media_type(AM_MEDIA_TYPE* pmt);

    // try to find the best format - prefers nv12, then mjpg, then rgb
    // returns the chosen format index and writes the selected pixel_format
    int pick_best_format(IAMStreamConfig* scfg, pixel_format& chosen_format) const;

    bool com_initialized_ = false;
    bool running_         = false;
    int  device_index_    = 0;
    pixel_format active_format_ = pixel_format::bgr;

    IGraphBuilder*    graph_          = nullptr;
    IMediaControl*    control_        = nullptr;
    ISampleGrabber*   grabber_        = nullptr;
    IBaseFilter*      grabber_filter_ = nullptr;
    ISampleGrabberCB* callback_impl_  = nullptr;
};
