#pragma once

// directshow capture source for usb capture cards
// delivers nv12 frames at the highest available framerate
// nv12 is preferred because it feeds directly into the gpu color conversion pipeline

#include "capture_source.h"
#include "sample_grabber.h"
#include <windows.h>
#include <dshow.h>
#include <string>
#include <vector>

// describes a physical capture device found in the system
struct capture_device_info {
    std::wstring friendly_name;
    int index = 0;
    IMoniker* moniker = nullptr;
};

// describes one capture format offered by a device
struct capture_format_info {
    int width         = 0;
    int height        = 0;
    double fps        = 0.0;
    std::string subtype_name;
    GUID subtype      = {};
    int format_index  = 0;
};

class directshow_capture : public capture_source {
public:
    directshow_capture();
    ~directshow_capture() override;

    directshow_capture(const directshow_capture&)            = delete;
    directshow_capture& operator=(const directshow_capture&) = delete;

    // initialize com - must be called before any other method
    bool initialize();

    // enumerate all video capture devices currently connected
    std::vector<capture_device_info> get_devices();

    // enumerate all formats supported by a specific device
    std::vector<capture_format_info> get_formats(int device_index);

    // find the nv12 format with the highest fps for a device
    // returns format_index or -1 if no nv12 format is available
    int find_best_nv12_format(int device_index);

    // start capturing from the given device and format, invoking cb for each frame
    bool start_capture(int device_index, int format_index, frame_callback cb);

    // capture_source interface
    bool start(frame_callback cb) override;
    void stop() override;
    [[nodiscard]] bool is_running() const override;
    [[nodiscard]] std::string name() const override { return "directshow_capture"; }

    // print device list and formats to console for debugging
    void print_devices();
    void print_formats(int device_index);

    // convert a directshow subtype guid to a readable fourcc string
    static std::string subtype_to_string(const GUID& subtype);

private:
    void cleanup_graph();
    static void free_media_type(AM_MEDIA_TYPE* pmt);

    bool com_initialized_ = false;
    bool running_         = false;
    int default_device_   = 0;   // used by the simple start() overload

    IGraphBuilder*   graph_          = nullptr;
    IMediaControl*   control_        = nullptr;
    ISampleGrabber*  grabber_        = nullptr;
    IBaseFilter*     grabber_filter_ = nullptr;
    ISampleGrabberCB* callback_impl_ = nullptr;

    std::vector<capture_device_info> devices_;
};
