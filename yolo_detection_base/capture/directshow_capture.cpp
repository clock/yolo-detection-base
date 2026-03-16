#define NOMINMAX
#include "directshow_capture.h"
#include <atomic>
#include <cstdio>
#include <cstring>
#include <algorithm>

#pragma comment(lib, "strmiids.lib")

// -------------------------------------------------------------------
// frame callback implementation - called by directshow on each frame
// -------------------------------------------------------------------

class frame_cb_impl : public ISampleGrabberCB {
public:
    frame_cb_impl(frame_callback cb, int w, int h)
        : user_cb_(std::move(cb)), ref_count_(1), width_(w), height_(h) {}

    STDMETHODIMP BufferCB(double, BYTE* buf, long buf_len) override {
        if (user_cb_) {
            raw_frame f{};
            f.data      = buf;
            f.width     = width_;
            f.height    = height_;
            f.data_size = static_cast<int>(buf_len);
            f.format    = pixel_format::nv12;
            user_cb_(f);
        }
        return S_OK;
    }

    STDMETHODIMP SampleCB(double, IMediaSample*) override { return S_OK; }

    STDMETHODIMP QueryInterface(REFIID riid, void** ppv) override {
        if (riid == IID_ISampleGrabberCB || riid == IID_IUnknown) {
            *ppv = static_cast<ISampleGrabberCB*>(this);
            AddRef();
            return S_OK;
        }
        *ppv = nullptr;
        return E_NOINTERFACE;
    }

    STDMETHODIMP_(ULONG) AddRef() override { return ++ref_count_; }
    STDMETHODIMP_(ULONG) Release() override {
        ULONG n = --ref_count_;
        if (n == 0) delete this;
        return n;
    }

private:
    frame_callback user_cb_;
    std::atomic<ULONG> ref_count_;
    int width_;
    int height_;
};

// -------------------------------------------------------------------
// directshow_capture
// -------------------------------------------------------------------

directshow_capture::directshow_capture() = default;

directshow_capture::~directshow_capture() {
    stop();
    for (auto& d : devices_) {
        if (d.moniker) d.moniker->Release();
    }
    devices_.clear();
    if (com_initialized_) {
        CoUninitialize();
        com_initialized_ = false;
    }
}

bool directshow_capture::initialize() {
    if (com_initialized_) return true;
    HRESULT hr = CoInitialize(nullptr);
    if (FAILED(hr)) {
        printf("directshow_capture: com initialization failed\n");
        return false;
    }
    com_initialized_ = true;
    return true;
}

std::vector<capture_device_info> directshow_capture::get_devices() {
    if (!com_initialized_) return {};

    // release any previously held monikers
    for (auto& d : devices_) {
        if (d.moniker) d.moniker->Release();
    }
    devices_.clear();

    ICreateDevEnum* dev_enum     = nullptr;
    IEnumMoniker*   enum_moniker = nullptr;

    HRESULT hr = CoCreateInstance(CLSID_SystemDeviceEnum, nullptr, CLSCTX_INPROC_SERVER,
                                  IID_ICreateDevEnum, reinterpret_cast<void**>(&dev_enum));
    if (FAILED(hr) || !dev_enum) return {};

    hr = dev_enum->CreateClassEnumerator(CLSID_VideoInputDeviceCategory, &enum_moniker, 0);
    dev_enum->Release();
    if (FAILED(hr) || !enum_moniker) return {};

    IMoniker* moniker = nullptr;
    ULONG fetched     = 0;
    int   index       = 0;

    while (enum_moniker->Next(1, &moniker, &fetched) == S_OK) {
        IPropertyBag* prop_bag = nullptr;
        hr = moniker->BindToStorage(nullptr, nullptr, IID_IPropertyBag,
                                    reinterpret_cast<void**>(&prop_bag));
        if (SUCCEEDED(hr)) {
            VARIANT var{};
            VariantInit(&var);
            if (SUCCEEDED(prop_bag->Read(L"FriendlyName", &var, nullptr))) {
                capture_device_info info{};
                info.friendly_name = var.bstrVal;
                info.index         = index++;
                info.moniker       = moniker;
                devices_.push_back(std::move(info));
            } else {
                moniker->Release();
            }
            VariantClear(&var);
            prop_bag->Release();
        } else {
            moniker->Release();
        }
    }
    enum_moniker->Release();
    return devices_;
}

std::vector<capture_format_info> directshow_capture::get_formats(int device_index) {
    if (device_index < 0 || device_index >= static_cast<int>(devices_.size())) return {};

    std::vector<capture_format_info> formats;

    IGraphBuilder*       temp_graph  = nullptr;
    ICaptureGraphBuilder2* builder   = nullptr;
    IBaseFilter*         cap_filter  = nullptr;
    IAMStreamConfig*     stream_cfg  = nullptr;

    do {
        if (FAILED(CoCreateInstance(CLSID_FilterGraph, nullptr, CLSCTX_INPROC_SERVER,
                                    IID_PPV_ARGS(&temp_graph)))) break;
        if (FAILED(CoCreateInstance(CLSID_CaptureGraphBuilder2, nullptr, CLSCTX_INPROC_SERVER,
                                    IID_PPV_ARGS(&builder)))) break;
        builder->SetFiltergraph(temp_graph);

        if (FAILED(devices_[device_index].moniker->BindToObject(nullptr, nullptr,
                   IID_IBaseFilter, reinterpret_cast<void**>(&cap_filter)))) break;
        temp_graph->AddFilter(cap_filter, L"cap");

        if (FAILED(builder->FindInterface(&PIN_CATEGORY_CAPTURE, &MEDIATYPE_Video,
                   cap_filter, IID_IAMStreamConfig, reinterpret_cast<void**>(&stream_cfg)))) break;

        int count = 0, cap_size = 0;
        stream_cfg->GetNumberOfCapabilities(&count, &cap_size);

        for (int i = 0; i < count; ++i) {
            AM_MEDIA_TYPE* pmt  = nullptr;
            auto* caps = new BYTE[cap_size];
            if (SUCCEEDED(stream_cfg->GetStreamCaps(i, &pmt, caps))) {
                if (pmt->formattype == FORMAT_VideoInfo && pmt->pbFormat) {
                    auto* vih = reinterpret_cast<VIDEOINFOHEADER*>(pmt->pbFormat);
                    capture_format_info fmt{};
                    fmt.width        = vih->bmiHeader.biWidth;
                    fmt.height       = std::abs(vih->bmiHeader.biHeight);
                    fmt.fps          = vih->AvgTimePerFrame > 0
                                       ? 10000000.0 / static_cast<double>(vih->AvgTimePerFrame)
                                       : 0.0;
                    fmt.subtype      = pmt->subtype;
                    fmt.subtype_name = subtype_to_string(pmt->subtype);
                    fmt.format_index = i;
                    formats.push_back(fmt);
                }
                free_media_type(pmt);
            }
            delete[] caps;
        }
    } while (false);

    if (stream_cfg)  stream_cfg->Release();
    if (cap_filter)  cap_filter->Release();
    if (builder)     builder->Release();
    if (temp_graph)  temp_graph->Release();

    return formats;
}

int directshow_capture::find_best_nv12_format(int device_index) {
    auto formats = get_formats(device_index);
    int    best_idx = -1;
    double best_fps = 0.0;
    for (const auto& f : formats) {
        if (f.subtype_name == "NV12" && f.fps > best_fps) {
            best_idx = f.format_index;
            best_fps = f.fps;
        }
    }
    if (best_idx >= 0) {
        printf("directshow_capture: best nv12 format at %.0f fps (format index %d)\n",
               best_fps, best_idx);
    }
    return best_idx;
}

bool directshow_capture::start_capture(int device_index, int format_index, frame_callback cb) {
    if (running_) {
        printf("directshow_capture: already running\n");
        return false;
    }
    if (device_index < 0 || device_index >= static_cast<int>(devices_.size())) {
        printf("directshow_capture: invalid device index %d\n", device_index);
        return false;
    }

    ICaptureGraphBuilder2* builder  = nullptr;
    IBaseFilter*           cap_fil  = nullptr;
    IAMStreamConfig*       scfg     = nullptr;
    bool                   ok       = false;

    do {
        if (FAILED(CoCreateInstance(CLSID_FilterGraph, nullptr, CLSCTX_INPROC_SERVER,
                                    IID_PPV_ARGS(&graph_)))) break;
        if (FAILED(CoCreateInstance(CLSID_CaptureGraphBuilder2, nullptr, CLSCTX_INPROC_SERVER,
                                    IID_PPV_ARGS(&builder)))) break;
        builder->SetFiltergraph(graph_);

        if (FAILED(devices_[device_index].moniker->BindToObject(nullptr, nullptr,
                   IID_IBaseFilter, reinterpret_cast<void**>(&cap_fil)))) break;
        graph_->AddFilter(cap_fil, L"cap");

        // create sample grabber filter
        if (FAILED(CoCreateInstance(CLSID_SampleGrabber, nullptr, CLSCTX_INPROC_SERVER,
                                    IID_ISampleGrabber, reinterpret_cast<void**>(&grabber_)))) break;
        grabber_->QueryInterface(IID_IBaseFilter, reinterpret_cast<void**>(&grabber_filter_));
        graph_->AddFilter(grabber_filter_, L"grabber");

        if (FAILED(builder->FindInterface(&PIN_CATEGORY_CAPTURE, &MEDIATYPE_Video,
                   cap_fil, IID_IAMStreamConfig, reinterpret_cast<void**>(&scfg)))) break;

        int count = 0, sz = 0;
        scfg->GetNumberOfCapabilities(&count, &sz);
        if (format_index >= count) break;

        AM_MEDIA_TYPE* pmt = nullptr;
        auto* caps = new BYTE[sz];
        if (FAILED(scfg->GetStreamCaps(format_index, &pmt, caps))) {
            delete[] caps;
            break;
        }
        scfg->SetFormat(pmt);

        auto* vih  = reinterpret_cast<VIDEOINFOHEADER*>(pmt->pbFormat);
        int   w    = vih->bmiHeader.biWidth;
        int   h    = std::abs(vih->bmiHeader.biHeight);

        // tell the grabber what media type to expect
        AM_MEDIA_TYPE mt{};
        mt.majortype  = MEDIATYPE_Video;
        mt.subtype    = pmt->subtype;
        mt.formattype = FORMAT_VideoInfo;
        grabber_->SetMediaType(&mt);

        free_media_type(pmt);
        delete[] caps;

        // install callback
        auto* impl = new frame_cb_impl(std::move(cb), w, h);
        callback_impl_ = impl;
        grabber_->SetCallback(impl, 1);  // 1 = BufferCB

        if (FAILED(builder->RenderStream(&PIN_CATEGORY_CAPTURE, &MEDIATYPE_Video,
                   cap_fil, nullptr, grabber_filter_))) break;
        if (FAILED(graph_->QueryInterface(IID_IMediaControl,
                   reinterpret_cast<void**>(&control_)))) break;
        if (FAILED(control_->Run())) break;

        running_ = true;
        ok       = true;
        printf("directshow_capture: started %dx%d on device %d\n", w, h, device_index);
    } while (false);

    if (!ok) cleanup_graph();

    if (scfg)    scfg->Release();
    if (cap_fil) cap_fil->Release();
    if (builder) builder->Release();

    return ok;
}

bool directshow_capture::start(frame_callback cb) {
    if (!initialize()) return false;
    get_devices();
    if (devices_.empty()) {
        printf("directshow_capture: no capture devices found\n");
        return false;
    }
    int fmt = find_best_nv12_format(default_device_);
    if (fmt < 0) {
        printf("directshow_capture: no nv12 format available on device %d\n", default_device_);
        return false;
    }
    return start_capture(default_device_, fmt, std::move(cb));
}

void directshow_capture::stop() {
    if (!running_) return;
    cleanup_graph();
    running_ = false;
}

bool directshow_capture::is_running() const {
    return running_;
}

void directshow_capture::print_devices() {
    auto devs = get_devices();
    printf("capture devices:\n");
    for (const auto& d : devs) {
        printf("  [%d] %ls\n", d.index, d.friendly_name.c_str());
    }
}

void directshow_capture::print_formats(int device_index) {
    auto fmts = get_formats(device_index);
    if (fmts.empty()) {
        printf("no formats for device %d\n", device_index);
        return;
    }
    printf("formats for device %d:\n", device_index);
    for (const auto& f : fmts) {
        printf("  [%d] %dx%d @ %.1f fps  %s\n",
               f.format_index, f.width, f.height, f.fps, f.subtype_name.c_str());
    }
}

std::string directshow_capture::subtype_to_string(const GUID& subtype) {
    // try interpreting the first 4 bytes as ascii fourcc
    char fourcc[5] = {};
    memcpy(fourcc, &subtype.Data1, 4);
    bool all_printable = true;
    for (int i = 0; i < 4; ++i) {
        if (fourcc[i] < 32 || fourcc[i] > 126) { all_printable = false; break; }
    }
    if (all_printable) return std::string(fourcc);

    // fall back to known guids
    if (subtype == MEDIASUBTYPE_NV12)  return "NV12";
    if (subtype == MEDIASUBTYPE_YV12)  return "YV12";
    if (subtype == MEDIASUBTYPE_IYUV)  return "IYUV";
    if (subtype == MEDIASUBTYPE_RGB24) return "RGB24";
    if (subtype == MEDIASUBTYPE_RGB32) return "RGB32";

    char hex[16];
    sprintf_s(hex, "0x%08X", subtype.Data1);
    return std::string(hex);
}

void directshow_capture::cleanup_graph() {
    if (grabber_) grabber_->SetCallback(nullptr, 0);
    if (control_) { control_->Stop(); control_->Release(); control_ = nullptr; }
    if (callback_impl_) { callback_impl_->Release(); callback_impl_ = nullptr; }
    if (grabber_filter_) { grabber_filter_->Release(); grabber_filter_ = nullptr; }
    if (grabber_) { grabber_->Release(); grabber_ = nullptr; }
    if (graph_)   { graph_->Release();   graph_   = nullptr; }
}

void directshow_capture::free_media_type(AM_MEDIA_TYPE* pmt) {
    if (!pmt) return;
    if (pmt->cbFormat != 0) {
        CoTaskMemFree(pmt->pbFormat);
        pmt->cbFormat = 0;
        pmt->pbFormat = nullptr;
    }
    if (pmt->pUnk) { pmt->pUnk->Release(); pmt->pUnk = nullptr; }
    CoTaskMemFree(pmt);
}
