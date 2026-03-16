#define NOMINMAX
#include "webcam_capture.h"
#include <atomic>
#include <cstdio>
#include <cstring>
#include <algorithm>

#pragma comment(lib, "strmiids.lib")

// -------------------------------------------------------------------
// frame callback - adapts directshow callbacks to our raw_frame type
// handles both nv12 and bgr delivery depending on what the webcam supports
// -------------------------------------------------------------------

class webcam_frame_cb : public ISampleGrabberCB {
public:
    webcam_frame_cb(frame_callback cb, int w, int h, pixel_format fmt)
        : user_cb_(std::move(cb)), ref_count_(1), width_(w), height_(h), format_(fmt) {}

    STDMETHODIMP BufferCB(double, BYTE* buf, long buf_len) override {
        if (user_cb_) {
            raw_frame f{};
            f.data      = buf;
            f.width     = width_;
            f.height    = height_;
            f.data_size = static_cast<int>(buf_len);
            f.format    = format_;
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
    frame_callback    user_cb_;
    std::atomic<ULONG> ref_count_;
    int            width_;
    int            height_;
    pixel_format   format_;
};

// -------------------------------------------------------------------
// webcam_capture
// -------------------------------------------------------------------

webcam_capture::webcam_capture(int device_index)
    : device_index_(device_index) {}

webcam_capture::~webcam_capture() {
    stop();
    if (com_initialized_) {
        CoUninitialize();
        com_initialized_ = false;
    }
}

bool webcam_capture::initialize() {
    if (com_initialized_) return true;
    if (FAILED(CoInitialize(nullptr))) {
        printf("webcam_capture: com initialization failed\n");
        return false;
    }
    com_initialized_ = true;
    return true;
}

bool webcam_capture::start(frame_callback cb) {
    if (!initialize()) return false;
    return start_directshow(device_index_, std::move(cb));
}

void webcam_capture::stop() {
    if (!running_) return;
    cleanup_graph();
    running_ = false;
}

bool webcam_capture::is_running() const {
    return running_;
}

int webcam_capture::pick_best_format(IAMStreamConfig* scfg,
                                     pixel_format& chosen_format) const {
    int count = 0, cap_sz = 0;
    scfg->GetNumberOfCapabilities(&count, &cap_sz);

    struct candidate {
        int            format_index;
        int            width;
        int            height;
        double         fps;
        pixel_format   fmt;
        int            priority;   // lower is better
    };

    std::vector<candidate> candidates;
    candidates.reserve(count);

    for (int i = 0; i < count; ++i) {
        AM_MEDIA_TYPE* pmt = nullptr;
        auto* caps = new BYTE[cap_sz];
        if (SUCCEEDED(scfg->GetStreamCaps(i, &pmt, caps))) {
            if (pmt->formattype == FORMAT_VideoInfo && pmt->pbFormat) {
                auto* vih = reinterpret_cast<VIDEOINFOHEADER*>(pmt->pbFormat);

                // classify the subtype
                pixel_format fmt   = pixel_format::bgr;
                int          prio  = 99;
                char fourcc[5]     = {};
                memcpy(fourcc, &pmt->subtype.Data1, 4);

                if (pmt->subtype == MEDIASUBTYPE_NV12) {
                    fmt = pixel_format::nv12; prio = 0;   // best - goes through gpu pipeline
                } else if (strncmp(fourcc, "MJPG", 4) == 0 ||
                           strncmp(fourcc, "JPEG", 4) == 0) {
                    fmt = pixel_format::bgr;  prio = 1;   // mjpg decoded to bgr by directshow
                } else if (pmt->subtype == MEDIASUBTYPE_RGB24 ||
                           pmt->subtype == MEDIASUBTYPE_RGB32) {
                    fmt = pixel_format::bgr;  prio = 2;   // raw rgb, works but large bandwidth
                } else {
                    // unsupported format, skip
                    free_media_type(pmt);
                    delete[] caps;
                    continue;
                }

                candidates.push_back({
                    i,
                    vih->bmiHeader.biWidth,
                    std::abs(vih->bmiHeader.biHeight),
                    vih->AvgTimePerFrame > 0
                        ? 10000000.0 / static_cast<double>(vih->AvgTimePerFrame) : 0.0,
                    fmt,
                    prio
                });
            }
            free_media_type(pmt);
        }
        delete[] caps;
    }

    if (candidates.empty()) return -1;

    // sort by priority asc, then fps desc
    std::sort(candidates.begin(), candidates.end(), [](const candidate& a, const candidate& b) {
        if (a.priority != b.priority) return a.priority < b.priority;
        return a.fps > b.fps;
    });

    chosen_format = candidates[0].fmt;
    printf("webcam_capture: selected format [%d] %dx%d @ %.0f fps  format=%s\n",
           candidates[0].format_index,
           candidates[0].width, candidates[0].height,
           candidates[0].fps,
           candidates[0].fmt == pixel_format::nv12 ? "nv12" : "bgr");

    return candidates[0].format_index;
}

bool webcam_capture::start_directshow(int device_index, frame_callback cb) {
    // enumerate video input devices
    ICreateDevEnum* dev_enum   = nullptr;
    IEnumMoniker*   enum_mon   = nullptr;

    HRESULT hr = CoCreateInstance(CLSID_SystemDeviceEnum, nullptr, CLSCTX_INPROC_SERVER,
                                  IID_ICreateDevEnum, reinterpret_cast<void**>(&dev_enum));
    if (FAILED(hr) || !dev_enum) return false;

    hr = dev_enum->CreateClassEnumerator(CLSID_VideoInputDeviceCategory, &enum_mon, 0);
    dev_enum->Release();
    if (FAILED(hr) || !enum_mon) return false;

    // advance to the requested device index
    IMoniker* moniker = nullptr;
    ULONG fetched     = 0;
    int   current_idx = 0;
    bool  found       = false;

    while (enum_mon->Next(1, &moniker, &fetched) == S_OK) {
        if (current_idx == device_index) { found = true; break; }
        moniker->Release();
        moniker = nullptr;
        ++current_idx;
    }
    enum_mon->Release();

    if (!found || !moniker) {
        printf("webcam_capture: device index %d not found\n", device_index);
        return false;
    }

    ICaptureGraphBuilder2* builder  = nullptr;
    IBaseFilter*           cap_fil  = nullptr;
    IAMStreamConfig*       scfg     = nullptr;
    bool ok = false;

    do {
        if (FAILED(CoCreateInstance(CLSID_FilterGraph, nullptr, CLSCTX_INPROC_SERVER,
                                    IID_PPV_ARGS(&graph_)))) break;
        if (FAILED(CoCreateInstance(CLSID_CaptureGraphBuilder2, nullptr, CLSCTX_INPROC_SERVER,
                                    IID_PPV_ARGS(&builder)))) break;
        builder->SetFiltergraph(graph_);

        if (FAILED(moniker->BindToObject(nullptr, nullptr,
                   IID_IBaseFilter, reinterpret_cast<void**>(&cap_fil)))) break;
        graph_->AddFilter(cap_fil, L"webcam");

        if (FAILED(CoCreateInstance(CLSID_SampleGrabber, nullptr, CLSCTX_INPROC_SERVER,
                                    IID_ISampleGrabber, reinterpret_cast<void**>(&grabber_)))) break;
        grabber_->QueryInterface(IID_IBaseFilter, reinterpret_cast<void**>(&grabber_filter_));
        graph_->AddFilter(grabber_filter_, L"grabber");

        if (FAILED(builder->FindInterface(&PIN_CATEGORY_CAPTURE, &MEDIATYPE_Video,
                   cap_fil, IID_IAMStreamConfig, reinterpret_cast<void**>(&scfg)))) break;

        pixel_format chosen_fmt = pixel_format::bgr;
        int fmt_idx = pick_best_format(scfg, chosen_fmt);
        if (fmt_idx < 0) break;

        int count = 0, sz = 0;
        scfg->GetNumberOfCapabilities(&count, &sz);

        AM_MEDIA_TYPE* pmt = nullptr;
        auto* caps = new BYTE[sz];
        if (FAILED(scfg->GetStreamCaps(fmt_idx, &pmt, caps))) {
            delete[] caps;
            break;
        }
        scfg->SetFormat(pmt);

        auto* vih = reinterpret_cast<VIDEOINFOHEADER*>(pmt->pbFormat);
        int w = vih->bmiHeader.biWidth;
        int h = std::abs(vih->bmiHeader.biHeight);

        AM_MEDIA_TYPE mt{};
        mt.majortype  = MEDIATYPE_Video;
        mt.subtype    = pmt->subtype;
        mt.formattype = FORMAT_VideoInfo;
        grabber_->SetMediaType(&mt);

        free_media_type(pmt);
        delete[] caps;

        auto* impl = new webcam_frame_cb(std::move(cb), w, h, chosen_fmt);
        callback_impl_ = impl;
        grabber_->SetCallback(impl, 1);

        if (FAILED(builder->RenderStream(&PIN_CATEGORY_CAPTURE, &MEDIATYPE_Video,
                   cap_fil, nullptr, grabber_filter_))) break;
        if (FAILED(graph_->QueryInterface(IID_IMediaControl,
                   reinterpret_cast<void**>(&control_)))) break;
        if (FAILED(control_->Run())) break;

        active_format_ = chosen_fmt;
        running_ = true;
        ok       = true;
        printf("webcam_capture: started %dx%d  format=%s\n", w, h,
               chosen_fmt == pixel_format::nv12 ? "nv12" : "bgr");
    } while (false);

    moniker->Release();
    if (scfg)    scfg->Release();
    if (cap_fil) cap_fil->Release();
    if (builder) builder->Release();

    if (!ok) cleanup_graph();
    return ok;
}

void webcam_capture::cleanup_graph() {
    if (grabber_) grabber_->SetCallback(nullptr, 0);
    if (control_) { control_->Stop(); control_->Release(); control_ = nullptr; }
    if (callback_impl_) { callback_impl_->Release(); callback_impl_ = nullptr; }
    if (grabber_filter_) { grabber_filter_->Release(); grabber_filter_ = nullptr; }
    if (grabber_) { grabber_->Release(); grabber_ = nullptr; }
    if (graph_)   { graph_->Release();   graph_   = nullptr; }
}

void webcam_capture::free_media_type(AM_MEDIA_TYPE* pmt) {
    if (!pmt) return;
    if (pmt->cbFormat) {
        CoTaskMemFree(pmt->pbFormat);
        pmt->cbFormat = 0;
        pmt->pbFormat = nullptr;
    }
    if (pmt->pUnk) { pmt->pUnk->Release(); pmt->pUnk = nullptr; }
    CoTaskMemFree(pmt);
}

void webcam_capture::print_devices() {
    ICreateDevEnum* dev_enum   = nullptr;
    IEnumMoniker*   enum_mon   = nullptr;
    HRESULT hr = CoCreateInstance(CLSID_SystemDeviceEnum, nullptr, CLSCTX_INPROC_SERVER,
                                  IID_ICreateDevEnum, reinterpret_cast<void**>(&dev_enum));
    if (FAILED(hr) || !dev_enum) return;
    hr = dev_enum->CreateClassEnumerator(CLSID_VideoInputDeviceCategory, &enum_mon, 0);
    dev_enum->Release();
    if (FAILED(hr) || !enum_mon) return;

    printf("webcam devices:\n");
    IMoniker* moniker = nullptr;
    ULONG     fetched = 0;
    int       idx     = 0;
    while (enum_mon->Next(1, &moniker, &fetched) == S_OK) {
        IPropertyBag* pb = nullptr;
        if (SUCCEEDED(moniker->BindToStorage(nullptr, nullptr, IID_IPropertyBag,
                      reinterpret_cast<void**>(&pb)))) {
            VARIANT var{};
            VariantInit(&var);
            if (SUCCEEDED(pb->Read(L"FriendlyName", &var, nullptr))) {
                printf("  [%d] %ls\n", idx, var.bstrVal);
            }
            VariantClear(&var);
            pb->Release();
        }
        moniker->Release();
        ++idx;
    }
    enum_mon->Release();
}
