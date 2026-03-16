#define NOMINMAX
#include "dxgi_capture.h"
#include <cstdio>
#include <vector>
#include <stdexcept>

#pragma comment(lib, "d3d11.lib")
#pragma comment(lib, "dxgi.lib")

dxgi_capture::dxgi_capture(int adapter_index, int output_index)
    : adapter_index_(adapter_index), output_index_(output_index) {}

dxgi_capture::~dxgi_capture() {
    stop();
    release_duplication();
    if (d3d_context_) { d3d_context_->Release(); d3d_context_ = nullptr; }
    if (d3d_device_)  { d3d_device_->Release();  d3d_device_  = nullptr; }
}

bool dxgi_capture::initialize() {
    // create d3d11 device - needed to access dxgi output duplication
    D3D_FEATURE_LEVEL feature_level;
    HRESULT hr = D3D11CreateDevice(
        nullptr,
        D3D_DRIVER_TYPE_HARDWARE,
        nullptr,
        0,
        nullptr, 0,
        D3D11_SDK_VERSION,
        &d3d_device_,
        &feature_level,
        &d3d_context_
    );

    if (FAILED(hr)) {
        printf("dxgi_capture: d3d11 device creation failed  hr=0x%08X\n", hr);
        return false;
    }

    return setup_duplication();
}

bool dxgi_capture::setup_duplication() {
    IDXGIDevice*  dxgi_device  = nullptr;
    IDXGIAdapter* adapter      = nullptr;
    IDXGIOutput*  output       = nullptr;
    IDXGIOutput1* output1      = nullptr;
    bool ok = false;

    do {
        if (FAILED(d3d_device_->QueryInterface(IID_PPV_ARGS(&dxgi_device)))) break;

        if (FAILED(dxgi_device->GetAdapter(&adapter))) break;

        // walk to the requested output (monitor)
        UINT out_idx = 0;
        IDXGIOutput* current_output = nullptr;
        while (adapter->EnumOutputs(out_idx, &current_output) != DXGI_ERROR_NOT_FOUND) {
            if (static_cast<int>(out_idx) == output_index_) {
                output = current_output;
                break;
            }
            current_output->Release();
            ++out_idx;
        }
        if (!output) {
            printf("dxgi_capture: output index %d not found\n", output_index_);
            break;
        }

        if (FAILED(output->QueryInterface(IID_PPV_ARGS(&output1)))) break;

        HRESULT hr = output1->DuplicateOutput(d3d_device_, &duplication_);
        if (FAILED(hr)) {
            printf("dxgi_capture: DuplicateOutput failed  hr=0x%08X\n", hr);
            break;
        }

        // get the desktop dimensions from the output description
        DXGI_OUTDUPL_DESC desc{};
        duplication_->GetDesc(&desc);
        width_  = static_cast<int>(desc.ModeDesc.Width);
        height_ = static_cast<int>(desc.ModeDesc.Height);

        // create a cpu-accessible staging texture to read pixels back
        D3D11_TEXTURE2D_DESC tex_desc{};
        tex_desc.Width            = width_;
        tex_desc.Height           = height_;
        tex_desc.MipLevels        = 1;
        tex_desc.ArraySize        = 1;
        tex_desc.Format           = DXGI_FORMAT_B8G8R8A8_UNORM;
        tex_desc.SampleDesc.Count = 1;
        tex_desc.Usage            = D3D11_USAGE_STAGING;
        tex_desc.CPUAccessFlags   = D3D11_CPU_ACCESS_READ;

        if (FAILED(d3d_device_->CreateTexture2D(&tex_desc, nullptr, &staging_tex_))) break;

        printf("dxgi_capture: initialized  %dx%d  output=%d\n", width_, height_, output_index_);
        ok = true;
    } while (false);

    if (output1)      output1->Release();
    if (output)       output->Release();
    if (adapter)      adapter->Release();
    if (dxgi_device)  dxgi_device->Release();

    return ok;
}

void dxgi_capture::release_duplication() {
    if (staging_tex_) { staging_tex_->Release(); staging_tex_ = nullptr; }
    if (duplication_) { duplication_->Release(); duplication_ = nullptr; }
}

bool dxgi_capture::start(frame_callback cb) {
    if (running_) return true;

    if (!d3d_device_ && !initialize()) return false;

    running_ = true;
    capture_thread_ = std::thread([this, cb = std::move(cb)]() mutable {
        capture_loop(std::move(cb));
    });

    return true;
}

void dxgi_capture::stop() {
    running_ = false;
    if (capture_thread_.joinable()) capture_thread_.join();
}

bool dxgi_capture::is_running() const {
    return running_.load();
}

void dxgi_capture::capture_loop(frame_callback cb) {
    // buffer to hold one bgra frame on the cpu side
    std::vector<unsigned char> frame_buf(static_cast<size_t>(width_) * height_ * 4);

    while (running_) {
        DXGI_OUTDUPL_FRAME_INFO frame_info{};
        IDXGIResource* desktop_resource = nullptr;

        // acquire the next changed frame - timeout 0 means return immediately
        HRESULT hr = duplication_->AcquireNextFrame(0, &frame_info, &desktop_resource);

        if (hr == DXGI_ERROR_WAIT_TIMEOUT) {
            // no new frame yet - yield and retry
            std::this_thread::yield();
            continue;
        }

        if (hr == DXGI_ERROR_ACCESS_LOST) {
            // desktop composition was reset (eg resolution change or sleep)
            // re-init duplication
            printf("dxgi_capture: access lost, reinitializing\n");
            release_duplication();
            if (!setup_duplication()) { running_ = false; break; }
            continue;
        }

        if (FAILED(hr)) {
            printf("dxgi_capture: AcquireNextFrame failed  hr=0x%08X\n", hr);
            running_ = false;
            break;
        }

        // copy the desktop texture to our cpu staging texture
        ID3D11Texture2D* desktop_tex = nullptr;
        if (SUCCEEDED(desktop_resource->QueryInterface(IID_PPV_ARGS(&desktop_tex)))) {
            d3d_context_->CopyResource(staging_tex_, desktop_tex);
            desktop_tex->Release();
        }
        desktop_resource->Release();
        duplication_->ReleaseFrame();

        // map the staging texture for cpu read
        D3D11_MAPPED_SUBRESOURCE mapped{};
        hr = d3d_context_->Map(staging_tex_, 0, D3D11_MAP_READ, 0, &mapped);
        if (SUCCEEDED(hr)) {
            // copy row by row to handle any pitch differences
            const auto* src = static_cast<const unsigned char*>(mapped.pData);
            auto*       dst = frame_buf.data();
            const int   row_bytes = width_ * 4;

            for (int y = 0; y < height_; ++y) {
                memcpy(dst + y * row_bytes, src + y * mapped.RowPitch, row_bytes);
            }
            d3d_context_->Unmap(staging_tex_, 0);

            // deliver the bgra frame
            raw_frame f{};
            f.data      = frame_buf.data();
            f.width     = width_;
            f.height    = height_;
            f.data_size = static_cast<int>(frame_buf.size());
            f.format    = pixel_format::bgra;
            cb(f);
        }
    }
}
