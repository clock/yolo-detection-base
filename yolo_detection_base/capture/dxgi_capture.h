#pragma once

// desktop duplication capture using dxgi
// this is the same mechanism obs and nvidia shadowplay use - it is the lowest-latency
// method for capturing the desktop on windows without a gpu performance penalty
// frames arrive as bgra textures directly from the gpu

#include "capture_source.h"
#include <windows.h>
#include <d3d11.h>
#include <dxgi1_2.h>
#include <string>
#include <thread>
#include <atomic>

class dxgi_capture : public capture_source {
public:
    // adapter_index: which gpu adapter to capture from (0 = primary)
    // output_index:  which monitor to capture (0 = primary)
    explicit dxgi_capture(int adapter_index = 0, int output_index = 0);
    ~dxgi_capture() override;

    dxgi_capture(const dxgi_capture&)            = delete;
    dxgi_capture& operator=(const dxgi_capture&) = delete;

    bool initialize();

    // capture_source interface
    bool start(frame_callback cb) override;
    void stop() override;
    [[nodiscard]] bool is_running() const override;
    [[nodiscard]] std::string name() const override { return "dxgi_capture"; }

    [[nodiscard]] int width()  const { return width_; }
    [[nodiscard]] int height() const { return height_; }

private:
    void capture_loop(frame_callback cb);
    bool setup_duplication();
    void release_duplication();

    int adapter_index_ = 0;
    int output_index_  = 0;
    int width_         = 0;
    int height_        = 0;

    std::atomic<bool>    running_{ false };
    std::thread          capture_thread_;

    ID3D11Device*              d3d_device_     = nullptr;
    ID3D11DeviceContext*       d3d_context_    = nullptr;
    IDXGIOutputDuplication*    duplication_    = nullptr;
    ID3D11Texture2D*           staging_tex_    = nullptr;
};
