#pragma once

// factory helper for creating trt_engine instances
// you can just construct trt_engine directly - this is provided for convenience

#include "trt_engine.hpp"
#include <memory>

struct engine_factory {
    static std::unique_ptr<trt_engine> create(const trt_engine_options& opts) {
        return std::make_unique<trt_engine>(opts);
    }

    // shorthand for fp16 engine on the default device
    static std::unique_ptr<trt_engine> create_fp16(int device_index = 0) {
        return create({ .precision = trt_precision::fp16, .device_index = device_index });
    }

    // shorthand for fp32 engine on the default device
    static std::unique_ptr<trt_engine> create_fp32(int device_index = 0) {
        return create({ .precision = trt_precision::fp32, .device_index = device_index });
    }
};
