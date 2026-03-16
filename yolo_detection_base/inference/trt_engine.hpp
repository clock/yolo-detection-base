#pragma once

// unified tensorrt engine - handles both fp16 and fp32 in a single class
// on first run it builds a device-specific engine from onnx and caches it
// subsequent runs load the cached engine directly
// multi-gpu support: set device_index in trt_engine_options to choose the gpu

#include "engine_base.hpp"
#include <NvOnnxParser.h>
#include <cuda_fp16.h>
#include <chrono>
#include <fstream>
#include <span>

// forward declared in engine_fp16_kernels.cu
void launch_fp32_to_fp16(const float* src, __half* dst, int count, cudaStream_t stream);

class trt_engine {
public:
    explicit trt_engine(const trt_engine_options& opts) : opts_(opts) {}

    ~trt_engine() {
        free_output_buffers();
    }

    trt_engine(const trt_engine&)            = delete;
    trt_engine& operator=(const trt_engine&) = delete;

    // attempt to load a cached engine, building from onnx if none exists
    // returns false if both loading and building fail
    bool build_and_load(const std::string& onnx_path, bool normalize = true) {
        normalize_ = normalize;

        const std::string cache = trt_util::engine_cache_name(onnx_path, opts_);

        if (trt_util::file_exists(cache)) {
            printf("trt_engine: loading cached engine %s\n", cache.c_str());
            if (deserialize(cache)) return true;
            // cache appears corrupted - remove it and rebuild
            printf("trt_engine: cache load failed, rebuilding\n");
            std::filesystem::remove(cache);
        }

        printf("trt_engine: building %s engine from %s\n",
               opts_.precision == trt_precision::fp16 ? "fp16" : "fp32",
               onnx_path.c_str());

        auto t0 = std::chrono::steady_clock::now();
        if (!build(onnx_path, cache)) return false;
        auto t1 = std::chrono::steady_clock::now();
        double secs = std::chrono::duration<double>(t1 - t0).count();
        printf("trt_engine: engine built in %.1fs\n", secs);

        return deserialize(cache);
    }

    // load a pre-existing engine file directly without building from onnx
    bool load(const std::string& engine_path, bool normalize = true) {
        normalize_ = normalize;
        if (!trt_util::file_exists(engine_path)) {
            printf("trt_engine: engine file not found: %s\n", engine_path.c_str());
            return false;
        }
        return deserialize(engine_path);
    }

    // run inference on a batch of gpu mats
    // output is written to feature_vecs as [batch][output_tensor] = flat float vector
    bool run(const std::vector<cv::cuda::GpuMat>& batch,
             std::vector<std::vector<float>>& feature_vecs)
    {
        if (!context_ || batch.empty()) return false;

        const auto batch_size = static_cast<int32_t>(batch.size());

        // create an inference stream
        cudaStream_t stream;
        trt_util::check_cuda(cudaStreamCreate(&stream));

        // preprocess: build a normalized blob in fp32 then optionally convert to fp16
        const auto& in_dims = input_dims_[0];
        std::vector<cv::cuda::GpuMat> preprocessed;
        preprocessed.reserve(batch.size());
        for (const auto& img : batch) {
            auto resized = trt_util::letterbox(img, in_dims.d[1], in_dims.d[2]);
            preprocessed.push_back(std::move(resized));
        }

        auto fp32_blob = trt_util::make_fp32_blob(preprocessed, sub_vals_, div_vals_, normalize_);

        // bind the input buffer
        const bool input_is_fp16 = (input_is_fp16_.size() > 0 && input_is_fp16_[0]);

        cv::cuda::GpuMat fp16_blob;
        void* input_ptr = nullptr;

        if (input_is_fp16) {
            // convert fp32 blob to fp16 using our cuda kernel
            const int elem_count = fp32_blob.rows * fp32_blob.cols * fp32_blob.channels();
            fp16_blob.create(fp32_blob.rows, fp32_blob.cols, CV_16FC(fp32_blob.channels()));
            launch_fp32_to_fp16(fp32_blob.ptr<float>(), fp16_blob.ptr<__half>(),
                                 elem_count, stream);
            input_ptr = fp16_blob.ptr<void>();
        } else {
            input_ptr = fp32_blob.ptr<void>();
        }

        // set input shape and address
        nvinfer1::Dims4 in_shape(batch_size, in_dims.d[0], in_dims.d[1], in_dims.d[2]);
        context_->setInputShape(io_names_[0].c_str(), in_shape);
        context_->setTensorAddress(io_names_[0].c_str(), input_ptr);

        // set output tensor addresses
        const size_t num_inputs = input_dims_.size();
        for (size_t i = num_inputs; i < io_names_.size(); ++i) {
            context_->setTensorAddress(io_names_[i].c_str(), output_buffers_[i - num_inputs]);
        }

        if (!context_->enqueueV3(stream)) {
            trt_util::check_cuda(cudaStreamDestroy(stream));
            return false;
        }

        // copy output tensors to cpu
        feature_vecs.clear();
        const size_t num_outputs = output_lengths_.size();

        for (int b = 0; b < batch_size; ++b) {
            std::vector<float> batch_out;
            batch_out.reserve(num_outputs > 0 ? output_lengths_[0] : 0);

            std::vector<float> out_vec;
            for (size_t oi = 0; oi < num_outputs; ++oi) {
                const size_t len = output_lengths_[oi];
                out_vec.resize(len);

                if (output_is_fp16_[oi]) {
                    std::vector<__half> fp16_out(len);
                    trt_util::check_cuda(cudaMemcpyAsync(
                        fp16_out.data(),
                        static_cast<char*>(output_buffers_[oi]) + b * len * sizeof(__half),
                        len * sizeof(__half),
                        cudaMemcpyDeviceToHost, stream));
                    trt_util::check_cuda(cudaStreamSynchronize(stream));
                    for (size_t e = 0; e < len; ++e) out_vec[e] = __half2float(fp16_out[e]);
                } else {
                    trt_util::check_cuda(cudaMemcpyAsync(
                        out_vec.data(),
                        static_cast<char*>(output_buffers_[oi]) + b * len * sizeof(float),
                        len * sizeof(float),
                        cudaMemcpyDeviceToHost, stream));
                    trt_util::check_cuda(cudaStreamSynchronize(stream));
                }
            }
            feature_vecs.push_back(std::move(out_vec));
        }

        trt_util::check_cuda(cudaStreamDestroy(stream));
        return true;
    }

    // convenience overload for a single image
    [[nodiscard]] bool run_single(const cv::cuda::GpuMat& frame, std::vector<float>& output) {
        std::vector<std::vector<float>> batch_out;
        if (!run({ frame }, batch_out) || batch_out.empty()) return false;
        output = std::move(batch_out[0]);
        return true;
    }

    [[nodiscard]] const std::vector<nvinfer1::Dims3>& input_dims()  const { return input_dims_; }
    [[nodiscard]] const std::vector<nvinfer1::Dims>&  output_dims() const { return output_dims_; }

    // returns the expected engine cache path for a given onnx file
    [[nodiscard]] std::string cache_path_for(const std::string& onnx_path) const {
        return trt_util::engine_cache_name(onnx_path, opts_);
    }

private:
    // build a serialized engine from onnx and write it to cache_path
    bool build(const std::string& onnx_path, const std::string& cache_path) {
        trt_util::check_cuda(cudaSetDevice(opts_.device_index));

        auto builder = std::unique_ptr<nvinfer1::IBuilder>(nvinfer1::createInferBuilder(logger_));
        if (!builder) return false;

        // explicit batch mode required for dynamic shapes
        const auto flags = 1U << static_cast<uint32_t>(
            nvinfer1::NetworkDefinitionCreationFlag::kEXPLICIT_BATCH);
        auto network = std::unique_ptr<nvinfer1::INetworkDefinition>(
            builder->createNetworkV2(flags));
        if (!network) return false;

        auto parser = std::unique_ptr<nvonnxparser::IParser>(
            nvonnxparser::createParser(*network, logger_));
        if (!parser) return false;

        // read the onnx file
        std::ifstream f(onnx_path, std::ios::binary | std::ios::ate);
        const std::streamsize sz = f.tellg();
        f.seekg(0);
        std::vector<char> buf(sz);
        if (!f.read(buf.data(), sz)) {
            printf("trt_engine: could not read %s\n", onnx_path.c_str());
            return false;
        }
        if (!parser->parse(buf.data(), buf.size())) {
            printf("trt_engine: onnx parse failed\n");
            return false;
        }

        auto config = std::unique_ptr<nvinfer1::IBuilderConfig>(builder->createBuilderConfig());
        if (!config) return false;

        // fp16 requires hardware support - fall back gracefully
        if (opts_.precision == trt_precision::fp16) {
            if (!builder->platformHasFastFp16()) {
                printf("trt_engine: gpu does not support fp16 - building fp32 engine instead\n");
            } else {
                config->setFlag(nvinfer1::BuilderFlag::kFP16);
                if (builder->platformHasTf32()) {
                    config->setFlag(nvinfer1::BuilderFlag::kTF32);
                }
            }
        }

        // set optimization profile for dynamic batch size
        auto* profile = builder->createOptimizationProfile();
        for (int i = 0; i < network->getNbInputs(); ++i) {
            const auto* in = network->getInput(i);
            const auto  d  = in->getDimensions();
            const int c = d.d[1], h = d.d[2], w = d.d[3];
            profile->setDimensions(in->getName(), nvinfer1::OptProfileSelector::kMIN,
                                   nvinfer1::Dims4(1, c, h, w));
            profile->setDimensions(in->getName(), nvinfer1::OptProfileSelector::kOPT,
                                   nvinfer1::Dims4(opts_.opt_batch, c, h, w));
            profile->setDimensions(in->getName(), nvinfer1::OptProfileSelector::kMAX,
                                   nvinfer1::Dims4(opts_.max_batch, c, h, w));
        }
        config->addOptimizationProfile(profile);

        cudaStream_t build_stream;
        trt_util::check_cuda(cudaStreamCreate(&build_stream));
        config->setProfileStream(build_stream);

        auto plan = std::unique_ptr<nvinfer1::IHostMemory>(
            builder->buildSerializedNetwork(*network, *config));

        trt_util::check_cuda(cudaStreamDestroy(build_stream));

        if (!plan) {
            printf("trt_engine: engine build failed\n");
            return false;
        }

        std::ofstream out(cache_path, std::ofstream::binary);
        out.write(static_cast<const char*>(plan->data()), plan->size());
        return true;
    }

    // deserialize an engine file and set up io tensors
    bool deserialize(const std::string& engine_path) {
        trt_util::check_cuda(cudaSetDevice(opts_.device_index));

        std::ifstream f(engine_path, std::ios::binary | std::ios::ate);
        const std::streamsize sz = f.tellg();
        f.seekg(0);
        std::vector<char> buf(sz);
        if (!f.read(buf.data(), sz)) return false;

        runtime_ = std::unique_ptr<nvinfer1::IRuntime>(nvinfer1::createInferRuntime(logger_));
        if (!runtime_) return false;

        engine_ = std::unique_ptr<nvinfer1::ICudaEngine>(
            runtime_->deserializeCudaEngine(buf.data(), buf.size()));
        if (!engine_) return false;

        context_ = std::unique_ptr<nvinfer1::IExecutionContext>(
            engine_->createExecutionContext());
        if (!context_) return false;

        // enumerate io tensors and allocate output buffers
        free_output_buffers();
        input_dims_.clear();
        output_dims_.clear();
        io_names_.clear();
        output_lengths_.clear();
        input_is_fp16_.clear();
        output_is_fp16_.clear();

        cudaStream_t alloc_stream;
        trt_util::check_cuda(cudaStreamCreate(&alloc_stream));

        for (int i = 0; i < engine_->getNbIOTensors(); ++i) {
            const char* name  = engine_->getIOTensorName(i);
            const auto  mode  = engine_->getTensorIOMode(name);
            const auto  shape = engine_->getTensorShape(name);
            const auto  dtype = engine_->getTensorDataType(name);
            io_names_.emplace_back(name);

            if (mode == nvinfer1::TensorIOMode::kINPUT) {
                input_dims_.emplace_back(shape.d[1], shape.d[2], shape.d[3]);
                input_is_fp16_.push_back(dtype == nvinfer1::DataType::kHALF);
            } else {
                // compute total elements for this output
                uint32_t len = 1;
                for (int d = 1; d < shape.nbDims; ++d) len *= shape.d[d];
                output_lengths_.push_back(len);
                output_dims_.push_back(shape);
                output_is_fp16_.push_back(dtype == nvinfer1::DataType::kHALF);

                // allocate persistent output buffer on gpu
                const size_t elem_sz = (dtype == nvinfer1::DataType::kHALF)
                                       ? sizeof(__half) : sizeof(float);
                void* out_buf = nullptr;
                trt_util::check_cuda(cudaMallocAsync(&out_buf,
                    static_cast<size_t>(len) * opts_.max_batch * elem_sz, alloc_stream));
                output_buffers_.push_back(out_buf);
            }
        }

        trt_util::check_cuda(cudaStreamSynchronize(alloc_stream));
        trt_util::check_cuda(cudaStreamDestroy(alloc_stream));

        // print summary
        const auto& in = input_dims_[0];
        const auto& out = output_dims_[0];
        printf("trt_engine: ready  input=%dx%dx%d  output dims=%d  precision=%s\n",
               in.d[0], in.d[1], in.d[2], out.nbDims,
               opts_.precision == trt_precision::fp16 ? "fp16" : "fp32");

        return true;
    }

    void free_output_buffers() {
        for (void* p : output_buffers_) {
            if (p) cudaFree(p);
        }
        output_buffers_.clear();
    }

    trt_engine_options opts_;
    trt_logger         logger_;

    std::unique_ptr<nvinfer1::IRuntime>          runtime_;
    std::unique_ptr<nvinfer1::ICudaEngine>        engine_;
    std::unique_ptr<nvinfer1::IExecutionContext>  context_;

    std::vector<void*>          output_buffers_;
    std::vector<uint32_t>       output_lengths_;
    std::vector<nvinfer1::Dims3> input_dims_;
    std::vector<nvinfer1::Dims>  output_dims_;
    std::vector<std::string>    io_names_;
    std::vector<bool>           input_is_fp16_;
    std::vector<bool>           output_is_fp16_;

    bool                          normalize_ = true;
    const std::array<float, 3>    sub_vals_  = { 0.f, 0.f, 0.f };
    const std::array<float, 3>    div_vals_  = { 1.f, 1.f, 1.f };
};
