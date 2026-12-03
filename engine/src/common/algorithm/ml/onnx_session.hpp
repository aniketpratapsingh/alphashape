#pragma once

// One loaded ONNX model and the calls to run it (WP-15.6).
//
// A session is created from the model's bytes (no file path), with every graph
// optimisation enabled and the intra-op thread count clamped to [1, 4]. Every
// failure -- the runtime is missing, the bytes are not a model, an input does not
// fit -- is a ValueError whose message starts with "onnx: ".

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "common/algorithm/ml/onnx_loader.hpp"

namespace alphashape::ml {

/// A float tensor: row-major data and its shape.
struct OnnxTensor {
    std::vector<std::int64_t> shape;
    std::vector<float> data;
};

class OnnxSession {
public:
    ~OnnxSession();
    OnnxSession(OnnxSession&& other) noexcept;
    OnnxSession& operator=(OnnxSession&& other) noexcept;
    OnnxSession(const OnnxSession&) = delete;
    OnnxSession& operator=(const OnnxSession&) = delete;

    /// Throws ValueError("onnx: ...") when the runtime is unavailable or the
    /// model cannot be loaded. `loader` null means OnnxLoader::shared().
    static OnnxSession create_from_memory(const std::vector<std::uint8_t>& model, int threads,
                                          std::shared_ptr<OnnxLoader> loader = nullptr);

    /// Declared shapes; a dynamic dimension is -1.
    const std::vector<std::vector<std::int64_t>>& input_shapes() const { return input_shapes_; }
    const std::vector<std::vector<std::int64_t>>& output_shapes() const { return output_shapes_; }
    const std::vector<std::string>& input_names() const { return input_names_; }
    const std::vector<std::string>& output_names() const { return output_names_; }

    /// Runs a model with one float input and returns every output. `shape` must
    /// match the declared input rank and every fixed dimension; `input` holds the
    /// product of `shape` floats.
    std::vector<OnnxTensor> run(const float* input, const std::vector<std::int64_t>& shape) const;

private:
    OnnxSession() = default;
    void release();

    std::shared_ptr<OnnxLoader> loader_;
    ort::OrtSession* session_ = nullptr;
    std::vector<std::string> input_names_;
    std::vector<std::string> output_names_;
    std::vector<std::vector<std::int64_t>> input_shapes_;
    std::vector<std::vector<std::int64_t>> output_shapes_;
};

}  // namespace alphashape::ml
