#include "common/algorithm/ml/onnx_session.hpp"

#include <algorithm>
#include <utility>

#include "base/utils/error.hpp"

namespace alphashape::ml {

namespace {

using ort::OrtApi;

[[noreturn]] void fail(const std::string& message) {
    throw ValueError("onnx: " + message);
}

/// Throws when `status` is an error (and frees it); a null status is success.
void check(const ort::OrtApi* api, ort::OrtStatus* status, const char* what) {
    if (status == nullptr) {
        return;
    }
    const char* text = api->fn<ort::FnGetErrorMessage>(OrtApi::GetErrorMessage)(status);
    std::string message = std::string(what) + ": " + (text != nullptr ? text : "unknown error");
    api->fn<ort::FnRelease<ort::OrtStatus>>(OrtApi::ReleaseStatus)(status);
    fail(message);
}

/// Owns one ORT handle until released.
template <class T>
class Handle {
public:
    Handle(const ort::OrtApi* api, OrtApi::Slot release) : api_(api), release_(release) {}
    ~Handle() {
        if (ptr_ != nullptr) {
            api_->fn<ort::FnRelease<T>>(release_)(ptr_);
        }
    }
    Handle(const Handle&) = delete;
    Handle& operator=(const Handle&) = delete;
    T** out() { return &ptr_; }
    T* get() const { return ptr_; }

private:
    const ort::OrtApi* api_;
    OrtApi::Slot release_;
    T* ptr_ = nullptr;
};

std::vector<std::int64_t> shape_of(const ort::OrtApi* api,
                                   const ort::OrtTensorTypeAndShapeInfo* info) {
    std::size_t rank = 0;
    check(api, api->fn<ort::FnGetDimensionsCount>(OrtApi::GetDimensionsCount)(info, &rank),
          "cannot read tensor rank");
    std::vector<std::int64_t> dims(rank);
    if (rank > 0) {
        check(api,
              api->fn<ort::FnGetDimensions>(OrtApi::GetDimensions)(info, dims.data(), rank),
              "cannot read tensor shape");
    }
    return dims;
}

std::size_t count_of(const ort::OrtApi* api, const ort::OrtSession* session, OrtApi::Slot slot,
                     const char* what) {
    std::size_t count = 0;
    check(api, api->fn<ort::FnSessionCount>(slot)(session, &count), what);
    return count;
}

}  // namespace

OnnxSession::~OnnxSession() {
    release();
}

void OnnxSession::release() {
    if (session_ != nullptr && loader_ && loader_->api() != nullptr) {
        loader_->api()->fn<ort::FnRelease<ort::OrtSession>>(OrtApi::ReleaseSession)(session_);
    }
    session_ = nullptr;
}

OnnxSession::OnnxSession(OnnxSession&& other) noexcept
    : loader_(std::move(other.loader_)),
      session_(std::exchange(other.session_, nullptr)),
      input_names_(std::move(other.input_names_)),
      output_names_(std::move(other.output_names_)),
      input_shapes_(std::move(other.input_shapes_)),
      output_shapes_(std::move(other.output_shapes_)) {}

OnnxSession& OnnxSession::operator=(OnnxSession&& other) noexcept {
    if (this != &other) {
        release();
        loader_ = std::move(other.loader_);
        session_ = std::exchange(other.session_, nullptr);
        input_names_ = std::move(other.input_names_);
        output_names_ = std::move(other.output_names_);
        input_shapes_ = std::move(other.input_shapes_);
        output_shapes_ = std::move(other.output_shapes_);
    }
    return *this;
}

OnnxSession OnnxSession::create_from_memory(const std::vector<std::uint8_t>& model, int threads,
                                            std::shared_ptr<OnnxLoader> loader) {
    if (!loader) {
        loader = OnnxLoader::shared();
    }
    if (!loader->available()) {
        fail("ONNX Runtime is unavailable. " + loader->unavailable_reason());
    }
    if (model.empty()) {
        fail("the model is empty");
    }
    const ort::OrtApi* api = loader->api();

    Handle<ort::OrtSessionOptions> options(api, OrtApi::ReleaseSessionOptions);
    check(api, api->fn<ort::FnCreateSessionOptions>(OrtApi::CreateSessionOptions)(options.out()),
          "cannot create session options");
    check(api,
          api->fn<ort::FnSetOptLevel>(OrtApi::SetSessionGraphOptimizationLevel)(
              options.get(), ort::kGraphOptimizeAll),
          "cannot set the optimisation level");
    check(api,
          api->fn<ort::FnSetThreads>(OrtApi::SetIntraOpNumThreads)(options.get(),
                                                                   std::clamp(threads, 1, 4)),
          "cannot set the thread count");
    check(api, api->fn<ort::FnSetThreads>(OrtApi::SetInterOpNumThreads)(options.get(), 1),
          "cannot set the thread count");

    OnnxSession result;
    result.loader_ = loader;
    check(api,
          api->fn<ort::FnCreateSessionFromArray>(OrtApi::CreateSessionFromArray)(
              loader->env(), model.data(), model.size(), options.get(), &result.session_),
          "cannot load the model");

    ort::OrtAllocator* allocator = nullptr;
    check(api,
          api->fn<ort::FnGetDefaultAllocator>(OrtApi::GetAllocatorWithDefaultOptions)(&allocator),
          "no default allocator");

    const auto describe = [&](OrtApi::Slot count_slot, OrtApi::Slot name_slot,
                              OrtApi::Slot type_slot, std::vector<std::string>& names,
                              std::vector<std::vector<std::int64_t>>& shapes) {
        const std::size_t count = count_of(api, result.session_, count_slot, "cannot count tensors");
        for (std::size_t i = 0; i < count; ++i) {
            char* name = nullptr;
            check(api,
                  api->fn<ort::FnSessionName>(name_slot)(result.session_, i, allocator, &name),
                  "cannot read a tensor name");
            names.emplace_back(name != nullptr ? name : "");
            if (name != nullptr) {
                api->fn<ort::FnAllocatorFree>(OrtApi::AllocatorFree)(allocator, name);
            }
            Handle<ort::OrtTypeInfo> type(api, OrtApi::ReleaseTypeInfo);
            check(api, api->fn<ort::FnSessionTypeInfo>(type_slot)(result.session_, i, type.out()),
                  "cannot read a tensor type");
            const ort::OrtTensorTypeAndShapeInfo* info = nullptr;
            check(api,
                  api->fn<ort::FnCastTypeInfo>(OrtApi::CastTypeInfoToTensorInfo)(type.get(), &info),
                  "cannot read a tensor type");
            if (info == nullptr) {
                fail("input or output \"" + names.back() + "\" is not a tensor");
            }
            shapes.push_back(shape_of(api, info));
        }
    };
    describe(OrtApi::SessionGetInputCount, OrtApi::SessionGetInputName,
             OrtApi::SessionGetInputTypeInfo, result.input_names_, result.input_shapes_);
    describe(OrtApi::SessionGetOutputCount, OrtApi::SessionGetOutputName,
             OrtApi::SessionGetOutputTypeInfo, result.output_names_, result.output_shapes_);
    return result;
}

std::vector<OnnxTensor> OnnxSession::run(const float* input,
                                         const std::vector<std::int64_t>& shape) const {
    if (session_ == nullptr || !loader_) {
        fail("the session is empty");
    }
    if (input == nullptr) {
        fail("the input is null");
    }
    if (input_shapes_.size() != 1) {
        fail("run() needs a model with exactly one input, this one has " +
             std::to_string(input_shapes_.size()));
    }
    const std::vector<std::int64_t>& declared = input_shapes_.front();
    if (shape.size() != declared.size()) {
        fail("input rank " + std::to_string(shape.size()) + " does not match the model's rank " +
             std::to_string(declared.size()));
    }
    std::size_t elements = 1;
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (shape[i] <= 0) {
            fail("input shape has a non-positive dimension");
        }
        if (declared[i] > 0 && declared[i] != shape[i]) {
            fail("input dimension " + std::to_string(i) + " is " + std::to_string(shape[i]) +
                 " but the model expects " + std::to_string(declared[i]));
        }
        elements *= static_cast<std::size_t>(shape[i]);
    }

    const ort::OrtApi* api = loader_->api();
    Handle<ort::OrtMemoryInfo> memory(api, OrtApi::ReleaseMemoryInfo);
    check(api,
          api->fn<ort::FnCreateCpuMemoryInfo>(OrtApi::CreateCpuMemoryInfo)(
              ort::kArenaAllocator, ort::kMemTypeDefault, memory.out()),
          "cannot describe CPU memory");
    Handle<ort::OrtValue> tensor(api, OrtApi::ReleaseValue);
    // ONNX Runtime reads the buffer; the const_cast is the C API's signature, not a write.
    check(api,
          api->fn<ort::FnCreateTensorWithData>(OrtApi::CreateTensorWithDataAsOrtValue)(
              memory.get(), const_cast<float*>(input), elements * sizeof(float), shape.data(),
              shape.size(), ort::kElementFloat, tensor.out()),
          "cannot wrap the input");

    const char* input_name = input_names_.front().c_str();
    std::vector<const char*> output_names;
    for (const std::string& name : output_names_) {
        output_names.push_back(name.c_str());
    }
    std::vector<ort::OrtValue*> outputs(output_names.size(), nullptr);
    const ort::OrtValue* inputs[1] = {tensor.get()};
    ort::OrtStatus* status = api->fn<ort::FnRun>(OrtApi::Run)(
        session_, nullptr, &input_name, inputs, 1, output_names.data(), output_names.size(),
        outputs.data());
    const auto release_outputs = [&]() {
        for (ort::OrtValue* value : outputs) {
            if (value != nullptr) {
                api->fn<ort::FnRelease<ort::OrtValue>>(OrtApi::ReleaseValue)(value);
            }
        }
    };
    try {
        check(api, status, "inference failed");
        std::vector<OnnxTensor> result;
        for (ort::OrtValue* value : outputs) {
            Handle<ort::OrtTensorTypeAndShapeInfo> info(api, OrtApi::ReleaseTensorTypeAndShapeInfo);
            check(api,
                  api->fn<ort::FnGetTensorTypeAndShape>(OrtApi::GetTensorTypeAndShape)(
                      value, info.out()),
                  "cannot read an output");
            int element_type = 0;
            check(api,
                  api->fn<ort::FnGetElementType>(OrtApi::GetTensorElementType)(info.get(),
                                                                               &element_type),
                  "cannot read an output type");
            if (element_type != ort::kElementFloat) {
                fail("an output is not float32 (element type " + std::to_string(element_type) +
                     ")");
            }
            OnnxTensor out;
            out.shape = shape_of(api, info.get());
            std::size_t count = 0;
            check(api,
                  api->fn<ort::FnGetElementCount>(OrtApi::GetTensorShapeElementCount)(info.get(),
                                                                                      &count),
                  "cannot count an output");
            void* data = nullptr;
            check(api, api->fn<ort::FnGetTensorMutableData>(OrtApi::GetTensorMutableData)(value, &data),
                  "cannot read an output");
            const float* floats = static_cast<const float*>(data);
            out.data.assign(floats, floats + count);
            result.push_back(std::move(out));
        }
        release_outputs();
        return result;
    } catch (...) {
        release_outputs();
        throw;
    }
}

}  // namespace alphashape::ml
