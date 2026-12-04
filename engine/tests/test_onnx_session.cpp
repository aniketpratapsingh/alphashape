// WP-15.6: the ONNX Runtime loader and session wrapper. ONNX Runtime is opened at
// run time, so these tests build everywhere; the ones that need the library skip
// when it is absent (CI points ALPHASHAPE_ORT_LIB at a pinned download on one lane).

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "base/utils/error.hpp"
#include "base/utils/portable_rng.hpp"
#include "common/algorithm/ml/onnx_loader.hpp"
#include "common/algorithm/ml/onnx_session.hpp"
#include "perf_gate.hpp"

namespace alphashape {
namespace {

// ---- a minimal protobuf writer: just enough to spell one ONNX model ----

void put_varint(std::string& out, std::uint64_t value) {
    while (value >= 0x80U) {
        out.push_back(static_cast<char>((value & 0x7FU) | 0x80U));
        value >>= 7U;
    }
    out.push_back(static_cast<char>(value));
}

void put_tag(std::string& out, unsigned field, unsigned wire) {
    put_varint(out, (static_cast<std::uint64_t>(field) << 3U) | wire);
}

void put_int(std::string& out, unsigned field, std::uint64_t value) {
    put_tag(out, field, 0);
    put_varint(out, value);
}

void put_bytes(std::string& out, unsigned field, const std::string& payload) {
    put_tag(out, field, 2);
    put_varint(out, payload.size());
    out += payload;
}

/// ValueInfoProto for a float tensor of the given shape.
std::string value_info(const std::string& name, const std::vector<std::int64_t>& dims) {
    std::string shape;
    for (const std::int64_t dim : dims) {
        std::string dimension;
        put_int(dimension, 1, static_cast<std::uint64_t>(dim));
        put_bytes(shape, 1, dimension);
    }
    std::string tensor;
    put_int(tensor, 1, 1);  // elem_type FLOAT
    put_bytes(tensor, 2, shape);
    std::string type;
    put_bytes(type, 1, tensor);
    std::string info;
    put_bytes(info, 1, name);
    put_bytes(info, 2, type);
    return info;
}

/// A one-node graph, y = Conv(x, w) with a 3x3 kernel that doubles its input
/// (centre weight 2, the rest 0) and "same" padding, on a 1x1xSxS image.
std::vector<std::uint8_t> tiny_conv_model(std::int64_t size) {
    float weights[9] = {0, 0, 0, 0, 2, 0, 0, 0, 0};
    std::string raw(reinterpret_cast<const char*>(weights), sizeof(weights));

    std::string initializer;
    for (const std::uint64_t dim : {1U, 1U, 3U, 3U}) {
        put_int(initializer, 1, dim);
    }
    put_int(initializer, 2, 1);  // data_type FLOAT
    put_bytes(initializer, 8, "w");
    put_bytes(initializer, 9, raw);

    std::string pads;
    put_bytes(pads, 1, "pads");
    for (int i = 0; i < 4; ++i) {
        put_int(pads, 8, 1);
    }
    put_int(pads, 20, 7);  // type INTS

    std::string node;
    put_bytes(node, 1, "x");
    put_bytes(node, 1, "w");
    put_bytes(node, 2, "y");
    put_bytes(node, 3, "conv");
    put_bytes(node, 4, "Conv");
    put_bytes(node, 5, pads);

    const std::vector<std::int64_t> dims = {1, 1, size, size};
    std::string graph;
    put_bytes(graph, 1, node);
    put_bytes(graph, 2, "tiny");
    put_bytes(graph, 5, initializer);
    put_bytes(graph, 11, value_info("x", dims));
    put_bytes(graph, 12, value_info("y", dims));

    std::string opset;
    put_int(opset, 2, 13);
    std::string model;
    put_int(model, 1, 8);  // ir_version
    put_bytes(model, 7, graph);
    put_bytes(model, 8, opset);
    return std::vector<std::uint8_t>(model.begin(), model.end());
}

/// Sets an environment variable for one scope and restores the previous value.
class ScopedEnv {
public:
    ScopedEnv(const char* name, const std::string& value) : name_(name) {
        if (const char* old = std::getenv(name)) {
            previous_ = old;
        }
        set(value);
    }
    ~ScopedEnv() {
        if (previous_) {
            set(*previous_);
        } else {
            unset();
        }
    }
    ScopedEnv(const ScopedEnv&) = delete;
    ScopedEnv& operator=(const ScopedEnv&) = delete;

private:
    void set(const std::string& value) const {
#if defined(_WIN32)
        _putenv_s(name_, value.c_str());
#else
        setenv(name_, value.c_str(), 1);
#endif
    }
    void unset() const {
#if defined(_WIN32)
        _putenv_s(name_, "");
#else
        unsetenv(name_);
#endif
    }
    const char* name_;
    std::optional<std::string> previous_;
};

TEST(OnnxSession, UnavailableIsGraceful) {
    const std::string missing = "/nonexistent-alphashape/libonnxruntime-missing.so";
    const ScopedEnv env("ALPHASHAPE_ORT_LIB", missing);
    const auto loader = ml::OnnxLoader::load();
    ASSERT_NE(loader, nullptr);
    EXPECT_FALSE(loader->available());
    EXPECT_EQ(loader->api(), nullptr);
    EXPECT_NE(loader->unavailable_reason().find(missing), std::string::npos)
        << loader->unavailable_reason();

    // Creating a session through it is the named ValueError, not a crash.
    try {
        ml::OnnxSession::create_from_memory(tiny_conv_model(8), 1, loader);
        FAIL() << "expected ValueError";
    } catch (const ValueError& error) {
        EXPECT_EQ(std::string(error.what()).rfind("onnx: ", 0), 0U) << error.what();
    }
}

TEST(OnnxSession, BundledDirectoriesAreRelativeToTheImage) {
    namespace fs = std::filesystem;
    const fs::path base = fs::path("pkg") / "Contents" / "MacOS";
    const std::vector<std::string> dirs = ml::OnnxLoader::bundled_directories(base.string());
    const std::vector<fs::path> expected = {
        base,
        fs::path("pkg") / "Contents" / "Frameworks",
        fs::path("pkg") / "Frameworks",
        fs::path("pkg") / "Contents" / "lib",
        fs::path("pkg") / "Contents" / "lib" / "alphashape",
        fs::path("pkg") / "alphashape",
        base / "onnxruntime",
    };
    ASSERT_EQ(dirs.size(), expected.size());
    for (std::size_t i = 0; i < dirs.size(); ++i) {
        EXPECT_EQ(fs::path(dirs[i]).lexically_normal(), expected[i].lexically_normal()) << i;
    }
    EXPECT_TRUE(ml::OnnxLoader::bundled_directories("").empty());
}

TEST(OnnxSession, LoadsTinyModel) {
    const auto loader = ml::OnnxLoader::load();
    if (!loader->available()) {
        GTEST_SKIP() << "ONNX Runtime not available: " << loader->unavailable_reason();
    }
    EXPECT_GE(loader->api_version(), 16U);
    EXPECT_LE(loader->api_version(), 18U);

    constexpr std::int64_t kSize = 64;
    const std::vector<std::uint8_t> model = tiny_conv_model(kSize);

    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();
    ml::OnnxSession session = ml::OnnxSession::create_from_memory(model, 2, loader);
    const auto t1 = Clock::now();

    const std::vector<std::int64_t> shape = {1, 1, kSize, kSize};
    ASSERT_EQ(session.input_shapes().size(), 1U);
    ASSERT_EQ(session.output_shapes().size(), 1U);
    EXPECT_EQ(session.input_shapes().front(), shape);
    EXPECT_EQ(session.output_shapes().front(), shape);
    EXPECT_EQ(session.input_names().front(), "x");
    EXPECT_EQ(session.output_names().front(), "y");

    std::mt19937_64 engine(7);
    std::vector<float> input(static_cast<std::size_t>(kSize * kSize));
    for (float& value : input) {
        value = static_cast<float>(rng::unit_interval(engine));
    }

    session.run(input.data(), shape);  // warm-up: first run allocates
    const auto t2 = Clock::now();
    const std::vector<ml::OnnxTensor> outputs = session.run(input.data(), shape);
    const auto t3 = Clock::now();

    ASSERT_EQ(outputs.size(), 1U);
    EXPECT_EQ(outputs[0].shape, shape);
    ASSERT_EQ(outputs[0].data.size(), input.size());
    for (std::size_t i = 0; i < input.size(); ++i) {
        ASSERT_FLOAT_EQ(outputs[0].data[i], 2.0F * input[i]) << "pixel " << i;
    }

    // A wrong shape is rejected before it reaches the runtime.
    EXPECT_THROW(session.run(input.data(), {1, 1, 32, 32}), ValueError);
    EXPECT_THROW(session.run(input.data(), {1, kSize, kSize}), ValueError);

    const auto ms = [](Clock::duration d) {
        return std::chrono::duration<double, std::milli>(d).count();
    };
    std::printf("[onnx] version %s api %u: create %.1f ms, run 64x64 %.2f ms\n",
                loader->version_string().c_str(), loader->api_version(), ms(t1 - t0), ms(t3 - t2));
    if (test::perf_asserts_enabled()) {
        EXPECT_LE(ms(t1 - t0), 300.0);
        EXPECT_LE(ms(t3 - t2), 20.0);
    }
}

TEST(OnnxSession, RejectsGarbage) {
    // With the runtime present the bytes are refused by it; without, the runtime is
    // refused first. Either way the failure is the named ValueError.
    std::mt19937_64 engine(11);
    std::vector<std::uint8_t> garbage(512);
    for (std::uint8_t& byte : garbage) {
        byte = static_cast<std::uint8_t>(rng::unit_interval(engine) * 256.0);
    }
    try {
        ml::OnnxSession::create_from_memory(garbage, 1);
        FAIL() << "expected ValueError";
    } catch (const ValueError& error) {
        EXPECT_EQ(std::string(error.what()).rfind("onnx: ", 0), 0U) << error.what();
    }
    EXPECT_THROW(ml::OnnxSession::create_from_memory({}, 1), ValueError);
}

}  // namespace
}  // namespace alphashape
