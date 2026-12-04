// https:// through libcurl (the model downloader's transport).
//
// The unconditional test needs no network: an unresolvable host must fail with an
// exception, whichever way the build was configured. The network test is opt-in
// (ALPHASHAPE_NETWORK_TESTS=1) because it fetches from the project's model mirror.

#include <cstddef>
#include <string>

#include <gtest/gtest.h>

#include "base/platform/env.hpp"
#include "base/utils/error.hpp"
#include "base/utils/http.hpp"

namespace alphashape {
namespace {

TEST(HttpsTransport, UnresolvableHostFailsWithAnError) {
    HttpGetOptions options;
    options.timeout_ms = 3000;
    try {
        (void)http_get("https://alphashape-nonexistent.invalid/x", options);
        FAIL() << "an unresolvable host cannot answer";
    } catch (const Error& error) {
        const std::string message = error.what();
#if ALPHASHAPE_HAVE_CURL
        EXPECT_EQ(message.find("no HTTPS support"), std::string::npos) << message;
#else
        EXPECT_NE(message.find("this build has no HTTPS support (libcurl not found at build time)"),
                  std::string::npos)
            << message;
#endif
    }
}

TEST(HttpsTransport, FetchesTheModelMirrorRange) {
    if (platform::get_env("ALPHASHAPE_NETWORK_TESTS") != "1") {
        GTEST_SKIP() << "set ALPHASHAPE_NETWORK_TESTS=1 to fetch from the model mirror";
    }
#if !ALPHASHAPE_HAVE_CURL
    GTEST_SKIP() << "this build has no HTTPS support";
#else
    constexpr std::size_t kWanted = 1024;
    std::string body;
    HttpGetOptions options;
    options.timeout_ms = 30000;
    // The API takes only a start offset, so read the first block and stop.
    options.on_data = [&](const char* data, std::size_t size) {
        body.append(data, size);
        return body.size() < kWanted;
    };
    const HttpResponseInfo info = http_get(
        "https://github.com/aniketpratapsingh/alphashape/releases/download/models-v1/u2net.onnx",
        options);
    EXPECT_TRUE(info.status == 200 || info.status == 206) << info.status;
    ASSERT_GE(body.size(), kWanted);
    // An ONNX file opens with a protobuf header: ir_version field, then producer_name.
    const std::string prefix = body.substr(0, 11);
    EXPECT_EQ(prefix.substr(0, 4), std::string("\x08\x06\x12\x07", 4));
    EXPECT_EQ(prefix.substr(4), "pytorch");
#endif
}

}  // namespace
}  // namespace alphashape
