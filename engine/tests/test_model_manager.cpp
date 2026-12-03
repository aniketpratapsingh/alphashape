// WP-15.7: SHA-256, the HTTP client, and the model manager (index, download,
// verify, licence gate). Nothing here touches the network: downloads run
// against file:// URLs and a loopback HTTP server written in this file.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "base/platform/env.hpp"
#include "base/platform/tcp.hpp"
#include "base/platform/temp.hpp"
#include "base/utils/error.hpp"
#include "base/utils/http.hpp"
#include "common/algorithm/ml/model_manager.hpp"
#include "common/algorithm/ml/sha256.hpp"
#include "common/core/document.hpp"
#include "common/tasks/params.hpp"
#include "common/tasks/registry.hpp"
#include "perf_gate.hpp"

namespace alphashape {
namespace {

namespace fs = std::filesystem;

class TempDir {
public:
    TempDir() : path_(platform::unique_temp_path("alphashape_models_", "")) {
        std::error_code ec;
        fs::create_directories(platform::path_from_utf8(path_), ec);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(platform::path_from_utf8(path_), ec);
    }
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;

    const std::string& path() const { return path_; }
    std::string child(const std::string& name) const {
        return platform::path_to_utf8(platform::path_from_utf8(path_) / platform::path_from_utf8(name));
    }

private:
    std::string path_;
};

/// A deterministic byte pattern that does not repeat within a block.
std::string pattern_bytes(std::size_t count) {
    std::string out(count, '\0');
    for (std::size_t i = 0; i < count; ++i) {
        const std::uint32_t mixed = static_cast<std::uint32_t>(i) * 2654435761U;
        out[i] = static_cast<char>((mixed >> 13U) & 0xFFU);
    }
    return out;
}

void write_file(const std::string& path, const std::string& bytes) {
    std::error_code ec;
    fs::create_directories(platform::path_from_utf8(path).parent_path(), ec);
    std::ofstream out(platform::path_from_utf8(path), std::ios::binary | std::ios::trunc);
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

std::string read_file(const std::string& path) {
    std::ifstream in(platform::path_from_utf8(path), std::ios::binary);
    std::ostringstream buffer;
    buffer << in.rdbuf();
    return buffer.str();
}

bool exists(const std::string& path) {
    std::error_code ec;
    return fs::exists(platform::path_from_utf8(path), ec);
}

ml::ModelEntry make_entry(const std::string& content, const std::string& url) {
    ml::ModelEntry entry;
    entry.name = "tiny";
    entry.task = "unit_test";
    entry.arch = "none";
    entry.file = "tiny.onnx";
    entry.bytes = content.size();
    entry.sha256 = ml::sha256_hex(content);
    entry.url = url;
    entry.licence = "Apache-2.0";
    entry.source_page = "https://example.invalid/tiny";
    return entry;
}

ml::ModelManagerOptions options_for(const TempDir& dir, const ml::ModelEntry& entry) {
    ml::ModelManagerOptions options;
    options.model_dir = dir.child("models");
    options.licence_dir = dir.child("licence");
    options.index = {entry};
    options.timeout_ms = 5000;
    return options;
}

// ---------------------------------------------------------------- SHA-256

TEST(Sha256, KnownVectors) {
    EXPECT_EQ(ml::sha256_hex(std::string()),
              "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    EXPECT_EQ(ml::sha256_hex(std::string("abc")),
              "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    EXPECT_EQ(ml::sha256_hex(std::string(
                  "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")),
              "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    EXPECT_EQ(ml::sha256_hex(std::string(1000000, 'a')),
              "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
}

TEST(Sha256, StreamingMatchesOneShotAcrossBlockBoundaries) {
    const std::string data = pattern_bytes(1000);
    const std::string expected = ml::sha256_hex(data);
    for (const std::size_t step : {1U, 7U, 55U, 56U, 63U, 64U, 65U, 200U}) {
        ml::Sha256 hash;
        for (std::size_t at = 0; at < data.size(); at += step) {
            hash.update(data.data() + at, std::min(step, data.size() - at));
        }
        EXPECT_EQ(hash.finish_hex(), expected) << "step " << step;
    }
    // Lengths around the padding boundary (55, 56, 64 bytes) against a split feed.
    for (const std::size_t length : {54U, 55U, 56U, 57U, 63U, 64U, 65U, 119U, 120U}) {
        const std::string part = data.substr(0, length);
        ml::Sha256 hash;
        hash.update(part.data(), length / 2);
        hash.update(part.data() + length / 2, length - length / 2);
        EXPECT_EQ(hash.finish_hex(), ml::sha256_hex(part)) << "length " << length;
    }
}

TEST(Sha256, FileDigestAndHexValidation) {
    TempDir dir;
    const std::string bytes = pattern_bytes(300000);
    write_file(dir.child("f.bin"), bytes);
    std::uint64_t count = 0;
    EXPECT_EQ(ml::sha256_file_hex(dir.child("f.bin"), &count), ml::sha256_hex(bytes));
    EXPECT_EQ(count, bytes.size());
    EXPECT_THROW((void)ml::sha256_file_hex(dir.child("missing.bin")), Error);
    EXPECT_TRUE(ml::is_sha256_hex(std::string(64, 'a')));
    EXPECT_TRUE(ml::is_sha256_hex(std::string(64, 'F')));
    EXPECT_FALSE(ml::is_sha256_hex(std::string(63, 'a')));
    EXPECT_FALSE(ml::is_sha256_hex(std::string(64, 'g')));
}

// -------------------------------------------------------------------- HTTP

TEST(Http, ParsesUrls) {
    const HttpUrl plain = parse_http_url("http://example.org/a/b?x=1");
    EXPECT_EQ(plain.scheme, "http");
    EXPECT_EQ(plain.host, "example.org");
    EXPECT_EQ(plain.port, 80);
    EXPECT_EQ(plain.path, "/a/b?x=1");
    const HttpUrl with_port = parse_http_url("http://127.0.0.1:8080");
    EXPECT_EQ(with_port.port, 8080);
    EXPECT_EQ(with_port.path, "/");
    EXPECT_EQ(parse_http_url("https://example.org/x").port, 443);
    EXPECT_EQ(parse_http_url("file:///tmp/x.bin").path, "/tmp/x.bin");
    EXPECT_THROW((void)parse_http_url("ftp://example.org/x"), ValueError);
    EXPECT_THROW((void)parse_http_url("no-scheme"), ValueError);
    EXPECT_THROW((void)parse_http_url("http://host:99999/x"), ValueError);
}

TEST(Http, HttpsIsRefusedWithAClearError) {
    try {
        (void)http_get("https://example.invalid/model.onnx", HttpGetOptions{});
        FAIL() << "https must be refused";
    } catch (const Error& error) {
        EXPECT_NE(std::string(error.what()).find("https is not supported"), std::string::npos);
    }
}

TEST(Http, FileUrlHonoursRange) {
    TempDir dir;
    const std::string bytes = pattern_bytes(1000);
    write_file(dir.child("data.bin"), bytes);
    const std::string url = "file://" + (dir.child("data.bin")[0] == '/' ? "" : std::string("/")) +
                            dir.child("data.bin");

    std::string got;
    HttpGetOptions options;
    options.range_start = 400;
    options.on_data = [&](const char* data, std::size_t size) {
        got.append(data, size);
        return true;
    };
    const HttpResponseInfo info = http_get(url, options);
    EXPECT_EQ(info.status, 206);
    EXPECT_TRUE(info.partial);
    EXPECT_EQ(info.body_start, 400U);
    EXPECT_EQ(info.total_size, 1000U);
    EXPECT_EQ(got, bytes.substr(400));

    options.range_start = 5000;
    EXPECT_EQ(http_get(url, options).status, 416);
}

// ------------------------------------------------- a loopback HTTP server

class TestServer {
public:
    struct Options {
        std::string body;
        /// Cut the first response off after this many body bytes (the headers
        /// still announce the full length), simulating a dropped connection.
        std::size_t cut_first_after = std::numeric_limits<std::size_t>::max();
        bool ignore_range = false;
    };

    explicit TestServer(Options options) : options_(std::move(options)) {
        std::string error;
        listener_ = platform::TcpListener::listen_loopback(error);
        if (listener_.valid()) {
            thread_ = std::thread([this] { serve(); });
        }
    }
    ~TestServer() {
        stop_ = true;
        if (thread_.joinable()) {
            thread_.join();
        }
    }
    TestServer(const TestServer&) = delete;
    TestServer& operator=(const TestServer&) = delete;

    bool ok() const { return listener_.valid(); }
    std::string url(const std::string& file) const {
        return "http://127.0.0.1:" + std::to_string(listener_.port()) + "/" + file;
    }
    std::string base() const { return "http://127.0.0.1:" + std::to_string(listener_.port()); }
    std::vector<std::uint64_t> range_starts() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return ranges_;
    }

private:
    void serve() {
        while (!stop_) {
            platform::TcpSocket client = listener_.accept(50);
            if (client.valid()) {
                handle(client);
            }
        }
    }

    void handle(platform::TcpSocket& client) {
        std::string request;
        char buffer[2048];
        while (request.find("\r\n\r\n") == std::string::npos && request.size() < 16384) {
            const long long got = client.receive(buffer, sizeof(buffer), 2000);
            if (got <= 0) {
                return;
            }
            request.append(buffer, static_cast<std::size_t>(got));
        }
        std::uint64_t start = 0;
        const std::size_t range_at = request.find("Range: bytes=");
        if (range_at != std::string::npos) {
            start = std::stoull(request.substr(range_at + 13));
        }
        const bool first = requests_++ == 0;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            ranges_.push_back(start);
        }
        const std::string& body = options_.body;
        if (options_.ignore_range) {
            start = 0;
        }
        std::ostringstream head;
        if (start >= body.size() && start > 0) {
            head << "HTTP/1.0 416 Range Not Satisfiable\r\nContent-Range: bytes */" << body.size()
                 << "\r\nContent-Length: 0\r\n\r\n";
            const std::string text = head.str();
            client.send_all(text.data(), text.size());
            return;
        }
        if (start > 0) {
            head << "HTTP/1.0 206 Partial Content\r\nContent-Range: bytes " << start << "-"
                 << body.size() - 1 << "/" << body.size() << "\r\n";
        } else {
            head << "HTTP/1.0 200 OK\r\n";
        }
        head << "Content-Length: " << body.size() - start << "\r\n\r\n";
        const std::string text = head.str();
        client.send_all(text.data(), text.size());
        std::size_t to_send = body.size() - static_cast<std::size_t>(start);
        if (first) {
            to_send = std::min(to_send, options_.cut_first_after);
        }
        client.send_all(body.data() + start, to_send);
    }

    Options options_;
    platform::TcpListener listener_;
    std::thread thread_;
    std::atomic<bool> stop_{false};
    mutable std::mutex mutex_;
    std::vector<std::uint64_t> ranges_;
    int requests_ = 0;
};

TEST(Http, GetsABodyFromTheLoopbackServer) {
    TestServer::Options server_options;
    server_options.body = pattern_bytes(200000);
    TestServer server(server_options);
    ASSERT_TRUE(server.ok());
    std::string got;
    HttpGetOptions options;
    options.on_data = [&](const char* data, std::size_t size) {
        got.append(data, size);
        return true;
    };
    const HttpResponseInfo info = http_get(server.url("x.bin"), options);
    EXPECT_EQ(info.status, 200);
    EXPECT_FALSE(info.partial);
    EXPECT_EQ(got, server_options.body);
}

// ------------------------------------------------------------ model index

TEST(ModelManager, AcceptsPinnedIndex) {
    const std::vector<ml::ModelEntry>& index = ml::bundled_model_index();
    ASSERT_FALSE(index.empty());
    bool has_u2net = false;
    for (const ml::ModelEntry& entry : index) {
        EXPECT_FALSE(entry.name.empty());
        EXPECT_FALSE(entry.task.empty());
        EXPECT_FALSE(entry.arch.empty());
        EXPECT_FALSE(entry.file.empty());
        EXPECT_GT(entry.bytes, 0U);
        EXPECT_EQ(entry.sha256.size(), 64U) << entry.name;
        EXPECT_TRUE(ml::is_sha256_hex(entry.sha256)) << entry.name;
        EXPECT_FALSE(entry.url.empty());
        EXPECT_FALSE(entry.licence.empty());
        EXPECT_FALSE(entry.source_page.empty());
        has_u2net = has_u2net || entry.name == "u2net";
    }
    EXPECT_TRUE(has_u2net);
    TempDir dir;
    ml::ModelManagerOptions options;
    options.model_dir = dir.child("models");
    options.licence_dir = dir.child("licence");
    const ml::ModelManager manager(options);
    EXPECT_EQ(manager.list("background_masking").size(), 1U);
    EXPECT_EQ(manager.list().size(), index.size());
    EXPECT_TRUE(manager.list("no_such_task").empty());
}

std::string entry_json(const std::string& name, const std::string& file, const std::string& sha) {
    return "{\"name\":\"" + name + "\",\"task\":\"t\",\"arch\":\"a\",\"file\":\"" + file +
           "\",\"bytes\":10,\"sha256\":\"" + sha +
           "\",\"url\":\"https://example.invalid/m\",\"licence\":\"MIT\","
           "\"source_page\":\"https://example.invalid\",\"notes\":\"caf\\u00e9\"}";
}

TEST(ModelManager, ParsesAndRejectsIndexDocuments) {
    const std::string good_sha(64, 'a');
    const auto document = [](const std::string& models) {
        return "{\"schema\":1,\"models\":[" + models + "]}";
    };
    const std::vector<ml::ModelEntry> parsed =
        ml::parse_model_index(document(entry_json("m1", "m1.onnx", good_sha)));
    ASSERT_EQ(parsed.size(), 1U);
    EXPECT_EQ(parsed[0].notes, "caf\xC3\xA9");
    EXPECT_EQ(parsed[0].bytes, 10U);
    EXPECT_TRUE(parsed[0].pinned());

    EXPECT_THROW((void)ml::parse_model_index("not json"), ValueError);
    EXPECT_THROW((void)ml::parse_model_index("{\"schema\":2,\"models\":[]}"), ValueError);
    EXPECT_THROW((void)ml::parse_model_index("{\"schema\":1}"), ValueError);
    EXPECT_THROW((void)ml::parse_model_index(document(entry_json("m1", "m1.onnx", "abc"))), ValueError);
    EXPECT_THROW((void)ml::parse_model_index(document(entry_json("m1", "../escape.onnx", good_sha))),
                 ValueError);
    EXPECT_THROW((void)ml::parse_model_index(
                     document(entry_json("m1", "a.onnx", good_sha) + "," + entry_json("m1", "b.onnx", good_sha))),
                 ValueError);
    EXPECT_THROW((void)ml::parse_model_index(document("{\"name\":\"x\"}")), ValueError);
}

TEST(ModelManager, ParsesFiftyEntriesQuickly) {
    std::string models;
    for (int i = 0; i < 50; ++i) {
        models += (i == 0 ? "" : ",") + entry_json("model" + std::to_string(i),
                                                   "model" + std::to_string(i) + ".onnx",
                                                   std::string(64, 'b'));
    }
    const std::string text = "{\"schema\":1,\"models\":[" + models + "]}";
    const auto begin = std::chrono::steady_clock::now();
    const std::vector<ml::ModelEntry> parsed = ml::parse_model_index(text);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
    EXPECT_EQ(parsed.size(), 50U);
    if (test::perf_asserts_enabled()) {
        EXPECT_LE(ms, 10.0);
    }
}

// ----------------------------------------------------------- verify + gate

TEST(ModelManager, LicenceGate) {
    TempDir dir;
    const std::string content = pattern_bytes(4096);
    const ml::ModelEntry entry = make_entry(content, "file:///unused");
    ml::ModelManager manager(options_for(dir, entry));
    write_file(manager.model_path("tiny"), content);

    EXPECT_FALSE(manager.licence_accepted("tiny"));
    try {
        (void)manager.ensure("tiny");
        FAIL() << "ensure must refuse without a licence acceptance";
    } catch (const Error& error) {
        EXPECT_NE(std::string(error.what()).find("licence not accepted"), std::string::npos);
    }
    EXPECT_THROW(manager.download("tiny"), Error);

    manager.accept_licence("tiny");
    EXPECT_TRUE(manager.licence_accepted("tiny"));
    const std::string path = manager.ensure("tiny");
    EXPECT_TRUE(fs::path(platform::path_from_utf8(path)).is_absolute());
    EXPECT_EQ(read_file(path), content);

    // The acceptance is stored per name, as the digest it was given for.
    EXPECT_EQ(read_file(dir.child("licence") + "/tiny").substr(0, 64), entry.sha256);

    // A new digest for the same name asks again.
    ml::ModelEntry changed = entry;
    changed.sha256 = std::string(64, 'c');
    ml::ModelManager later(options_for(dir, changed));
    EXPECT_FALSE(later.licence_accepted("tiny"));

    manager.revoke_licence("tiny");
    EXPECT_FALSE(manager.licence_accepted("tiny"));
    EXPECT_THROW((void)manager.ensure("tiny"), Error);
}

TEST(ModelManager, UnknownModelAndUnpinnedEntry) {
    TempDir dir;
    ml::ModelEntry entry = make_entry(pattern_bytes(100), "file:///unused");
    entry.sha256 = std::string(64, '0');
    ml::ModelManager manager(options_for(dir, entry));
    EXPECT_THROW((void)manager.entry("nope"), ValueError);
    manager.accept_licence("tiny");
    try {
        (void)manager.ensure("tiny");
        FAIL() << "an unpinned entry must be refused";
    } catch (const Error& error) {
        EXPECT_NE(std::string(error.what()).find("no pinned digest"), std::string::npos);
    }
}

TEST(ModelManager, RejectsCorruptFile) {
    TempDir dir;
    const std::string content = pattern_bytes(50000);
    const ml::ModelEntry entry = make_entry(content, "file:///unused");
    ml::ModelManager manager(options_for(dir, entry));
    manager.accept_licence("tiny");
    const std::string path = manager.model_path("tiny");

    write_file(path, content);
    EXPECT_EQ(manager.status("tiny"), ml::ModelStatus::Ready);
    EXPECT_NO_THROW((void)manager.ensure("tiny"));

    // One byte short: refused, and the file is deleted.
    write_file(path, content.substr(0, content.size() - 1));
    EXPECT_EQ(manager.status("tiny"), ml::ModelStatus::Corrupt);
    try {
        (void)manager.ensure("tiny");
        FAIL() << "a truncated model must be refused";
    } catch (const Error& error) {
        const std::string message = error.what();
        EXPECT_NE(message.find("File integrity is broken"), std::string::npos) << message;
        EXPECT_NE(message.find(entry.sha256), std::string::npos) << "expected digest missing";
    }
    EXPECT_FALSE(exists(path));
    EXPECT_EQ(manager.status("tiny"), ml::ModelStatus::NotDownloaded);

    // Same size, one flipped bit.
    std::string flipped = content;
    flipped[1234] = static_cast<char>(flipped[1234] ^ 1);
    write_file(path, flipped);
    EXPECT_THROW((void)manager.ensure("tiny"), Error);
    EXPECT_FALSE(exists(path));
}

TEST(ModelManager, AcceptsAHandPlacedFileInTheStoreRoot) {
    TempDir dir;
    const std::string content = pattern_bytes(2048);
    const ml::ModelEntry entry = make_entry(content, "file:///unused");
    ml::ModelManager manager(options_for(dir, entry));
    manager.accept_licence("tiny");
    write_file(dir.child("models") + "/tiny.onnx", content);
    EXPECT_EQ(manager.status("tiny"), ml::ModelStatus::Ready);
    EXPECT_EQ(read_file(manager.ensure("tiny")), content);
    EXPECT_TRUE(manager.remove("tiny"));
    EXPECT_EQ(manager.status("tiny"), ml::ModelStatus::NotDownloaded);
}

// ---------------------------------------------------------------- download

TEST(ModelManager, DownloadsFromAFileUrl) {
    TempDir dir;
    const std::string content = pattern_bytes(700000);
    write_file(dir.child("mirror") + "/tiny.onnx", content);
    const ml::ModelEntry entry = make_entry(content, "file:///not/used.onnx");
    ml::ModelManagerOptions options = options_for(dir, entry);
    const std::string mirror = dir.child("mirror");
    options.url_base = "file://" + std::string(mirror[0] == '/' ? "" : "/") + mirror;
    ml::ModelManager manager(options);
    manager.accept_licence("tiny");

    double last = 0.0;
    bool saw_verify = false;
    Progress progress;
    progress.report = [&](const std::string& stage, double fraction) {
        last = fraction;
        saw_verify = saw_verify || stage == "verify";
    };
    const std::string path = manager.ensure("tiny", progress);
    EXPECT_EQ(read_file(path), content);
    EXPECT_TRUE(saw_verify);
    EXPECT_DOUBLE_EQ(last, 1.0);
    EXPECT_FALSE(exists(path + ".part"));
    EXPECT_EQ(manager.status("tiny"), ml::ModelStatus::Ready);

    // A second ensure reuses the verified file without fetching.
    write_file(dir.child("mirror") + "/tiny.onnx", "changed upstream");
    EXPECT_EQ(manager.ensure("tiny"), path);
}

TEST(ModelManager, DownloadWithRange) {
    TempDir dir;
    TestServer::Options server_options;
    server_options.body = pattern_bytes(1000000);  // 1 MB
    server_options.cut_first_after = 500000;       // drop after 500 KB
    TestServer server(server_options);
    ASSERT_TRUE(server.ok());

    const ml::ModelEntry entry = make_entry(server_options.body, server.url("tiny.onnx"));
    ml::ModelManager manager(options_for(dir, entry));
    manager.accept_licence("tiny");
    const std::string target = manager.model_path("tiny");

    const auto begin = std::chrono::steady_clock::now();
    // First attempt: the connection drops after 500 KB; the partial file is kept.
    EXPECT_THROW(manager.download("tiny"), Error);
    EXPECT_FALSE(exists(target));
    ASSERT_TRUE(exists(target + ".part"));
    EXPECT_EQ(fs::file_size(platform::path_from_utf8(target + ".part")), 500000U);
    EXPECT_NE(manager.status("tiny"), ml::ModelStatus::Ready);

    // Second attempt resumes with a Range request and the digest checks out.
    const std::string path = manager.ensure("tiny");
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    EXPECT_EQ(read_file(path), server_options.body);
    EXPECT_FALSE(exists(target + ".part"));
    const std::vector<std::uint64_t> ranges = server.range_starts();
    ASSERT_EQ(ranges.size(), 2U);
    EXPECT_EQ(ranges[0], 0U);
    EXPECT_EQ(ranges[1], 500000U);
    if (test::perf_asserts_enabled()) {
        EXPECT_LE(seconds, 5.0);
    }
}

TEST(ModelManager, RestartsWhenTheServerIgnoresRange) {
    TempDir dir;
    TestServer::Options server_options;
    server_options.body = pattern_bytes(300000);
    server_options.ignore_range = true;
    TestServer server(server_options);
    ASSERT_TRUE(server.ok());

    const ml::ModelEntry entry = make_entry(server_options.body, server.url("tiny.onnx"));
    ml::ModelManager manager(options_for(dir, entry));
    manager.accept_licence("tiny");
    // A leftover partial file from an earlier run.
    write_file(manager.model_path("tiny") + ".part", server_options.body.substr(0, 1000));

    EXPECT_EQ(read_file(manager.ensure("tiny")), server_options.body);
}

TEST(ModelManager, CorruptDownloadIsRejectedAndDiscarded) {
    TempDir dir;
    const std::string good = pattern_bytes(200000);
    TestServer::Options server_options;
    server_options.body = good;
    server_options.body[777] = static_cast<char>(server_options.body[777] ^ 0x40);  // same size
    TestServer server(server_options);
    ASSERT_TRUE(server.ok());

    const ml::ModelEntry entry = make_entry(good, server.url("tiny.onnx"));
    ml::ModelManager manager(options_for(dir, entry));
    manager.accept_licence("tiny");
    try {
        (void)manager.ensure("tiny");
        FAIL() << "a download that fails the digest must be rejected";
    } catch (const Error& error) {
        EXPECT_NE(std::string(error.what()).find("File integrity is broken"), std::string::npos);
    }
    EXPECT_FALSE(exists(manager.model_path("tiny")));
    EXPECT_FALSE(exists(manager.model_path("tiny") + ".part"));
}

TEST(ModelManager, DownloadViaHttpsExplainsTheManualRoute) {
    TempDir dir;
    const std::string content = pattern_bytes(100);
    const ml::ModelEntry entry = make_entry(content, "https://example.invalid/tiny.onnx");
    ml::ModelManager manager(options_for(dir, entry));
    manager.accept_licence("tiny");
    try {
        (void)manager.ensure("tiny");
        FAIL() << "https downloads are unavailable";
    } catch (const Error& error) {
        const std::string message = error.what();
        EXPECT_NE(message.find("https is not supported"), std::string::npos) << message;
        EXPECT_NE(message.find("manually"), std::string::npos) << message;
    }
}

TEST(ModelManager, CancellationKeepsThePartialFile) {
    TempDir dir;
    const std::string content = pattern_bytes(900000);
    write_file(dir.child("mirror") + "/tiny.onnx", content);
    const ml::ModelEntry entry = make_entry(content, "file:///unused");
    ml::ModelManagerOptions options = options_for(dir, entry);
    const std::string mirror = dir.child("mirror");
    options.url_base = "file://" + std::string(mirror[0] == '/' ? "" : "/") + mirror;
    ml::ModelManager manager(options);
    manager.accept_licence("tiny");

    Progress progress;
    progress.cancelled = [] { return true; };
    EXPECT_THROW(manager.download("tiny", progress), CancelledError);
    EXPECT_FALSE(exists(manager.model_path("tiny")));
    EXPECT_TRUE(exists(manager.model_path("tiny") + ".part"));
    // The next run resumes and finishes.
    EXPECT_EQ(read_file(manager.ensure("tiny")), content);
}

TEST(ModelManager, HashesLargeFilesQuickly) {
    TempDir dir;
    const std::string bytes = pattern_bytes(32U << 20U);
    write_file(dir.child("big.bin"), bytes);
    const auto begin = std::chrono::steady_clock::now();
    const std::string digest = ml::sha256_file_hex(dir.child("big.bin"));
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    EXPECT_EQ(digest, ml::sha256_hex(bytes));
    // 176 MB hashes in about 0.3 s on the reference machine (32 MiB in ~0.06 s);
    // the gate leaves room for shared runners and instrumented builds.
    if (test::perf_asserts_enabled()) {
        EXPECT_LE(seconds, 5.0);
    }
}

// -------------------------------------------------------------------- task

TEST(DownloadModelsTask, DefaultsDoNothingAndUnknownNamesAreRejected) {
    TaskRegistry& registry = builtin_registry();
    const TaskEntry& entry = registry.require("DownloadModels");
    EXPECT_EQ(entry.task->name(), "DownloadModels");

    Document document;
    Chunk& chunk = document.workspace().add_chunk("Chunk 1");
    document.set_active_chunk_id(chunk.id());

    Params defaults = make_params(entry);
    EXPECT_NO_THROW(run_task(registry, document, "DownloadModels", defaults, Progress{}));

    TempDir dir;
    Params unknown = make_params(entry);
    unknown.set("models", ParamValue{std::vector<std::string>{"nope"}});
    unknown.set("model_dir", ParamValue{dir.child("store")});
    EXPECT_THROW(run_task(registry, document, "DownloadModels", unknown, Progress{}), ValueError);
}

TEST(DownloadModelsTask, RefusesWithoutLicenceAndWithoutAPinnedDigest) {
    TaskRegistry& registry = builtin_registry();
    const TaskEntry& entry = registry.require("DownloadModels");
    TempDir dir;
    Document document;
    Chunk& chunk = document.workspace().add_chunk("Chunk 1");
    document.set_active_chunk_id(chunk.id());

    Params params = make_params(entry);
    params.set("models", ParamValue{std::vector<std::string>{"u2net"}});
    params.set("model_dir", ParamValue{dir.child("store")});
    try {
        run_task(registry, document, "DownloadModels", params, Progress{});
        FAIL() << "the licence gate must close the task";
    } catch (const Error& error) {
        EXPECT_NE(std::string(error.what()).find("licence not accepted"), std::string::npos);
    }

    // With the licence accepted the bundled entry is still unpinned (the mirror
    // release is not published), which the manager reports instead of fetching.
    params.set("accept_licence", ParamValue{true});
    try {
        run_task(registry, document, "DownloadModels", params, Progress{});
        FAIL() << "an unpinned index entry must not be fetched";
    } catch (const Error& error) {
        EXPECT_NE(std::string(error.what()).find("no pinned digest"), std::string::npos);
    }
}

}  // namespace
}  // namespace alphashape
