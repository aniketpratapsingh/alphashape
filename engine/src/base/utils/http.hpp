#pragma once

// Minimal HTTP GET with Range support (WP-15.7).
//
// What the model manager needs and no more: plain http:// over a TCP socket,
// file:// for local mirrors and tests, a Range request so an interrupted
// download resumes, redirects, and a per-read timeout. https:// goes through
// libcurl (TLS peer verification on, redirects followed) when the build found it;
// without it an https:// URL fails with "this build has no HTTPS support" and the
// caller tells the user to fetch the file manually. The hand-written http path
// refuses Transfer-Encoding: chunked; the request is sent as HTTP/1.0, which a
// conforming server answers with a plain body.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>

namespace alphashape {

struct HttpUrl {
    std::string scheme;  ///< "http", "https" or "file"
    std::string host;
    int port = 0;
    std::string path;  ///< request target (path and query), starting with '/'
};

/// Splits a URL. Throws ValueError for a scheme other than http, https, file.
HttpUrl parse_http_url(const std::string& url);

struct HttpResponseInfo {
    static constexpr std::uint64_t kUnknown = ~std::uint64_t{0};

    int status = 0;
    /// True when the server honoured the Range request: the body starts at
    /// `body_start` rather than at byte 0 of the resource.
    bool partial = false;
    std::uint64_t body_start = 0;
    /// Bytes in this response's body, kUnknown when not announced.
    std::uint64_t content_length = kUnknown;
    /// Size of the whole resource when the server said so, else kUnknown.
    std::uint64_t total_size = kUnknown;
    /// True when on_data asked to stop before the body ended.
    bool aborted = false;
};

struct HttpGetOptions {
    /// Ask for the body from this byte on (0 = the whole resource).
    std::uint64_t range_start = 0;
    /// Per connect and per read; <= 0 means 30 s.
    int timeout_ms = 30000;
    int max_redirects = 5;
    /// Called once, after the headers and before the first body byte.
    std::function<void(const HttpResponseInfo&)> on_headers;
    /// Called for every body block; return false to stop the transfer.
    std::function<bool(const char* data, std::size_t size)> on_data;
};

/// GET `url`. A 416 answer (the range starts at or past the end) is returned as
/// status 416 with no body; every other status outside 200/206 and redirects
/// throws Error, as do network failures, timeouts and truncated bodies.
HttpResponseInfo http_get(const std::string& url, const HttpGetOptions& options);

}  // namespace alphashape
