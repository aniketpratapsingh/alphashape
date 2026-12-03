#include "base/utils/http.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <vector>

#include "base/platform/env.hpp"
#include "base/platform/tcp.hpp"
#include "base/utils/error.hpp"

namespace alphashape {
namespace {

std::string lower(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return text;
}

std::string trim(const std::string& text) {
    std::size_t begin = 0;
    std::size_t end = text.size();
    while (begin < end && (text[begin] == ' ' || text[begin] == '\t')) {
        ++begin;
    }
    while (end > begin && (text[end - 1] == ' ' || text[end - 1] == '\t' || text[end - 1] == '\r')) {
        --end;
    }
    return text.substr(begin, end - begin);
}

bool parse_u64(const std::string& text, std::uint64_t& value) {
    if (text.empty() || text.size() > 19) {
        return false;
    }
    std::uint64_t result = 0;
    for (const char c : text) {
        if (c < '0' || c > '9') {
            return false;
        }
        result = result * 10U + static_cast<std::uint64_t>(c - '0');
    }
    value = result;
    return true;
}

/// A file:// URL as a filesystem path ("file:///C:/x" drops the slash before a drive).
std::string file_url_path(const HttpUrl& url) {
    std::string path = url.path;
    if (path.size() >= 3 && path[0] == '/' && std::isalpha(static_cast<unsigned char>(path[1])) != 0 &&
        path[2] == ':') {
        path.erase(0, 1);
    }
    return path;
}

HttpResponseInfo get_file(const HttpUrl& url, const HttpGetOptions& options) {
    const std::string path = file_url_path(url);
    std::ifstream in(platform::path_from_utf8(path), std::ios::binary | std::ios::ate);
    if (!in) {
        throw Error("http: cannot open " + path);
    }
    const std::streamoff size_signed = in.tellg();
    const std::uint64_t size = size_signed < 0 ? 0U : static_cast<std::uint64_t>(size_signed);
    HttpResponseInfo info;
    info.total_size = size;
    if (options.range_start > size) {
        info.status = 416;
        return info;
    }
    info.status = options.range_start > 0 ? 206 : 200;
    info.partial = options.range_start > 0;
    info.body_start = options.range_start;
    info.content_length = size - options.range_start;
    in.seekg(static_cast<std::streamoff>(options.range_start));
    if (options.on_headers) {
        options.on_headers(info);
    }
    std::vector<char> buffer(1U << 18U);
    while (in) {
        in.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
        const std::streamsize got = in.gcount();
        if (got > 0 && options.on_data &&
            !options.on_data(buffer.data(), static_cast<std::size_t>(got))) {
            info.aborted = true;
            return info;
        }
    }
    return info;
}

std::string resolve_location(const HttpUrl& base, const std::string& location) {
    if (location.find("://") != std::string::npos) {
        return location;
    }
    std::string origin = base.scheme + "://" + base.host;
    const bool default_port = (base.scheme == "http" && base.port == 80) ||
                              (base.scheme == "https" && base.port == 443);
    if (!default_port) {
        origin += ":" + std::to_string(base.port);
    }
    if (!location.empty() && location[0] == '/') {
        return origin + location;
    }
    const std::size_t slash = base.path.rfind('/');
    return origin + base.path.substr(0, slash == std::string::npos ? 0 : slash + 1) + location;
}

HttpResponseInfo get_http(const std::string& url_text, const HttpUrl& url,
                          const HttpGetOptions& options, int redirects_left) {
    const int timeout = options.timeout_ms > 0 ? options.timeout_ms : 30000;
    std::string error;
    platform::TcpSocket socket = platform::TcpSocket::connect(url.host, url.port, timeout, error);
    if (!socket.valid()) {
        throw Error("http: " + error);
    }
    std::string request = "GET " + url.path + " HTTP/1.0\r\nHost: " + url.host;
    if (url.port != 80) {
        request += ":" + std::to_string(url.port);
    }
    request += "\r\nUser-Agent: alphashape\r\nAccept: */*\r\nConnection: close\r\n";
    if (options.range_start > 0) {
        request += "Range: bytes=" + std::to_string(options.range_start) + "-\r\n";
    }
    request += "\r\n";
    if (!socket.send_all(request.data(), request.size())) {
        throw Error("http: sending the request to " + url.host + " failed");
    }

    // Read the header block (up to the blank line); anything after it is body.
    std::string head;
    std::string body_prefix;
    std::vector<char> buffer(1U << 16U);
    for (;;) {
        const long long got = socket.receive(buffer.data(), buffer.size(), timeout);
        if (got == platform::TcpSocket::kTimeout) {
            throw Error("http: timed out waiting for " + url_text);
        }
        if (got <= 0) {
            throw Error("http: connection closed before the response headers from " + url_text);
        }
        head.append(buffer.data(), static_cast<std::size_t>(got));
        const std::size_t end = head.find("\r\n\r\n");
        if (end != std::string::npos) {
            body_prefix = head.substr(end + 4);
            head.resize(end);
            break;
        }
        if (head.size() > (1U << 16U)) {
            throw Error("http: response headers from " + url_text + " are too large");
        }
    }

    // Status line, then "Name: value" lines.
    const std::size_t line_end = head.find("\r\n");
    const std::string status_line = head.substr(0, line_end);
    const std::size_t first_space = status_line.find(' ');
    int status = 0;
    if (status_line.compare(0, 5, "HTTP/") != 0 || first_space == std::string::npos) {
        throw Error("http: malformed response from " + url_text);
    }
    status = std::atoi(status_line.c_str() + first_space + 1);

    HttpResponseInfo info;
    info.status = status;
    std::string location;
    bool chunked = false;
    std::uint64_t range_first = 0;
    std::uint64_t range_total = HttpResponseInfo::kUnknown;
    bool have_range = false;
    std::size_t pos = (line_end == std::string::npos) ? head.size() : line_end + 2;
    while (pos < head.size()) {
        std::size_t next = head.find("\r\n", pos);
        if (next == std::string::npos) {
            next = head.size();
        }
        const std::string line = head.substr(pos, next - pos);
        pos = next + 2;
        const std::size_t colon = line.find(':');
        if (colon == std::string::npos) {
            continue;
        }
        const std::string name = lower(trim(line.substr(0, colon)));
        const std::string value = trim(line.substr(colon + 1));
        if (name == "content-length") {
            std::uint64_t length = 0;
            if (parse_u64(value, length)) {
                info.content_length = length;
            }
        } else if (name == "location") {
            location = value;
        } else if (name == "transfer-encoding" && lower(value).find("chunked") != std::string::npos) {
            chunked = true;
        } else if (name == "content-range") {
            // "bytes <first>-<last>/<total>" (total may be '*').
            const std::size_t space = value.find(' ');
            const std::size_t dash = value.find('-');
            const std::size_t slash = value.find('/');
            if (space != std::string::npos && dash != std::string::npos && slash != std::string::npos &&
                parse_u64(value.substr(space + 1, dash - space - 1), range_first)) {
                have_range = true;
                std::uint64_t total = 0;
                if (parse_u64(value.substr(slash + 1), total)) {
                    range_total = total;
                }
            }
        }
    }

    if (status == 301 || status == 302 || status == 303 || status == 307 || status == 308) {
        if (location.empty()) {
            throw Error("http: redirect without a Location from " + url_text);
        }
        if (redirects_left <= 0) {
            throw Error("http: too many redirects from " + url_text);
        }
        return http_get(resolve_location(url, location), [&] {
            HttpGetOptions next = options;
            next.max_redirects = redirects_left - 1;
            return next;
        }());
    }
    if (status == 416) {
        info.total_size = range_total;
        return info;
    }
    if (status != 200 && status != 206) {
        throw Error("http: server answered " + std::to_string(status) + " for " + url_text);
    }
    if (chunked) {
        throw Error("http: chunked transfer encoding is not supported (" + url_text + ")");
    }
    if (status == 206 && have_range) {
        info.partial = true;
        info.body_start = range_first;
        info.total_size = range_total;
    } else if (status == 206) {
        throw Error("http: partial response without Content-Range from " + url_text);
    } else {
        info.total_size = info.content_length;
    }
    if (options.on_headers) {
        options.on_headers(info);
    }

    std::uint64_t received = 0;
    const auto deliver = [&](const char* data, std::size_t size) {
        if (size == 0) {
            return true;
        }
        received += static_cast<std::uint64_t>(size);
        return !options.on_data || options.on_data(data, size);
    };
    if (!deliver(body_prefix.data(), body_prefix.size())) {
        info.aborted = true;
        return info;
    }
    while (info.content_length == HttpResponseInfo::kUnknown || received < info.content_length) {
        const long long got = socket.receive(buffer.data(), buffer.size(), timeout);
        if (got == platform::TcpSocket::kTimeout) {
            throw Error("http: timed out after " + std::to_string(received) + " bytes of " + url_text);
        }
        if (got == platform::TcpSocket::kEof) {
            break;
        }
        if (got < 0) {
            throw Error("http: read error after " + std::to_string(received) + " bytes of " + url_text);
        }
        if (!deliver(buffer.data(), static_cast<std::size_t>(got))) {
            info.aborted = true;
            return info;
        }
    }
    if (info.content_length != HttpResponseInfo::kUnknown && received < info.content_length) {
        throw Error("http: connection closed after " + std::to_string(received) + " of " +
                    std::to_string(info.content_length) + " bytes from " + url_text);
    }
    return info;
}

}  // namespace

HttpUrl parse_http_url(const std::string& url) {
    HttpUrl out;
    const std::size_t scheme_end = url.find("://");
    if (scheme_end == std::string::npos) {
        throw ValueError("http: not a URL: " + url);
    }
    out.scheme = lower(url.substr(0, scheme_end));
    if (out.scheme != "http" && out.scheme != "https" && out.scheme != "file") {
        throw ValueError("http: unsupported URL scheme '" + out.scheme + "' in " + url);
    }
    const std::string rest = url.substr(scheme_end + 3);
    if (out.scheme == "file") {
        // file:///abs/path (empty authority) or file://localhost/abs/path.
        const std::size_t slash = rest.find('/');
        out.path = slash == std::string::npos ? "/" : rest.substr(slash);
        return out;
    }
    const std::size_t slash = rest.find('/');
    const std::string authority = rest.substr(0, slash);
    out.path = slash == std::string::npos ? "/" : rest.substr(slash);
    std::string host = authority;
    out.port = out.scheme == "https" ? 443 : 80;
    const std::size_t colon = authority.rfind(':');
    if (colon != std::string::npos && authority.find(']') == std::string::npos) {
        host = authority.substr(0, colon);
        std::uint64_t port = 0;
        if (!parse_u64(authority.substr(colon + 1), port) || port == 0 || port > 65535U) {
            throw ValueError("http: bad port in " + url);
        }
        out.port = static_cast<int>(port);
    }
    if (host.empty()) {
        throw ValueError("http: no host in " + url);
    }
    out.host = host;
    return out;
}

HttpResponseInfo http_get(const std::string& url, const HttpGetOptions& options) {
    const HttpUrl parsed = parse_http_url(url);
    if (parsed.scheme == "file") {
        return get_file(parsed, options);
    }
    if (parsed.scheme == "https") {
        throw Error("http: https is not supported by this build (no TLS client): " + url);
    }
    return get_http(url, parsed, options, options.max_redirects);
}

}  // namespace alphashape
