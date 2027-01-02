#include "common/sample/sample_project.hpp"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <memory>
#include <optional>
#include <system_error>
#include <utility>

#include "base/io/zip.hpp"
#include "base/platform/env.hpp"
#include "base/utils/error.hpp"
#include "base/utils/http.hpp"
#include "common/update/checksum.hpp"

namespace alphashape::sample {
namespace {

namespace fs = std::filesystem;

constexpr std::size_t kMaxSumsBytes = 1024 * 1024;

std::string lower(std::string_view text) {
    std::string result(text);
    for (char& c : result) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return result;
}

/// The one sentence every network failure ends with, so the user always knows what to try.
std::string manual_hint() {
    return std::string("Check your internet connection and try again, or download ") +
           kAssetName + " from " + kReleasesPageUrl + " and unzip it yourself.";
}

/// The release (or the asset in it) does not exist: the only failure that sends the fetch on to
/// the next candidate.
class NotFoundError : public Error {
public:
    using Error::Error;
};

bool looks_not_found(const std::string& message) {
    // http_get words a 404 "server answered 404"; a file:// stand-in that is missing says
    // "cannot open".
    return message.find("server answered 404") != std::string::npos ||
           message.find("http: cannot open") != std::string::npos;
}

std::string get_text(const std::string& url, int timeout_ms) {
    std::string body;
    HttpGetOptions options;
    options.timeout_ms = timeout_ms;
    bool too_large = false;
    options.on_data = [&](const char* data, std::size_t size) {
        if (body.size() + size > kMaxSumsBytes) {
            too_large = true;
            return false;
        }
        body.append(data, size);
        return true;
    };
    try {
        http_get(url, options);
    } catch (const Error& error) {
        if (looks_not_found(error.what())) {
            throw NotFoundError(error.what());
        }
        throw;
    }
    if (too_large) {
        throw Error("the checksum list is larger than expected; refusing to use it");
    }
    return body;
}

std::string checksum_for_asset(const std::string& base_url, int timeout_ms) {
    const std::string text = get_text(base_url + "SHA256SUMS", timeout_ms);
    const auto entries = update::parse_sha256sums(text);
    const update::ChecksumEntry* entry = update::find_checksum(entries, kAssetName);
    if (entry == nullptr) {
        throw NotFoundError(std::string("this release does not list ") + kAssetName +
                            " in its SHA256SUMS, so the sample cannot be verified; refusing to "
                            "use it");
    }
    return entry->sha256;
}

void download(const std::string& url, const fs::path& dest, const FetchOptions& options) {
    std::ofstream out(dest, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw Error("cannot write " + platform::path_to_utf8(dest));
    }
    std::uint64_t received = 0;
    std::uint64_t total = 0;
    bool too_large = false;
    bool cancelled = false;
    HttpGetOptions http;
    http.timeout_ms = options.timeout_ms;
    http.on_headers = [&](const HttpResponseInfo& info) {
        if (info.content_length != HttpResponseInfo::kUnknown) {
            total = info.content_length;
        }
    };
    http.on_data = [&](const char* data, std::size_t size) {
        if (options.cancelled && options.cancelled()) {
            cancelled = true;
            return false;
        }
        received += size;
        if (received > kMaxDownloadBytes) {
            too_large = true;
            return false;
        }
        out.write(data, static_cast<std::streamsize>(size));
        if (!out) {
            return false;
        }
        if (options.progress) {
            options.progress(received, total);
        }
        return true;
    };
    try {
        http_get(url, http);
    } catch (const Error& error) {
        if (looks_not_found(error.what())) {
            throw NotFoundError(error.what());
        }
        throw;
    }
    out.close();
    if (cancelled) {
        throw CancelledError("the sample download was cancelled");
    }
    if (too_large) {
        throw Error("the sample download is larger than expected; refusing to use it");
    }
    if (!out) {
        throw Error("writing " + platform::path_to_utf8(dest) + " failed (disk full?)");
    }
    if (received == 0) {
        throw Error("the sample download was empty");
    }
}

}  // namespace

bool is_safe_entry_name(std::string_view name) {
    if (name.empty() || name.size() > 512 || name.front() == '/') {
        return false;
    }
    std::size_t start = 0;
    while (start <= name.size()) {
        const std::size_t slash = name.find('/', start);
        const std::string_view part =
            name.substr(start, slash == std::string_view::npos ? std::string_view::npos
                                                               : slash - start);
        // A trailing slash (a directory entry) leaves one empty final component; an empty
        // component anywhere else ("a//b") is refused.
        if (part.empty()) {
            if (slash == std::string_view::npos && start > 0) {
                break;
            }
            return false;
        }
        if (part == "." || part == "..") {
            return false;
        }
        start = slash == std::string_view::npos ? name.size() + 1 : slash + 1;
    }
    for (const char c : name) {
        const auto u = static_cast<unsigned char>(c);
        if (u < 0x20 || u == 0x7f || c == '\\' || c == ':') {
            return false;
        }
    }
    return true;
}

bool is_photo_name(std::string_view name) {
    const std::string text = lower(name);
    const auto ends = [&](std::string_view suffix) {
        return text.size() > suffix.size() &&
               text.compare(text.size() - suffix.size(), suffix.size(), suffix) == 0;
    };
    return ends(".jpg") || ends(".jpeg");
}

Extracted extract_sample_zip(const fs::path& zip_path, const fs::path& dest_dir) {
    std::unique_ptr<ZipFileReader> reader;
    try {
        reader = std::make_unique<ZipFileReader>(platform::path_to_utf8(zip_path));
    } catch (const Error& error) {
        throw Error(std::string("the sample archive is not a valid zip file: ") + error.what());
    }
    const std::vector<std::string>& names = reader->names();
    if (names.size() > kMaxEntries) {
        throw Error("the sample archive has too many entries; refusing to unpack it");
    }
    const std::string prefix = std::string(kFolderName) + "/";

    // Check everything before writing anything: one bad name rejects the whole archive.
    std::uint64_t total = 0;
    std::vector<std::string> files;
    for (const std::string& name : names) {
        if (!is_safe_entry_name(name)) {
            throw Error("the sample archive contains an unsafe path ('" + name +
                        "'); refusing to unpack it");
        }
        if (name.compare(0, prefix.size(), prefix) != 0) {
            throw Error("the sample archive contains '" + name + "' outside " + kFolderName +
                        "/; refusing to unpack it");
        }
        if (name.back() == '/') {
            continue;
        }
        total += reader->entry_size(name);
        if (total > kMaxTotalBytes) {
            throw Error("the sample archive unpacks to more than expected; refusing to unpack it");
        }
        files.push_back(name);
    }

    Extracted result;
    result.root = dest_dir / kFolderName;
    std::error_code ec;
    for (const std::string& name : files) {
        const fs::path target = dest_dir / platform::path_from_utf8(name);
        fs::create_directories(target.parent_path(), ec);
        if (ec) {
            throw Error("cannot create " + platform::path_to_utf8(target.parent_path()) + ": " +
                        ec.message());
        }
        reader->extract_to_file(name, platform::path_to_utf8(target));
        if (is_photo_name(name)) {
            result.photos.push_back(target);
        }
    }
    if (result.photos.empty()) {
        throw Error("the sample archive contains no photographs");
    }
    std::sort(result.photos.begin(), result.photos.end());
    return result;
}

namespace {

/// One release: SHA256SUMS, the zip, the checksum comparison, the extraction. Throws
/// NotFoundError when the release lacks the files, Error for everything else.
Extracted fetch_from(std::string base, const fs::path& dest_dir, const FetchOptions& options) {
    if (base.empty() || base.back() != '/') {
        base.push_back('/');
    }
    const fs::path partial = dest_dir / (std::string(kAssetName) + ".part");
    const auto remove_partial = [&]() {
        std::error_code ignored;
        fs::remove(partial, ignored);
    };
    try {
        std::string expected = checksum_for_asset(base, options.timeout_ms);
        download(base + kAssetName, partial, options);
        std::optional<std::string> actual = update::sha256_hex_file(partial);
        if (actual && !update::checksum_matches(expected, *actual)) {
            // A release published between the two requests would serve a new zip with an old
            // checksum list. Ask once more before calling the download corrupt.
            expected = checksum_for_asset(base, options.timeout_ms);
        }
        if (!actual || !update::checksum_matches(expected, *actual)) {
            throw Error(std::string("the downloaded sample does not match the checksum in "
                                    "SHA256SUMS (expected ") +
                        expected + ", got " + actual.value_or("nothing") +
                        "); it was discarded");
        }
        Extracted extracted = extract_sample_zip(partial, dest_dir);
        remove_partial();
        return extracted;
    } catch (...) {
        remove_partial();
        throw;
    }
}

}  // namespace

std::string own_release_base_url(std::string_view version) {
    if (version.empty() || version.size() > 64) {
        return {};
    }
    for (const char c : version) {
        const bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') ||
                        (c >= 'A' && c <= 'Z') || c == '.' || c == '-' || c == '+';
        if (!ok) {
            return {};
        }
    }
    return std::string(kReleasesDownloadBase) + "v" + std::string(version) + "/";
}

Extracted fetch_sample(const fs::path& dest_dir, const FetchOptions& options) {
    std::error_code ec;
    fs::create_directories(dest_dir, ec);
    if (ec) {
        throw Error("cannot create " + platform::path_to_utf8(dest_dir) + ": " + ec.message());
    }
    std::vector<std::string> candidates;
    if (!options.own_base_url.empty()) {
        candidates.push_back(options.own_base_url);
    }
    candidates.push_back(options.base_url);

    std::string last_missing;
    for (const std::string& base : candidates) {
        try {
            return fetch_from(base, dest_dir, options);
        } catch (const NotFoundError& error) {
            last_missing = error.what();  // try the next release
        } catch (const CancelledError&) {
            throw;
        } catch (const Error& error) {
            const std::string message = error.what();
            // Network and HTTP failures all start with "http:"; the integrity and archive errors
            // already say what to do.
            if (message.rfind("http:", 0) == 0) {
                throw Error("could not download the sample project (" + message + "). " +
                            manual_hint());
            }
            throw;
        }
    }
    throw Error("could not download the sample project (" + last_missing + "). " + manual_hint());
}

std::string next_steps_text(const Extracted& extracted, const std::string& project,
                            bool shell_expands_globs) {
    const std::string photos_dir = platform::path_to_utf8(extracted.root / "images");
    std::string text = "Sample project ready: " + std::to_string(extracted.photos.size()) +
                       " photographs in " + photos_dir + "\n\nNext:\n";
    text += "  alphashape-cli --new \"" + project + "\" --add-images";
    if (shell_expands_globs) {
        text += " \"" + photos_dir + "\"/*\n";
    } else {
        for (const fs::path& photo : extracted.photos) {
            text += " \"" + platform::path_to_utf8(photo) + "\"";
        }
        text += "\n";
    }
    text += "  alphashape-cli --project \"" + project + "\" --task MatchPhotos\n";
    text += "  alphashape-cli --project \"" + project + "\" --task AlignCameras\n";
    text += "See the photographs' credit and licence in " +
            platform::path_to_utf8(extracted.root) + "\n";
    return text;
}

}  // namespace alphashape::sample
