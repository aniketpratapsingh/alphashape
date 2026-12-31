#include "base/io/lazy_source.hpp"

#include <filesystem>
#include <system_error>

#include "base/platform/env.hpp"

namespace alphashape {

namespace fs = std::filesystem;

LazySource::LazySource(std::string path) : path_(std::move(path)) {}

std::shared_ptr<LazySource> LazySource::open(const std::string& path) {
    auto source = std::make_shared<LazySource>(path);
    source->with_reader([](const ZipSource&) {});
    return source;
}

void LazySource::with_reader(const std::function<void(const ZipSource&)>& fn) const {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    const ZipFileReader reader(path_);
    fn(reader);
}

bool LazySource::is_file(const std::string& other) const {
    if (other == path_) {
        return true;
    }
    std::error_code ec;
    const bool same =
        fs::equivalent(platform::path_from_utf8(path_), platform::path_from_utf8(other), ec);
    return !ec && same;
}

}  // namespace alphashape
