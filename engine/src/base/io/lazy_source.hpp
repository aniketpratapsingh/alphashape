#pragma once

// LazySource: a project archive that stays available after the load that
// opened it, so a payload can be decoded (or copied into a new archive) later.
//
// The file is opened for each use and closed again when the use ends, so a
// loaded project never keeps its archive open: it can be replaced by a save,
// moved or deleted like any file that is not being read. A use is serialised by
// a mutex, since an archive reader owns one stream position.

#include <functional>
#include <memory>
#include <mutex>
#include <string>

#include "base/io/zip.hpp"

namespace alphashape {

class LazySource {
public:
    /// Open `path` once (parsing its central directory, so an unreadable
    /// archive is reported by the load that asked for it) and return the source.
    static std::shared_ptr<LazySource> open(const std::string& path);

    explicit LazySource(std::string path);

    LazySource(const LazySource&) = delete;
    LazySource& operator=(const LazySource&) = delete;

    const std::string& path() const { return path_; }

    /// Run `fn` with the archive open. The reader must not escape the call, and
    /// A nested use opens the archive a second time.
    void with_reader(const std::function<void(const ZipSource&)>& fn) const;

    /// True when `other` names the same file this source reads.
    bool is_file(const std::string& other) const;

private:
    std::string path_;
    mutable std::recursive_mutex mutex_;
};

}  // namespace alphashape
