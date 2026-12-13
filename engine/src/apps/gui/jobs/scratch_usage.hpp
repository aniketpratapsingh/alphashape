#pragma once

// How much disk a running job's scratch directories take.
//
// A task creates its scratch tree as `<parent>/<name>-<pid>` (see base/io/scratch_dir.hpp). The
// queue attributes to a job the trees of this process that did not exist when the job started.
// Measuring walks the files, so it is bounded (an entry cap) and meant for a worker thread, never
// the GUI thread.
//
// No Qt types in this header.

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <set>
#include <string>

namespace alphashape::gui {

/// The names of the immediate children of `parent` (empty when it does not exist). One shallow
/// directory read.
std::set<std::string> list_scratch_names(const std::filesystem::path& parent);

struct ScratchUsage {
    std::uint64_t bytes = 0;
    /// The entry cap was hit, so `bytes` is a lower bound.
    bool truncated = false;
};

/// Total size of the regular files under every child of `parent` named `<anything>-<pid>` that is
/// not in `ignore`. Symlinks are not followed. Visits at most `max_entries` filesystem entries.
/// Never throws.
ScratchUsage measure_scratch(const std::filesystem::path& parent,
                             const std::set<std::string>& ignore, long long pid,
                             std::size_t max_entries = 200000);

}  // namespace alphashape::gui
