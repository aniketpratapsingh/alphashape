#pragma once

// Per-job scratch directories.
//
// A long task (dense matching, meshing, texture baking) needs somewhere to put
// intermediate files that must not survive the run. ScratchDir owns one such
// tree: it is created on demand, carries a `pid` file so a later process can
// tell whether its owner is still alive, and is removed when the object goes
// out of scope unless keep() was called.
//
// The tree lives under the project when the caller has one
// (`<project>.files/scratch/<job-id>-<pid>/`) and under the system temporary
// directory otherwise (`<temp>/alphashape-scratch/<job-id>-<pid>/`); a second
// live ScratchDir with the same job id in the same process gets a numeric suffix
// (`<job-id>-<pid>-1`, ...) so two trees never share a directory. Nothing is
// created until a ScratchDir is constructed, so opening or saving a project
// never adds a `scratch/` directory to its `.files` tree.
//
// purge_stale_scratch() is the startup sweep: it removes child directories of a
// scratch parent that are older than a day and whose owner is gone.

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>

namespace alphashape {

/// The directory that holds system-temporary scratch trees:
/// `<temp>/alphashape-scratch`. It is not created here; a ScratchDir creates it
/// on demand.
std::filesystem::path system_scratch_parent();

/// The scratch parent for a project container path: `<base>.files/scratch`, or
/// an empty path when `project_path` is empty. A `<base>.files/project.zip`
/// opened directly maps to that `.files` directory's own `scratch`. The
/// directory is not created here.
std::filesystem::path project_scratch_parent(const std::filesystem::path& project_path);

/// One job's scratch tree. Move-only: the destructor removes the tree, so a
/// copy would double-remove. All filesystem errors during removal are logged
/// and swallowed; the destructor never throws.
class ScratchDir {
public:
    /// The advisory size limit before the first warning, 20 GiB.
    static constexpr std::uint64_t kDefaultSoftLimit =
        20ULL * 1024ULL * 1024ULL * 1024ULL;

    /// The soft limit a ScratchDir created from now on starts with: kDefaultSoftLimit until
    /// set_default_soft_limit() changes it. Thread-safe.
    static std::uint64_t default_soft_limit();
    /// Change the starting soft limit for ScratchDirs created afterwards (a live one keeps
    /// its own). 0 restores kDefaultSoftLimit.
    static void set_default_soft_limit(std::uint64_t bytes);

    /// Create the tree. `project_path` selects the location: empty means the
    /// system temporary directory, otherwise the project's `.files/scratch`.
    /// `job_id` names the job and is sanitised to a safe directory component.
    /// Throws Error when the tree cannot be created.
    ScratchDir(std::filesystem::path project_path, std::string job_id);
    ~ScratchDir();

    ScratchDir(ScratchDir&& other) noexcept;
    ScratchDir& operator=(ScratchDir&& other) noexcept;
    ScratchDir(const ScratchDir&) = delete;
    ScratchDir& operator=(const ScratchDir&) = delete;

    /// The root of this job's tree.
    const std::filesystem::path& path() const { return root_; }

    /// Resolve `relative` under the root and create its parent directories.
    /// Throws ValueError for an empty name, an absolute name, a name with a
    /// root (a Windows drive or UNC prefix), or any `..` component, so a caller
    /// cannot escape the tree.
    std::filesystem::path file(const std::string& relative);

    /// Add to the advisory byte counter. The first time the total exceeds the
    /// soft limit one warning is logged; later calls stay quiet.
    void note_bytes(std::uint64_t bytes);
    std::uint64_t bytes_written() const { return bytes_written_; }

    /// Override the soft limit (default kDefaultSoftLimit).
    void set_soft_limit(std::uint64_t bytes) { soft_limit_ = bytes; }

    /// Keep the tree after this object is destroyed, and log where it is.
    void keep();

    /// Remove regular files under the root that were not modified within
    /// `age`. Directories are left in place; symlinks are not followed.
    void collect(std::chrono::seconds age);

private:
    void remove_tree() noexcept;

    std::filesystem::path root_;
    std::uint64_t bytes_written_ = 0;
    std::uint64_t soft_limit_ = default_soft_limit();
    bool warned_ = false;
    bool keep_ = false;
};

/// Remove stale child directories of `scratch_parent`: a directory is stale
/// when its last write is older than `min_age` (24 hours by default) and either
/// it has no `pid` file or the pid it names is not a live process, so the tree
/// of a running job is never removed whatever its age. Symlinks are never
/// followed and non-directory entries are ignored. Returns the number of
/// directories removed. Never throws.
std::size_t purge_stale_scratch(const std::filesystem::path& scratch_parent,
                                std::chrono::seconds min_age = std::chrono::hours(24));

}  // namespace alphashape
