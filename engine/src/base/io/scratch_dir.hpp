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
// A resumable task keeps its tree across runs instead: ScratchDir::persistent()
// opens (creating on first use) a directory with a caller-chosen, deterministic
// name, and the tree stays on disk until discard() is called. Such a tree holds a
// `progress.json` (see common/tasks/checkpoint.hpp); the startup sweep leaves a
// tree whose progress file is younger than the resume keep time (7 days) alone,
// even when its owner is long gone, so an interrupted job can be resumed after
// the application was restarted.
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

    /// Open the directory `<scratch parent>/<name>` (the project's scratch parent,
    /// or the system one when `project_path` is empty), creating it when it does
    /// not exist and reusing it, with whatever it holds, when it does. `name` is
    /// sanitised like a job id. Unlike the constructor's trees this one is kept
    /// when the object goes out of scope; discard() removes it. Throws Error when
    /// it cannot be created.
    static ScratchDir persistent(std::filesystem::path project_path, const std::string& name);

    /// Adopt `directory` (created when missing) as a tree that is kept until
    /// discard(). The directory is used as given: no pid file is written and the
    /// name is not sanitised, so a task can nest the trees of several
    /// OutOfCoreVolumes under one persistent root.
    static ScratchDir adopt(std::filesystem::path directory);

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

    /// Undo keep() or persistent(): the tree is removed again when this object goes
    /// away. Used when a persistent tree becomes an asset's own store.
    void unkeep() noexcept { keep_ = false; }

    /// Remove the tree now, whether or not keep() was called. The object stays
    /// valid but its root no longer exists; file() recreates parent directories
    /// on demand. Never throws.
    void discard() noexcept;

    /// Remove regular files under the root that were not modified within
    /// `age`. Directories are left in place; symlinks are not followed.
    void collect(std::chrono::seconds age);

private:
    // Deliberately not default-constructible: `ScratchDir({}, "job")` must not
    // also consider this private overload on some compilers.
    struct KeptTag {
        explicit KeptTag(int) {}
    };
    ScratchDir(KeptTag, std::filesystem::path root);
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
/// directories removed. A directory that holds a `progress.json` modified within
/// `resume_keep` (7 days by default) is a resumable job's tree and is kept
/// whatever its age or owner; pass zero to remove those too. Never throws.
std::size_t purge_stale_scratch(const std::filesystem::path& scratch_parent,
                                std::chrono::seconds min_age = std::chrono::hours(24),
                                std::chrono::seconds resume_keep = std::chrono::hours(24 * 7));

}  // namespace alphashape
