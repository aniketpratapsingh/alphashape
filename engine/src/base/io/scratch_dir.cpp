#include "base/io/scratch_dir.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <fstream>
#include <system_error>
#include <utility>

#include "base/platform/env.hpp"
#include "base/platform/process.hpp"
#include "base/platform/temp.hpp"
#include "base/utils/error.hpp"
#include "base/utils/log.hpp"

namespace alphashape {

namespace fs = std::filesystem;

namespace {

/// A directory component safe to place under a scratch parent: letters, digits,
/// '-', '_' and '.' survive; every other byte becomes '_'. An empty result
/// becomes "job".
std::string sanitise_component(const std::string& text) {
    std::string out;
    out.reserve(text.size());
    for (const char c : text) {
        const unsigned char byte = static_cast<unsigned char>(c);
        if (std::isalnum(byte) != 0 || c == '-' || c == '_' || c == '.') {
            out.push_back(c);
        } else {
            out.push_back('_');
        }
    }
    if (out.empty()) {
        out = "job";
    }
    return out;
}

/// True when `name` is a single, non-escaping path component: not empty, not
/// absolute, no root name (a Windows drive or UNC prefix), and no `..` part.
bool is_safe_relative(const std::string& name) {
    if (name.empty()) {
        return false;
    }
    const fs::path parsed = platform::path_from_utf8(name);
    if (parsed.is_absolute() || parsed.has_root_name() || parsed.has_root_directory()) {
        return false;
    }
    for (const fs::path& part : parsed) {
        if (part == "..") {
            return false;
        }
    }
    return true;
}

std::atomic<std::uint64_t> g_default_soft_limit{ScratchDir::kDefaultSoftLimit};

/// The pid recorded in `dir/pid`, or 0 when the file is missing or unreadable.
long long read_pid_file(const fs::path& dir) {
    std::ifstream in(dir / "pid");
    if (!in) {
        return 0;
    }
    long long pid = 0;
    in >> pid;
    return in ? pid : 0;
}

}  // namespace

std::uint64_t ScratchDir::default_soft_limit() {
    return g_default_soft_limit.load();
}

void ScratchDir::set_default_soft_limit(std::uint64_t bytes) {
    g_default_soft_limit.store(bytes == 0 ? kDefaultSoftLimit : bytes);
}

fs::path system_scratch_parent() {
    return platform::path_from_utf8(platform::temp_directory()) / "alphashape-scratch";
}

fs::path project_scratch_parent(const fs::path& project_path) {
    if (project_path.empty()) {
        return fs::path();
    }
    // A project.zip opened directly lives in `<base>.files`, so its scratch is
    // that directory's own `scratch`, not a sibling of it.
    if (project_path.extension() == ".zip" &&
        project_path.parent_path().extension() == ".files") {
        return project_path.parent_path() / "scratch";
    }
    fs::path base = project_path;
    base.replace_extension();
    return platform::path_from_utf8(platform::path_to_utf8(base) + ".files") / "scratch";
}

ScratchDir::ScratchDir(fs::path project_path, std::string job_id) {
    const std::string component =
        sanitise_component(job_id) + "-" + std::to_string(platform::process_id());
    const fs::path parent = project_path.empty()
                                ? system_scratch_parent()
                                : project_scratch_parent(project_path);
    std::error_code ec;
    fs::create_directories(parent, ec);
    if (ec) {
        throw Error("scratch: cannot create '" + platform::path_to_utf8(parent) +
                    "': " + ec.message());
    }
    // One tree per ScratchDir: two live ones with the same job id in one process
    // (two out-of-core products built or loaded in a session) must not share a
    // directory, or the later one overwrites the earlier one's tiles and the
    // first to be destroyed removes the other's tree. create_directory reports
    // whether it made the directory, so a taken name gets a numeric suffix.
    root_ = parent / component;
    for (int suffix = 1;; ++suffix) {
        const bool created = fs::create_directory(root_, ec);
        if (ec) {
            throw Error("scratch: cannot create '" + platform::path_to_utf8(root_) +
                        "': " + ec.message());
        }
        if (created) {
            break;
        }
        root_ = parent / (component + "-" + std::to_string(suffix));
    }
    // The pid file lets a later process decide whether this tree is stale.
    std::ofstream pid_file(root_ / "pid", std::ios::trunc);
    if (pid_file) {
        pid_file << platform::process_id() << '\n';
    }
}

ScratchDir::ScratchDir(KeptTag, fs::path root) : root_(std::move(root)), keep_(true) {}

ScratchDir ScratchDir::persistent(fs::path project_path, const std::string& name) {
    const fs::path parent = project_path.empty() ? system_scratch_parent()
                                                 : project_scratch_parent(project_path);
    fs::path root = parent / sanitise_component(name);
    std::error_code ec;
    fs::create_directories(root, ec);
    if (ec) {
        throw Error("scratch: cannot create '" + platform::path_to_utf8(root) +
                    "': " + ec.message());
    }
    // The pid file records the latest owner; an old one is simply replaced.
    std::ofstream pid_file(root / "pid", std::ios::trunc);
    if (pid_file) {
        pid_file << platform::process_id() << '\n';
    }
    return ScratchDir(KeptTag{0}, std::move(root));
}

ScratchDir ScratchDir::adopt(fs::path directory) {
    std::error_code ec;
    fs::create_directories(directory, ec);
    if (ec) {
        throw Error("scratch: cannot create '" + platform::path_to_utf8(directory) +
                    "': " + ec.message());
    }
    return ScratchDir(KeptTag{0}, std::move(directory));
}

void ScratchDir::discard() noexcept {
    remove_tree();
    keep_ = true;
}

ScratchDir::~ScratchDir() {
    if (!keep_) {
        remove_tree();
    }
}

ScratchDir::ScratchDir(ScratchDir&& other) noexcept
    : root_(std::move(other.root_)),
      bytes_written_(other.bytes_written_),
      soft_limit_(other.soft_limit_),
      warned_(other.warned_),
      keep_(other.keep_) {
    // The moved-from object must not remove the tree the new owner now holds.
    other.keep_ = true;
    other.root_.clear();
}

ScratchDir& ScratchDir::operator=(ScratchDir&& other) noexcept {
    if (this != &other) {
        if (!keep_) {
            remove_tree();
        }
        root_ = std::move(other.root_);
        bytes_written_ = other.bytes_written_;
        soft_limit_ = other.soft_limit_;
        warned_ = other.warned_;
        keep_ = other.keep_;
        other.keep_ = true;
        other.root_.clear();
    }
    return *this;
}

fs::path ScratchDir::file(const std::string& relative) {
    if (!is_safe_relative(relative)) {
        throw ValueError("scratch: unsafe relative path '" + relative + "'");
    }
    const fs::path target = root_ / platform::path_from_utf8(relative);
    std::error_code ec;
    fs::create_directories(target.parent_path(), ec);
    if (ec) {
        throw Error("scratch: cannot create '" +
                    platform::path_to_utf8(target.parent_path()) + "': " + ec.message());
    }
    return target;
}

void ScratchDir::note_bytes(std::uint64_t bytes) {
    bytes_written_ += bytes;
    if (!warned_ && bytes_written_ > soft_limit_) {
        warned_ = true;
        Log::write(LogLevel::Warn,
                   "scratch: '" + platform::path_to_utf8(root_) + "' passed its soft limit of " +
                       std::to_string(soft_limit_) + " bytes");
    }
}

void ScratchDir::keep() {
    keep_ = true;
    Log::write(LogLevel::Info, "scratch: keeping '" + platform::path_to_utf8(root_) + "'");
}

void ScratchDir::collect(std::chrono::seconds age) {
    std::error_code ec;
    if (!fs::is_directory(root_, ec)) {
        return;
    }
    // Compare against the file clock's own now(): file_time_type and
    // system_clock differ per platform, so a conversion would be wrong.
    const fs::file_time_type cutoff = fs::file_time_type::clock::now() - age;
    for (fs::recursive_directory_iterator it(root_, ec), end; it != end; it.increment(ec)) {
        if (ec) {
            break;
        }
        std::error_code entry_ec;
        if (!it->is_regular_file(entry_ec)) {
            continue;
        }
        const fs::file_time_type modified = it->last_write_time(entry_ec);
        if (entry_ec) {
            continue;
        }
        if (modified < cutoff) {
            std::error_code remove_ec;
            fs::remove(it->path(), remove_ec);
        }
    }
}

void ScratchDir::remove_tree() noexcept {
    if (root_.empty()) {
        return;
    }
    std::error_code ec;
    fs::remove_all(root_, ec);
    if (ec) {
        Log::write(LogLevel::Warn, "scratch: could not remove '" +
                                       platform::path_to_utf8(root_) + "': " + ec.message());
    }
}

std::size_t purge_stale_scratch(const fs::path& scratch_parent, std::chrono::seconds min_age,
                                std::chrono::seconds resume_keep) {
    std::error_code ec;
    if (!fs::is_directory(scratch_parent, ec)) {
        return 0;
    }
    const fs::file_time_type cutoff =
        fs::file_time_type::clock::now() - min_age;
    const fs::file_time_type resume_cutoff =
        fs::file_time_type::clock::now() - resume_keep;
    std::size_t removed = 0;
    for (fs::directory_iterator it(scratch_parent, ec), end; it != end; it.increment(ec)) {
        if (ec) {
            break;
        }
        std::error_code entry_ec;
        // symlink_status: a symlink to a directory is not a directory here, so
        // the sweep never follows one out of the parent.
        if (it->symlink_status(entry_ec).type() != fs::file_type::directory) {
            continue;
        }
        const fs::file_time_type modified = it->last_write_time(entry_ec);
        if (entry_ec || modified >= cutoff) {
            continue;
        }
        const long long pid = read_pid_file(it->path());
        if (pid != 0 && platform::process_is_alive(pid)) {
            continue;
        }
        // A resumable job's tree: its progress file says an interrupted run can
        // still continue from here, so it outlives its owner for a while.
        if (resume_keep.count() > 0) {
            std::error_code progress_ec;
            const fs::path progress_file = it->path() / "progress.json";
            if (fs::is_regular_file(progress_file, progress_ec) && !progress_ec) {
                const fs::file_time_type progress_time =
                    fs::last_write_time(progress_file, progress_ec);
                if (!progress_ec && progress_time >= resume_cutoff) {
                    continue;
                }
            }
        }
        std::error_code remove_ec;
        fs::remove_all(it->path(), remove_ec);
        if (!remove_ec) {
            ++removed;
        }
    }
    return removed;
}

}  // namespace alphashape
