#pragma once

// Checkpoints for resumable builds.
//
// A long task (dense matching, meshing, DEM and orthomosaic assembly) is a series
// of units: one camera, one tile, one block, one phase. A Checkpoint records which
// units finished, in `progress.json` inside the task's scratch directory, so a run
// that was cancelled or killed can continue from the finished units instead of
// starting over.
//
// progress.json holds
//
//   { "version": 1, "task": "BuildDem", "params_hash": "<16 hex>",
//     "input_revision_hash": "<16 hex>",
//     "units": [ { "key": "<16 hex>", "output": "<text>" }, ... ] }
//
// `params_hash` fingerprints the parameters that shape the output and
// `input_revision_hash` the chunk's inputs (see chunk_input_hash). A unit key is
// an FNV-1a hash over the unit's identity, the input hash and the parameter hash,
// so it changes whenever either changes; the hashes cover metadata only, never
// pixel data. `output` is a small text the task attaches to a unit (a counter, a
// file name); it is opaque to the checkpoint.
//
// Opening a checkpoint whose file is missing, unreadable, from another version or
// task, or written for other parameters or inputs starts clean: a warning is
// logged (except for a missing file) and every other entry of the directory except
// the `pid` file is removed, so stale intermediate files never mix with a fresh
// run. The directory must therefore be dedicated to one task run.
//
// The file is written to a temporary name and renamed into place, after every
// kFlushInterval marked units and whenever flush() is called (stage ends,
// cancellation). finish() removes it when the task succeeds.

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "base/io/scratch_dir.hpp"
#include "common/core/chunk.hpp"
#include "common/tasks/params.hpp"

namespace alphashape {

/// Incremental 64-bit FNV-1a. Doubles are hashed by bit pattern so the value does
/// not depend on formatting.
class Fnv1a {
public:
    Fnv1a& add_bytes(const void* data, std::size_t size);
    /// Hash a contiguous byte range eight bytes at a time: a cheap content digest
    /// for geometry arrays, where a per-byte walk would be too slow.
    Fnv1a& add_bytes_wide(const void* data, std::size_t size);
    Fnv1a& add(std::string_view text);
    Fnv1a& add(std::uint64_t value);
    Fnv1a& add(std::int64_t value);
    Fnv1a& add(int value) { return add(static_cast<std::int64_t>(value)); }
    Fnv1a& add(double value);
    std::uint64_t value() const { return state_; }

private:
    std::uint64_t state_ = 14695981039346656037ULL;
};

/// 16 lowercase hex digits.
std::string hex64(std::uint64_t value);

/// A hash over every declared parameter's name and effective value, except those
/// named in `exclude` (the `resume` switch itself, which must not change the key
/// of a re-queued job).
std::uint64_t params_fingerprint(const Params& params,
                                 const std::vector<std::string>& exclude = {"resume"});

/// A hash over the cameras, sensors and frames as metadata: every camera's id, sensor
/// link, enabled flag and pose, every sensor's type, size and calibration, and every
/// frame's id, path, size, camera link and on-disk file size and modification time.
/// This is the whole input of a task that works from the photographs alone (dense
/// matching). Pixel data is never read.
std::uint64_t camera_input_hash(const Chunk& chunk);

/// camera_input_hash extended with the chunk's CRS and CRS slots, its transform, its
/// tie points, the shapes of the named `shape_layers` (the layers a task reads), the
/// id, label, group, flags and meta of each depth-map set, point cloud, model,
/// elevation and orthomosaic, and the content each of those products contributes to
/// a task: the depth-map set revision and per-map metadata, the mesh or point-cloud
/// geometry, and an elevation's georeferencing (grid origin, pixel size, CRS and
/// nodata). Assets without a recorded revision are fingerprinted by a cheap content
/// digest; pixel data is never read. Changing any hashed input changes the hash.
std::uint64_t chunk_input_hash(const Chunk& chunk,
                               const std::vector<std::string>& shape_layers = {});

/// The dedicated scratch directory of a resumable task: `resume-<task>-c<chunk
/// id>-<params hash>` under the project's scratch parent (the system's when the
/// document has no path). An unsaved document adds the process id, since its
/// scratch cannot be found by anyone else. The directory is created on first use
/// and kept until discard().
ScratchDir open_resume_scratch(const std::filesystem::path& project_path,
                               const std::string& task, std::uint64_t params_hash,
                               std::int32_t chunk_id);

/// True when a resumable folder for this project, task, settings and chunk already
/// holds a `progress.json` (the folder a run with `resume` on would continue from).
bool has_resume_scratch(const std::filesystem::path& project_path, const std::string& task,
                        std::uint64_t params_hash, std::int32_t chunk_id);

class Checkpoint {
public:
    static constexpr int kVersion = 1;
    /// Marked units between automatic flushes.
    static constexpr std::size_t kFlushInterval = 32;

    /// Open `directory` (which must exist) for `task`. See the file comment for
    /// what happens when the file does not match.
    Checkpoint(std::filesystem::path directory, std::string task, std::uint64_t params_hash,
               std::uint64_t input_revision_hash);
    /// Writes unflushed marks (a run that was cancelled or threw keeps them) unless
    /// finish() was called. Never throws.
    ~Checkpoint();
    Checkpoint(const Checkpoint&) = delete;
    Checkpoint& operator=(const Checkpoint&) = delete;

    /// True when a valid progress file for these parameters and inputs was loaded.
    bool resumed() const;
    /// Why a present file was rejected ("" when it was loaded or absent).
    const std::string& rejection() const { return rejection_; }
    const std::filesystem::path& directory() const { return directory_; }
    std::uint64_t params_hash() const { return params_hash_; }
    std::uint64_t input_revision_hash() const { return input_hash_; }

    /// The key of the unit named `unit_id`: FNV-1a over the id, the input hash and
    /// the parameter hash, as 16 hex digits.
    std::string unit_key(std::string_view unit_id) const;

    bool done(const std::string& key) const;
    /// The output recorded for `key`, or "" when the unit is not done.
    std::string output(const std::string& key) const;
    /// Record `key` as done with the output `text`, replacing an earlier entry. Flushes after
    /// every kFlushInterval marks.
    void mark(const std::string& key, const std::string& text = {});
    /// Drop `key` (a no-op when absent). Takes effect on the next flush.
    void forget(const std::string& key);
    std::size_t unit_count() const;
    /// How many times progress.json was written (tests).
    std::size_t flush_count() const { return flush_count_; }
    /// Total bytes written to progress.json so far (tests).
    std::uint64_t bytes_written() const { return bytes_written_; }
    /// Steady-clock seconds spent in Checkpoint's own work so far: construction
    /// and load, marks, flushes, resets, finishes and key hashing/lookups. Every
    /// entry point charges only its outermost call, so a mark that flushes is
    /// counted once (tests).
    double work_seconds() const { return work_seconds_; }

    /// Write progress.json now (write-then-rename). Throws Error when the file cannot
    /// be written.
    void flush();
    /// Forget every unit and remove every other entry of the directory except `pid`,
    /// then write an empty progress file.
    void reset();
    /// The task succeeded: remove progress.json and stop flushing. The scratch
    /// directory itself is the caller's to discard.
    void finish() noexcept;

    std::filesystem::path file_path() const { return directory_ / "progress.json"; }

private:
    void wipe_directory() noexcept;
    bool load(std::string& reason);

    std::filesystem::path directory_;
    std::string task_;
    std::uint64_t params_hash_ = 0;
    std::uint64_t input_hash_ = 0;
    std::vector<std::pair<std::string, std::string>> units_;
    std::unordered_map<std::string, std::size_t> index_;
    std::size_t unflushed_ = 0;
    std::size_t flush_count_ = 0;
    std::uint64_t bytes_written_ = 0;
    mutable double work_seconds_ = 0.0;
    /// Nesting depth of timed entry points; only the outermost reads the clock.
    mutable int work_depth_ = 0;
    bool resumed_ = false;
    bool finished_ = false;
    std::string rejection_;
};

}  // namespace alphashape
