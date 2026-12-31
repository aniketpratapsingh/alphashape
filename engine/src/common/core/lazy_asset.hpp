#pragma once

// LazyAsset: the "not decoded yet" state of a heavy project payload.
//
// Opening a project parses doc.xml and every small container, but a large
// payload (a dense cloud, depth maps, a mesh and its textures, a DEM, an
// orthomosaic, tie points, a tiled model) stays in the archive until something
// asks for it. The asset's slot then carries one of these. It remembers
//
//   * the archive the payload is stored in (a LazySource),
//   * the doc.xml element it was described by, as plain records, so a save that
//     never touched the payload can write the same description and copy the
//     stored bytes instead of decoding and re-encoding them,
//   * a loader that decodes the payload into the slot on first access.
//
// Every Chunk accessor that can reach the payload calls ensure() first, so a
// reader never sees an empty placeholder. ensure() is thread-safe: concurrent
// first accesses decode once, and later calls cost one atomic load.

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "base/io/lazy_source.hpp"

namespace alphashape {

/// One doc.xml element, reduced to what a carry-over save needs: its name, its
/// attributes in written order, and its child elements (minus <meta>, which
/// belongs to the slot and is written from it).
struct LazyRecord {
    std::string element;
    std::vector<std::pair<std::string, std::string>> attrs;
    std::vector<LazyRecord> children;
};

class LazyAsset {
public:
    /// Decodes the payload into `target`, whose type the creator of the loader
    /// knows (an AssetSlot<T>* for a slot, a TiePoints* for tie points).
    /// `records` is the stored description as it stands now: a save that
    /// replaced the archive renames the entries in it, so a loader reads entry
    /// names from `records`, never from what it captured at open.
    using Loader = std::function<void(void* target, const std::vector<LazyRecord>& records)>;

    LazyAsset(std::shared_ptr<LazySource> source, std::vector<LazyRecord> records,
              Loader loader);

    /// True once the payload is in memory (or was never going to be decoded).
    bool loaded() const { return loaded_.load(std::memory_order_acquire); }

    /// Decode the payload into `target` unless that already happened. A loader
    /// that throws leaves the asset unloaded, so a retry throws again.
    void ensure(void* target) const;

    const std::shared_ptr<LazySource>& source() const { return source_; }

    /// The stored description; a save to the same archive rewrites the entry
    /// names in it (see ProjectIO::save).
    std::vector<LazyRecord>& records() { return records_; }
    const std::vector<LazyRecord>& records() const { return records_; }

    /// Payloads decoded by a loader since the process started or the counter
    /// was last reset. Test and diagnostics only: a command that never reaches
    /// a heavy payload is asserted to leave it unchanged.
    static std::uint64_t payloads_loaded();
    static void reset_payloads_loaded();

    /// Payloads a save copied from the source archive without decoding them.
    static std::uint64_t payloads_carried();
    static void reset_payloads_carried();
    static void count_carried();

private:
    std::shared_ptr<LazySource> source_;
    std::vector<LazyRecord> records_;
    Loader loader_;
    mutable std::mutex mutex_;
    mutable std::atomic<bool> loaded_{false};
};

/// What a save collects while it carries payloads over: the asset and the
/// stored description with the entry names the new archive uses. When the save
/// replaced the archive the asset was read from, ProjectIO::save applies them
/// so the asset keeps pointing at entries that exist.
struct LazyRebind {
    std::shared_ptr<LazyAsset> asset;
    std::vector<LazyRecord> records;
};

struct LazyRebindLog {
    std::vector<LazyRebind> items;
};

}  // namespace alphashape
