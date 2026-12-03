#pragma once

/// @file model_manager.hpp
/// @brief Model index, download, verification and licence gate (WP-15.7).
///
/// Machine-learning models are not shipped with the engine. A bundled JSON
/// index (model_index.json) names each model, its pinned size and SHA-256, the
/// URL of the release asset that mirrors it, and its licence. The manager keeps
/// the files in a store directory:
///
///   <store>/<task>/<file>            the verified model
///   <store>/<task>/<file>.part       an interrupted download (resumed with Range)
///   <licence_dir>/<name>             "<sha256>\n" once the licence was accepted
///
/// The default store is `<settings>/models` (settings: %LOCALAPPDATA%\alphashape,
/// ~/Library/Application Support/alphashape, or $XDG_DATA_HOME/alphashape);
/// ALPHASHAPE_MODEL_DIR, or the `model_dir` option, replaces it. A model file
/// placed there by hand is used like a downloaded one (it must still match the
/// pinned digest), which is the fallback while downloads are unavailable.
///
/// Every load verifies size and SHA-256. A mismatch deletes the file and throws
/// Error("File integrity is broken: ...") carrying both digests.
///
/// The licence gate: ensure() and download() throw Error("licence not accepted:
/// ...") until accept_licence(name) has recorded the entry's current digest. A
/// changed digest in a later index therefore asks for acceptance again.

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "base/utils/http.hpp"
#include "common/tasks/task.hpp"

namespace alphashape::ml {

/// One model of the index.
struct ModelEntry {
    std::string name;         ///< unique key, e.g. "u2net"
    std::string task;         ///< what it is for, e.g. "background_masking"; also the store sub-directory
    std::string arch;
    std::string file;         ///< file name inside the task directory
    std::uint64_t bytes = 0;  ///< pinned size
    std::string sha256;       ///< pinned digest, 64 hex characters
    std::string url;          ///< http://, https:// or file://
    std::string licence;      ///< SPDX id, shown to the user before the first download
    std::string source_page;
    std::string notes;

    /// False while the digest is the all-zero placeholder (the mirror release
    /// does not exist yet): such an entry can be listed but not fetched or loaded.
    bool pinned() const;
};

enum class ModelStatus { NotDownloaded, Downloading, Ready, Corrupt };

/// "NotDownloaded", "Downloading", "Ready" or "Corrupt".
const char* to_string(ModelStatus status);

/// Parses an index document. Throws ValueError("model index: ...") for a bad
/// document, a missing or malformed key, a duplicate name, a file or task name
/// that is not a plain path component, or a digest that is not 64 hex digits.
std::vector<ModelEntry> parse_model_index(const std::string& json);

/// The index compiled into the engine, parsed once.
const std::vector<ModelEntry>& bundled_model_index();

/// How a URL is fetched. The default is alphashape::http_get; tests inject their own.
using ModelFetcher =
    std::function<HttpResponseInfo(const std::string& url, const HttpGetOptions& options)>;

struct ModelManagerOptions {
    /// Store directory; empty = ALPHASHAPE_MODEL_DIR, else the settings default.
    std::string model_dir;
    /// Licence acceptance directory; empty = derived from the store (see above).
    std::string licence_dir;
    /// Empty = the bundled index.
    std::vector<ModelEntry> index;
    /// Replaces the URL of every entry with `<url_base>/<file>` (a mirror or a
    /// local directory as file:///...). Empty = each entry's own URL.
    std::string url_base;
    /// Empty = http_get.
    ModelFetcher fetcher;
    /// Per connect and per read.
    int timeout_ms = 30000;
};

class ModelManager {
public:
    explicit ModelManager(ModelManagerOptions options = {});

    /// ALPHASHAPE_MODEL_DIR when set, else `<settings>/models`. Throws Error when
    /// the platform names no home directory.
    static std::string default_model_dir();

    const std::vector<ModelEntry>& index() const { return index_; }
    /// Entries for `task`; empty `task` lists them all.
    std::vector<ModelEntry> list(const std::string& task = "") const;
    /// Throws ValueError("unknown model '<name>'").
    const ModelEntry& entry(const std::string& name) const;

    const std::string& model_dir() const { return model_dir_; }
    /// Where the verified file lives (whether or not it exists yet).
    std::string model_path(const std::string& name) const;

    /// NotDownloaded (no file), Downloading (a transfer of this model is running
    /// in this process), Ready (size and digest match) or Corrupt (they do not).
    /// Hashes the file; never deletes it.
    ModelStatus status(const std::string& name) const;

    bool licence_accepted(const std::string& name) const;
    /// Records the entry's current digest as accepted.
    void accept_licence(const std::string& name);
    void revoke_licence(const std::string& name);

    /// The absolute path of a verified model, downloading it first when absent.
    /// Throws Error("licence not accepted: ...") before anything else when the
    /// gate is closed, and Error("File integrity is broken: ...") (after
    /// deleting the file) on a size or digest mismatch.
    std::string ensure(const std::string& name, const Progress& progress = {});

    /// Fetches the model into the store, resuming a `.part` file with a Range
    /// request when the server supports it, then verifies and installs it. Does
    /// nothing when a verified file is already there. Progress stages are
    /// "download" and "verify". Throws CancelledError when cancelled (the partial
    /// file is kept so the next call resumes).
    void download(const std::string& name, const Progress& progress = {});

    /// Deletes the model file and any partial download. True when something was removed.
    bool remove(const std::string& name);

private:
    std::string url_for(const ModelEntry& entry) const;
    std::string existing_path(const ModelEntry& entry) const;
    void require_licence(const ModelEntry& entry) const;
    void require_pinned(const ModelEntry& entry) const;
    /// Throws (and removes `path`) on a size or digest mismatch.
    void verify_or_remove(const ModelEntry& entry, const std::string& path) const;
    void fetch_into_part(const ModelEntry& entry, const std::string& part_path,
                         const Progress& progress) const;

    std::vector<ModelEntry> index_;
    std::string model_dir_;
    std::string licence_dir_;
    std::string url_base_;
    ModelFetcher fetcher_;
    int timeout_ms_;
};

}  // namespace alphashape::ml
