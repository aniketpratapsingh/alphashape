#pragma once

// The sample project: a small set of real drone photographs that a first-time user can fetch with
// one command (alphashape-cli --fetch-sample DIR) or one click (Help > Try the Sample Project).
//
// The photographs are published as a release asset, alphashape-sample-brighton-beach.zip (the
// same bytes are attached to every release without a version in the name). This header is the
// whole policy and none of the user interface:
//   * the fixed download location (HTTPS, this repository's releases only): the build's own
//     release first (releases/download/v<version>/, so a release candidate finds its own sample
//     before any final release exists), and only when that release does not exist or carries no
//     sample (a nightly or development build, an older release) releases/latest/download/;
//   * the integrity check: the zip must match its entry in the SHA256SUMS of the release that
//     served it;
//   * a defensive extraction (no absolute paths, no "..", a fixed top-level folder, bounded size).
//
// Qt-free, so the command line and the GUI share it and the unit tests run without a display or a
// network. Network access goes through base/utils/http (libcurl for https); a test points
// FetchOptions::base_url at a file:// directory instead.

#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace alphashape::sample {

/// The release asset, and the same bytes under the name a versioned release also carries.
inline constexpr const char* kAssetName = "alphashape-sample-brighton-beach.zip";
/// Where the newest release serves its assets from.
inline constexpr const char* kLatestDownloadBase =
    "https://github.com/aniketpratapsingh/alphashape/releases/latest/download/";
/// Where a specific release serves its assets from: <base>v<version>/.
inline constexpr const char* kReleasesDownloadBase =
    "https://github.com/aniketpratapsingh/alphashape/releases/download/";
/// Shown when a download fails: the page a user can fetch the zip from by hand.
inline constexpr const char* kReleasesPageUrl =
    "https://github.com/aniketpratapsingh/alphashape/releases/latest";
/// The one top-level folder inside the zip. Everything is extracted below it.
inline constexpr const char* kFolderName = "alphashape-sample-brighton-beach";
/// Limits applied to the archive and the download; the real asset is about 70 MiB and 21 entries.
inline constexpr std::size_t kMaxEntries = 256;
inline constexpr std::uint64_t kMaxTotalBytes = 1ULL << 30;   // uncompressed, all entries
inline constexpr std::uint64_t kMaxDownloadBytes = 1ULL << 30;

/// True for a zip entry name that is safe to create below a chosen folder: relative, forward
/// slashes only, no empty / "." / ".." component, no drive letter or colon, no control character.
bool is_safe_entry_name(std::string_view name);

/// True for a photograph entry (.jpg / .jpeg, any case).
bool is_photo_name(std::string_view name);

struct Extracted {
    /// dest/<kFolderName>.
    std::filesystem::path root;
    /// The photographs, sorted by name.
    std::vector<std::filesystem::path> photos;
};

/// Extract `zip_path` below `dest_dir` (created when missing). Every entry must be safe
/// (is_safe_entry_name) and below kFolderName/; directory entries are skipped; an entry over the
/// limits or with a bad checksum stops the extraction. Existing files of the same name are
/// overwritten, so running it again is harmless. Throws alphashape::Error with a user-facing
/// message; fewer than one photograph is an error too.
Extracted extract_sample_zip(const std::filesystem::path& zip_path,
                             const std::filesystem::path& dest_dir);

/// The directory URL of release v<version> of this repository (ending in '/'), or "" when
/// `version` is empty or holds anything but letters, digits and ".-+" (so the host and path stay
/// fixed whatever the build reports). Includes prerelease suffixes: "0.2.0-rc.1".
std::string own_release_base_url(std::string_view version);

struct FetchOptions {
    /// Tried first when not empty: the directory URL (ending in '/') of the build's own release,
    /// normally own_release_base_url(<build version>). When it has no SHA256SUMS (HTTP 404, no
    /// such tag) or does not list the sample, base_url is used instead; any other failure is
    /// reported as it is.
    std::string own_base_url;
    /// Directory URL (ending in '/') the asset and SHA256SUMS are fetched from when the own
    /// release does not have them. Tests use a file:// URL.
    std::string base_url = kLatestDownloadBase;
    /// Called with (bytes received, total bytes or 0 when unknown) while the zip downloads.
    std::function<void(std::uint64_t, std::uint64_t)> progress;
    /// Polled while downloading; returning true stops the fetch with CancelledError.
    std::function<bool()> cancelled;
    /// Per connect / per read timeout.
    int timeout_ms = 30000;
};

/// Download the sample, verify it against SHA256SUMS of the same release, and extract it below
/// `dest_dir`. Nothing is left behind on failure except what was already extracted by an earlier
/// run. Throws alphashape::Error (a message that says what to do next, for example when offline),
/// or alphashape::CancelledError when FetchOptions::cancelled asked to stop.
Extracted fetch_sample(const std::filesystem::path& dest_dir, const FetchOptions& options = {});

/// Whether the user's shell expands "images/*" itself (POSIX shells do; cmd.exe and PowerShell
/// do not pass a glob on to programs).
#ifdef _WIN32
inline constexpr bool kShellExpandsGlobs = false;
#else
inline constexpr bool kShellExpandsGlobs = true;
#endif

/// The commands the command line prints after a fetch: create a project from the photographs and
/// align them. `project` is the path proposed for the project file. Where the shell does not
/// expand globs the photographs are listed one by one, so the command works as printed in cmd
/// and PowerShell too.
std::string next_steps_text(const Extracted& extracted, const std::string& project,
                            bool shell_expands_globs = kShellExpandsGlobs);

}  // namespace alphashape::sample
