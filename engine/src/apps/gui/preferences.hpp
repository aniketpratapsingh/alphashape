#pragma once

// Preferences: the user's persistent choices, kept in the GUI's QSettings store.
//
// One plain struct with a defensive loader. Every read goes through `value(key, default)` and a
// range check, so a settings file that is missing, hand-edited or damaged yields the default for
// the field it cannot read, never an exception and never an out-of-range value. The dialog
// (PreferencesDialog) edits a copy and stores it; GuiApp::apply_preferences() puts the parts that
// act on the process (undo depth, recent-files limit, GPU device mask, log level, ...) into
// effect, both at start-up and after the dialog changed something.

#include <cstdint>

#include <QSettings>
#include <QString>

#include "apps/gui/jobs/memory_settings.hpp"
#include "gpu/gpu.hpp"

namespace alphashape::gui {

struct Preferences {
    // --- Limits (the loader clamps to these) ---
    static constexpr int kMinRecent = 1;
    static constexpr int kMaxRecent = 10;
    static constexpr int kMinUndoEntries = 5;
    static constexpr int kMaxUndoEntries = 1000;
    static constexpr double kMinFontScale = 0.75;
    static constexpr double kMaxFontScale = 2.0;
    static constexpr int kMinIconSize = 12;
    static constexpr int kMaxIconSize = 48;
    static constexpr double kMinWheelStep = 0.1;
    static constexpr double kMaxWheelStep = 10.0;

    // --- General ---
    /// Locale name ("de", "fr_FR", "qps-ploc"); empty follows the system.
    QString language;
    int recent_count = kMaxRecent;
    int undo_depth = 100;

    // --- GPU ---
    /// Bit i set = device i of gpu::enumerate_devices() may be used.
    std::uint64_t gpu_mask = gpu::kAllDevicesMask;

    // --- Appearance ---
    double font_scale = 1.0;
    int icon_size = 16;

    // --- Navigation ---
    /// Swap what the left button does (orbit <-> pan).
    bool swap_left_button = false;
    /// Terrain-style bindings: left drag pans, right drag orbits.
    bool terrain_bindings = false;
    /// Dolly steps per wheel notch.
    double wheel_step = 1.0;

    // --- Advanced ---
    /// "trace" .. "off", or empty to leave the engine's own default (or --log-level) alone.
    QString log_level;
    /// Scratch directory for undo spill files; empty keeps the project's own cache.
    QString cache_dir;
    /// Switch the Vulkan validation layer on for GPU contexts created from now on.
    bool vulkan_validation = false;
    /// Extra folders (separated by the platform path separator) put on sys.path for the console.
    QString python_path;
    /// Memory limit for jobs, in megabytes; 0 lets the engine choose from the machine. The
    /// ALPHASHAPE_MEMORY_LIMIT_MB environment variable overrides it.
    int memory_limit_mb = 0;
    /// Size at which a job's scratch directory logs a warning, in megabytes.
    int scratch_soft_limit_mb = kDefaultScratchSoftLimitMb;

    // --- 2-D views ---
    /// Draw the basemap under the georeferenced 2-D views. Off by default: nothing is fetched
    /// until the user turns it on.
    bool basemap_enabled = false;

    /// Read every field, falling back to its default (and clamping) when the stored value is
    /// absent or unreadable.
    static Preferences load(const QSettings& settings);
    /// Write every field.
    void store(QSettings& settings) const;

    /// The log levels the Advanced tab offers, lowest first.
    static const char* const* log_level_names(int* count);
    /// True when `name` is one of log_level_names().
    static bool valid_log_level(const QString& name);

    bool operator==(const Preferences& other) const;
};

/// The QSettings key of a field, for tests and for code that reads one value on its own.
namespace pref_keys {
constexpr const char* kLanguage = "prefs/language";
constexpr const char* kRecentCount = "prefs/recent_count";
constexpr const char* kUndoDepth = "prefs/undo_depth";
constexpr const char* kGpuMask = "prefs/gpu_device_mask";
constexpr const char* kFontScale = "prefs/font_scale";
constexpr const char* kIconSize = "prefs/icon_size";
constexpr const char* kSwapLeftButton = "prefs/nav_swap_left_button";
constexpr const char* kTerrainBindings = "prefs/nav_terrain_bindings";
constexpr const char* kWheelStep = "prefs/nav_wheel_step";
constexpr const char* kLogLevel = "prefs/log_level";
constexpr const char* kCacheDir = "prefs/cache_dir";
constexpr const char* kVulkanValidation = "prefs/vulkan_validation";
constexpr const char* kPythonPath = "prefs/python_path";
constexpr const char* kBasemapEnabled = "prefs/basemap_enabled";
constexpr const char* kMemoryLimitMb = "prefs/memory_limit_mb";
constexpr const char* kScratchSoftLimitMb = "prefs/scratch_soft_limit_mb";
}  // namespace pref_keys

}  // namespace alphashape::gui
