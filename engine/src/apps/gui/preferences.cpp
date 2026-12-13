#include "apps/gui/preferences.hpp"

#include <algorithm>
#include <cmath>
#include <iterator>

#include <QVariant>

namespace alphashape::gui {

namespace {

constexpr const char* kLogLevels[] = {"trace", "debug", "info", "warn", "error", "off"};

int read_int(const QSettings& settings, const char* key, int fallback, int lo, int hi) {
    bool ok = false;
    const int value = settings.value(QString::fromLatin1(key), fallback).toInt(&ok);
    return ok ? std::clamp(value, lo, hi) : fallback;
}

double read_double(const QSettings& settings, const char* key, double fallback, double lo,
                   double hi) {
    bool ok = false;
    const double value = settings.value(QString::fromLatin1(key), fallback).toDouble(&ok);
    if (!ok || !std::isfinite(value)) {
        return fallback;
    }
    return std::clamp(value, lo, hi);
}

bool read_bool(const QSettings& settings, const char* key, bool fallback) {
    const QVariant stored = settings.value(QString::fromLatin1(key), fallback);
    if (stored.metaType().id() == QMetaType::QString) {
        const QString text = stored.toString().trimmed().toLower();
        if (text == QLatin1String("true") || text == QLatin1String("1")) {
            return true;
        }
        if (text == QLatin1String("false") || text == QLatin1String("0")) {
            return false;
        }
        return fallback;
    }
    return stored.canConvert<bool>() ? stored.toBool() : fallback;
}

QString read_string(const QSettings& settings, const char* key) {
    const QVariant stored = settings.value(QString::fromLatin1(key));
    if (!stored.isValid() || !stored.canConvert<QString>()) {
        return {};
    }
    // A list (a value with an unescaped comma in an INI file) is a damaged string here.
    if (stored.metaType().id() == QMetaType::QStringList) {
        return stored.toStringList().join(QLatin1Char(','));
    }
    return stored.toString();
}

/// A locale name: letters, digits, '_' '-' only; anything else is treated as damaged.
bool plausible_locale(const QString& name) {
    if (name.size() > 32) {
        return false;
    }
    return std::all_of(name.begin(), name.end(), [](QChar c) {
        return c.isLetterOrNumber() || c == QLatin1Char('_') || c == QLatin1Char('-');
    });
}

}  // namespace

const char* const* Preferences::log_level_names(int* count) {
    if (count != nullptr) {
        *count = static_cast<int>(std::size(kLogLevels));
    }
    return kLogLevels;
}

bool Preferences::valid_log_level(const QString& name) {
    return std::any_of(std::begin(kLogLevels), std::end(kLogLevels), [&](const char* level) {
        return name == QLatin1String(level);
    });
}

Preferences Preferences::load(const QSettings& settings) {
    Preferences p;
    const QString lang = read_string(settings, pref_keys::kLanguage);
    p.language = plausible_locale(lang) ? lang : QString();
    p.recent_count = read_int(settings, pref_keys::kRecentCount, p.recent_count, kMinRecent,
                              kMaxRecent);
    p.undo_depth = read_int(settings, pref_keys::kUndoDepth, p.undo_depth, kMinUndoEntries,
                            kMaxUndoEntries);

    // Stored as hexadecimal text: a 64-bit mask does not survive every QSettings backend as a
    // number.
    bool mask_ok = false;
    const QString mask_text = read_string(settings, pref_keys::kGpuMask).trimmed();
    const std::uint64_t parsed = mask_text.toULongLong(&mask_ok, 16);
    p.gpu_mask = mask_ok ? parsed : gpu::kAllDevicesMask;

    p.font_scale =
        read_double(settings, pref_keys::kFontScale, p.font_scale, kMinFontScale, kMaxFontScale);
    p.icon_size =
        read_int(settings, pref_keys::kIconSize, p.icon_size, kMinIconSize, kMaxIconSize);

    p.swap_left_button = read_bool(settings, pref_keys::kSwapLeftButton, p.swap_left_button);
    p.terrain_bindings = read_bool(settings, pref_keys::kTerrainBindings, p.terrain_bindings);
    p.wheel_step =
        read_double(settings, pref_keys::kWheelStep, p.wheel_step, kMinWheelStep, kMaxWheelStep);

    const QString level_name = read_string(settings, pref_keys::kLogLevel).trimmed().toLower();
    p.log_level = valid_log_level(level_name) ? level_name : QString();
    p.cache_dir = read_string(settings, pref_keys::kCacheDir).trimmed();
    p.vulkan_validation = read_bool(settings, pref_keys::kVulkanValidation, false);
    p.python_path = read_string(settings, pref_keys::kPythonPath).trimmed();
    p.basemap_enabled = read_bool(settings, pref_keys::kBasemapEnabled, false);
    p.memory_limit_mb = read_int(settings, pref_keys::kMemoryLimitMb, p.memory_limit_mb,
                                 kMinMemoryLimitMb, kMaxMemoryLimitMb);
    p.scratch_soft_limit_mb =
        read_int(settings, pref_keys::kScratchSoftLimitMb, p.scratch_soft_limit_mb,
                 kMinScratchSoftLimitMb, kMaxScratchSoftLimitMb);
    return p;
}

void Preferences::store(QSettings& settings) const {
    const auto put = [&settings](const char* key, const QVariant& value) {
        settings.setValue(QString::fromLatin1(key), value);
    };
    put(pref_keys::kLanguage, language);
    put(pref_keys::kRecentCount, recent_count);
    put(pref_keys::kUndoDepth, undo_depth);
    put(pref_keys::kGpuMask, QString::number(gpu_mask, 16));
    put(pref_keys::kFontScale, font_scale);
    put(pref_keys::kIconSize, icon_size);
    put(pref_keys::kSwapLeftButton, swap_left_button);
    put(pref_keys::kTerrainBindings, terrain_bindings);
    put(pref_keys::kWheelStep, wheel_step);
    put(pref_keys::kLogLevel, log_level);
    put(pref_keys::kCacheDir, cache_dir);
    put(pref_keys::kVulkanValidation, vulkan_validation);
    put(pref_keys::kPythonPath, python_path);
    put(pref_keys::kBasemapEnabled, basemap_enabled);
    put(pref_keys::kMemoryLimitMb, memory_limit_mb);
    put(pref_keys::kScratchSoftLimitMb, scratch_soft_limit_mb);
}

bool Preferences::operator==(const Preferences& o) const {
    return language == o.language && recent_count == o.recent_count &&
           undo_depth == o.undo_depth && gpu_mask == o.gpu_mask &&
           font_scale == o.font_scale && icon_size == o.icon_size &&
           swap_left_button == o.swap_left_button && terrain_bindings == o.terrain_bindings &&
           wheel_step == o.wheel_step && log_level == o.log_level && cache_dir == o.cache_dir &&
           vulkan_validation == o.vulkan_validation && python_path == o.python_path &&
           basemap_enabled == o.basemap_enabled && memory_limit_mb == o.memory_limit_mb &&
           scratch_soft_limit_mb == o.scratch_soft_limit_mb;
}

}  // namespace alphashape::gui
