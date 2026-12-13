#pragma once

// Preferences (GUI-32): six tabs over the Preferences struct, plus the update settings and the
// Add Photos import option that predate it.
//
//   General     language, theme, recent-files count, undo depth, updates, photo import
//   GPU         the devices the engine found, one checkbox each (the device mask)
//   Network     present but disabled until distributed processing arrives
//   Appearance  font scale, icon size
//   Navigation  mouse bindings and the wheel step
//   Advanced    log level, cache directory, Vulkan validation, Python path, memory limit,
//               scratch soft limit and the Clear scratch button
//
// Every change is stored in QSettings at once (the dialog has no OK/Cancel to lose edits to) and
// announced with preferences_changed(), which the window forwards to GuiApp::apply_preferences().
// The GPU device mask is process-wide state of the GPU layer and is set directly.
//
// Check Now asks the window to run a manual check; it never starts a request from the dialog
// itself, so a test can wire the signal without a network.

#include <filesystem>
#include <functional>
#include <utility>
#include <vector>

#include <QDialog>

#include "apps/gui/preferences.hpp"
#include "apps/gui/theme/theme_mode.hpp"
#include "apps/gui/update_checker.hpp"
#include "gpu/gpu.hpp"

class QCheckBox;
class QComboBox;
class QDoubleSpinBox;
class QLabel;
class QLineEdit;
class QListWidget;
class QPushButton;
class QSettings;
class QSpinBox;
class QTabWidget;

namespace alphashape::gui {

class PreferencesDialog : public QDialog {
    Q_OBJECT

public:
    /// `settings` holds the preferences and the Add Photos import options; the update settings
    /// live in the checker's own store.
    PreferencesDialog(UpdateChecker& checker, QSettings& settings, QWidget* parent = nullptr);

    QCheckBox* auto_check() const { return auto_check_; }
    QComboBox* channel() const { return channel_; }
    QPushButton* check_now() const { return check_now_; }
    /// "Load the DJI XMP lens calibration when adding photos".
    QCheckBox* load_xmp_calibration() const { return load_xmp_calibration_; }

    QTabWidget* tabs() const { return tabs_; }
    QComboBox* language() const { return language_; }
    QComboBox* theme() const { return theme_; }
    QSpinBox* recent_count() const { return recent_count_; }
    QSpinBox* undo_depth() const { return undo_depth_; }
    QListWidget* gpu_devices() const { return gpu_list_; }
    QLabel* gpu_note() const { return gpu_note_; }
    QDoubleSpinBox* font_scale() const { return font_scale_; }
    QSpinBox* icon_size() const { return icon_size_; }
    QCheckBox* swap_left_button() const { return swap_left_; }
    QCheckBox* terrain_bindings() const { return terrain_; }
    QDoubleSpinBox* wheel_step() const { return wheel_step_; }
    QComboBox* log_level() const { return log_level_; }
    QLineEdit* cache_dir() const { return cache_dir_; }
    QCheckBox* vulkan_validation() const { return validation_; }
    QLineEdit* python_path() const { return python_path_; }
    QWidget* network_tab() const { return network_tab_; }
    /// Memory limit in MB (0 = automatic) and the note saying whether the environment
    /// variable overrides it.
    QSpinBox* memory_limit() const { return memory_limit_; }
    QLabel* memory_note() const { return memory_note_; }
    QSpinBox* scratch_soft_limit() const { return scratch_soft_limit_; }
    QPushButton* clear_scratch_button() const { return clear_scratch_; }
    QLabel* scratch_status() const { return scratch_status_; }

    /// Asked before scratch folders are removed; true goes ahead. Default: a message box.
    using ConfirmHandler = std::function<bool(const QString& title, const QString& text)>;
    void set_confirm_handler(ConfirmHandler handler) { confirm_ = std::move(handler); }
    /// The scratch parents Clear scratch sweeps. Default: the temporary-directory one.
    using ScratchParentsProvider = std::function<std::vector<std::filesystem::path>()>;
    void set_scratch_parents_provider(ScratchParentsProvider provider) {
        scratch_parents_ = std::move(provider);
    }
    /// What the Clear scratch button does after its confirmation: remove the stale scratch
    /// folders (see purge_stale_scratch; a folder of a live process is never removed) from every
    /// scratch parent, and report the count in scratch_status(). Returns the count.
    std::size_t clear_scratch();

    /// The preferences as the widgets show them now.
    const Preferences& preferences() const { return prefs_; }

    /// Fill the GPU tab from `devices` (the dialog enumerates them itself, the first time the
    /// tab is shown; tests supply their own list). Each device's checkbox follows the stored
    /// device mask.
    void set_gpu_devices(const std::vector<gpu::DeviceInfo>& devices);
    /// True once the GPU tab has been filled.
    bool gpu_devices_loaded() const { return gpu_loaded_; }

Q_SIGNALS:
    void check_requested();
    /// Emitted after any preference changed and was stored.
    void preferences_changed(const alphashape::gui::Preferences& prefs);
    /// The theme combo changed (the window applies it; the theme choice is stored by GuiApp).
    void theme_requested(alphashape::gui::ThemeMode mode);

private:
    QWidget* build_general_tab();
    QWidget* build_gpu_tab();
    QWidget* build_network_tab();
    QWidget* build_appearance_tab();
    QWidget* build_navigation_tab();
    QWidget* build_advanced_tab();
    /// Read the widgets into prefs_, store them and announce the change.
    void commit();
    void on_tab_changed(int index);
    void update_gpu_note();

    UpdateChecker& checker_;
    QSettings& settings_;
    Preferences prefs_;
    bool loading_ = true;  ///< true while the constructor fills the widgets (no commits)
    ConfirmHandler confirm_;
    ScratchParentsProvider scratch_parents_;

    QTabWidget* tabs_ = nullptr;
    QCheckBox* auto_check_ = nullptr;
    QComboBox* channel_ = nullptr;
    QPushButton* check_now_ = nullptr;
    QCheckBox* load_xmp_calibration_ = nullptr;
    QComboBox* language_ = nullptr;
    QComboBox* theme_ = nullptr;
    QSpinBox* recent_count_ = nullptr;
    QSpinBox* undo_depth_ = nullptr;
    QListWidget* gpu_list_ = nullptr;
    QLabel* gpu_note_ = nullptr;
    bool gpu_loaded_ = false;
    int gpu_tab_index_ = -1;
    QWidget* network_tab_ = nullptr;
    QDoubleSpinBox* font_scale_ = nullptr;
    QSpinBox* icon_size_ = nullptr;
    QCheckBox* swap_left_ = nullptr;
    QCheckBox* terrain_ = nullptr;
    QDoubleSpinBox* wheel_step_ = nullptr;
    QComboBox* log_level_ = nullptr;
    QLineEdit* cache_dir_ = nullptr;
    QCheckBox* validation_ = nullptr;
    QLineEdit* python_path_ = nullptr;
    QSpinBox* memory_limit_ = nullptr;
    QLabel* memory_note_ = nullptr;
    QSpinBox* scratch_soft_limit_ = nullptr;
    QPushButton* clear_scratch_ = nullptr;
    QLabel* scratch_status_ = nullptr;
};

}  // namespace alphashape::gui

Q_DECLARE_METATYPE(alphashape::gui::Preferences)
Q_DECLARE_METATYPE(alphashape::gui::ThemeMode)
