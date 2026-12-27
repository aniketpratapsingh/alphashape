#include "apps/gui/preferences_dialog.hpp"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <cmath>
#include <string>

#include <QCheckBox>
#include <QComboBox>
#include <QDialogButtonBox>
#include <QDoubleSpinBox>
#include <QFileDialog>
#include <QFormLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QLocale>
#include <QMessageBox>
#include <QPushButton>
#include <QSettings>
#include <QSpinBox>
#include <QTabWidget>
#include <QVBoxLayout>

#include "apps/gui/jobs/memory_settings.hpp"
#include "apps/gui/translations.hpp"
#include "base/io/scratch_dir.hpp"
#include "base/platform/memory.hpp"
#include "common/core/memory_budget.hpp"
#include "apps/gui/model_manager_page.hpp"

namespace alphashape::gui {

namespace {
/// QSettings key for the Add Photos "load XMP lens calibration" option. The
/// same key is read by MainWindow and WorkflowController when they build the
/// AddPhotos parameters.
constexpr const char* kLoadXmpCalibrationKey = "photos/load_xmp_calibration";
constexpr const char* kThemeKey = "ui/theme";

QString language_label(const QString& code) {
    const QLocale locale(code);
    QString name = locale.nativeLanguageName();
    if (name.isEmpty() || locale.language() == QLocale::C) {
        return code;
    }
    name[0] = name.at(0).toUpper();
    return name;
}

QString gib_text(std::uint64_t bytes) {
    const double gib = static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0);
    return QString::number(gib, 'f', 1);
}
}  // namespace

PreferencesDialog::PreferencesDialog(UpdateChecker& checker, QSettings& settings, QWidget* parent)
    : QDialog(parent), checker_(checker), settings_(settings),
      prefs_(Preferences::load(settings)) {
    setObjectName(QStringLiteral("preferencesDialog"));
    setWindowTitle(tr("Preferences"));
    resize(520, 440);

    auto* layout = new QVBoxLayout(this);
    tabs_ = new QTabWidget(this);
    tabs_->setObjectName(QStringLiteral("preferences.tabs"));
    tabs_->addTab(build_general_tab(), tr("General"));
    gpu_tab_index_ = tabs_->addTab(build_gpu_tab(), tr("GPU"));
    tabs_->addTab(build_network_tab(), tr("Network"));
    tabs_->addTab(build_appearance_tab(), tr("Appearance"));
    tabs_->addTab(build_navigation_tab(), tr("Navigation"));
    tabs_->addTab(build_advanced_tab(), tr("Advanced"));
    tabs_->addTab(ModelManagerPage::create_default(this), tr("Models"));
    layout->addWidget(tabs_, 1);

    auto* buttons = new QDialogButtonBox(QDialogButtonBox::Close, this);
    buttons->setObjectName(QStringLiteral("preferences.buttons"));
    layout->addWidget(buttons);

    connect(auto_check_, &QCheckBox::toggled, this, [this](bool checked) {
        checker_.set_automatic_checks_enabled(checked);
    });
    connect(channel_, &QComboBox::currentIndexChanged, this, [this](int index) {
        const auto channel = static_cast<update::Channel>(channel_->itemData(index).toInt());
        checker_.set_channel(channel);
    });
    connect(load_xmp_calibration_, &QCheckBox::toggled, this, [this](bool checked) {
        settings_.setValue(QString::fromLatin1(kLoadXmpCalibrationKey), checked);
    });
    connect(check_now_, &QPushButton::clicked, this, &PreferencesDialog::check_requested);
    connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::accept);
    connect(tabs_, &QTabWidget::currentChanged, this, [this](int index) { on_tab_changed(index); });

    loading_ = false;
}

QWidget* PreferencesDialog::build_general_tab() {
    auto* page = new QWidget(this);
    page->setObjectName(QStringLiteral("preferences.general"));
    auto* layout = new QVBoxLayout(page);

    auto* form = new QFormLayout();
    language_ = new QComboBox(page);
    language_->setObjectName(QStringLiteral("preferences.language"));
    language_->addItem(tr("System default"), QString());
    language_->addItem(QStringLiteral("English"), QStringLiteral("en"));
    for (const QString& code : Translations::available_locales()) {
        if (code != QLatin1String("en")) {
            language_->addItem(language_label(code), code);
        }
    }
    int language_index = language_->findData(prefs_.language);
    if (language_index < 0) {
        language_->addItem(prefs_.language, prefs_.language);
        language_index = language_->count() - 1;
    }
    language_->setCurrentIndex(language_index);
    language_->setToolTip(tr("Takes effect the next time alphashape starts."));
    form->addRow(tr("Language:"), language_);

    theme_ = new QComboBox(page);
    theme_->setObjectName(QStringLiteral("preferences.theme"));
    theme_->addItem(tr("Dark"), static_cast<int>(ThemeMode::Dark));
    theme_->addItem(tr("Light"), static_cast<int>(ThemeMode::Light));
    const auto stored_theme =
        theme_from_name(settings_.value(QString::fromLatin1(kThemeKey)).toString().toStdString());
    theme_->setCurrentIndex(
        theme_->findData(static_cast<int>(stored_theme.value_or(ThemeMode::Dark))));
    form->addRow(tr("Theme:"), theme_);

    recent_count_ = new QSpinBox(page);
    recent_count_->setObjectName(QStringLiteral("preferences.recent_count"));
    recent_count_->setRange(Preferences::kMinRecent, Preferences::kMaxRecent);
    recent_count_->setValue(prefs_.recent_count);
    form->addRow(tr("Recent projects to remember:"), recent_count_);

    undo_depth_ = new QSpinBox(page);
    undo_depth_->setObjectName(QStringLiteral("preferences.undo_depth"));
    undo_depth_->setRange(Preferences::kMinUndoEntries, Preferences::kMaxUndoEntries);
    undo_depth_->setValue(prefs_.undo_depth);
    form->addRow(tr("Undo steps to keep:"), undo_depth_);
    layout->addLayout(form);

    auto* heading = new QLabel(tr("Updates"), page);
    heading->setObjectName(QStringLiteral("preferences.updates_heading"));
    layout->addWidget(heading);

    auto* updates = new QFormLayout();
    auto_check_ = new QCheckBox(tr("Automatically check for updates"), page);
    auto_check_->setObjectName(QStringLiteral("preferences.auto_updates"));
    auto_check_->setChecked(checker_.automatic_checks_enabled());
    updates->addRow(auto_check_);

    channel_ = new QComboBox(page);
    channel_->setObjectName(QStringLiteral("preferences.channel"));
    channel_->addItem(tr("Stable"), static_cast<int>(update::Channel::Stable));
    channel_->addItem(tr("Include pre-releases"),
                      static_cast<int>(update::Channel::Prerelease));
    channel_->setCurrentIndex(
        channel_->findData(static_cast<int>(checker_.channel())));
    updates->addRow(tr("Channel:"), channel_);
    layout->addLayout(updates);

    auto* privacy = new QLabel(
        tr("Checks contact github.com only: one request for the public release list, and "
           "the installer download when you approve it. No usage data is sent."),
        page);
    privacy->setObjectName(QStringLiteral("preferences.privacy"));
    privacy->setWordWrap(true);
    layout->addWidget(privacy);

    check_now_ = new QPushButton(tr("Check Now"), page);
    check_now_->setObjectName(QStringLiteral("preferences.check_now"));
    layout->addWidget(check_now_);

    auto* photos_heading = new QLabel(tr("Photos"), page);
    photos_heading->setObjectName(QStringLiteral("preferences.photos_heading"));
    layout->addWidget(photos_heading);

    load_xmp_calibration_ =
        new QCheckBox(tr("Load the DJI XMP lens calibration when adding photos"), page);
    load_xmp_calibration_->setObjectName(QStringLiteral("preferences.load_xmp_calibration"));
    load_xmp_calibration_->setToolTip(
        tr("Seed each sensor's initial calibration from the DJI factory lens calibration "
           "(DewarpData) in the photo's XMP. On by default; when it is off, or a photo "
           "carries no such calibration, the EXIF focal length is used instead."));
    load_xmp_calibration_->setChecked(
        settings_.value(QString::fromLatin1(kLoadXmpCalibrationKey), true).toBool());
    layout->addWidget(load_xmp_calibration_);
    layout->addStretch(1);

    const auto changed = [this]() { commit(); };
    connect(language_, &QComboBox::currentIndexChanged, this, changed);
    connect(recent_count_, qOverload<int>(&QSpinBox::valueChanged), this, changed);
    connect(undo_depth_, qOverload<int>(&QSpinBox::valueChanged), this, changed);
    connect(theme_, &QComboBox::currentIndexChanged, this, [this](int index) {
        if (!loading_) {
            Q_EMIT theme_requested(static_cast<ThemeMode>(theme_->itemData(index).toInt()));
        }
    });
    return page;
}

QWidget* PreferencesDialog::build_gpu_tab() {
    auto* page = new QWidget(this);
    page->setObjectName(QStringLiteral("preferences.gpu"));
    auto* layout = new QVBoxLayout(page);
    layout->addWidget(new QLabel(tr("Processing may use the checked devices:"), page));

    gpu_list_ = new QListWidget(page);
    gpu_list_->setObjectName(QStringLiteral("preferences.gpu_devices"));
    gpu_list_->setAccessibleName(tr("GPU devices"));
    auto* waiting = new QListWidgetItem(tr("Looking for devices..."), gpu_list_);
    waiting->setFlags(Qt::NoItemFlags);
    layout->addWidget(gpu_list_, 1);

    gpu_note_ = new QLabel(page);
    gpu_note_->setObjectName(QStringLiteral("preferences.gpu_note"));
    gpu_note_->setWordWrap(true);
    layout->addWidget(gpu_note_);
    update_gpu_note();

    connect(gpu_list_, &QListWidget::itemChanged, this, [this](QListWidgetItem*) {
        if (loading_ || !gpu_loaded_) {
            return;
        }
        const int count = std::min(gpu_list_->count(), 64);
        std::uint64_t mask = prefs_.gpu_mask;
        for (int i = 0; i < count; ++i) {
            const QListWidgetItem* item = gpu_list_->item(i);
            if (!item->flags().testFlag(Qt::ItemIsUserCheckable)) {
                continue;
            }
            const std::uint64_t bit = std::uint64_t{1} << static_cast<unsigned>(i);
            if (item->checkState() == Qt::Checked) {
                mask |= bit;
            } else {
                mask &= ~bit;
            }
        }
        prefs_.gpu_mask = mask;
        update_gpu_note();
        commit();
    });
    return page;
}

QWidget* PreferencesDialog::build_network_tab() {
    network_tab_ = new QWidget(this);
    network_tab_->setObjectName(QStringLiteral("preferences.network"));
    auto* layout = new QVBoxLayout(network_tab_);
    auto* note = new QLabel(tr("Network processing arrives with distributed processing. The "
                               "settings below are shown for reference and cannot be changed "
                               "yet."),
                            network_tab_);
    note->setObjectName(QStringLiteral("preferences.network_note"));
    note->setWordWrap(true);
    layout->addWidget(note);

    auto* form = new QFormLayout();
    auto* host = new QLineEdit(network_tab_);
    host->setObjectName(QStringLiteral("preferences.network_host"));
    host->setPlaceholderText(tr("Host"));
    auto* port = new QSpinBox(network_tab_);
    port->setObjectName(QStringLiteral("preferences.network_port"));
    port->setRange(1, 65535);
    port->setValue(5653);
    auto* priority = new QSpinBox(network_tab_);
    priority->setObjectName(QStringLiteral("preferences.network_priority"));
    priority->setRange(-3, 3);
    form->addRow(tr("Host:"), host);
    form->addRow(tr("Port:"), port);
    form->addRow(tr("Priority:"), priority);
    layout->addLayout(form);
    layout->addStretch(1);

    // Only the controls are disabled: the explanation must stay readable.
    host->setEnabled(false);
    port->setEnabled(false);
    priority->setEnabled(false);
    return network_tab_;
}

QWidget* PreferencesDialog::build_appearance_tab() {
    auto* page = new QWidget(this);
    page->setObjectName(QStringLiteral("preferences.appearance"));
    auto* form = new QFormLayout(page);

    font_scale_ = new QDoubleSpinBox(page);
    font_scale_->setObjectName(QStringLiteral("preferences.font_scale"));
    font_scale_->setRange(Preferences::kMinFontScale, Preferences::kMaxFontScale);
    font_scale_->setSingleStep(0.05);
    font_scale_->setDecimals(2);
    font_scale_->setValue(prefs_.font_scale);
    form->addRow(tr("Font scale:"), font_scale_);

    icon_size_ = new QSpinBox(page);
    icon_size_->setObjectName(QStringLiteral("preferences.icon_size"));
    icon_size_->setRange(Preferences::kMinIconSize, Preferences::kMaxIconSize);
    icon_size_->setSingleStep(2);
    icon_size_->setSuffix(tr(" px"));
    icon_size_->setValue(prefs_.icon_size);
    form->addRow(tr("Icon size:"), icon_size_);

    const auto changed = [this]() { commit(); };
    connect(font_scale_, qOverload<double>(&QDoubleSpinBox::valueChanged), this, changed);
    connect(icon_size_, qOverload<int>(&QSpinBox::valueChanged), this, changed);
    return page;
}

QWidget* PreferencesDialog::build_navigation_tab() {
    auto* page = new QWidget(this);
    page->setObjectName(QStringLiteral("preferences.navigation"));
    auto* layout = new QVBoxLayout(page);

    swap_left_ = new QCheckBox(tr("Swap the left mouse button between orbit and pan"), page);
    swap_left_->setObjectName(QStringLiteral("preferences.nav_swap_left"));
    swap_left_->setChecked(prefs_.swap_left_button);
    layout->addWidget(swap_left_);

    terrain_ = new QCheckBox(tr("Terrain bindings: left drag pans, right drag orbits"), page);
    terrain_->setObjectName(QStringLiteral("preferences.nav_terrain"));
    terrain_->setChecked(prefs_.terrain_bindings);
    layout->addWidget(terrain_);

    auto* form = new QFormLayout();
    wheel_step_ = new QDoubleSpinBox(page);
    wheel_step_->setObjectName(QStringLiteral("preferences.nav_wheel_step"));
    wheel_step_->setRange(Preferences::kMinWheelStep, Preferences::kMaxWheelStep);
    wheel_step_->setSingleStep(0.1);
    wheel_step_->setDecimals(1);
    wheel_step_->setValue(prefs_.wheel_step);
    form->addRow(tr("Zoom steps per wheel notch:"), wheel_step_);
    layout->addLayout(form);
    layout->addStretch(1);

    const auto changed = [this]() { commit(); };
    connect(swap_left_, &QCheckBox::toggled, this, changed);
    connect(terrain_, &QCheckBox::toggled, this, changed);
    connect(wheel_step_, qOverload<double>(&QDoubleSpinBox::valueChanged), this, changed);
    return page;
}

QWidget* PreferencesDialog::build_advanced_tab() {
    auto* page = new QWidget(this);
    page->setObjectName(QStringLiteral("preferences.advanced"));
    auto* form = new QFormLayout(page);

    log_level_ = new QComboBox(page);
    log_level_->setObjectName(QStringLiteral("preferences.log_level"));
    log_level_->addItem(tr("Default"), QString());
    int count = 0;
    const char* const* names = Preferences::log_level_names(&count);
    for (int i = 0; i < count; ++i) {
        log_level_->addItem(QString::fromLatin1(names[i]), QString::fromLatin1(names[i]));
    }
    log_level_->setCurrentIndex(std::max(0, log_level_->findData(prefs_.log_level)));
    form->addRow(tr("Log level:"), log_level_);

    auto* cache_row = new QHBoxLayout();
    cache_dir_ = new QLineEdit(page);
    cache_dir_->setObjectName(QStringLiteral("preferences.cache_dir"));
    cache_dir_->setPlaceholderText(tr("Next to each project"));
    cache_dir_->setText(prefs_.cache_dir);
    cache_dir_->setToolTip(tr("Folder for the undo history's scratch files. Leave empty to keep "
                              "them beside the project."));
    auto* browse = new QPushButton(tr("Browse..."), page);
    browse->setObjectName(QStringLiteral("preferences.cache_browse"));
    cache_row->addWidget(cache_dir_, 1);
    cache_row->addWidget(browse);
    form->addRow(tr("Cache directory:"), cache_row);

    validation_ = new QCheckBox(tr("Enable Vulkan validation layers (slower; for diagnosing GPU "
                                   "problems)"),
                                page);
    validation_->setObjectName(QStringLiteral("preferences.vulkan_validation"));
    validation_->setChecked(prefs_.vulkan_validation);
    form->addRow(validation_);

    python_path_ = new QLineEdit(page);
    python_path_->setObjectName(QStringLiteral("preferences.python_path"));
    python_path_->setPlaceholderText(tr("Folders added to the console's module search path"));
    python_path_->setText(prefs_.python_path);
    form->addRow(tr("Python path:"), python_path_);

    memory_limit_ = new QSpinBox(page);
    memory_limit_->setObjectName(QStringLiteral("preferences.memory_limit"));
    memory_limit_->setRange(kMinMemoryLimitMb, kMaxMemoryLimitMb);
    memory_limit_->setSingleStep(256);
    memory_limit_->setSuffix(tr(" MB"));
    memory_limit_->setSpecialValueText(tr("Automatic"));
    memory_limit_->setValue(prefs_.memory_limit_mb);
    memory_limit_->setToolTip(tr("The most memory a job may plan to use. Automatic picks a share "
                                 "of the machine's memory. Applies to jobs started after the "
                                 "change."));
    form->addRow(tr("Memory limit:"), memory_limit_);
    memory_note_ = new QLabel(page);
    memory_note_->setObjectName(QStringLiteral("preferences.memory_note"));
    memory_note_->setWordWrap(true);
    if (memory_limit_overridden_by_environment()) {
        memory_note_->setText(
            tr("The environment variable ALPHASHAPE_MEMORY_LIMIT_MB is set to %1 MB and "
               "overrides this setting.")
                .arg(memory_limit_environment_mb()));
    } else if (prefs_.memory_limit_mb == 0) {
        memory_note_->setText(
            tr("Automatic: about %1 on this machine.")
                .arg(QString::fromStdString(platform::format_gb(
                    static_cast<double>(core::default_limit_bytes())))));
    }
    form->addRow(QString(), memory_note_);

    scratch_soft_limit_ = new QSpinBox(page);
    scratch_soft_limit_->setObjectName(QStringLiteral("preferences.scratch_soft_limit"));
    scratch_soft_limit_->setRange(kMinScratchSoftLimitMb, kMaxScratchSoftLimitMb);
    scratch_soft_limit_->setSingleStep(1024);
    scratch_soft_limit_->setSuffix(tr(" MB"));
    scratch_soft_limit_->setValue(prefs_.scratch_soft_limit_mb);
    scratch_soft_limit_->setToolTip(tr("A job whose scratch folder grows past this size logs a "
                                       "warning (it keeps running)."));
    form->addRow(tr("Scratch soft limit:"), scratch_soft_limit_);

    auto* scratch_row = new QHBoxLayout();
    clear_scratch_ = new QPushButton(tr("Clear scratch..."), page);
    clear_scratch_->setObjectName(QStringLiteral("preferences.clear_scratch"));
    clear_scratch_->setToolTip(tr("Remove scratch folders left behind by jobs that no longer "
                                  "run. A running job's folder is never removed."));
    scratch_status_ = new QLabel(page);
    scratch_status_->setObjectName(QStringLiteral("preferences.scratch_status"));
    scratch_row->addWidget(clear_scratch_);
    scratch_row->addWidget(scratch_status_, 1);
    form->addRow(tr("Scratch folders:"), scratch_row);

    connect(memory_limit_, qOverload<int>(&QSpinBox::valueChanged), this, [this]() { commit(); });
    connect(scratch_soft_limit_, qOverload<int>(&QSpinBox::valueChanged), this,
            [this]() { commit(); });
    connect(clear_scratch_, &QPushButton::clicked, this, [this]() {
        const QString title = tr("Clear scratch");
        const QString text = tr("Remove scratch folders left behind by jobs that are no longer "
                                "running? A running job's folder is kept.");
        const bool go = confirm_ ? confirm_(title, text)
                                 : QMessageBox::question(this, title, text) == QMessageBox::Yes;
        if (go) {
            clear_scratch();
        }
    });
    connect(log_level_, &QComboBox::currentIndexChanged, this, [this]() { commit(); });
    connect(cache_dir_, &QLineEdit::editingFinished, this, [this]() { commit(); });
    connect(python_path_, &QLineEdit::editingFinished, this, [this]() { commit(); });
    connect(validation_, &QCheckBox::toggled, this, [this]() { commit(); });
    connect(browse, &QPushButton::clicked, this, [this]() {
        const QString chosen = QFileDialog::getExistingDirectory(this, tr("Cache directory"),
                                                                 cache_dir_->text());
        if (!chosen.isEmpty()) {
            cache_dir_->setText(chosen);
            commit();
        }
    });
    return page;
}

void PreferencesDialog::on_tab_changed(int index) {
    if (index == gpu_tab_index_ && !gpu_loaded_) {
        set_gpu_devices(gpu::enumerate_devices());
    }
}

void PreferencesDialog::set_gpu_devices(const std::vector<gpu::DeviceInfo>& devices) {
    const bool was_loading = loading_;
    loading_ = true;
    gpu_list_->clear();
    if (devices.empty()) {
        auto* none = new QListWidgetItem(tr("No GPU found; processing runs on the CPU."),
                                         gpu_list_);
        none->setFlags(Qt::NoItemFlags);
    }
    for (std::size_t i = 0; i < devices.size(); ++i) {
        const gpu::DeviceInfo& device = devices[i];
        const QString kind = device.software ? tr("software") : device.integrated
                                                                    ? tr("integrated")
                                                                    : tr("discrete");
        auto* item = new QListWidgetItem(
            tr("%1 (%2, %3 GiB device memory)")
                .arg(QString::fromStdString(device.name), kind, gib_text(device.memory_bytes)),
            gpu_list_);
        item->setFlags(Qt::ItemIsEnabled | Qt::ItemIsUserCheckable | Qt::ItemIsSelectable);
        const bool on = i >= 64 || ((prefs_.gpu_mask >> i) & std::uint64_t{1}) != 0;
        item->setCheckState(on ? Qt::Checked : Qt::Unchecked);
    }
    gpu_loaded_ = true;
    loading_ = was_loading;
    update_gpu_note();
}

void PreferencesDialog::update_gpu_note() {
    QString text = tr("A change applies the next time alphashape starts.");
    if (gpu_loaded_ && gpu_list_->count() > 0) {
        bool any = false;
        bool listed = false;
        for (int i = 0; i < gpu_list_->count(); ++i) {
            const QListWidgetItem* item = gpu_list_->item(i);
            if (item->flags().testFlag(Qt::ItemIsUserCheckable)) {
                listed = true;
                any = any || item->checkState() == Qt::Checked;
            }
        }
        if (listed && !any) {
            text += QLatin1Char(' ') +
                    tr("Every device is switched off, so GPU-accelerated steps run on the CPU.");
        }
    }
    gpu_note_->setText(text);
}

std::size_t PreferencesDialog::clear_scratch() {
    // Ten minutes of quiet first: a folder a job is creating right now has no pid file for a
    // moment, and one that old with no live owner is a leftover.
    constexpr std::chrono::seconds kQuiet(600);
    const std::vector<std::filesystem::path> parents =
        scratch_parents_ ? scratch_parents_()
                         : std::vector<std::filesystem::path>{system_scratch_parent()};
    std::size_t removed = 0;
    for (const std::filesystem::path& parent : parents) {
        // An explicit clear also removes the trees of interrupted resumable jobs (resume_keep 0):
        // the user asked for the space back.
        removed += purge_stale_scratch(parent, kQuiet, std::chrono::seconds(0));
    }
    scratch_status_->setText(removed == 0 ? tr("No stale scratch folders found.")
                                          : tr("Removed %n stale scratch folder(s).", nullptr,
                                               static_cast<int>(removed)));
    return removed;
}

void PreferencesDialog::commit() {
    if (loading_) {
        return;
    }
    prefs_.language = language_->currentData().toString();
    prefs_.recent_count = recent_count_->value();
    prefs_.undo_depth = undo_depth_->value();
    prefs_.font_scale = font_scale_->value();
    prefs_.icon_size = icon_size_->value();
    prefs_.swap_left_button = swap_left_->isChecked();
    prefs_.terrain_bindings = terrain_->isChecked();
    prefs_.wheel_step = wheel_step_->value();
    prefs_.log_level = log_level_->currentData().toString();
    prefs_.cache_dir = cache_dir_->text().trimmed();
    prefs_.vulkan_validation = validation_->isChecked();
    prefs_.python_path = python_path_->text().trimmed();
    prefs_.memory_limit_mb = memory_limit_->value();
    prefs_.scratch_soft_limit_mb = scratch_soft_limit_->value();
    prefs_.store(settings_);
    settings_.sync();
    // The mask is process-wide state of the GPU layer; every other value is applied by
    // whoever listens to preferences_changed().
    gpu::set_device_mask(prefs_.gpu_mask);
    Q_EMIT preferences_changed(prefs_);
}

}  // namespace alphashape::gui
