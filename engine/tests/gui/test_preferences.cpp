// PreferencesTest.* and Translations.*: the Preferences dialog (WP-14.20), the settings it
// stores, what GuiApp does with them, and the translation mechanism. Offscreen, no modal dialogs.

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <QAction>
#include <QCheckBox>
#include <QComboBox>
#include <QCoreApplication>
#include <QDir>
#include <QDoubleSpinBox>
#include <QFile>
#include <QKeySequence>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QMenuBar>
#include <QSettings>
#include <QSpinBox>
#include <QTemporaryDir>
#include <QTabWidget>
#include <QtGlobal>

#include "apps/gui/preferences.hpp"
#include "apps/gui/preferences_dialog.hpp"
#include "apps/gui/translations.hpp"
#include "apps/gui/update_source.hpp"
#include "base/utils/log.hpp"
#include "gpu/gpu.hpp"
#include "harness.hpp"
#include "../perf_gate.hpp"

using namespace alphashape;
using namespace alphashape::gui;
using alphashape::gui::testing::GuiTest;
using alphashape::gui::testing::pump;

namespace {

/// Restores process-wide state a preferences test may change: the GPU device mask and the
/// installed translator.
class ProcessStateGuard {
public:
    ProcessStateGuard() : mask_(gpu::device_mask()), level_(Log::level()) {}
    ~ProcessStateGuard() {
        gpu::set_device_mask(mask_);
        Log::set_level(level_);
        qunsetenv("ALPHASHAPE_GPU_VALIDATION");
        Translations::install(QStringLiteral("en"));
    }
    ProcessStateGuard(const ProcessStateGuard&) = delete;
    ProcessStateGuard& operator=(const ProcessStateGuard&) = delete;

private:
    std::uint64_t mask_;
    LogLevel level_;
};

class PreferencesTest : public GuiTest {
protected:
    /// A dialog over the running app's settings whose changes reach the app, the way the
    /// window wires it.
    std::unique_ptr<PreferencesDialog> open_dialog() {
        auto dialog =
            std::make_unique<PreferencesDialog>(window().update_checker(), app().settings());
        QObject::connect(dialog.get(), &PreferencesDialog::preferences_changed,
                         [this](const Preferences& prefs) { app().apply_preferences(prefs); });
        return dialog;
    }
};

gpu::DeviceInfo make_device(const char* name, bool integrated, bool software,
                            std::uint64_t memory) {
    gpu::DeviceInfo info;
    info.name = name;
    info.integrated = integrated;
    info.software = software;
    info.memory_bytes = memory;
    return info;
}

}  // namespace

TEST_F(PreferencesTest, HasTheTabsInOrder) {
    auto dialog = open_dialog();
    QStringList titles;
    for (int i = 0; i < dialog->tabs()->count(); ++i) {
        titles << dialog->tabs()->tabText(i);
    }
    EXPECT_EQ(titles, (QStringList{"General", "GPU", "Network", "Appearance", "Navigation",
                                   "Advanced", "Models"}));
    // The Network tab explains itself and its controls are switched off.
    dialog->tabs()->setCurrentIndex(2);
    const auto* note = dialog->findChild<QLabel*>(QStringLiteral("preferences.network_note"));
    ASSERT_NE(note, nullptr);
    EXPECT_TRUE(note->text().contains(QStringLiteral("distributed processing")));
    EXPECT_FALSE(dialog->findChild<QLineEdit*>(QStringLiteral("preferences.network_host"))
                     ->isEnabled());
    EXPECT_FALSE(dialog->findChild<QSpinBox*>(QStringLiteral("preferences.network_port"))
                     ->isEnabled());
}

TEST_F(PreferencesTest, PersistAcrossRestart) {
    ProcessStateGuard guard;
    {
        auto dialog = open_dialog();
        dialog->undo_depth()->setValue(42);
        dialog->recent_count()->setValue(3);
        dialog->icon_size()->setValue(24);
        dialog->swap_left_button()->setChecked(true);
        dialog->terrain_bindings()->setChecked(true);
        dialog->wheel_step()->setValue(2.5);
        dialog->vulkan_validation()->setChecked(true);
        dialog->log_level()->setCurrentIndex(dialog->log_level()->findData(QStringLiteral("warn")));
        dialog->cache_dir()->setText(scratch(QStringLiteral("cache")));
        dialog->python_path()->setText(QStringLiteral("/opt/site-a:/opt/site-b"));
        // Line edits store when editing finishes.
        Q_EMIT dialog->cache_dir()->editingFinished();
        Q_EMIT dialog->python_path()->editingFinished();
    }
    EXPECT_EQ(app().preferences().undo_depth, 42);
    EXPECT_EQ(app().undo_stack().max_depth(), 42U);

    rebuild(/*reset_settings=*/false);

    const Preferences& restored = app().preferences();
    EXPECT_EQ(restored.undo_depth, 42);
    EXPECT_EQ(restored.recent_count, 3);
    EXPECT_EQ(restored.icon_size, 24);
    EXPECT_TRUE(restored.swap_left_button);
    EXPECT_TRUE(restored.terrain_bindings);
    EXPECT_DOUBLE_EQ(restored.wheel_step, 2.5);
    EXPECT_TRUE(restored.vulkan_validation);
    EXPECT_EQ(restored.log_level, QStringLiteral("warn"));
    EXPECT_EQ(restored.cache_dir, scratch(QStringLiteral("cache")));
    EXPECT_EQ(restored.python_path, QStringLiteral("/opt/site-a:/opt/site-b"));
    // The start-up application: the stack's depth follows the stored value.
    EXPECT_EQ(app().undo_stack().max_depth(), 42U);

    // A reopened dialog shows what was stored.
    auto reopened = open_dialog();
    EXPECT_EQ(reopened->undo_depth()->value(), 42);
    EXPECT_EQ(reopened->recent_count()->value(), 3);
    EXPECT_TRUE(reopened->swap_left_button()->isChecked());
    EXPECT_DOUBLE_EQ(reopened->wheel_step()->value(), 2.5);
    EXPECT_EQ(reopened->python_path()->text(), QStringLiteral("/opt/site-a:/opt/site-b"));
}

TEST_F(PreferencesTest, RecentLimitTrimsTheList) {
    app().add_recent_file(scratch(QStringLiteral("a.psx")));
    app().add_recent_file(scratch(QStringLiteral("b.psx")));
    app().add_recent_file(scratch(QStringLiteral("c.psx")));
    ASSERT_EQ(app().recent_files().size(), 3);

    Preferences prefs = app().preferences();
    prefs.recent_count = 2;
    app().apply_preferences(prefs);
    EXPECT_EQ(app().recent_files().size(), 2);
    app().add_recent_file(scratch(QStringLiteral("d.psx")));
    EXPECT_EQ(app().recent_files().size(), 2);
    EXPECT_EQ(app().recent_files().first(), QDir::cleanPath(scratch(QStringLiteral("d.psx"))));
}

TEST_F(PreferencesTest, GpuDeviceMaskApplied) {
    ProcessStateGuard guard;
    gpu::set_device_mask(gpu::kAllDevicesMask);

    const std::vector<gpu::DeviceInfo> devices = {
        make_device("Integrated GPU", true, false, 8ULL << 30),
        make_device("Discrete GPU", false, false, 16ULL << 30),
        make_device("CPU driver", false, true, 32ULL << 30),
    };
    auto dialog = open_dialog();
    dialog->set_gpu_devices(devices);
    ASSERT_TRUE(dialog->gpu_devices_loaded());
    ASSERT_EQ(dialog->gpu_devices()->count(), 3);
    for (int i = 0; i < 3; ++i) {
        EXPECT_EQ(dialog->gpu_devices()->item(i)->checkState(), Qt::Checked);
    }
    // Names and memory are shown.
    EXPECT_TRUE(dialog->gpu_devices()->item(1)->text().contains(QStringLiteral("Discrete GPU")));
    EXPECT_TRUE(dialog->gpu_devices()->item(1)->text().contains(QStringLiteral("16.0 GiB")));

    // Switching the discrete card off clears bit 1 in the mask, in the settings and in the
    // GPU layer, and the engine's choice moves to the integrated device.
    dialog->gpu_devices()->item(1)->setCheckState(Qt::Unchecked);
    const std::uint64_t expected = gpu::kAllDevicesMask & ~(std::uint64_t{1} << 1);
    EXPECT_EQ(gpu::device_mask(), expected);
    EXPECT_EQ(Preferences::load(app().settings()).gpu_mask, expected);
    EXPECT_EQ(app().preferences().gpu_mask, expected);
    EXPECT_EQ(gpu::pick_device_for_mask(devices, gpu::device_mask()), std::optional<int>(0));

    // Everything off: no device can be picked, and the note says the CPU takes over.
    dialog->gpu_devices()->item(0)->setCheckState(Qt::Unchecked);
    dialog->gpu_devices()->item(2)->setCheckState(Qt::Unchecked);
    EXPECT_EQ(gpu::pick_device_for_mask(devices, gpu::device_mask()), std::nullopt);
    EXPECT_TRUE(dialog->gpu_note()->text().contains(QStringLiteral("CPU")));

    // A restart applies the stored mask before anything asks for a GPU.
    dialog.reset();
    gpu::set_device_mask(gpu::kAllDevicesMask);
    rebuild(/*reset_settings=*/false);
    EXPECT_EQ(gpu::device_mask() & 0b111U, 0U);
}

TEST_F(PreferencesTest, GpuTabWithoutDevicesSaysSo) {
    ProcessStateGuard guard;
    auto dialog = open_dialog();
    dialog->set_gpu_devices({});
    ASSERT_EQ(dialog->gpu_devices()->count(), 1);
    EXPECT_TRUE(dialog->gpu_devices()->item(0)->text().contains(QStringLiteral("CPU")));
    EXPECT_EQ(gpu::device_mask(), gpu::kAllDevicesMask);
}

TEST_F(PreferencesTest, CorruptSettingsStarts) {
    ProcessStateGuard guard;
    const QString file = scratch(QStringLiteral("corrupt.ini"));
    {
        std::ofstream out(file.toStdString());
        out << "[prefs]\n"
               "undo_depth=banana\n"
               "recent_count=-7\n"
               "gpu_device_mask=not-hex\n"
               "font_scale=nan\n"
               "icon_size=99999\n"
               "language=../../etc/passwd\n"
               "log_level=LOUD\n"
               "nav_wheel_step=0\n"
               "nav_swap_left_button=maybe\n"
               "[shortcuts]\n"
               "action.file.save=@@@\n"
               "[window]\n"
               "geometry=garbage\n"
               "state=garbage\n"
               "%%% not an ini line\n"
               "\x01\x02 binary junk =\n";
    }
    // The loader alone: every field is a usable value.
    {
        const QSettings settings(file, QSettings::IniFormat);
        const Preferences loaded = Preferences::load(settings);
        EXPECT_EQ(loaded.undo_depth, 100);              // unreadable: default
        EXPECT_EQ(loaded.recent_count, Preferences::kMinRecent);  // out of range: clamped
        EXPECT_EQ(loaded.gpu_mask, gpu::kAllDevicesMask);
        EXPECT_DOUBLE_EQ(loaded.font_scale, 1.0);       // NaN: default
        EXPECT_EQ(loaded.icon_size, Preferences::kMaxIconSize);
        EXPECT_TRUE(loaded.language.isEmpty());         // not a locale name
        EXPECT_TRUE(loaded.log_level.isEmpty());
        EXPECT_DOUBLE_EQ(loaded.wheel_step, Preferences::kMinWheelStep);
        EXPECT_FALSE(loaded.swap_left_button);
    }

    // And a whole application starts on that file: window built, shortcut kept, no failure.
    const QByteArray previous = qgetenv("ALPHASHAPE_GUI_SETTINGS_FILE");
    qputenv("ALPHASHAPE_GUI_SETTINGS_FILE", file.toLocal8Bit());
    {
        GuiApp second(Options{});
        MainWindow second_window(second);
        second_window.show();
        pump(30);
        EXPECT_EQ(second.preferences().undo_depth, 100);
        EXPECT_EQ(second.undo_stack().max_depth(), 100U);
        const auto* save = second_window.findChild<QAction*>(QStringLiteral("action.file.save"));
        ASSERT_NE(save, nullptr);
        EXPECT_EQ(save->shortcut(), QKeySequence(QKeySequence::Save));
    }
    qputenv("ALPHASHAPE_GUI_SETTINGS_FILE", previous);
}

TEST_F(PreferencesTest, OpensQuickly) {
    // The first construction pays for the style and font setup; the best of five is the cost
    // the user sees on every later open.
    std::chrono::milliseconds best = std::chrono::milliseconds::max();
    for (int i = 0; i < 5; ++i) {
        const auto start = std::chrono::steady_clock::now();
        auto dialog = open_dialog();
        dialog->show();
        const auto spent = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - start);
        best = std::min(best, spent);
    }
    if (alphashape::test::perf_asserts_enabled()) {
        EXPECT_LE(best.count(), 100);
    }
}

TEST_F(PreferencesTest, LanguageAppliedAtStart) {
    ProcessStateGuard guard;
    Preferences prefs = app().preferences();
    prefs.language = QString::fromLatin1(kPseudoLocale);
    app().apply_preferences(prefs);

    rebuild(/*reset_settings=*/false);
    EXPECT_EQ(Translations::current(), QString::fromLatin1(kPseudoLocale));
    QStringList titles;
    for (QAction* entry : window().menuBar()->actions()) {
        titles << entry->text();
    }
    ASSERT_FALSE(titles.isEmpty());
    EXPECT_EQ(titles.first(), pseudo_localize(QStringLiteral("&File")));
    EXPECT_NE(titles.first(), QStringLiteral("&File"));
}

TEST(Translations, PseudoLocaleLoads) {
    ProcessStateGuard guard;
    const QString source = QStringLiteral("Save changes to %1?");
    EXPECT_EQ(QCoreApplication::translate("MainWindow", "Preferences"), QStringLiteral("Preferences"));

    ASSERT_TRUE(Translations::install(QString::fromLatin1(kPseudoLocale)));
    EXPECT_EQ(Translations::current(), QString::fromLatin1(kPseudoLocale));

    // Every lookup is answered, bracketed and accented.
    const QString translated = QCoreApplication::translate("MainWindow", "Preferences");
    EXPECT_NE(translated, QStringLiteral("Preferences"));
    EXPECT_TRUE(translated.startsWith(QLatin1Char('[')));
    EXPECT_TRUE(translated.endsWith(QLatin1Char(']')));
    EXPECT_EQ(translated, pseudo_localize(QStringLiteral("Preferences")));

    // Placeholders, accelerators and markup survive.
    const QString with_placeholder = pseudo_localize(source);
    EXPECT_TRUE(with_placeholder.contains(QStringLiteral("%1")));
    EXPECT_TRUE(pseudo_localize(QStringLiteral("%n photo(s)")).contains(QStringLiteral("%n")));
    EXPECT_TRUE(pseudo_localize(QStringLiteral("&File")).contains(QLatin1Char('&')));
    const QString markup = pseudo_localize(QStringLiteral("<b>Bold</b> text"));
    EXPECT_TRUE(markup.contains(QStringLiteral("<b>")));
    EXPECT_TRUE(markup.contains(QStringLiteral("</b>")));
    EXPECT_EQ(pseudo_localize(QString()), QString());

    // Widgets built now speak the pseudo-locale: the dialog reads its strings through tr().
    QTemporaryDir scratch_dir;
    ASSERT_TRUE(scratch_dir.isValid());
    QSettings settings(QDir(scratch_dir.path()).filePath(QStringLiteral("pseudo.ini")),
                       QSettings::IniFormat);
    UpdateChecker checker(settings, std::make_unique<NetworkUpdateSource>());
    PreferencesDialog dialog(checker, settings);
    EXPECT_EQ(dialog.windowTitle(), pseudo_localize(QStringLiteral("Preferences")));
    EXPECT_EQ(dialog.tabs()->tabText(0), pseudo_localize(QStringLiteral("General")));

    // Removing it restores the source language.
    EXPECT_FALSE(Translations::install(QStringLiteral("en")));
    EXPECT_EQ(Translations::current(), QString());
    EXPECT_EQ(QCoreApplication::translate("MainWindow", "Preferences"), QStringLiteral("Preferences"));
}

TEST(Translations, MissingCatalogueKeepsEnglish) {
    ProcessStateGuard guard;
    EXPECT_FALSE(Translations::install(QStringLiteral("xx_YY")));
    EXPECT_EQ(Translations::current(), QString());
    EXPECT_EQ(QCoreApplication::translate("MainWindow", "Preferences"), QStringLiteral("Preferences"));
    EXPECT_TRUE(Translations::available_locales().contains(QStringLiteral("en")));
}
