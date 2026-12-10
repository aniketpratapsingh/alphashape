// Accessibility.*: the accessibility baseline of the main window (M14 section 4.12, WP-14.23).
//
//   NamesPresent              every dock, pane, tab bar, table, tool button, text field and the
//                             viewport has a non-empty accessible name; the viewport is a Canvas.
//   ContrastAA                text/background token pairs reach 4.5:1 in both themes (WCAG 2.1),
//                             for an explicit table of pairs and for every pair the style sheet
//                             template actually uses.
//   MenusKeyboardReachable    every top-level menu has a unique mnemonic and every visible entry
//                             has a label; entries are reachable with the arrow keys.
//   FocusOrder                Tab walks menu -> Workspace -> centre -> Photos -> right dock ->
//                             status; F6 cycles panes; Ctrl+Tab cycles the centre tabs.
//   ShortcutDocUpToDate       engine/docs/gui-keyboard-map.md lists exactly the shortcuts the
//                             window defines.
//
// Qt's own widgets (scroll bars, the line edit inside a spin box, ...) are accepted with the
// names Qt gives them: needs_name() excludes them, and the test lists no custom exception.

#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>

#include <QAbstractButton>
#include <QApplication>
#include <QAccessible>
#include <QAccessibleInterface>
#include <QAction>
#include <QColor>
#include <QDockWidget>
#include <QFile>
#include <QHash>
#include <QJsonDocument>
#include <QJsonObject>
#include <QMenu>
#include <QMenuBar>
#include <QMetaObject>
#include <QRegularExpression>
#include <QSet>
#include <QShortcut>
#include <QStatusBar>
#include <QTabWidget>
#include <QWidget>

#include "apps/gui/accessibility.hpp"
#include "apps/gui/photo_view.hpp"
#include "apps/gui/start_screen.hpp"
#include "apps/gui/viewer/viewport_widget.hpp"
#include "common/commands/model_commands.hpp"
#include "common/core/document.hpp"
#include "common/tasks/params.hpp"
#include "common/tasks/registry.hpp"
#include "contrast_check.hpp"
#include "harness.hpp"
#include "hold_task.hpp"

using namespace alphashape;
using namespace alphashape::gui;
using alphashape::gui::testing::contrast_ratio;
using alphashape::gui::testing::Gate;
using alphashape::gui::testing::GuiTest;
using alphashape::gui::testing::HoldTask;
using alphashape::gui::testing::kNormalTextMinimum;
using alphashape::gui::testing::pump;
using alphashape::gui::testing::pump_until;
using alphashape::gui::testing::resolve_token;

namespace {

class Accessibility : public GuiTest {
protected:
    /// Open a project (one chunk) so the centre shows the Model / Photo tabs, not the launcher.
    void open_project_page() {
        app().execute(make_add_chunk_command(app().document().workspace(), "Chunk", -1));
        show_window();
        pump(50);
        ASSERT_FALSE(window().showing_start_screen());
    }

    static QString name_of(QWidget* widget) {
        QAccessibleInterface* iface = QAccessible::queryAccessibleInterface(widget);
        return iface != nullptr ? iface->text(QAccessible::Name) : QString();
    }
};

QString repo_file(const char* relative) {
    return QStringLiteral(ALPHASHAPE_REPO_ROOT "/") + QString::fromLatin1(relative);
}

QByteArray read_all(const QString& path) {
    QFile file(path);
    EXPECT_TRUE(file.open(QIODevice::ReadOnly)) << path.toStdString();
    return file.readAll().replace("\r\n", "\n");
}

// --- NamesPresent ----------------------------------------------------------------------------

void check_every_named_widget(GuiTest* /*fixture*/, MainWindow& window, int* checked) {
    for (QWidget* widget : window.findChildren<QWidget*>()) {
        if (!AccessibilityController::needs_name(widget)) {
            continue;
        }
        ++*checked;
        QAccessibleInterface* iface = QAccessible::queryAccessibleInterface(widget);
        ASSERT_NE(iface, nullptr) << widget->metaObject()->className();
        EXPECT_FALSE(iface->text(QAccessible::Name).trimmed().isEmpty())
            << "unnamed " << widget->metaObject()->className() << " '"
            << widget->objectName().toStdString() << "'";
    }
}

TEST_F(Accessibility, NamesPresent) {
    // The launcher page first: its buttons and lists are named too.
    show_window();
    pump(50);
    ASSERT_TRUE(window().showing_start_screen());
    int checked = 0;
    check_every_named_widget(this, window(), &checked);
    EXPECT_FALSE(window().start_screen()->accessibleName().isEmpty());

    open_project_page();
    check_every_named_widget(this, window(), &checked);
    EXPECT_GT(checked, 10);

    // Docks and the panes inside them.
    const QList<QDockWidget*> docks = window().findChildren<QDockWidget*>();
    EXPECT_GE(docks.size(), 5);
    QSet<QString> dock_names;
    for (QDockWidget* dock : docks) {
        EXPECT_FALSE(dock->accessibleName().isEmpty()) << dock->objectName().toStdString();
        EXPECT_FALSE(name_of(dock).isEmpty()) << dock->objectName().toStdString();
        ASSERT_NE(dock->widget(), nullptr);
        EXPECT_FALSE(dock->widget()->accessibleName().isEmpty())
            << "pane in " << dock->objectName().toStdString();
        dock_names.insert(dock->accessibleName());
        // The title bar's close button is how a pane is toggled off from the keyboard.
        if (auto* close = dock->findChild<QAbstractButton*>(
                QStringLiteral("qt_dockwidget_closebutton"))) {
            EXPECT_EQ(close->accessibleName(), QStringLiteral("Toggle ") + dock->windowTitle());
        }
    }
    EXPECT_EQ(dock_names.size(), docks.size()) << "two docks share an accessible name";

    // The viewport: named, a Canvas, and its description follows the projection.
    ViewportWidget* viewport = window().viewport();
    EXPECT_FALSE(viewport->accessibleName().isEmpty());
    QAccessibleInterface* viewport_iface = QAccessible::queryAccessibleInterface(viewport);
    ASSERT_NE(viewport_iface, nullptr);
    EXPECT_EQ(viewport_iface->role(), QAccessible::Canvas);
    EXPECT_FALSE(viewport_iface->text(QAccessible::Name).isEmpty());
    EXPECT_TRUE(viewport_iface->text(QAccessible::Description)
                    .contains(QStringLiteral("Projection: perspective")));
    viewport->set_orthographic(true);
    EXPECT_TRUE(viewport_iface->text(QAccessible::Description)
                    .contains(QStringLiteral("Projection: orthographic")));

    // The rest of the chrome.
    EXPECT_FALSE(window().menuBar()->accessibleName().isEmpty());
    EXPECT_FALSE(window().statusBar()->accessibleName().isEmpty());
    EXPECT_FALSE(window().central_tabs()->accessibleName().isEmpty());
    EXPECT_FALSE(window().photo_view()->accessibleName().isEmpty());
    for (const char* name : {"status.jobs", "status.progress", "status.cancel"}) {
        auto* widget = window().findChild<QWidget*>(QString::fromLatin1(name));
        ASSERT_NE(widget, nullptr) << name;
        EXPECT_FALSE(widget->accessibleName().isEmpty()) << name;
    }
    EXPECT_TRUE(warnings().empty()) << warnings().text();
}

TEST_F(Accessibility, NamesSurviveLayoutChanges) {
    // Qt creates the dock tab bars itself, after the window's constructor; the controller must
    // name them when they appear.
    open_project_page();
    window().reset_layout();
    pump(50);
    int checked = 0;
    check_every_named_widget(this, window(), &checked);
    EXPECT_GT(checked, 10);
}

// --- ContrastAA ------------------------------------------------------------------------------

struct TokenPair {
    const char* text;
    const char* surface;
};

// Text on a surface, as the style sheets use them. Disabled text is exempt (WCAG 1.4.3 excludes
// inactive components), so text.disabled is not here.
const TokenPair kPairs[] = {
    {"text.primary", "surface.app"},       {"text.primary", "surface.panel"},
    {"text.primary", "surface.raised"},    {"text.primary", "surface.overlay"},
    {"text.primary", "surface.sunken"},    {"text.primary", "selection.bg"},
    {"text.secondary", "surface.app"},     {"text.secondary", "surface.panel"},
    {"text.secondary", "surface.raised"},  {"text.secondary", "surface.overlay"},
    {"text.secondary", "surface.sunken"},  {"text.secondary", "selection.bg"},
    {"text.link", "surface.app"},          {"text.link", "surface.panel"},
    {"text.link", "surface.raised"},       {"text.link", "surface.overlay"},
    {"text.link", "surface.sunken"},       {"accent.text", "surface.app"},
    {"accent.text", "surface.panel"},      {"accent.text", "surface.raised"},
    {"accent.text", "surface.overlay"},    {"accent.text", "surface.sunken"},
    {"accent.text", "accent.subtle"},      {"accent.onAccent", "accent.base"},
    {"status.success", "surface.app"},     {"status.success", "surface.panel"},
    {"status.success", "surface.raised"},  {"status.success", "surface.overlay"},
    {"status.success", "status.successBg"},
    {"status.warning", "surface.app"},     {"status.warning", "surface.panel"},
    {"status.warning", "surface.raised"},  {"status.warning", "surface.overlay"},
    {"status.warning", "status.warningBg"},
    {"status.error", "surface.app"},       {"status.error", "surface.panel"},
    {"status.error", "surface.raised"},    {"status.error", "surface.overlay"},
    {"status.error", "status.errorBg"},
    {"status.info", "surface.app"},        {"status.info", "surface.panel"},
    {"status.info", "surface.raised"},     {"status.info", "surface.overlay"},
    {"status.info", "status.infoBg"},
    {"status.processing", "surface.app"},  {"status.processing", "surface.panel"},
    {"status.processing", "surface.raised"},
    {"status.processing", "surface.overlay"},
    {"status.processing", "status.processingBg"},
};

TEST_F(Accessibility, ContrastAA) {
    const QJsonObject tokens =
        QJsonDocument::fromJson(read_all(repo_file("design/system/tokens.json"))).object();
    const QJsonObject color = tokens.value(QStringLiteral("color")).toObject();
    ASSERT_FALSE(color.isEmpty());

    for (const char* mode : {"dark", "light"}) {
        const QJsonObject theme = color.value(QString::fromLatin1(mode)).toObject();
        ASSERT_FALSE(theme.isEmpty()) << mode;

        // 1. The explicit table.
        for (const TokenPair& pair : kPairs) {
            const QColor text = resolve_token(theme, QString::fromLatin1(pair.text));
            const QColor surface = resolve_token(theme, QString::fromLatin1(pair.surface));
            ASSERT_TRUE(text.isValid() && surface.isValid())
                << mode << ": " << pair.text << " on " << pair.surface;
            EXPECT_GE(contrast_ratio(text, surface), kNormalTextMinimum)
                << mode << ": " << pair.text << " on " << pair.surface;
        }

        // 2. The viewport's own toolbar and card.
        const QJsonObject viewport =
            color.value(QStringLiteral("viewport")).toObject().value(QString::fromLatin1(mode))
                .toObject();
        ASSERT_FALSE(viewport.isEmpty()) << mode;
        const QJsonObject toolbar = viewport.value(QStringLiteral("toolbar")).toObject();
        EXPECT_GE(contrast_ratio(QColor(toolbar.value(QStringLiteral("text")).toString()),
                                 QColor(toolbar.value(QStringLiteral("bg")).toString())),
                  kNormalTextMinimum)
            << mode << " viewport toolbar";
        const QJsonObject card = viewport.value(QStringLiteral("card")).toObject();
        for (const char* background : {"bg", "bg2"}) {
            const QString bg = card.value(QString::fromLatin1(background)).toString();
            if (bg.isEmpty()) {
                continue;
            }
            for (const char* text : {"text", "secondary", "tertiary"}) {
                EXPECT_GE(contrast_ratio(QColor(card.value(QString::fromLatin1(text)).toString()),
                                         QColor(bg)),
                          kNormalTextMinimum)
                    << mode << " viewport card " << text << " on " << background;
            }
        }

        // 3. Every accent variant (teal, ember, copper) must stay readable too.
        const QJsonObject variants = color.value(QStringLiteral("accentVariants")).toObject();
        const QJsonObject surfaces = theme.value(QStringLiteral("surface")).toObject();
        int variant_count = 0;
        for (auto it = variants.begin(); it != variants.end(); ++it) {
            if (it.key().startsWith(QLatin1Char('_'))) {
                continue;
            }
            ++variant_count;
            const QJsonObject accent = it.value().toObject().value(QString::fromLatin1(mode))
                                           .toObject();
            const QColor base(accent.value(QStringLiteral("base")).toString());
            const QColor on_accent(accent.value(QStringLiteral("onAccent")).toString());
            const QColor text(accent.value(QStringLiteral("text")).toString());
            const QColor subtle(accent.value(QStringLiteral("subtle")).toString());
            const std::string where = mode + std::string(" accent ") + it.key().toStdString();
            EXPECT_GE(contrast_ratio(on_accent, base), kNormalTextMinimum) << where;
            EXPECT_GE(contrast_ratio(text, subtle), kNormalTextMinimum) << where;
            for (const char* surface : {"app", "panel", "raised", "overlay", "sunken"}) {
                EXPECT_GE(contrast_ratio(text, QColor(surfaces.value(QString::fromLatin1(surface))
                                                          .toString())),
                          kNormalTextMinimum)
                    << where << " text on " << surface;
            }
            const QJsonObject status = accent.value(QStringLiteral("status")).toObject();
            for (const char* kind : {"warning", "error"}) {
                const QColor fg(status.value(QString::fromLatin1(kind)).toString());
                EXPECT_GE(contrast_ratio(fg, QColor(status.value(QString::fromLatin1(kind) +
                                                                 QStringLiteral("Bg"))
                                                        .toString())),
                          kNormalTextMinimum)
                    << where << " " << kind << " on its background";
                for (const char* surface : {"app", "panel", "raised", "overlay"}) {
                    EXPECT_GE(contrast_ratio(fg, QColor(surfaces.value(QString::fromLatin1(surface))
                                                            .toString())),
                              kNormalTextMinimum)
                        << where << " " << kind << " on " << surface;
                }
            }
        }
        EXPECT_GE(variant_count, 3) << mode;
    }
}

TEST_F(Accessibility, ContrastOfEveryPairInTheStyleSheet) {
    // The pairs the style sheet template really uses: every rule that sets both `color` and
    // `background-color` to tokens. Disabled states are exempt (inactive components).
    const QJsonObject tokens =
        QJsonDocument::fromJson(read_all(repo_file("design/system/tokens.json"))).object();
    const QJsonObject color = tokens.value(QStringLiteral("color")).toObject();
    QString source = QString::fromUtf8(read_all(repo_file("design/system/alphashape.qss.in")));
    ASSERT_FALSE(source.isEmpty());
    source.remove(QRegularExpression(QStringLiteral("/\\*.*?\\*/"),
                                     QRegularExpression::DotMatchesEverythingOption));

    const QRegularExpression rule(QStringLiteral("([^{}]+)\\{([^{}]*)\\}"));
    const QRegularExpression foreground(QStringLiteral("(?<![-\\w])color:\\s*\\$([\\w.]+)"));
    const QRegularExpression background(
        QStringLiteral("(?<![-\\w])background-color:\\s*\\$([\\w.]+)"));

    int pairs = 0;
    auto matches = rule.globalMatch(source);
    while (matches.hasNext()) {
        const QRegularExpressionMatch match = matches.next();
        const QString selector = match.captured(1).simplified();
        const QString body = match.captured(2);
        if (selector.contains(QStringLiteral("disabled"))) {
            continue;
        }
        const QRegularExpressionMatch fg = foreground.match(body);
        const QRegularExpressionMatch bg = background.match(body);
        if (!fg.hasMatch() || !bg.hasMatch()) {
            continue;
        }
        ++pairs;
        for (const char* mode : {"dark", "light"}) {
            const QJsonObject theme = color.value(QString::fromLatin1(mode)).toObject();
            const QColor text = resolve_token(theme, fg.captured(1));
            const QColor surface = resolve_token(theme, bg.captured(1));
            ASSERT_TRUE(text.isValid() && surface.isValid())
                << selector.toStdString() << ": " << fg.captured(1).toStdString() << " on "
                << bg.captured(1).toStdString();
            EXPECT_GE(contrast_ratio(text, surface), kNormalTextMinimum)
                << mode << ": " << selector.toStdString() << " (" << fg.captured(1).toStdString()
                << " on " << bg.captured(1).toStdString() << ")";
        }
    }
    // The template has well over this many such rules; fewer means the parse broke.
    EXPECT_GE(pairs, 8);
}

TEST_F(Accessibility, ContrastFormulaMatchesWcagReferenceValues) {
    EXPECT_NEAR(contrast_ratio(QColor(Qt::black), QColor(Qt::white)), 21.0, 1e-9);
    EXPECT_NEAR(contrast_ratio(QColor(Qt::white), QColor(Qt::white)), 1.0, 1e-9);
    // #767676 on white is the well-known smallest grey that still passes 4.5:1.
    EXPECT_GE(contrast_ratio(QColor(0x76, 0x76, 0x76), QColor(Qt::white)), 4.5);
    EXPECT_LT(contrast_ratio(QColor(0x77, 0x77, 0x77), QColor(Qt::white)), 4.5);
    EXPECT_NEAR(contrast_ratio(QColor(Qt::white), QColor(Qt::black)),
                contrast_ratio(QColor(Qt::black), QColor(Qt::white)), 1e-12);
}

// --- MenusKeyboardReachable ------------------------------------------------------------------

void walk_menu(QMenu* menu, int depth, int* entries, QStringList* problems) {
    for (QAction* entry : menu->actions()) {
        if (entry->isSeparator() || !entry->isVisible()) {
            continue;
        }
        ++*entries;
        QString text = entry->text();
        text.remove(QLatin1Char('&'));
        if (text.trimmed().isEmpty()) {
            problems->append(QStringLiteral("entry '%1' in menu '%2' has no label")
                                 .arg(entry->objectName(), menu->objectName()));
        }
        if (QMenu* sub = entry->menu()) {
#if !defined(Q_OS_MACOS)  // no menu mnemonics on macOS (see MenusKeyboardReachable)
            if (QKeySequence::mnemonic(entry->text()).isEmpty()) {
                problems->append(QStringLiteral("submenu '%1' has no mnemonic").arg(entry->text()));
            }
#endif
            if (depth < 4) {
                walk_menu(sub, depth + 1, entries, problems);
            }
        }
    }
}

TEST_F(Accessibility, MenusKeyboardReachable) {
    open_project_page();
    [[maybe_unused]] QSet<QKeySequence> mnemonics;
    int menus = 0;
    int entries = 0;
    QStringList problems;
    for (QAction* top : window().menuBar()->actions()) {
        QMenu* menu = top->menu();
        ASSERT_NE(menu, nullptr) << top->text().toStdString();
        ++menus;
        // Alt+<letter> opens it: a mnemonic must exist and be unique in the bar.
        // macOS has no menu mnemonics (Qt returns an empty sequence there by design); the
        // menu bar is reached through the system's own keyboard navigation instead.
#if !defined(Q_OS_MACOS)
        const QKeySequence mnemonic = QKeySequence::mnemonic(top->text());
        EXPECT_FALSE(mnemonic.isEmpty()) << "menu '" << top->text().toStdString() << "'";
        EXPECT_FALSE(mnemonics.contains(mnemonic))
            << "two menus share the mnemonic of '" << top->text().toStdString() << "'";
        mnemonics.insert(mnemonic);
#endif
        EXPECT_FALSE(menu->actions().isEmpty()) << top->text().toStdString();
        walk_menu(menu, 0, &entries, &problems);
    }
    EXPECT_GE(menus, 6);  // File, Edit, View, Workflow, Tools, Help
    EXPECT_GT(entries, 30);
    EXPECT_TRUE(problems.isEmpty()) << problems.join(QLatin1Char('\n')).toStdString();
    // The menu bar can take keyboard focus (F10 / Alt on platforms with a visible bar).
    EXPECT_FALSE(window().menuBar()->accessibleName().isEmpty());
}

// --- FocusOrder ------------------------------------------------------------------------------

int leader_index(const QList<QWidget*>& chain, const QWidget* container) {
    for (int i = 0; i < static_cast<int>(chain.size()); ++i) {
        if (chain.at(i) == container || container->isAncestorOf(chain.at(i))) {
            return i;
        }
    }
    return -1;
}

TEST_F(Accessibility, FocusOrder) {
    open_project_page();
    AccessibilityController& a11y = window().accessibility();

    // The chain's leaders, in the order the spec names them.
    const QList<QWidget*> chain = a11y.focus_chain();
    ASSERT_GE(chain.size(), 5);
    QDockWidget* workspace = dock(QStringLiteral("dock.workspace"));
    QDockWidget* photos = dock(QStringLiteral("dock.photos"));
    QDockWidget* properties = dock(QStringLiteral("dock.properties"));
    ASSERT_NE(workspace, nullptr);
    ASSERT_NE(photos, nullptr);
    ASSERT_NE(properties, nullptr);
    const int i_workspace = leader_index(chain, workspace);
    const int i_centre = leader_index(chain, window().central_tabs());
    const int i_photos = leader_index(chain, photos);
    const int i_right = leader_index(chain, properties);
    const int i_status = leader_index(chain, window().statusBar());
    ASSERT_GE(i_workspace, 0);
    ASSERT_GE(i_centre, 0);
    ASSERT_GE(i_photos, 0);
    ASSERT_GE(i_right, 0);
    ASSERT_GE(i_status, 0);
    EXPECT_LT(i_workspace, i_centre);
    EXPECT_LT(i_centre, i_photos);
    EXPECT_LT(i_photos, i_right);
    EXPECT_LT(i_right, i_status);
    // A menu bar that takes Tab focus comes first.
    if (leader_index(chain, window().menuBar()) >= 0) {
        EXPECT_EQ(leader_index(chain, window().menuBar()), 0);
        EXPECT_LT(0, i_workspace);
    }

    // Qt's own chain agrees: walking nextInFocusChain from the first leader meets the leaders
    // in this order.
    QList<int> seen;
    QWidget* start = chain.first();
    QWidget* walker = start;
    for (int step = 0; step < 20000; ++step) {
        const qsizetype index = chain.indexOf(walker);
        if (index >= 0) {
            seen.append(static_cast<int>(index));
        }
        walker = walker->nextInFocusChain();
        if (walker == start) {
            break;
        }
    }
    ASSERT_EQ(seen.size(), static_cast<int>(chain.size()));
    for (int i = 0; i < static_cast<int>(seen.size()); ++i) {
        EXPECT_EQ(seen.at(i), i) << "leader " << i << " is out of order in the Tab chain";
    }
    EXPECT_TRUE(warnings().empty()) << warnings().text();
}

TEST_F(Accessibility, F6CyclesPanesBothWays) {
    open_project_page();
    AccessibilityController& a11y = window().accessibility();
    const QList<QWidget*> ring = a11y.pane_ring();
    ASSERT_GE(ring.size(), 5);
    EXPECT_TRUE(dock(QStringLiteral("dock.workspace"))->isAncestorOf(ring.first()));
    EXPECT_EQ(ring.last(), window().statusBar());
    EXPECT_TRUE(ring.contains(window().central_tabs()->currentWidget()));

    // Make the window the active one the way a user would, so focus changes are not deferred
    // by the platform (Windows activates asynchronously).
    // No raise(): the offscreen plugin warns that it does not support it, and the test
    // fails on any warning.
    window().activateWindow();
    pump_until([&]() { return window().isActiveWindow(); }, 3000);
    pump(50);
#if defined(Q_OS_WIN)
    if (!window().isActiveWindow()) {
        GTEST_SKIP() << "window cannot be activated on this runner";
    }
#endif

    const auto describe = [](const QWidget* w) {
        return w == nullptr ? std::string("null")
                            : std::string(w->metaObject()->className()) + " '" +
                                  w->objectName().toStdString() + "'";
    };
    const int n = static_cast<int>(ring.size());
    // Forward: n steps visit every pane once, in ring order, starting wherever focus was.
    QList<QWidget*> visited;
    for (int i = 0; i < n; ++i) {
        QWidget* target = a11y.cycle_pane(true);
        ASSERT_NE(target, nullptr);
        // Focus lands on the target or, if the target hands it on, a widget inside it.
        QWidget* focused = window().focusWidget();
        EXPECT_TRUE(focused == target || (focused != nullptr && target->isAncestorOf(focused)))
            << "step " << i << ": target " << describe(target) << ", window focus "
            << describe(focused) << ", app focus " << describe(QApplication::focusWidget())
            << ", active window " << describe(QApplication::activeWindow()) << ", ring size " << n;
        visited.append(target);
    }
    const int start = static_cast<int>(ring.indexOf(visited.first()));
    ASSERT_GE(start, 0);
    for (int i = 0; i < n; ++i) {
        EXPECT_EQ(visited.at(i), ring.at((start + i) % n)) << "step " << i;
    }
    // One more wraps to the first; backwards undoes it.
    EXPECT_EQ(a11y.cycle_pane(true), visited.first());
    EXPECT_EQ(a11y.cycle_pane(false), ring.at((start + n - 1) % n));
    EXPECT_EQ(a11y.cycle_pane(false), ring.at((start + n - 2) % n));
    EXPECT_TRUE(warnings().empty()) << warnings().text();
}

TEST_F(Accessibility, CentreTabsCycleAndShortcutsAreBound) {
    // On the launcher page there are no centre tabs to cycle.
    show_window();
    pump(50);
    ASSERT_TRUE(window().showing_start_screen());
    EXPECT_EQ(window().accessibility().cycle_centre_tab(true), -1);

    open_project_page();
    AccessibilityController& a11y = window().accessibility();
    QTabWidget* tabs = window().central_tabs();
    ASSERT_EQ(tabs->count(), 3);
    ASSERT_EQ(tabs->currentIndex(), 0);
    EXPECT_EQ(a11y.cycle_centre_tab(true), 1);
    EXPECT_EQ(tabs->currentIndex(), 1);
    EXPECT_EQ(a11y.cycle_centre_tab(true), 2);
    EXPECT_EQ(tabs->currentIndex(), 2);
    EXPECT_EQ(a11y.cycle_centre_tab(true), 0);  // wraps
    EXPECT_EQ(a11y.cycle_centre_tab(false), 2);
    EXPECT_EQ(tabs->currentIndex(), 2);
    EXPECT_EQ(a11y.cycle_centre_tab(false), 1);
    EXPECT_EQ(a11y.cycle_centre_tab(false), 0);

    // The keys are bound to the same operations (an emitted activated() is the whole path from
    // the shortcut map onwards; the key matching itself is Qt's).
    const auto shortcut = [&](const char* name) {
        auto* found = window().findChild<QShortcut*>(QString::fromLatin1(name));
        EXPECT_NE(found, nullptr) << name;
        return found;
    };
    QShortcut* next_tab = shortcut("shortcut.tab.next");
    QShortcut* previous_tab = shortcut("shortcut.tab.previous");
    QShortcut* next_pane = shortcut("shortcut.pane.next");
    QShortcut* previous_pane = shortcut("shortcut.pane.previous");
    ASSERT_TRUE(next_tab && previous_tab && next_pane && previous_pane);
    EXPECT_EQ(next_tab->key(), AccessibilityController::next_centre_tab_key());
    EXPECT_EQ(previous_tab->key(), AccessibilityController::previous_centre_tab_key());
    EXPECT_EQ(next_pane->key(), QKeySequence(QStringLiteral("F6")));
    EXPECT_EQ(previous_pane->key(), QKeySequence(QStringLiteral("Shift+F6")));

    QMetaObject::invokeMethod(next_tab, "activated");
    EXPECT_EQ(tabs->currentIndex(), 1);
    QMetaObject::invokeMethod(previous_tab, "activated");
    EXPECT_EQ(tabs->currentIndex(), 0);

    const QList<QWidget*> ring = a11y.pane_ring();
    QMetaObject::invokeMethod(next_pane, "activated");
    QWidget* after_next = window().focusWidget();
    ASSERT_NE(after_next, nullptr);
    EXPECT_TRUE(ring.contains(after_next));
    QMetaObject::invokeMethod(previous_pane, "activated");
    EXPECT_NE(window().focusWidget(), after_next);
}

// --- Announcements ---------------------------------------------------------------------------

TEST_F(Accessibility, JobStateIsAnnounced) {
    open_project_page();
    AccessibilityController& a11y = window().accessibility();
    QStringList heard;
    QObject::connect(&a11y, &AccessibilityController::announced,
                     [&heard](const QString& text) { heard.append(text); });
    // A failed job would otherwise open a modal error box, which never closes offscreen.
    int errors = 0;
    window().set_error_handler([&errors](const QString&, const QString&) { ++errors; });

    TaskRegistry registry;
    auto gate = std::make_shared<Gate>();
    auto started = std::make_shared<std::atomic<bool>>(false);
    registry.register_task(std::make_shared<HoldTask>(gate, started));
    app().jobs().set_registry(&registry);
    const std::int32_t chunk = app().document().workspace().chunks().front()->id();

    app().jobs().submit("HoldTask", Params{}, chunk);
    ASSERT_TRUE(pump_until([&]() { return started->load(); }, 15000));
    EXPECT_TRUE(heard.contains(QStringLiteral("HoldTask: running"))) << heard.join(',').toStdString();
    auto* pill = window().findChild<QWidget*>(QStringLiteral("status.jobs"));
    ASSERT_NE(pill, nullptr);
    EXPECT_EQ(pill->accessibleDescription(), a11y.last_announcement());

    gate->open();
    ASSERT_TRUE(pump_until([&]() { return !app().jobs().busy(); }, 15000));
    EXPECT_EQ(a11y.last_announcement(), QStringLiteral("HoldTask: succeeded"));
    EXPECT_EQ(pill->accessibleDescription(), QStringLiteral("HoldTask: succeeded"));

    // A job that fails is announced with its reason.
    heard.clear();
    app().jobs().submit("NoSuchTask", Params{}, chunk);
    ASSERT_TRUE(pump_until([&]() { return !app().jobs().busy(); }, 15000));
    ASSERT_FALSE(heard.isEmpty());
    EXPECT_TRUE(a11y.last_announcement().startsWith(QStringLiteral("NoSuchTask: failed")))
        << a11y.last_announcement().toStdString();
    EXPECT_EQ(errors, 1);
    app().jobs().set_registry(&builtin_registry());
    EXPECT_TRUE(warnings().empty()) << warnings().text();
}

// --- ShortcutDocUpToDate ---------------------------------------------------------------------

QString normalise_keys(QString keys) {
#if defined(Q_OS_MACOS)
    keys.replace(QStringLiteral("Meta+"), QStringLiteral("Ctrl+"));
#endif
    return keys;
}

TEST_F(Accessibility, ShortcutDocUpToDate) {
    open_project_page();

    // What the window defines: id -> keys ("" when the platform has no standard key for it).
    QHash<QString, QString> actual;
    for (QAction* action : window().findChildren<QAction*>()) {
        if (action->objectName().isEmpty()) {
            continue;
        }
        actual.insert(action->objectName(), normalise_keys(action->shortcut().toString(
                                                QKeySequence::PortableText)));
    }
    for (QShortcut* shortcut : window().findChildren<QShortcut*>()) {
        ASSERT_FALSE(shortcut->objectName().isEmpty()) << "a QShortcut without an object name";
        actual.insert(shortcut->objectName(),
                      normalise_keys(shortcut->key().toString(QKeySequence::PortableText)));
    }

    // What the document lists: rows of the form | `id` | keys | description |.
    const QString doc = QString::fromUtf8(read_all(repo_file("engine/docs/gui-keyboard-map.md")));
    QHash<QString, QString> documented;
    const QRegularExpression row(QStringLiteral("^\\|\\s*`([^`]+)`\\s*\\|\\s*([^|]+?)\\s*\\|"),
                                 QRegularExpression::MultilineOption);
    auto rows = row.globalMatch(doc);
    while (rows.hasNext()) {
        const QRegularExpressionMatch match = rows.next();
        EXPECT_FALSE(documented.contains(match.captured(1)))
            << "listed twice: " << match.captured(1).toStdString();
        documented.insert(match.captured(1), match.captured(2));
    }
    ASSERT_GE(documented.size(), 10);

    // Every shortcut the window has is listed ...
    for (auto it = actual.begin(); it != actual.end(); ++it) {
        if (!it.value().isEmpty()) {
            EXPECT_TRUE(documented.contains(it.key()))
                << "shortcut " << it.value().toStdString() << " of '" << it.key().toStdString()
                << "' is not in engine/docs/gui-keyboard-map.md";
        }
    }
    // ... and every listed one exists, with the keys the document gives.
    for (auto it = documented.begin(); it != documented.end(); ++it) {
        ASSERT_TRUE(actual.contains(it.key()))
            << "'" << it.key().toStdString() << "' is documented but no longer exists";
        if (!it.value().startsWith(QStringLiteral("standard:"))) {
            EXPECT_EQ(actual.value(it.key()), it.value()) << it.key().toStdString();
        }
    }
}

TEST_F(Accessibility, ShortcutsAreUnambiguous) {
    open_project_page();
    QHash<QString, QString> owners;  // keys -> object name
    const auto claim = [&](const QString& keys, const QString& owner) {
        if (keys.isEmpty()) {
            return;
        }
        EXPECT_FALSE(owners.contains(keys))
            << keys.toStdString() << " is bound to both '" << owners.value(keys).toStdString()
            << "' and '" << owner.toStdString() << "'";
        owners.insert(keys, owner);
    };
    for (QAction* action : window().findChildren<QAction*>()) {
        // A widget-scoped shortcut (the Photos list's Delete) cannot clash with a window one.
        if (action->shortcutContext() == Qt::WindowShortcut ||
            action->shortcutContext() == Qt::ApplicationShortcut) {
            claim(action->shortcut().toString(QKeySequence::PortableText), action->objectName());
        }
    }
    for (QShortcut* shortcut : window().findChildren<QShortcut*>()) {
        claim(shortcut->key().toString(QKeySequence::PortableText), shortcut->objectName());
    }
    EXPECT_GE(owners.size(), 6);
}

}  // namespace
