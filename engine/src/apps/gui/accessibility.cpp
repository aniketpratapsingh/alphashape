#include "apps/gui/accessibility.hpp"

#include <mutex>
#include <optional>

#include <QAbstractButton>
#include <QAbstractItemView>
#include <QAbstractSpinBox>
#include <QAccessible>
#include <QAccessibleEvent>
#include <QAccessibleWidget>
#include <QApplication>
#include <QComboBox>
#include <QDockWidget>
#include <QEvent>
#include <QHeaderView>
#include <QLineEdit>
#include <QMainWindow>
#include <QMenuBar>
#include <QPlainTextEdit>
#include <QProgressBar>
#include <QShortcut>
#include <QStackedWidget>
#include <QStatusBar>
#include <QTabBar>
#include <QTabWidget>
#include <QTextEdit>
#include <QTimer>

#include "apps/gui/app.hpp"
#include "apps/gui/job_manager.hpp"
#include "apps/gui/main_window.hpp"
#include "apps/gui/photo_view.hpp"
#include "apps/gui/start_screen.hpp"
#include "apps/gui/viewer/viewport_widget.hpp"

namespace alphashape::gui {

namespace {

/// The viewport reports the Canvas role and a description that follows its projection.
class ViewportAccessible : public QAccessibleWidget {
public:
    explicit ViewportAccessible(QWidget* widget)
        : QAccessibleWidget(widget, QAccessible::Canvas) {}

    QString text(QAccessible::Text which) const override {
        if (which == QAccessible::Description) {
            const auto* viewport = qobject_cast<const ViewportWidget*>(widget());
            if (viewport != nullptr) {
                const QString projection = viewport->camera().orthographic()
                                               ? QObject::tr("orthographic")
                                               : QObject::tr("perspective");
                return QObject::tr(
                           "3D view of the scene. F fits the scene, P or 5 toggles between "
                           "perspective and orthographic, Escape cancels a region edit. "
                           "Projection: %1.")
                    .arg(projection);
            }
        }
        return QAccessibleWidget::text(which);
    }
};

QAccessibleInterface* make_interface(const QString& /*class_name*/, QObject* object) {
    if (qobject_cast<ViewportWidget*>(object) != nullptr) {
        return new ViewportAccessible(static_cast<QWidget*>(object));
    }
    return nullptr;
}

void install_interface_factory() {
    static std::once_flag once;
    std::call_once(once, []() { QAccessible::installFactory(&make_interface); });
}

QString humanize(QString text) {
    text.replace(QLatin1Char('.'), QLatin1Char(' '));
    text.replace(QLatin1Char('_'), QLatin1Char(' '));
    text.replace(QLatin1Char('-'), QLatin1Char(' '));
    text = text.simplified();
    if (!text.isEmpty()) {
        text[0] = text[0].toUpper();
    }
    return text;
}

/// What the assistive technology reads for `widget` right now.
QString effective_name(QWidget* widget) {
    if (QAccessibleInterface* iface = QAccessible::queryAccessibleInterface(widget)) {
        return iface->text(QAccessible::Name);
    }
    return widget->accessibleName();
}

QString role_word(const QWidget* widget) {
    if (qobject_cast<const QAbstractButton*>(widget) != nullptr) {
        return QObject::tr("button");
    }
    if (qobject_cast<const QHeaderView*>(widget) != nullptr) {
        return QObject::tr("header");
    }
    if (qobject_cast<const QAbstractItemView*>(widget) != nullptr) {
        return QObject::tr("list");
    }
    if (qobject_cast<const QTabBar*>(widget) != nullptr) {
        return QObject::tr("tabs");
    }
    if (qobject_cast<const QLineEdit*>(widget) != nullptr) {
        return QObject::tr("text field");
    }
    if (qobject_cast<const QComboBox*>(widget) != nullptr) {
        return QObject::tr("selector");
    }
    if (qobject_cast<const QAbstractSpinBox*>(widget) != nullptr) {
        return QObject::tr("number field");
    }
    if (qobject_cast<const QProgressBar*>(widget) != nullptr) {
        return QObject::tr("progress");
    }
    return QObject::tr("text");
}

/// A name for a widget that has none: tool tip, placeholder, its object name, or the nearest
/// named ancestor plus what the widget is.
QString fallback_name(const QWidget* widget) {
    const QString tip = widget->toolTip().simplified();
    if (!tip.isEmpty()) {
        return tip;
    }
    if (const auto* edit = qobject_cast<const QLineEdit*>(widget)) {
        if (!edit->placeholderText().isEmpty()) {
            return edit->placeholderText();
        }
    }
    const QString object = widget->objectName();
    if (!object.isEmpty() && !object.startsWith(QStringLiteral("qt_"))) {
        return humanize(object);
    }
    for (const QWidget* parent = widget->parentWidget(); parent != nullptr;
         parent = parent->parentWidget()) {
        if (!parent->accessibleName().isEmpty()) {
            return QObject::tr("%1 %2").arg(parent->accessibleName(), role_word(widget));
        }
    }
    return role_word(widget);
}

void name_if_empty(QWidget* widget, const QString& name, const QString& description = {}) {
    if (widget == nullptr) {
        return;
    }
    if (widget->accessibleName().isEmpty()) {
        widget->setAccessibleName(name);
    }
    if (!description.isEmpty() && widget->accessibleDescription().isEmpty()) {
        widget->setAccessibleDescription(description);
    }
}

/// True for a widget the Tab key can land on and that belongs to `window` (a floating dock is
/// its own window and keeps its own chain).
bool takes_tab_focus(const QWidget* widget, const QWidget* window, const QWidget* root) {
    return (widget->focusPolicy() & Qt::TabFocus) != 0 && widget->isEnabled() &&
           widget->focusProxy() == nullptr && widget->window() == window &&
           widget->isVisibleTo(root) &&
           !widget->objectName().startsWith(QStringLiteral("qt_spinbox"));
}

void collect_focusable(QWidget* root, const QWidget* window, QList<QWidget*>& out) {
    if (root == nullptr || !root->isVisibleTo(window) ||
        (window->isVisible() && !root->isVisible())) {
        return;
    }
    if (takes_tab_focus(root, window, root)) {
        out.append(root);
    }
    for (QWidget* child : root->findChildren<QWidget*>()) {
        if (takes_tab_focus(child, window, root)) {
            out.append(child);
        }
    }
}

/// The widget F6 should focus inside `root`: the console prompt, else the first item view,
/// else the first widget that takes Tab focus, else the root itself.
QWidget* preferred_target(QWidget* root, const QWidget* window) {
    if (root == nullptr) {
        return nullptr;
    }
    // The console prompt, but only when it can take focus: the console disables its input
    // row when the build has no embedded Python (the Windows CI build), and setFocus() on a
    // disabled widget does nothing, so F6 would stick on the previous pane.
    if (auto* prompt = root->findChild<QLineEdit*>(QStringLiteral("console.input"))) {
        if (takes_tab_focus(prompt, window, root)) {
            return prompt;
        }
    }
    for (auto* view : root->findChildren<QAbstractItemView*>()) {
        if (qobject_cast<QHeaderView*>(view) == nullptr && takes_tab_focus(view, window, root)) {
            return view;
        }
    }
    QList<QWidget*> all;
    collect_focusable(root, window, all);
    return all.isEmpty() ? root : all.first();
}

}  // namespace

AccessibilityController::AccessibilityController(MainWindow& window, GuiApp& app)
    : QObject(&window), window_(window), app_(app) {
    setObjectName(QStringLiteral("accessibility"));
    install_interfaces();

    // The status strip has no focusable child while idle, so the strip itself takes Tab focus:
    // the end of the chain is somewhere a keyboard user can see and reach.
    window_.statusBar()->setFocusPolicy(Qt::TabFocus);

    const auto add_shortcut = [this](const char* name, const QKeySequence& key, bool pane,
                                     bool forward) {
        auto* shortcut = new QShortcut(key, &window_);
        shortcut->setObjectName(QString::fromLatin1(name));
        shortcut->setContext(Qt::WindowShortcut);
        connect(shortcut, &QShortcut::activated, this, [this, pane, forward]() {
            if (pane) {
                cycle_pane(forward);
            } else {
                cycle_centre_tab(forward);
            }
        });
    };
    add_shortcut("shortcut.pane.next", next_pane_key(), true, true);
    add_shortcut("shortcut.pane.previous", previous_pane_key(), true, false);
    add_shortcut("shortcut.tab.next", next_centre_tab_key(), false, true);
    add_shortcut("shortcut.tab.previous", previous_centre_tab_key(), false, false);

    // Application-wide so a widget created later inside a pane (a start-screen row, a dialog
    // page) is named when it first shows, not only the window's direct children.
    qApp->installEventFilter(this);
    // Dock tab bars appear (and are recycled) when docks are tabified, moved or shown.
    connect(&window_, &QMainWindow::tabifiedDockWidgetActivated, this,
            [this](QDockWidget*) { schedule_refresh(); });
    for (QDockWidget* dock : window_.findChildren<QDockWidget*>()) {
        connect(dock, &QDockWidget::dockLocationChanged, this,
                [this](Qt::DockWidgetArea) { schedule_refresh(); });
        connect(dock, &QDockWidget::visibilityChanged, this, [this](bool) { schedule_refresh(); });
        connect(dock, &QDockWidget::topLevelChanged, this, [this](bool) { schedule_refresh(); });
    }
    connect_jobs();
    refresh();
    schedule_refresh();
}

AccessibilityController::~AccessibilityController() = default;

void AccessibilityController::install_interfaces() {
    install_interface_factory();
}

QKeySequence AccessibilityController::next_pane_key() {
    return QKeySequence(QStringLiteral("F6"));
}

QKeySequence AccessibilityController::previous_pane_key() {
    return QKeySequence(QStringLiteral("Shift+F6"));
}

QKeySequence AccessibilityController::next_centre_tab_key() {
#if defined(Q_OS_MACOS)
    return QKeySequence(QStringLiteral("Meta+Tab"));  // the Control key; Command+Tab is the OS's
#else
    return QKeySequence(QStringLiteral("Ctrl+Tab"));
#endif
}

QKeySequence AccessibilityController::previous_centre_tab_key() {
#if defined(Q_OS_MACOS)
    return QKeySequence(QStringLiteral("Meta+Shift+Tab"));
#else
    return QKeySequence(QStringLiteral("Ctrl+Shift+Tab"));
#endif
}

bool AccessibilityController::needs_name(const QWidget* widget) {
    if (widget == nullptr) {
        return false;
    }
    // Qt's accessible tab bar reads its name from the current tab (accessibleTabName, else the
    // tab text), never from accessibleName. A bar without tabs is a spare QMainWindowLayout
    // keeps hidden; assistive technology is not shown it, so it needs no name.
    if (const auto* bar = qobject_cast<const QTabBar*>(widget)) {
        return bar->count() > 0;
    }
    if (widget->objectName().startsWith(QStringLiteral("qt_"))) {
        return false;
    }
    if (qobject_cast<const QLineEdit*>(widget) != nullptr) {
        const QWidget* parent = widget->parentWidget();
        if (qobject_cast<const QAbstractSpinBox*>(parent) != nullptr ||
            qobject_cast<const QComboBox*>(parent) != nullptr) {
            return false;
        }
        return true;
    }
    return qobject_cast<const QAbstractButton*>(widget) != nullptr ||
           qobject_cast<const QAbstractItemView*>(widget) != nullptr ||
           qobject_cast<const QComboBox*>(widget) != nullptr ||
           qobject_cast<const QAbstractSpinBox*>(widget) != nullptr ||
           qobject_cast<const QProgressBar*>(widget) != nullptr ||
           qobject_cast<const QPlainTextEdit*>(widget) != nullptr ||
           qobject_cast<const QTextEdit*>(widget) != nullptr;
}

void AccessibilityController::refresh() {
    if (refreshing_) {
        return;
    }
    refreshing_ = true;
    ensure_viewport_interface();
    ensure_pane_focusable();
    apply_names();
    apply_tab_order();
    refreshing_ = false;
}

void AccessibilityController::schedule_refresh() {
    if (refresh_pending_) {
        return;
    }
    refresh_pending_ = true;
    QTimer::singleShot(0, this, [this]() {
        refresh_pending_ = false;
        refresh();
    });
}

bool AccessibilityController::eventFilter(QObject* watched, QEvent* event) {
    const QEvent::Type type = event->type();
    if (type == QEvent::ChildAdded || type == QEvent::LayoutRequest || type == QEvent::Show) {
        if (watched == &window_) {
            schedule_refresh();
        } else if (watched->isWidgetType() &&
                   static_cast<QWidget*>(watched)->window() == &window_) {
            schedule_refresh();
        }
    }
    return QObject::eventFilter(watched, event);
}

void AccessibilityController::apply_names() {
    window_.menuBar()->setAccessibleName(tr("Main menu"));
    name_if_empty(window_.statusBar(), tr("Status strip"),
                  tr("Project, jobs and notices. Press F6 to reach it."));

    for (QDockWidget* dock : window_.findChildren<QDockWidget*>()) {
        const QString title = dock->windowTitle();
        name_if_empty(dock, tr("%1 pane").arg(title));
        name_if_empty(dock->widget(), title);
        // The title bar's buttons: closing a dock is how View > <Pane> toggles it off.
        if (auto* close = dock->findChild<QAbstractButton*>(
                QStringLiteral("qt_dockwidget_closebutton"))) {
            close->setAccessibleName(tr("Toggle %1").arg(title));  // overrides Qt's "Close"
        }
        if (auto* floating = dock->findChild<QAbstractButton*>(
                QStringLiteral("qt_dockwidget_floatbutton"))) {
            floating->setAccessibleName(tr("Float %1").arg(title));
        }
    }

    name_if_empty(window_.central_stack(), tr("Central area"));
    name_if_empty(window_.central_tabs(), tr("Views"),
                  tr("Model and Photo views. Ctrl+Tab switches between them."));
    name_if_empty(window_.viewport(), tr("3D viewport"));
    name_if_empty(window_.photo_view(), tr("Photo view"),
                  tr("One photo with its markers."));
    name_if_empty(window_.start_screen(), tr("Start screen"),
                  tr("Create or open a project."));

    // The job pill and its siblings in the status strip.
    struct Named {
        const char* object;
        QString name;
    };
    const Named status_widgets[] = {{"status.jobs", tr("Job status")},
                                    {"status.progress", tr("Job progress")},
                                    {"status.cancel", tr("Cancel running job")},
                                    {"statusReveal", tr("Reveal exported file")},
                                    {"statusUpdate", tr("Update available")}};
    for (const Named& entry : status_widgets) {
        name_if_empty(window_.findChild<QWidget*>(QString::fromLatin1(entry.object)), entry.name);
    }
    if (auto* pill = window_.findChild<QWidget*>(QStringLiteral("status.jobs"))) {
        if (pill->accessibleDescription().isEmpty()) {
            pill->setAccessibleDescription(tr("No jobs running"));
        }
    }

    // A tab bar is announced by its current tab's name, so every tab needs one: the dock tab
    // bars show the dock titles; fill any tab whose text is empty.
    for (QTabBar* bar : window_.findChildren<QTabBar*>()) {
        for (int i = 0; i < bar->count(); ++i) {
            if (bar->tabText(i).trimmed().isEmpty() && bar->accessibleTabName(i).isEmpty()) {
                bar->setAccessibleTabName(i, tr("Tab %1").arg(i + 1));
            }
        }
    }

    // Everything else that takes input or shows a table, list or tree.
    const QList<QWidget*> widgets = window_.findChildren<QWidget*>();
    for (QWidget* widget : widgets) {
        if (!needs_name(widget) || !effective_name(widget).isEmpty()) {
            continue;
        }
        if (auto* header = qobject_cast<QHeaderView*>(widget)) {
            const QString owner = header->parentWidget() != nullptr
                                      ? effective_name(header->parentWidget())
                                      : QString();
            widget->setAccessibleName(owner.isEmpty() ? tr("Header")
                                                      : tr("%1 header").arg(owner));
            continue;
        }
        if (auto* tabs = qobject_cast<QTabBar*>(widget)) {
            if (auto* owner = qobject_cast<QTabWidget*>(tabs->parentWidget())) {
                const QString owner_name = effective_name(owner);
                widget->setAccessibleName(owner_name.isEmpty() ? tr("Tabs")
                                                               : tr("%1 tabs").arg(owner_name));
                continue;
            }
        }
        widget->setAccessibleName(fallback_name(widget));
    }
}

void AccessibilityController::ensure_viewport_interface() {
    ViewportWidget* viewport = window_.viewport();
    QAccessibleInterface* iface = QAccessible::queryAccessibleInterface(viewport);
    if (iface != nullptr && iface->role() != QAccessible::Canvas) {
        // An interface created before the factory existed is cached for the object's lifetime;
        // drop it so the next query goes through the factory.
        QAccessible::deleteAccessibleInterface(QAccessible::uniqueId(iface));
        QAccessible::queryAccessibleInterface(viewport);
    }
}

void AccessibilityController::ensure_pane_focusable() {
    // A pane with nothing to focus (Properties with no selection shows only a hint) would drop
    // out of the Tab chain and F6 ring; the pane itself takes Tab focus then.
    const QWidget* window = &window_;
    for (QDockWidget* dock : window_.findChildren<QDockWidget*>()) {
        QWidget* pane = dock->widget();
        if (pane == nullptr || (pane->focusPolicy() & Qt::TabFocus) != 0) {
            continue;
        }
        QList<QWidget*> inside;
        collect_focusable(pane, window, inside);
        if (inside.isEmpty()) {
            pane->setFocusPolicy(Qt::TabFocus);
        }
    }
}

QList<QList<QWidget*>> AccessibilityController::focus_groups() const {
    QList<QList<QWidget*>> groups;
    const QWidget* window = &window_;
    const auto add = [&](const QList<QWidget*>& roots) {
        QList<QWidget*> group;
        for (QWidget* root : roots) {
            collect_focusable(root, window, group);
        }
        if (!group.isEmpty()) {
            groups.append(group);
        }
    };
    const auto dock_root = [this](const char* name) -> QWidget* {
        QDockWidget* dock = window_.dock(QString::fromLatin1(name));
        return dock != nullptr ? dock->widget() : nullptr;
    };

    add({window_.menuBar()});
    add({dock_root("dock.workspace")});
    if (window_.showing_start_screen()) {
        add({window_.start_screen()});
    } else {
        QTabWidget* tabs = window_.central_tabs();
        add({tabs->findChild<QTabBar*>(), tabs->currentWidget()});
    }
    add({dock_root("dock.photos"), dock_root("dock.log"), dock_root("dock.console"),
         dock_root("dock.queue")});
    add({dock_root("dock.properties"), dock_root("dock.reference")});
    add({window_.statusBar()});
    return groups;
}

void AccessibilityController::apply_tab_order() {
    QWidget* previous = nullptr;
    for (const QList<QWidget*>& group : focus_groups()) {
        for (QWidget* widget : group) {
            if (previous != nullptr && previous != widget) {
                QWidget::setTabOrder(previous, widget);
            }
            previous = widget;
        }
    }
}

QList<QWidget*> AccessibilityController::focus_chain() const {
    QList<QWidget*> leaders;
    for (const QList<QWidget*>& group : focus_groups()) {
        leaders.append(group.first());
    }
    return leaders;
}

QList<QWidget*> AccessibilityController::pane_ring() const {
    QList<QWidget*> ring;
    const QWidget* window = &window_;
    const auto add_dock = [&](const char* name) {
        QDockWidget* dock = window_.dock(QString::fromLatin1(name));
        // Once the window is shown, "showing" means really visible: a dock hidden behind
        // another tab may still count as visible-to-the-window on some platforms, and focus
        // cannot land in it.
        const bool showing = dock != nullptr && (window_.isVisible() ? dock->isVisible()
                                                                      : dock->isVisibleTo(&window_));
        if (showing && dock->widget() != nullptr) {
            QWidget* target = preferred_target(dock->widget(), window);
            // The target itself must be showing too: on Windows a dock tabbed behind another
            // reports isVisible() while its contents do not, and setFocus() then does nothing.
            if (target != nullptr && (!window_.isVisible() || target->isVisible())) {
                ring.append(target);
            }
        }
    };
    add_dock("dock.workspace");
    if (window_.showing_start_screen()) {
        ring.append(preferred_target(window_.start_screen(), window));
    } else if (QWidget* page = window_.central_tabs()->currentWidget()) {
        ring.append(page);
    }
    add_dock("dock.photos");
    add_dock("dock.log");
    add_dock("dock.console");
    add_dock("dock.queue");
    add_dock("dock.properties");
    add_dock("dock.reference");
    ring.append(window_.statusBar());
    return ring;
}

QWidget* AccessibilityController::cycle_pane(bool forward) {
    const QList<QWidget*> ring = pane_ring();
    if (ring.isEmpty()) {
        return nullptr;
    }
    // The pane that holds focus now: a ring entry is the focus target, so the pane is the dock
    // (or the central page, or the status strip) that contains the focused widget.
    const auto index_of = [&](const QWidget* focus) -> int {
        for (int i = 0; focus != nullptr && i < ring.size(); ++i) {
            const QWidget* entry = ring.at(i);
            const QWidget* pane = entry;
            for (const QWidget* up = entry; up != nullptr; up = up->parentWidget()) {
                if (qobject_cast<const QDockWidget*>(up) != nullptr) {
                    pane = up;
                    break;
                }
            }
            if (pane == focus || pane->isAncestorOf(focus)) {
                return i;
            }
        }
        return -1;
    };
    int current = index_of(QApplication::focusWidget());
    if (current < 0) {
        current = index_of(window_.focusWidget());
    }
    if (current < 0) {
        current = last_pane_;
    }
    const int count = static_cast<int>(ring.size());
    int next = 0;
    if (current >= 0) {
        next = forward ? (current + 1) % count : (current + count - 1) % count;
    } else if (!forward) {
        next = count - 1;
    }
    last_pane_ = next;
    QWidget* target = ring.at(next);
    while (target->focusProxy() != nullptr) {
        target = target->focusProxy();
    }
    target->setFocus(Qt::TabFocusReason);
    return target;
}

int AccessibilityController::cycle_centre_tab(bool forward) {
    if (window_.showing_start_screen()) {
        return -1;
    }
    QTabWidget* tabs = window_.central_tabs();
    const int count = tabs->count();
    if (count == 0) {
        return -1;
    }
    const int next = forward ? (tabs->currentIndex() + 1) % count
                             : (tabs->currentIndex() + count - 1) % count;
    tabs->setCurrentIndex(next);
    if (QWidget* page = tabs->currentWidget()) {
        page->setFocus(Qt::TabFocusReason);
    }
    return next;
}

void AccessibilityController::announce(const QString& text) {
    last_announcement_ = text;
    if (auto* pill = window_.findChild<QWidget*>(QStringLiteral("status.jobs"))) {
        pill->setAccessibleDescription(text);
        QAccessibleEvent changed(pill, QAccessible::DescriptionChanged);
        QAccessible::updateAccessibility(&changed);
        QAccessibleEvent alert(pill, QAccessible::Alert);
        QAccessible::updateAccessibility(&alert);
    }
    Q_EMIT announced(text);
}

void AccessibilityController::connect_jobs() {
    JobManager& jobs = app_.jobs();
    connect(&jobs, &JobManager::job_state_changed, this,
            [this, &jobs](quint64 id, JobManager::State state) {
                // A failure is announced with its reason by job_finished.
                if (state == JobManager::State::Failed) {
                    return;
                }
                const std::optional<JobManager::Job> job = jobs.job(id);
                announce(tr("%1: %2").arg(job ? job->task : tr("Job"),
                                          JobManager::state_name(state)));
            });
    connect(&jobs, &JobManager::job_finished, this,
            [this, &jobs](quint64 id, JobManager::State state, const QString& message) {
                if (state != JobManager::State::Failed) {
                    return;
                }
                const std::optional<JobManager::Job> job = jobs.job(id);
                const QString task = job ? job->task : tr("Job");
                announce(message.isEmpty() ? tr("%1: failed").arg(task)
                                           : tr("%1: failed, %2").arg(task, message));
            });
}

}  // namespace alphashape::gui
