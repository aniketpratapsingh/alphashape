#pragma once

// AccessibilityController: the window's accessibility baseline (M14 section 4.12).
//
//   * Names. Every dock, pane, tab bar, table/tree/list, button, text field and the viewport gets
//     an accessible name, and the viewport reports the Canvas role. A widget whose name Qt
//     already derives (a button's text, a label's buddy) is left alone; only an empty effective
//     name is filled in.
//   * Focus order. Tab walks menu bar -> Workspace -> centre (view tabs, viewport / photo view)
//     -> bottom docks (Photos, Log, Console) -> right docks (Properties, Reference) -> status
//     strip, whatever order the widgets were created in. F6 / Shift+F6 jump between panes and
//     Ctrl+Tab / Ctrl+Shift+Tab step through the centre tabs (Control+Tab on macOS, where
//     Command+Tab belongs to the system).
//   * Announcements. Job state changes are published through QAccessible so a screen reader says
//     them: the status strip's job pill ("status.jobs") carries the text as its description and
//     raises an alert event.
//
// The controller is a child of the window and re-applies names and tab order (coalesced to one
// pass per event-loop turn) whenever a child widget is added or the layout changes, because Qt
// creates the dock tab bars on its own.

#include <QKeySequence>
#include <QList>
#include <QObject>
#include <QString>

class QEvent;
class QShortcut;
class QWidget;

namespace alphashape::gui {

class GuiApp;
class MainWindow;

class AccessibilityController : public QObject {
    Q_OBJECT

public:
    AccessibilityController(MainWindow& window, GuiApp& app);
    ~AccessibilityController() override;

    /// The pane and centre-tab shortcuts. Fixed, not user-editable: they are part of the
    /// accessibility contract (docs/gui-keyboard-map.md lists them and a test keeps it true).
    static QKeySequence next_pane_key();
    static QKeySequence previous_pane_key();
    static QKeySequence next_centre_tab_key();
    static QKeySequence previous_centre_tab_key();

    /// Install the accessible-interface factory (the viewport's Canvas role). Idempotent; the
    /// main window calls it before any of its widgets can be queried, because Qt caches an
    /// interface per object and a later factory would not replace one already created.
    static void install_interfaces();

    /// True for the widget kinds that must have an accessible name (buttons, item views, tab
    /// bars, text fields, combo and spin boxes, progress bars, text areas); Qt's own internals
    /// ("qt_*" objects, the line edit inside a spin box) are not in the set.
    static bool needs_name(const QWidget* widget);

    /// Fill in every missing name and re-link the tab order now. Normally driven by events.
    void refresh();

    /// One entry per visible focus group, in tab order: the first widget of the group that
    /// accepts Tab focus (menu bar, Workspace tree, ..., status strip).
    QList<QWidget*> focus_chain() const;

    /// The F6 ring: the visible panes in order (Workspace, centre, Photos / Log / Console,
    /// Properties / Reference, status strip). Each entry is the widget that receives focus.
    QList<QWidget*> pane_ring() const;

    /// Move focus to the next / previous pane of pane_ring() and return its focus target
    /// (nullptr when the ring is empty).
    QWidget* cycle_pane(bool forward);

    /// Select the next / previous centre tab (wrapping) and return its index; -1 while the
    /// start screen shows.
    int cycle_centre_tab(bool forward);

    /// The last text announced for job state, "" before the first.
    QString last_announcement() const { return last_announcement_; }
    /// Publish `text` to assistive technology through the job pill.
    void announce(const QString& text);

Q_SIGNALS:
    void announced(const QString& text);

protected:
    bool eventFilter(QObject* watched, QEvent* event) override;

private:
    void schedule_refresh();
    void apply_names();
    void ensure_pane_focusable();
    void ensure_viewport_interface();
    void apply_tab_order();
    QList<QList<QWidget*>> focus_groups() const;
    void connect_jobs();

    MainWindow& window_;
    GuiApp& app_;
    QString last_announcement_;
    int last_pane_ = -1;
    bool refresh_pending_ = false;
    bool refreshing_ = false;
};

}  // namespace alphashape::gui
