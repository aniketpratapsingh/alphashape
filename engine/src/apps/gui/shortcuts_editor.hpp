#pragma once

// Keyboard shortcuts: the command table and its editor.
//
// Every QAction the main window owns whose objectName starts with "action." is a command: the
// objectName is its stable id ("action.file.save"), the action's text its label, and the key
// sequence the action carried when the table first saw it is the default. A user binding lives
// in QSettings under "shortcuts/<id>" (the portable key text, or "none" for a command the user
// unbound); a command with no stored value keeps its default. Conflicts, two commands sharing
// one sequence, are shown and never resolved for the user.
//
// ShortcutTable owns the rules and is usable without a dialog (MainWindow applies the stored
// bindings at start-up with ShortcutTable::apply_saved); ShortcutsEditor is the dialog on top.

#include <QAbstractTableModel>
#include <QDialog>
#include <QKeySequence>
#include <QList>
#include <QPointer>
#include <QSortFilterProxyModel>
#include <QString>
#include <QStringList>

class QAction;
class QKeySequenceEdit;
class QLabel;
class QLineEdit;
class QPushButton;
class QSettings;
class QTableView;
class QWidget;

namespace alphashape::gui {

struct ShortcutCommand {
    QString id;
    QString label;
    QKeySequence default_sequence;
    QKeySequence sequence;  ///< what the action carries now
    QPointer<QAction> action;
};

class ShortcutTable : public QAbstractTableModel {
    Q_OBJECT

public:
    enum Column { LabelColumn = 0, ShortcutColumn, DefaultColumn, ConflictColumn, ColumnCount };
    /// Role carrying the command id.
    static constexpr int kIdRole = Qt::UserRole + 1;

    /// Collects the commands under `root` and applies the stored bindings. `settings` must
    /// outlive the table.
    ShortcutTable(QWidget* root, QSettings& settings, QObject* parent = nullptr);

    /// Remember each command's default and apply the stored bindings; safe to call again.
    /// Returns the number of commands that now carry a binding other than their default.
    static int apply_saved(QWidget* root, const QSettings& settings);
    /// The QSettings key of a command's binding.
    static QString settings_key(const QString& id);
    /// True for the actions the table lists as commands.
    static bool is_command(const QAction* action);

    int row_of(const QString& id) const;
    const ShortcutCommand& command(int row) const { return commands_.at(row); }
    const QList<ShortcutCommand>& commands() const { return commands_; }

    /// Bind `sequence` to the command in `row` (an empty one unbinds it). The action changes
    /// at once and the binding is stored. Returns the labels of the other commands that now
    /// share the sequence (empty when there is no conflict).
    QStringList set_sequence(int row, const QKeySequence& sequence);
    /// Back to the default; removes the stored binding.
    void reset(int row);
    void reset_all();
    /// True when the command's binding differs from its default.
    bool is_customized(int row) const;

    /// Labels of the commands, other than `exclude_id`, that carry `sequence`.
    QStringList commands_using(const QKeySequence& sequence, const QString& exclude_id) const;
    /// Labels of the other commands sharing the binding of the command in `row`.
    QStringList conflicts(int row) const;
    /// Every command that takes part in a conflict, by id.
    QStringList conflicting_ids() const;

    int rowCount(const QModelIndex& parent = {}) const override;
    int columnCount(const QModelIndex& parent = {}) const override;
    QVariant data(const QModelIndex& index, int role) const override;
    QVariant headerData(int section, Qt::Orientation orientation, int role) const override;

private:
    void changed_rows();

    QSettings& settings_;
    QList<ShortcutCommand> commands_;
};

class ShortcutsEditor : public QDialog {
    Q_OBJECT

public:
    ShortcutsEditor(QWidget* root, QSettings& settings, QWidget* parent = nullptr);

    ShortcutTable* table() const { return table_; }
    QTableView* view() const { return view_; }
    QKeySequenceEdit* sequence_edit() const { return edit_; }
    QPushButton* assign_button() const { return assign_; }
    QLabel* conflict_label() const { return conflict_; }
    QLineEdit* filter_edit() const { return filter_; }

    /// Select the command `id` in the table (clears the filter first).
    bool select_command(const QString& id);
    /// Bind the sequence in the edit box to the selected command (what Assign does).
    void assign_current();

private:
    int current_source_row() const;
    void update_conflict_hint();
    void on_selection_changed();

    ShortcutTable* table_ = nullptr;
    QSortFilterProxyModel* proxy_ = nullptr;
    QLineEdit* filter_ = nullptr;
    QTableView* view_ = nullptr;
    QKeySequenceEdit* edit_ = nullptr;
    QPushButton* assign_ = nullptr;
    QPushButton* clear_ = nullptr;
    QPushButton* reset_ = nullptr;
    QPushButton* reset_all_ = nullptr;
    QLabel* conflict_ = nullptr;
};

}  // namespace alphashape::gui
