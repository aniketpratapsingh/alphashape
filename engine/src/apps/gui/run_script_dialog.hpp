#pragma once

// Tools > Run Script: pick a Python file and hand it to the console. The dialog validates the
// path (an existing .py file) and reports a bad one in place; running is the caller's business
// (the window forwards run_requested() to the Console pane), so the dialog never starts an
// interpreter itself.

#include <QDialog>
#include <QString>

class QLabel;
class QLineEdit;
class QPushButton;
class QSettings;

namespace alphashape::gui {

class RunScriptDialog : public QDialog {
    Q_OBJECT

public:
    /// `settings` remembers the last script ("scripts/last"); it must outlive the dialog.
    RunScriptDialog(QSettings& settings, QWidget* parent = nullptr);

    QLineEdit* path_edit() const { return path_; }
    QPushButton* run_button() const { return run_; }
    QLabel* error_label() const { return error_; }

    /// Why `path` cannot be run ("" when it can).
    static QString problem_with(const QString& path);

    /// Validate the path in the box; on success remember it, emit run_requested() and close.
    /// Returns true when the script was handed over.
    bool submit();

Q_SIGNALS:
    void run_requested(const QString& path);

private:
    void browse();

    QSettings& settings_;
    QLineEdit* path_ = nullptr;
    QPushButton* browse_ = nullptr;
    QPushButton* run_ = nullptr;
    QLabel* error_ = nullptr;
};

}  // namespace alphashape::gui
