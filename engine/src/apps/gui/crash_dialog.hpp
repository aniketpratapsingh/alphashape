#pragma once

// The "Unexpected error" dialog: what happened, where the log went, and three ways out.
// Open Log shows the log file (it does not close the dialog), Restart and Quit close it with
// the matching choice.

#include <functional>
#include <utility>

#include <QDialog>
#include <QString>

class QPushButton;

namespace alphashape::gui {

class CrashDialog : public QDialog {
    Q_OBJECT

public:
    enum class Choice { None, Restart, Quit };

    /// `log_path` may be empty when no log could be written.
    CrashDialog(const QString& what, const QString& log_path, QWidget* parent = nullptr);

    Choice choice() const { return choice_; }
    const QString& log_path() const { return log_path_; }

    QPushButton* open_log_button() const { return open_log_; }
    QPushButton* restart_button() const { return restart_; }
    QPushButton* quit_button() const { return quit_; }

    /// How "Open Log" shows the file. Default: the desktop's handler for the file.
    using OpenHandler = std::function<void(const QString& path)>;
    void set_open_handler(OpenHandler handler) { open_handler_ = std::move(handler); }

private:
    QString log_path_;
    Choice choice_ = Choice::None;
    QPushButton* open_log_ = nullptr;
    QPushButton* restart_ = nullptr;
    QPushButton* quit_ = nullptr;
    OpenHandler open_handler_;
};

}  // namespace alphashape::gui
