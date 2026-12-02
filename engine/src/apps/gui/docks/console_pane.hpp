#pragma once

// ConsolePane: the Console dock. Its Python tab is an interactive prompt on the interpreter the
// PythonHost embeds: type a statement, press Enter, read the result. Engine log lines stream into
// the same output view while you work (GuiApp::log_message marshals them from whichever thread
// logged onto the GUI thread, so the pane never takes a lock).
//
//   - The prompt shares the interpreter's `__main__` namespace with scripts: a name bound here is
//     visible to a script run later, and the other way round.
//   - An unfinished block (a `def`, a loop, an open bracket) switches the prompt to "..." and
//     runs when the block ends with an empty line.
//   - An error prints its traceback in the error colour and the session carries on.
//   - Up / Down walk the history of what was typed (the draft line is kept for the way back).
//   - The interpreter starts on the first command, not with the window.
//
// A build without Python shows the tab disabled with the reason instead of a prompt.

#include <QLineEdit>
#include <QPlainTextEdit>
#include <QString>
#include <QStringList>
#include <QWidget>

#include "base/utils/log.hpp"

class QLabel;
class QTabWidget;

namespace alphashape::gui {

class GuiApp;

/// The one-line prompt with a command history.
class ConsoleInput : public QLineEdit {
    Q_OBJECT

public:
    static constexpr int kMaxHistory = 500;

    explicit ConsoleInput(QWidget* parent = nullptr);

    /// Add a submitted line to the history (empty lines and a repeat of the last entry are
    /// skipped) and put the history cursor back past the end.
    void remember(const QString& line);
    const QStringList& history() const { return history_; }

protected:
    void keyPressEvent(QKeyEvent* event) override;

private:
    QStringList history_;
    int cursor_ = 0;  ///< index into history_; history_.size() means "the draft being typed"
    QString draft_;
};

class ConsolePane : public QWidget {
    Q_OBJECT

public:
    /// Lines the output keeps; older ones are dropped.
    static constexpr int kMaxLines = 10000;

    explicit ConsolePane(GuiApp& app, QWidget* parent = nullptr);
    ~ConsolePane() override;

    QTabWidget* tabs() { return tabs_; }
    QPlainTextEdit* output() { return output_; }
    ConsoleInput* input() { return input_; }
    /// Shown instead of the prompt when this build has no Python; null otherwise.
    QLabel* disabled_label() { return disabled_; }
    /// True when the Python prompt is usable.
    bool python_enabled() const { return enabled_; }
    /// "Python tab enabled" state of the prompt: ">>> " or "... " while a block is open.
    QString prompt() const;
    /// All of the output as plain text.
    QString output_text() const { return output_->toPlainText(); }

    /// Enter one line as if it had been typed (echoes it, runs it or waits for more of the block).
    void submit(const QString& line);
    /// Run a script file in the console's namespace, echoing it and printing what it prints.
    /// Returns false (after printing the traceback) when the script raised.
    bool run_script(const QString& path);

private:
    void append_text(const QString& text, const QColor& colour);
    void append_log(alphashape::LogLevel level, const QString& text);
    void print_output(const std::string& out, const std::string& err);
    void set_busy(bool busy);
    QColor error_colour() const;
    QColor dim_colour() const;

    GuiApp& app_;
    QTabWidget* tabs_ = nullptr;
    QPlainTextEdit* output_ = nullptr;
    ConsoleInput* input_ = nullptr;
    QLabel* prompt_label_ = nullptr;
    QLabel* disabled_ = nullptr;
    QStringList pending_;  ///< the lines of the block being typed
    bool enabled_ = false;
};

}  // namespace alphashape::gui
