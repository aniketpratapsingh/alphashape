#pragma once

// Crash handling (GUI-45). Nothing here talks to the network: a crash report is a text file in
// the user's own log directory, and the user decides what to do with it.
//
// CrashLog keeps the last messages Qt and the engine printed in a ring buffer (it installs a
// Qt message handler that chains to the previous one). When something goes wrong
// (CrashLog::write) the buffer, the reason and a short description of the machine are written
// to `<log dir>/crash-<timestamp>.log`. A fatal Qt message writes the file before the process
// aborts; an exception that escapes an event handler is caught by GuardedApplication, which
// writes the file and asks the user (CrashDialog) whether to restart or quit.

#include <QApplication>
#include <QString>
#include <QStringList>

namespace alphashape::gui {

class CrashLog {
public:
    /// Lines the ring buffer keeps.
    static constexpr int kCapacity = 200;
    /// Crash logs kept in the directory; older ones are removed when a new one is written.
    static constexpr int kKeepFiles = 20;

    /// Install the Qt message handler that feeds the ring buffer (idempotent).
    static void install();
    /// Directory the logs go to: ALPHASHAPE_LOG_DIR, else ~/.alphashape/logs.
    static QString default_directory();
    /// Add a line to the ring buffer (the engine's log lines come through here too).
    static void note(const QString& line);
    /// The buffered lines, oldest first.
    static QStringList recent_lines();
    static void clear();

    /// Write a crash log for `reason` and return its path; empty when the directory cannot be
    /// created or written. `directory` empty means default_directory().
    static QString write(const QString& reason, const QString& directory = {});
};

/// QApplication whose notify() turns an exception thrown inside an event handler into a crash
/// log and the "Unexpected error" dialog, instead of letting it unwind through Qt's event loop
/// (which Qt does not support).
class GuardedApplication : public QApplication {
public:
    using QApplication::QApplication;
    bool notify(QObject* receiver, QEvent* event) override;
};

/// Write the crash log for `what`, show the dialog and carry out the choice (restart or quit).
/// Used by GuardedApplication and by main()'s outer try/catch. Re-entrant calls (an exception
/// thrown while the dialog is up) only write the log.
void report_unexpected_error(const QString& what);

}  // namespace alphashape::gui
