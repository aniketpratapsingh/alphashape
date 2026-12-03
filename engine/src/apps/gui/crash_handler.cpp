#include "apps/gui/crash_handler.hpp"

#include <atomic>
#include <deque>
#include <exception>
#include <mutex>

#include <QByteArray>
#include <QCoreApplication>
#include <QDateTime>
#include <QDir>
#include <QEvent>
#include <QFile>
#include <QFileInfo>
#include <QProcess>
#include <QStringList>
#include <QSysInfo>
#include <QTextStream>
#include <QtGlobal>

#include "apps/gui/crash_dialog.hpp"

#ifndef ALPHASHAPE_GUI_VERSION
#define ALPHASHAPE_GUI_VERSION "0.0.0"
#endif

namespace alphashape::gui {

namespace {

std::mutex g_mutex;
std::deque<QString> g_lines;
QtMessageHandler g_previous = nullptr;
std::atomic<bool> g_installed{false};
std::atomic<bool> g_reporting{false};

void push_line(const QString& line) {
    const std::lock_guard<std::mutex> lock(g_mutex);
    g_lines.push_back(line);
    while (g_lines.size() > static_cast<std::size_t>(CrashLog::kCapacity)) {
        g_lines.pop_front();
    }
}

const char* level_name(QtMsgType type) {
    switch (type) {
        case QtDebugMsg:
            return "debug";
        case QtInfoMsg:
            return "info";
        case QtWarningMsg:
            return "warning";
        case QtCriticalMsg:
            return "critical";
        case QtFatalMsg:
            return "fatal";
    }
    return "message";
}

void message_handler(QtMsgType type, const QMessageLogContext& context, const QString& message) {
    push_line(QStringLiteral("[qt %1] %2").arg(QString::fromLatin1(level_name(type)), message));
    if (type == QtFatalMsg) {
        // The process aborts after the handler returns: this is the last chance to keep a record.
        CrashLog::write(QStringLiteral("Qt fatal message: ") + message);
    }
    if (g_previous != nullptr) {
        g_previous(type, context, message);
    }
}

void prune(const QDir& dir) {
    const QFileInfoList logs =
        dir.entryInfoList({QStringLiteral("crash-*.log")}, QDir::Files, QDir::Name);
    for (qsizetype i = 0; i + CrashLog::kKeepFiles < logs.size(); ++i) {
        QFile::remove(logs.at(i).absoluteFilePath());
    }
}

}  // namespace

void CrashLog::install() {
    if (g_installed.exchange(true)) {
        return;
    }
    g_previous = qInstallMessageHandler(message_handler);
}

QString CrashLog::default_directory() {
    const QByteArray env = qgetenv("ALPHASHAPE_LOG_DIR");
    if (!env.isEmpty()) {
        return QString::fromLocal8Bit(env);
    }
    return QDir(QDir::homePath()).filePath(QStringLiteral(".alphashape/logs"));
}

void CrashLog::note(const QString& line) { push_line(line); }

QStringList CrashLog::recent_lines() {
    const std::lock_guard<std::mutex> lock(g_mutex);
    QStringList lines;
    for (const QString& line : g_lines) {
        lines << line;
    }
    return lines;
}

void CrashLog::clear() {
    const std::lock_guard<std::mutex> lock(g_mutex);
    g_lines.clear();
}

QString CrashLog::write(const QString& reason, const QString& directory) {
    const QDir dir(directory.isEmpty() ? default_directory() : directory);
    if (!dir.exists() && !QDir().mkpath(dir.absolutePath())) {
        return {};
    }
    const QDateTime now = QDateTime::currentDateTime();
    const QString name =
        QStringLiteral("crash-%1.log").arg(now.toString(QStringLiteral("yyyyMMdd-HHmmss-zzz")));
    const QString path = dir.filePath(name);
    QFile file(path);
    if (!file.open(QIODevice::WriteOnly | QIODevice::Text)) {
        return {};
    }
    QTextStream out(&file);
    out << "alphashape " << ALPHASHAPE_GUI_VERSION << " crash log\n";
    out << "time: " << now.toString(Qt::ISODate) << '\n';
    out << "system: " << QSysInfo::prettyProductName() << " (" << QSysInfo::currentCpuArchitecture()
        << ")\n";
    out << "qt: " << qVersion() << '\n';
    out << "reason: " << reason << "\n\n";
    out << "recent messages (oldest first):\n";
    for (const QString& line : recent_lines()) {
        out << line << '\n';
    }
    out.flush();
    file.close();
    prune(dir);
    return path;
}

bool GuardedApplication::notify(QObject* receiver, QEvent* event) {
    try {
        return QApplication::notify(receiver, event);
    } catch (const std::exception& error) {
        report_unexpected_error(QString::fromUtf8(error.what()));
    } catch (...) {
        report_unexpected_error(QStringLiteral("an exception of unknown type"));
    }
    return false;
}

void report_unexpected_error(const QString& what) {
    const QString path = CrashLog::write(what);
    if (g_reporting.exchange(true)) {
        return;  // already asking the user: only the log is added
    }
    CrashDialog dialog(what, path);
    dialog.exec();
    g_reporting = false;
    if (dialog.choice() == CrashDialog::Choice::Restart) {
        QStringList arguments = QCoreApplication::arguments();
        if (!arguments.isEmpty()) {
            arguments.removeFirst();
        }
        static_cast<void>(
            QProcess::startDetached(QCoreApplication::applicationFilePath(), arguments));
    }
    QCoreApplication::exit(dialog.choice() == CrashDialog::Choice::Restart ? 0 : 1);
}

}  // namespace alphashape::gui
