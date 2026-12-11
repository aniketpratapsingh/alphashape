// alphashape-gui: the desktop front end.
//
// Exit codes: 0 success, 1 runtime error (for example --open on an unreadable project),
// 64 bad usage (EX_USAGE, as alphashape-cli).

#include <clocale>
#include <cstdio>
#include <cstddef>
#include <exception>
#include <string>
#include <string_view>
#include <vector>

#include <QApplication>
#include <QByteArray>
#include <QSslSocket>
#include <QStringList>
#include <QString>
#include <QtGlobal>

#include "apps/gui/app.hpp"
#include "apps/gui/command_line.hpp"
#include "apps/gui/crash_handler.hpp"
#include "apps/gui/docks/console_pane.hpp"
#include "apps/gui/main_window.hpp"
#include "base/io/scratch_dir.hpp"
#include "base/platform/console.hpp"
#include "base/platform/env.hpp"
#include "base/utils/log.hpp"

#ifndef ALPHASHAPE_GUI_VERSION
#define ALPHASHAPE_GUI_VERSION "0.0.0"
#endif

int main(int argc, char** argv) {
    using namespace alphashape;
    using namespace alphashape::gui;

    // On Windows the installed executable is a GUI-subsystem binary (no console
    // window beside the app), and Windows gives such a process no standard
    // handles even when a terminal started it. Adopting the parent's console
    // keeps --help, --version, --offscreen-smoke and the log visible from a
    // command prompt; a redirection the caller set up is left untouched. It is
    // a no-op off Windows.
    (void)platform::attach_parent_console();

    // The smoke run must work on a machine with no display server. Only the literal flags are
    // looked for here; the real parse happens below, once Qt has removed its own options.
    bool wants_smoke = false;
    bool wants_script = false;
    bool wants_gui = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        wants_script = wants_script || arg == "-r" || arg == "--run-script" ||
                       arg.rfind("--run-script=", 0) == 0;
        wants_gui = wants_gui || arg == "--gui";
        if (std::string_view(argv[i]) == "--offscreen-smoke" ||
            std::string_view(argv[i]) == "--self-test-tls") {
            wants_smoke = true;
        }
    }
    // `-r script.py` without --gui is a command-line run: it never shows a window, so it needs no
    // display server either.
    wants_smoke = wants_smoke || (wants_script && !wants_gui);
    bool headless = false;
#if defined(Q_OS_UNIX) && !defined(Q_OS_MACOS)
    headless = qEnvironmentVariableIsEmpty("DISPLAY") && qEnvironmentVariableIsEmpty("WAYLAND_DISPLAY");
#endif
    bool forced_offscreen_for_headless = false;
    if ((wants_smoke || headless) && qEnvironmentVariableIsEmpty("QT_QPA_PLATFORM")) {
        forced_offscreen_for_headless = headless && !wants_smoke;
        // Also lets --help / --version / bad usage run on a display-less machine.
        qputenv("QT_QPA_PLATFORM", "offscreen");
    }

    // The QApplication goes first: it strips Qt's own options (-platform, -style, ...) from
    // the argument list, and QCoreApplication::arguments() is Unicode-correct on Windows.
    GuardedApplication qapp(argc, argv);
    CrashLog::install();
    // Qt adopts the user's locale from the environment on Unix, and our
    // doc.xml/calibration number I/O uses snprintf/strtod, which follow
    // LC_NUMERIC. A comma-decimal locale would then write "1,5" and read back
    // garbage, so force the C numeric locale for the whole GUI process. This
    // must come after the QApplication constructor, which applies Qt's own
    // locale selection.
    std::setlocale(LC_NUMERIC, "C");
    QApplication::setOrganizationName(QStringLiteral("alphashape"));
    QApplication::setApplicationName(QStringLiteral("alphashape"));
    QApplication::setApplicationVersion(QStringLiteral(ALPHASHAPE_GUI_VERSION));

    std::vector<std::string> args;
    const QStringList qt_args = QCoreApplication::arguments();
    for (qsizetype i = 1; i < qt_args.size(); ++i) {
        const QByteArray utf8 = qt_args[i].toUtf8();
        args.emplace_back(utf8.constData(), static_cast<std::size_t>(utf8.size()));
    }
    const ParseResult parsed = parse_command_line(args);
    if (!parsed.ok()) {
        std::fprintf(stderr, "alphashape-gui: %s\n\n%s", parsed.error.c_str(), usage_text());
        return 64;
    }
    const Options& options = parsed.options;
    if (options.action == Options::Action::Help) {
        std::fputs(usage_text(), stdout);
        return 0;
    }
    if (options.action == Options::Action::Version) {
        std::printf("alphashape-gui %s\n", ALPHASHAPE_GUI_VERSION);
        return 0;
    }
    if (options.self_test_tls) {
        // Packaging diagnostic: proves the Qt TLS backend in this build actually
        // loads (an HTTPS plugin that is missing or cannot dlopen its library
        // leaves the updater unable to reach GitHub). No network is used.
        const QStringList backends = QSslSocket::availableBackends();
        QString active = QSslSocket::activeBackend();
        if (active.isEmpty() && !backends.isEmpty()) {
            QSslSocket::setActiveBackend(backends.first());
            active = QSslSocket::activeBackend();
        }
        const bool ssl = QSslSocket::supportsSsl();
        std::printf("tls: ssl supported: %s\n", ssl ? "yes" : "no");
        std::printf("tls: backends: %s\n",
                    backends.join(QStringLiteral(",")).toUtf8().constData());
        std::printf("tls: active: %s\n", active.toUtf8().constData());
        std::fflush(stdout);
        if (!ssl || backends.isEmpty() || active.isEmpty()) {
            std::fputs("alphashape-gui: no usable TLS backend\n", stderr);
            return 1;
        }
        return 0;
    }
    if (forced_offscreen_for_headless && !options.offscreen_smoke) {
        // We only picked the offscreen platform so that parsing could run; a real session needs one.
        std::fputs("alphashape-gui: no display available (set DISPLAY or QT_QPA_PLATFORM)\n", stderr);
        return 1;
    }
    if (options.log_level) {
        Log::set_level(*options.log_level);
    }
    // Sweep scratch trees left behind by processes that are gone. Cheap and
    // best-effort: a failure here must never stop the application starting.
    (void)purge_stale_scratch(system_scratch_parent());
    // One switch for both spellings: the checker reads this variable, so the
    // command-line flag and ALPHASHAPE_NO_UPDATE_CHECK=1 take the same path.
    if (options.no_update_check) {
        platform::set_env("ALPHASHAPE_NO_UPDATE_CHECK", "1");
    }

    try {
        GuiApp app(options);
        if (options.run_script && !options.gui) {
            // Headless: no window, so no Application backend either (GUI-only calls raise).
            PythonHost& host = app.python_host();
            if (!host.available()) {
                std::fprintf(stderr, "alphashape-gui: %s\n", PythonHost::unavailable_reason().c_str());
                return 1;
            }
            const PythonHost::Output result = host.run_script(*options.run_script, {}, true);
            std::fputs(result.out.c_str(), stdout);
            std::fflush(stdout);
            std::fputs(result.err.c_str(), stderr);
            return result.exit_code ? *result.exit_code : (result.ok ? 0 : 1);
        }
        MainWindow window(app);
        window.show();
        if (options.run_script) {
            window.console_pane()->run_script(QString::fromStdString(*options.run_script));
        }
        if (options.offscreen_smoke) {
            QApplication::processEvents();
            std::puts("gui ready");
            std::fflush(stdout);
            return 0;
        }
        try {
            return QApplication::exec();
        } catch (const std::exception& e) {
            // An exception that escaped every handler: keep a log and ask what to do.
            report_unexpected_error(QString::fromUtf8(e.what()));
            return 1;
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "alphashape-gui: %s\n", e.what());
        return 1;
    }
}
