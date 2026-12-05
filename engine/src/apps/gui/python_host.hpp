#pragma once

// PythonHost: the interpreter embedded in the GUI process, behind the Console pane and the
// `-r` / `--gui` command line.
//
// One interpreter per process, created lazily on first use (a session that never opens the
// console never pays for it; the start is timed and logged at debug level, target <= 120 ms).
// The REPL and scripts share the interpreter's `__main__` namespace, so a name bound in the
// console is visible to a script that runs afterwards and the other way round. Every call runs
// on the calling (GUI) thread with the GIL held; scripts that need engine work queue tasks
// through `alphashape.application().enqueue_task(...)` and the job manager runs them on its
// worker thread.
//
// The `alphashape` module the interpreter imports is the very module the extension build ships
// (engine/python/bindings/module.cpp), registered as a built-in so it shares this process's
// engine state (the Log sink, the task registry, the open Document) instead of loading a second
// copy of it.
//
// A build without Python (ALPHASHAPE_BUILD_PYTHON=OFF, or no embeddable interpreter found at
// configure time) compiles a host whose available() is false; unavailable_reason() says why and
// the console shows it in a disabled Python tab.

#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace alphashape::gui {

class GuiApp;

class PythonHost {
public:
    /// What one statement or script printed, and whether it ended normally. A raised exception
    /// leaves ok == false and its traceback in `err` (the session keeps going).
    struct Output {
        bool ok = true;
        std::string out;
        std::string err;
        /// The script asked for the open document, so it may have edited it.
        bool touched_document = false;
        /// Set when the script ended through SystemExit and the caller asked for it to be
        /// honoured (run_script with honor_exit): the process status the script asked for.
        std::optional<int> exit_code;
    };

    explicit PythonHost(GuiApp& app);
    ~PythonHost();
    PythonHost(const PythonHost&) = delete;
    PythonHost& operator=(const PythonHost&) = delete;

    /// True when this build can embed Python at all.
    static bool compiled_in();
    /// Why the Python tab is disabled; empty when compiled_in().
    static std::string unavailable_reason();

    bool available() const { return compiled_in(); }
    /// True once the interpreter exists (it is created by the first start/execute/run_script).
    bool started() const;
    /// Create the interpreter if needed. On failure returns false and fills `error`.
    bool start(std::string* error = nullptr);
    /// Milliseconds the interpreter took to start, 0 before it did.
    double start_milliseconds() const;

    /// Run source text in the shared `__main__` namespace the way an interactive prompt does:
    /// a single expression echoes its value, several statements just run. Never throws.
    Output execute(const std::string& source);
    /// True when `source` is an unfinished block (the console then asks for a continuation line).
    bool needs_more(const std::string& source);
    /// Run a script file in the shared `__main__` namespace with sys.argv = [path] + args.
    /// SystemExit is ignored with a note (the console must keep running) unless `honor_exit`,
    /// the headless `-r` mode: it then ends the script and the status lands in `exit_code`
    /// (None -> 0, int -> itself, 255 when outside 0..255, anything else printed to `err` -> 1).
    Output run_script(const std::string& path, const std::vector<std::string>& args = {},
                      bool honor_exit = false);

    /// Tell the host a window exists. Registers (true) or withdraws (false) the Application
    /// backend that `alphashape.application()` needs for document access and task queueing.
    /// Without it those members raise.
    void set_gui_running(bool running);
    bool gui_running() const { return gui_running_; }

private:
    void prepare_namespace();

    struct Impl;
    GuiApp& app_;
    std::unique_ptr<Impl> impl_;
    bool gui_running_ = false;
};

}  // namespace alphashape::gui
