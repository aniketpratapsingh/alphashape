#include "apps/gui/python_host.hpp"

#if defined(ALPHASHAPE_GUI_PYTHON)

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

#include <pybind11/embed.h>
#include <pybind11/stl.h>

#include "app_backend.hpp"
#include "apps/gui/app.hpp"
#include "apps/gui/application_api.hpp"
#include "base/platform/env.hpp"
#include "base/utils/log.hpp"

namespace py = pybind11;

// The `alphashape` module as a built-in of this process: `import alphashape` finds it before any
// file on sys.path, so the interpreter, the GUI and the job worker all see one copy of the engine.
PYBIND11_EMBEDDED_MODULE(alphashape, m) { alphashape_python_bind_module(m); }

namespace alphashape::gui {

namespace {

/// The helpers the console is built from, run once into a private namespace. Every entry point
/// returns (ok, stdout, stderr); an exception never escapes into C++.
constexpr const char* kBootstrap = R"PY(
import sys, io, os, traceback, codeop, __main__

_compiler = codeop.CommandCompiler()

def needs_more(src):
    try:
        return _compiler(src, "<console>", "single") is None
    except (SyntaxError, ValueError, OverflowError):
        return False

def _run(fn):
    out, err = io.StringIO(), io.StringIO()
    saved = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = out, err
    ok = True
    try:
        try:
            fn()
        except SystemExit:
            err.write("SystemExit ignored: the console keeps running\n")
        except BaseException as exc:
            ok = False
            tb = exc.__traceback__
            while tb is not None and tb.tb_frame.f_globals is globals():
                tb = tb.tb_next
            traceback.print_exception(type(exc), exc, tb, file=err)
    finally:
        sys.stdout, sys.stderr = saved
    return ok, out.getvalue(), err.getvalue()

def execute(src):
    ns = __main__.__dict__
    def fn():
        try:
            code = compile(src, "<console>", "single")
        except SyntaxError:
            code = compile(src, "<console>", "exec")
        exec(code, ns)
    return _run(fn)

def run_script(path, args):
    ns = __main__.__dict__
    def fn():
        with open(path, "rb") as handle:
            data = handle.read()
        saved_argv = sys.argv
        sys.argv = [path] + list(args)
        folder = os.path.dirname(os.path.abspath(path))
        sys.path.insert(0, folder)
        ns["__file__"] = path
        try:
            exec(compile(data, path, "exec"), ns)
        finally:
            sys.argv = saved_argv
            try:
                sys.path.remove(folder)
            except ValueError:
                pass
    return _run(fn)

def reset_main():
    ns = __main__.__dict__
    for key in [k for k in ns if not (k.startswith("__") and k.endswith("__"))]:
        del ns[key]
)PY";

/// Process-wide: an embedded interpreter cannot be cleanly torn down and recreated once pybind11
/// has registered types in it, so it lives until the process ends.
struct Interpreter {
    bool started = false;
    double start_ms = 0.0;
    py::dict* scope = nullptr;  ///< the bootstrap namespace; intentionally never freed
};

Interpreter& interpreter() {
    static Interpreter instance;
    return instance;
}

PythonHost::Output unpack(const py::object& result) {
    const py::tuple parts = result.cast<py::tuple>();
    PythonHost::Output output;
    output.ok = parts[0].cast<bool>();
    output.out = parts[1].cast<std::string>();
    output.err = parts[2].cast<std::string>();
    return output;
}

/// Put the folders of the "Python path" preference at the front of sys.path (those not already
/// there). The list uses the platform path separator.
void add_user_paths(const std::string& list) {
    if (list.empty()) {
        return;
    }
    constexpr char kSeparator = ':';  // the embedded interpreter is not built on Windows
    std::vector<std::string> parts;
    std::size_t begin = 0;
    while (begin <= list.size()) {
        std::size_t end = list.find(kSeparator, begin);
        if (end == std::string::npos) {
            end = list.size();
        }
        if (end > begin) {
            parts.push_back(list.substr(begin, end - begin));
        }
        begin = end + 1;
    }
    try {
        py::list path = py::module_::import("sys").attr("path");
        for (auto it = parts.rbegin(); it != parts.rend(); ++it) {
            const py::str item(*it);
            if (!path.contains(item)) {
                path.attr("insert")(0, item);
            }
        }
    } catch (const std::exception& e) {
        alphashape::log(LogLevel::Warn) << "python: cannot apply the Python path preference: "
                                        << e.what();
    }
}

PythonHost::Output failure(const std::string& message) {
    PythonHost::Output output;
    output.ok = false;
    output.err = message + "\n";
    return output;
}

}  // namespace

struct PythonHost::Impl {
    std::unique_ptr<GuiApplicationBackend> backend;
    bool prepared = false;  ///< this host has reset `__main__` for its own use

    std::uint64_t requests() const { return backend ? backend->document_requests() : 0; }
};

PythonHost::PythonHost(GuiApp& app) : app_(app), impl_(std::make_unique<Impl>()) {}

PythonHost::~PythonHost() {
    set_gui_running(false);
}

bool PythonHost::compiled_in() { return true; }

std::string PythonHost::unavailable_reason() { return {}; }

bool PythonHost::started() const { return interpreter().started; }

double PythonHost::start_milliseconds() const { return interpreter().start_ms; }

bool PythonHost::start(std::string* error) {
    Interpreter& state = interpreter();
    if (state.started) {
        add_user_paths(app_.preferences().python_path.toStdString());
        prepare_namespace();
        return true;
    }
    const auto begin = std::chrono::steady_clock::now();
    try {
#if defined(ALPHASHAPE_PYTHON_BUILD_PREFIX)
        // The interpreter finds its standard library relative to the executable, which is not a
        // Python install. Without PYTHONHOME it falls back to the prefix it was built for; point
        // it at the prefix this binary was configured with when that is still on disk.
        if (platform::get_env("PYTHONHOME").empty()) {
            const std::filesystem::path prefix(ALPHASHAPE_PYTHON_BUILD_PREFIX);
            std::error_code ec;
            if (std::filesystem::exists(prefix / "lib", ec)) {
                platform::set_env("PYTHONHOME", prefix.string());
            }
        }
#endif
        py::initialize_interpreter(false, 0, nullptr, false);
        state.scope = new py::dict();
        (*state.scope)["__name__"] = "alphashape_console";
        (*state.scope)["__builtins__"] = py::module_::import("builtins");
        py::exec(kBootstrap, *state.scope);
        state.started = true;
    } catch (const std::exception& e) {
        if (error != nullptr) {
            *error = std::string("cannot start the Python interpreter: ") + e.what();
        }
        return false;
    }
    state.start_ms = std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - begin)
                         .count();
    alphashape::log(LogLevel::Debug) << "python: interpreter started in " << state.start_ms << " ms";
    add_user_paths(app_.preferences().python_path.toStdString());
    prepare_namespace();
    return true;
}

void PythonHost::prepare_namespace() {
    // A host starts from a clean `__main__`; the interpreter outlives hosts, which matters only
    // where several are created in one process (the tests).
    if (!impl_->prepared) {
        impl_->prepared = true;
        (*interpreter().scope)["reset_main"]();
    }
}

PythonHost::Output PythonHost::execute(const std::string& source) {
    std::string error;
    if (!start(&error)) {
        return failure(error);
    }
    const std::uint64_t before = impl_->requests();
    try {
        Output output = unpack((*interpreter().scope)["execute"](source));
        output.touched_document = impl_->requests() != before;
        return output;
    } catch (const std::exception& e) {
        return failure(e.what());
    }
}

bool PythonHost::needs_more(const std::string& source) {
    std::string error;
    if (!start(&error)) {
        return false;
    }
    try {
        return (*interpreter().scope)["needs_more"](source).cast<bool>();
    } catch (const std::exception&) {
        return false;
    }
}

PythonHost::Output PythonHost::run_script(const std::string& path,
                                          const std::vector<std::string>& args) {
    std::string error;
    if (!start(&error)) {
        return failure(error);
    }
    const std::uint64_t before = impl_->requests();
    try {
        Output output = unpack((*interpreter().scope)["run_script"](path, args));
        output.touched_document = impl_->requests() != before;
        return output;
    } catch (const std::exception& e) {
        return failure(e.what());
    }
}

void PythonHost::set_gui_running(bool running) {
    if (running == gui_running_) {
        return;
    }
    gui_running_ = running;
    if (running) {
        impl_->backend = std::make_unique<GuiApplicationBackend>(app_);
        alphashape::python::set_application_backend(impl_->backend.get());
    } else {
        // Withdraw before the backend dies, but only if it is still ours.
        if (alphashape::python::application_backend() == impl_->backend.get()) {
            alphashape::python::set_application_backend(nullptr);
        }
        impl_->backend.reset();
    }
}

}  // namespace alphashape::gui

#else  // no embeddable Python in this build

namespace alphashape::gui {

struct PythonHost::Impl {};

PythonHost::PythonHost(GuiApp& app) : app_(app) { (void)app_; }
PythonHost::~PythonHost() = default;

bool PythonHost::compiled_in() { return false; }

std::string PythonHost::unavailable_reason() {
    return "This build has no embedded Python. Packaged releases leave it out so the app does not "
           "depend on a Python installation; build from source with "
           "-DALPHASHAPE_GUI_EMBED_PYTHON=ON to use the console.";
}

bool PythonHost::started() const { return false; }
double PythonHost::start_milliseconds() const { return 0.0; }

bool PythonHost::start(std::string* error) {
    if (error != nullptr) {
        *error = unavailable_reason();
    }
    return false;
}

PythonHost::Output PythonHost::execute(const std::string&) {
    Output output;
    output.ok = false;
    output.err = unavailable_reason() + "\n";
    return output;
}

bool PythonHost::needs_more(const std::string&) { return false; }

PythonHost::Output PythonHost::run_script(const std::string&, const std::vector<std::string>&) {
    return execute({});
}

void PythonHost::set_gui_running(bool running) { gui_running_ = running; }

}  // namespace alphashape::gui

#endif
