#pragma once

// The seam between the Python `alphashape.Application` class and a host program.
//
// The `Application` object a script sees (alphashape.application()) is a thin handle. Everything
// it can do beyond reporting the version needs a running front end (the GUI): it reads the open
// project, finds the active chunk and queues tasks on the GUI's job manager. The module cannot
// depend on the GUI, so the GUI registers an ApplicationBackend here when its window exists and
// withdraws it when the window goes away. With no backend registered (a plain `import alphashape`,
// or a headless `-r` run) every GUI-only member raises alphashape.Error.

#include <cstdint>
#include <memory>
#include <string>

#include <pybind11/pybind11.h>

#include "common/core/document.hpp"
#include "common/tasks/params.hpp"

namespace alphashape::python {

class ApplicationBackend {
public:
    virtual ~ApplicationBackend() = default;

    /// The project the front end is editing. Throws alphashape::Error when it cannot be handed
    /// out right now (a task is running and owns it).
    virtual std::shared_ptr<Document> document() = 0;
    /// Queue `task` on the front end's job manager and return its job id. `chunk_id` -1 means the
    /// active chunk. Returns immediately; the task runs on the worker thread.
    virtual std::uint64_t enqueue_task(const std::string& task, Params params,
                                       std::int32_t chunk_id) = 0;
    /// True while a queued task is pending or running.
    virtual bool busy() const = 0;
    /// Process events until no task is pending or `timeout_ms` has passed. Returns true if idle.
    virtual bool wait_idle(int timeout_ms) = 0;
    /// The version the application reports about itself.
    virtual std::string version() const = 0;
};

/// Register (or, with nullptr, withdraw) the backend. The caller keeps ownership and must
/// withdraw it before destroying it. Thread-safe.
void set_application_backend(ApplicationBackend* backend);
/// The registered backend, or nullptr when no GUI is running.
ApplicationBackend* application_backend();
/// Version reported by `Application.version` when no backend is registered.
std::string module_version();

}  // namespace alphashape::python

/// Fills `m` with the whole `alphashape` module. Shared by the extension module (module_entry.cpp)
/// and by the interpreter the GUI embeds, so both expose exactly the same surface.
void alphashape_python_bind_module(pybind11::module_& m);
