#pragma once

// GuiApplicationBackend: what `alphashape.application()` reaches into while the GUI runs. It is
// the GUI's implementation of the Python module's ApplicationBackend seam
// (python/bindings/app_backend.hpp): the open Document, the job manager and the version.
// Only compiled into builds that embed Python.

#if defined(ALPHASHAPE_GUI_PYTHON)

#include <cstdint>
#include <memory>
#include <string>

#include "app_backend.hpp"

namespace alphashape::gui {

class GuiApp;

class GuiApplicationBackend final : public alphashape::python::ApplicationBackend {
public:
    explicit GuiApplicationBackend(GuiApp& app) : app_(app) {}

    /// Throws alphashape::Error while a task runs (it owns the document then).
    std::shared_ptr<Document> document() override;
    std::uint64_t enqueue_task(const std::string& task, Params params,
                               std::int32_t chunk_id) override;
    bool busy() const override;
    bool wait_idle(int timeout_ms) override;
    std::string version() const override;

    /// How many times a script asked for the document; the console compares it before and
    /// after a run to learn whether the script may have edited the project.
    std::uint64_t document_requests() const { return document_requests_; }

private:
    GuiApp& app_;
    std::uint64_t document_requests_ = 0;
};

}  // namespace alphashape::gui

#endif
