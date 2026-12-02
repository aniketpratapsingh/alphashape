#include "apps/gui/application_api.hpp"

#if defined(ALPHASHAPE_GUI_PYTHON)

#include <QCoreApplication>
#include <QElapsedTimer>
#include <QEventLoop>

#include "apps/gui/app.hpp"
#include "base/utils/error.hpp"

#ifndef ALPHASHAPE_GUI_VERSION
#define ALPHASHAPE_GUI_VERSION "0.0.0"
#endif

namespace alphashape::gui {

std::shared_ptr<Document> GuiApplicationBackend::document() {
    if (app_.jobs().busy()) {
        throw Error("the document is in use by a running task; call wait_idle() first");
    }
    ++document_requests_;
    return app_.shared_document();
}

std::uint64_t GuiApplicationBackend::enqueue_task(const std::string& task, Params params,
                                                  std::int32_t chunk_id) {
    return app_.jobs().submit(task, std::move(params), chunk_id);
}

bool GuiApplicationBackend::busy() const { return app_.jobs().busy(); }

bool GuiApplicationBackend::wait_idle(int timeout_ms) {
    QElapsedTimer clock;
    clock.start();
    // User input is excluded so a key press cannot start another console command while this
    // one is still running.
    while (app_.jobs().busy() && clock.elapsed() < timeout_ms) {
        QCoreApplication::processEvents(QEventLoop::ExcludeUserInputEvents, 20);
    }
    return !app_.jobs().busy();
}

std::string GuiApplicationBackend::version() const { return ALPHASHAPE_GUI_VERSION; }

}  // namespace alphashape::gui

#endif
