#include "app_backend.hpp"

#include <atomic>

#ifndef ALPHASHAPE_PYTHON_VERSION
#define ALPHASHAPE_PYTHON_VERSION "0.0.0"
#endif

namespace alphashape::python {

namespace {
std::atomic<ApplicationBackend*> g_backend{nullptr};
}

void set_application_backend(ApplicationBackend* backend) { g_backend.store(backend); }

ApplicationBackend* application_backend() { return g_backend.load(); }

std::string module_version() { return ALPHASHAPE_PYTHON_VERSION; }

}  // namespace alphashape::python
