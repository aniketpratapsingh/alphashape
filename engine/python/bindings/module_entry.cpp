// The loadable extension module: `import alphashape` from any Python. The module body lives in
// module.cpp so the GUI's embedded interpreter can register the very same one.

#include <pybind11/pybind11.h>

#include "app_backend.hpp"

PYBIND11_MODULE(alphashape, m) { alphashape_python_bind_module(m); }
