# Shared by the Linux and Windows install rules: what of a python-build-standalone tree is
# shipped. The macOS app is assembled by packaging/macos/build-app.sh with the same list.
# The standard library, lib-dynload / DLLs and the shared libpython stay; test suites, IDLE, Tk,
# demos, ensurepip, pip, bytecode caches, headers and static libraries go.
set(ALPHASHAPE_PYTHON_RUNTIME_EXCLUDES
    PATTERN "test" EXCLUDE
    PATTERN "tests" EXCLUDE
    PATTERN "idlelib" EXCLUDE
    PATTERN "tkinter" EXCLUDE
    PATTERN "turtledemo" EXCLUDE
    PATTERN "ensurepip" EXCLUDE
    PATTERN "pip" EXCLUDE
    PATTERN "pip-*" EXCLUDE
    PATTERN "__pycache__" EXCLUDE
    PATTERN "config-*" EXCLUDE
    PATTERN "include" EXCLUDE
    PATTERN "pkgconfig" EXCLUDE
    PATTERN "share" EXCLUDE
    PATTERN "bin" EXCLUDE
    PATTERN "Scripts" EXCLUDE
    PATTERN "libs" EXCLUDE
    PATTERN "tcl" EXCLUDE
    PATTERN "_tkinter*" EXCLUDE
    PATTERN "tcl*.dll" EXCLUDE
    PATTERN "tk*.dll" EXCLUDE
    PATTERN "*.a" EXCLUDE
    PATTERN "*.pdb" EXCLUDE
    PATTERN "*.lib" EXCLUDE)
