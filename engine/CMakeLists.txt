cmake_minimum_required(VERSION 3.24)

project(alphashape
    VERSION 0.10.1
    DESCRIPTION "Photogrammetry engine"
    LANGUAGES CXX)

# The version the app reports about itself (About box, update check). A release
# build passes its tag (v0.3.0, v0.3.0-rc.2, ...) so a pre-release knows it is
# one: the update check must see v0.3.0-rc.2 as older than v0.3.0, which a bare
# PROJECT_VERSION of 0.3.0 cannot express. A label whose numeric part does not
# match PROJECT_VERSION, or that is not a semantic version, is ignored with a
# warning rather than stamped.
set(ALPHASHAPE_VERSION_LABEL "" CACHE STRING
    "Release tag stamped into the app's reported version (e.g. v0.3.0-rc.2); empty or 'dev' reports PROJECT_VERSION")
set(ALPHASHAPE_DISPLAY_VERSION "${PROJECT_VERSION}")
if(ALPHASHAPE_VERSION_LABEL AND NOT ALPHASHAPE_VERSION_LABEL STREQUAL "dev")
    string(REGEX REPLACE "^[vV]" "" _alphashape_label "${ALPHASHAPE_VERSION_LABEL}")
    if(_alphashape_label MATCHES "^([0-9]+\\.[0-9]+\\.[0-9]+)(-[0-9A-Za-z.-]+)?$")
        if(CMAKE_MATCH_1 VERSION_EQUAL PROJECT_VERSION)
            set(ALPHASHAPE_DISPLAY_VERSION "${_alphashape_label}")
        else()
            message(WARNING "alphashape: version label ${ALPHASHAPE_VERSION_LABEL} does not "
                            "match VERSION ${PROJECT_VERSION}; reporting ${PROJECT_VERSION}")
        endif()
    else()
        message(WARNING "alphashape: version label ${ALPHASHAPE_VERSION_LABEL} is not a "
                        "semantic version; reporting ${PROJECT_VERSION}")
    endif()
endif()

# ---------------------------------------------------------------------------
# Global settings
# ---------------------------------------------------------------------------
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(ALPHASHAPE_BUILD_TESTS   "Build the test suite"        ON)
# PROJ is the CRS engine. Turning it OFF compiles the legacy three-CRS
# stub (projection/transverse_mercator) and skips the Crs.* suites.
option(ALPHASHAPE_USE_PROJ      "Use PROJ for coordinate systems" ON)
option(ALPHASHAPE_BUILD_PYTHON  "Build the Python bindings"   ON)
# Install rules for the PyPI wheel only (see pyproject.toml); replaces the per-OS package rules.
option(ALPHASHAPE_BUILD_WHEEL   "Install only the Python module and PROJ data, for a wheel" OFF)
option(ALPHASHAPE_BUILD_CLI     "Build the CLI application"   ON)
# The ONNX Runtime loader and session wrapper (AI features). ONNX Runtime is
# never linked: it is opened at run time, so this option adds no dependency and the
# release packages neither bundle nor require it.
# HTTPS downloads (the model manager) go through libcurl. ON looks for it and builds without
# HTTPS, with a configure warning, when it is missing; OFF never looks.
option(ALPHASHAPE_WITH_CURL     "Fetch https:// URLs through libcurl" ON)
option(ALPHASHAPE_BUILD_ML      "Build the ONNX Runtime loader and session wrapper" ON)
# Windows only: install rules and the CPack NSIS installer. Off by default
# because it needs a fully populated build (vcpkg DLLs, Qt, VCToolsRedistDir),
# which a developer build on Windows often is not.
option(ALPHASHAPE_BUILD_INSTALLER "Install rules and the NSIS installer (Windows)" OFF)
# The Qt 6 desktop GUI is opt-in. With it ON, a missing Qt 6.6+ (QPalette::Accent) is a
# configuration error rather than a silent downgrade.
option(ALPHASHAPE_BUILD_GUI     "Build the Qt 6 desktop GUI (requires Qt 6.6+)" OFF)
option(ALPHASHAPE_WARNINGS_AS_ERRORS "Treat warnings as errors" OFF)
# Bug-hunting configuration: ASan + UBSan (abort on undefined behaviour), and
# Eigen NaN initialisation so a matrix that is declared then partially written
# surfaces as NaN rather than whatever the heap happened to hold. See TESTING.md.
option(ALPHASHAPE_SANITIZE       "Build with AddressSanitizer + UndefinedBehaviorSanitizer" OFF)
set(ALPHASHAPE_SANITIZE_ASAN_OPTIONS "detect_leaks=0" CACHE STRING
    "ASAN_OPTIONS (without suppressions) the sanitized tests run under; detect_leaks=1 on Linux")
option(ALPHASHAPE_EIGEN_NAN_INIT "Define EIGEN_INITIALIZE_MATRICES_BY_NAN in our translation units" OFF)

# ---------------------------------------------------------------------------
# Portable compiler and platform layer
# ---------------------------------------------------------------------------
# Every policy flag -- the warning set, warnings-as-errors, FP contraction and
# the Windows CRT/header defines -- lives in one interface target and is
# selected per compiler family there (GNU/Clang, clang-cl, MSVC). In-tree
# targets link ALPHASHAPE_COMPILER_FLAGS (through alphashape_warnings, which is
# kept as an alias so the per-directory CMakeLists files need no edit).
include(${CMAKE_SOURCE_DIR}/cmake/alphashape_platform.cmake)
add_library(alphashape_warnings INTERFACE)
target_link_libraries(alphashape_warnings INTERFACE ALPHASHAPE_COMPILER_FLAGS)

# ---------------------------------------------------------------------------
# Sanitizers and Eigen NaN initialisation
# ---------------------------------------------------------------------------
# One interface target every in-tree target links, so the flags reach our
# translation units (and the final link) without touching the prebuilt
# Homebrew libraries, which are not instrumented.
add_library(alphashape_sanitize INTERFACE)
if(ALPHASHAPE_SANITIZE)
    target_compile_options(alphashape_sanitize INTERFACE
        -fsanitize=address,undefined
        -fno-omit-frame-pointer
        -fno-sanitize-recover=undefined)
    target_link_options(alphashape_sanitize INTERFACE
        -fsanitize=address,undefined
        -fno-omit-frame-pointer
        # UBSan prints the diagnostic then aborts; the flag above is what makes
        # the test fail loudly instead of silently continuing past the bug.
        -fno-sanitize-recover=undefined)
    # Marks the instrumented build so a test can widen a *timing* budget (this
    # build is Debug + ASan + UBSan, several times slower than Release). It must
    # never gate a correctness assertion.
    target_compile_definitions(alphashape_sanitize INTERFACE ALPHASHAPE_SANITIZED_BUILD=1)
endif()
if(ALPHASHAPE_EIGEN_NAN_INIT)
    # Applied only through this interface target, i.e. only to our own TUs.
    # See the ODR note in TESTING.md: Eigen objects never cross the Ceres
    # boundary by value; Ceres is driven through raw double* blocks.
    target_compile_definitions(alphashape_sanitize INTERFACE EIGEN_INITIALIZE_MATRICES_BY_NAN)
endif()

# ---------------------------------------------------------------------------
# Dependencies
# ---------------------------------------------------------------------------
# Homebrew installs config packages under /opt/homebrew on Apple silicon, and
# libomp is keg-only (Apple clang ships no OpenMP runtime).
if(APPLE AND EXISTS "/opt/homebrew")
    list(APPEND CMAKE_PREFIX_PATH /opt/homebrew)
    if(NOT OpenMP_ROOT AND EXISTS "/opt/homebrew/opt/libomp")
        set(OpenMP_ROOT /opt/homebrew/opt/libomp)
    endif()
endif()

find_package(Threads REQUIRED)
include(${CMAKE_SOURCE_DIR}/cmake/alphashape_omp.cmake)
find_package(Eigen3 REQUIRED)
find_package(Ceres REQUIRED)
find_package(ZLIB REQUIRED)
set(ALPHASHAPE_HAVE_CURL OFF)
if(ALPHASHAPE_WITH_CURL)
    find_package(CURL)
    if(CURL_FOUND AND TARGET CURL::libcurl)
        set(ALPHASHAPE_HAVE_CURL ON)
    else()
        message(WARNING "alphashape: libcurl not found; this build has no HTTPS support "
                        "(http:// and file:// downloads still work). Install the libcurl "
                        "development package or pass -DALPHASHAPE_WITH_CURL=OFF.")
    endif()
endif()

# ---------------------------------------------------------------------------
# PROJ — coordinate system engine, proj.db and the grid data directory.
# Two discovery paths, because Homebrew ships a CMake config package while the
# Debian/Ubuntu packages ship only proj.pc:
#   1. find_package(PROJ 9.3 CONFIG) -> PROJ::proj
#   2. pkg_check_modules(PROJ IMPORTED_TARGET proj) -> PkgConfig::PROJ
# Either way the interface target below is what the rest of the tree links, so
# a caller never names a package variant.
# ---------------------------------------------------------------------------
if(ALPHASHAPE_USE_PROJ)
    # Test for the *target*, never for PROJ_FOUND: pkg_check_modules caches
    # PROJ_FOUND=1 as an INTERNAL entry, so a build directory that once took
    # the pkg-config path would, on a later reconfigure, read that stale 1 and
    # then link PROJ::proj, which the config package never created.
    find_package(PROJ 9.3 CONFIG QUIET)
    if(TARGET PROJ::proj)
        set(ALPHASHAPE_PROJ_TARGET PROJ::proj)
    else()
        find_package(PkgConfig QUIET)
        if(COMMAND pkg_check_modules)
            pkg_check_modules(PROJ IMPORTED_TARGET QUIET proj>=9.3)
        endif()
        if(TARGET PkgConfig::PROJ)
            set(ALPHASHAPE_PROJ_TARGET PkgConfig::PROJ)
        else()
            message(FATAL_ERROR
                "alphashape: PROJ >= 9.3 is required for the coordinate system "
                "engine.\n"
                "  macOS:  brew install proj\n"
                "  Ubuntu: sudo apt install libproj-dev proj-data\n"
                "Configure with -DALPHASHAPE_USE_PROJ=OFF to build the legacy "
                "three-CRS stub instead (the Crs.* tests are skipped).")
        endif()
    endif()
    # Runtime version probe, used by crs::proj_version() diagnostics and by the
    # Crs.ProjVersionAtLeast9_3 test. Both discovery paths define PROJ_VERSION
    # (find_package from the config's version file, pkg_check_modules from
    # proj.pc); the imported targets do not carry it.
    if(PROJ_VERSION)
        message(STATUS "  PROJ ............. ${PROJ_VERSION} (${ALPHASHAPE_PROJ_TARGET})")
    else()
        message(STATUS "  PROJ ............. >=9.3 (${ALPHASHAPE_PROJ_TARGET})")
    endif()
else()
    message(STATUS "  PROJ ............. disabled (ALPHASHAPE_USE_PROJ=OFF, legacy stub)")
endif()

# One interface target so no module names a package variant. When PROJ is
# disabled the target is empty and the legacy stub compiles instead; the model
# library checks ALPHASHAPE_USE_PROJ in its own CMakeLists.
add_library(alphashape_proj INTERFACE)
if(ALPHASHAPE_USE_PROJ)
    target_link_libraries(alphashape_proj INTERFACE ${ALPHASHAPE_PROJ_TARGET})
    target_compile_definitions(alphashape_proj INTERFACE
        ALPHASHAPE_USE_PROJ=1
        # Used by the data-directory search (step 3: <project>/../tools/proj-data).
        ALPHASHAPE_PROJECT_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
endif()

# ---------------------------------------------------------------------------
# laz-perf -- LAZ (compressed LAS) codec, Apache-2.0.
# Resolution order:
#   1. an installed copy (a lazperf/readers.hpp header plus the lazperf library), as
#      Homebrew and vcpkg provide;
#   2. the pinned 3.4.0 source tarball, fetched once at configure time (SHA-256
#      checked) and built here as a small static library, because the Debian/Ubuntu
#      archives carry no laz-perf package. Needs network at configure time only.
# When neither works the build still succeeds with ALPHASHAPE_HAVE_LAZ=OFF: LAS is
# unaffected and reading or writing ".laz" throws an Error naming the missing library.
# -DALPHASHAPE_WITH_LAZ=OFF skips the lookup entirely.
# ---------------------------------------------------------------------------
option(ALPHASHAPE_WITH_LAZ "Build LAZ support (laz-perf)" ON)
set(ALPHASHAPE_HAVE_LAZ OFF)
add_library(alphashape_lazperf INTERFACE)
if(ALPHASHAPE_WITH_LAZ)
    find_path(ALPHASHAPE_LAZPERF_INCLUDE_DIR lazperf/readers.hpp)
    find_library(ALPHASHAPE_LAZPERF_LIBRARY NAMES lazperf lazperf_s)
    if(ALPHASHAPE_LAZPERF_INCLUDE_DIR AND ALPHASHAPE_LAZPERF_LIBRARY)
        target_include_directories(alphashape_lazperf SYSTEM INTERFACE
            "${ALPHASHAPE_LAZPERF_INCLUDE_DIR}")
        target_link_libraries(alphashape_lazperf INTERFACE "${ALPHASHAPE_LAZPERF_LIBRARY}")
        set(ALPHASHAPE_HAVE_LAZ ON)
        message(STATUS "  laz-perf ......... ${ALPHASHAPE_LAZPERF_LIBRARY}")
    else()
        # file(DOWNLOAD) rather than FetchContent: a failed download must leave the
        # build working without LAZ, and FetchContent turns it into a hard error.
        set(_lazperf_root "${CMAKE_BINARY_DIR}/_deps/lazperf")
        set(_lazperf_tgz "${_lazperf_root}/laz-perf-3.4.0.tar.gz")
        set(alphashape_lazperf_src_SOURCE_DIR "${_lazperf_root}/laz-perf-3.4.0")
        if(NOT EXISTS "${alphashape_lazperf_src_SOURCE_DIR}/cpp/lazperf/readers.hpp")
            file(DOWNLOAD
                https://github.com/hobuinc/laz-perf/archive/refs/tags/3.4.0.tar.gz
                "${_lazperf_tgz}"
                EXPECTED_HASH SHA256=ddc1219cac345aee53a33b52dde6b28892e85708b848ab6831dc0c9aa795534d
                TLS_VERIFY ON
                STATUS _lazperf_status)
            list(GET _lazperf_status 0 _lazperf_code)
            if(_lazperf_code EQUAL 0)
                file(ARCHIVE_EXTRACT INPUT "${_lazperf_tgz}" DESTINATION "${_lazperf_root}")
            else()
                message(STATUS "  laz-perf download failed: ${_lazperf_status}")
                file(REMOVE "${_lazperf_tgz}")
            endif()
        endif()
        file(GLOB _alphashape_lazperf_sources
            "${alphashape_lazperf_src_SOURCE_DIR}/cpp/lazperf/*.cpp"
            "${alphashape_lazperf_src_SOURCE_DIR}/cpp/lazperf/detail/*.cpp")
        if(_alphashape_lazperf_sources)
            add_library(alphashape_lazperf_static STATIC ${_alphashape_lazperf_sources})
            set_target_properties(alphashape_lazperf_static PROPERTIES
                CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)
            target_include_directories(alphashape_lazperf_static SYSTEM PUBLIC
                "${alphashape_lazperf_src_SOURCE_DIR}/cpp")
            # LAZPERF_VENDORED turns LAZPERF_EXPORT into nothing for a static build.
            target_compile_definitions(alphashape_lazperf_static PUBLIC LAZPERF_VENDORED)
            if(MSVC)
                target_compile_options(alphashape_lazperf_static PRIVATE /w)
            else()
                target_compile_options(alphashape_lazperf_static PRIVATE -w)
            endif()
            target_link_libraries(alphashape_lazperf INTERFACE alphashape_lazperf_static)
            set(ALPHASHAPE_HAVE_LAZ ON)
            message(STATUS "  laz-perf ......... 3.4.0 (fetched, built in-tree)")
        else()
            message(WARNING "alphashape: laz-perf was not found and could not be fetched; "
                            "this build reads and writes LAS only (LAZ reports a clear "
                            "error). Install laz-perf or pass -DALPHASHAPE_WITH_LAZ=OFF.")
        endif()
    endif()
else()
    message(STATUS "  laz-perf ......... disabled (ALPHASHAPE_WITH_LAZ=OFF)")
endif()

# Image codecs. These are keg-only Homebrew formulae, and CMake's FindJPEG /
# FindPNG / FindTIFF modules prefer the copies buried in
# /Library/Frameworks/Mono.framework/Headers when it is on the default search
# path — which is why the framework copy of libpng (1.4.12) would otherwise
# shadow the keg's 1.6.x. Demoting framework search *for these lookups only* is
# what makes the modules pick the Homebrew headers and libraries; the version
# assertion below turns a silent regression into a configure error.
set(ALPHASHAPE_SAVED_FIND_FRAMEWORK "${CMAKE_FIND_FRAMEWORK}")
if(APPLE AND EXISTS "/opt/homebrew")
    foreach(_alphashape_keg jpeg-turbo libpng libtiff)
        if(EXISTS "/opt/homebrew/opt/${_alphashape_keg}")
            list(APPEND CMAKE_PREFIX_PATH "/opt/homebrew/opt/${_alphashape_keg}")
        endif()
    endforeach()
    set(CMAKE_FIND_FRAMEWORK LAST)
endif()

find_package(JPEG REQUIRED)
find_package(PNG REQUIRED)
find_package(TIFF REQUIRED)
# The job database prefers SQLite and falls back to a JSON-lines log.
# Optional on purpose: every lane compiles and tests the fallback regardless.
find_package(SQLite3 QUIET)

# Qt is LGPL-3: it is always linked dynamically (the official binaries are shared).
# ShaderTools provides qt_add_shaders(), which turns the viewport's GLSL into the .qsb files
# every QRhi backend loads; the GuiPrivate module supplies the RHI headers (rhi/qrhi.h).
if(ALPHASHAPE_BUILD_GUI)
    find_package(Qt6 6.7 QUIET COMPONENTS Widgets Test ShaderTools Network)
    if(NOT Qt6_FOUND)
        message(FATAL_ERROR "alphashape: ALPHASHAPE_BUILD_GUI=ON but Qt 6.7 or newer (Widgets, "
                            "Test, ShaderTools, Network) was not found. Point CMAKE_PREFIX_PATH at a Qt 6 "
                            "install, or pass -DALPHASHAPE_BUILD_GUI=OFF.")
    endif()
endif()

# Restore only what was there: on non-Apple hosts CMAKE_FIND_FRAMEWORK is unset,
# and assigning an empty string back leaves an invalid value that later
# find_package(Python3) calls warn about.
if(DEFINED ALPHASHAPE_SAVED_FIND_FRAMEWORK AND
   NOT "${ALPHASHAPE_SAVED_FIND_FRAMEWORK}" STREQUAL "")
    set(CMAKE_FIND_FRAMEWORK "${ALPHASHAPE_SAVED_FIND_FRAMEWORK}")
else()
    unset(CMAKE_FIND_FRAMEWORK)
endif()

# A version below 1.6 means FindPNG matched a stale framework or system copy
# rather than the Homebrew keg, which would decode differently.
if(PNG_VERSION_STRING VERSION_LESS "1.6")
    if(APPLE)
        message(FATAL_ERROR "alphashape: found libpng ${PNG_VERSION_STRING}, expected >= 1.6 from "
                            "/opt/homebrew/opt/libpng")
    else()
        message(FATAL_ERROR "alphashape: found libpng ${PNG_VERSION_STRING}, expected >= 1.6")
    endif()
endif()

# Every module includes headers relative to src/, e.g. "common/core/chunk.hpp".
set(ALPHASHAPE_INCLUDE_DIR ${PROJECT_SOURCE_DIR}/src)

# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------
add_subdirectory(src)
# Offline developer tools (not shipped): the point-classifier trainer.
add_subdirectory(tools)

# Tests are registered from more than one directory (tests/ for the C++ suite,
# python/ for the Python parity and CLI end-to-end checks), so enable testing at
# the top level unconditionally. ALPHASHAPE_BUILD_TESTS gates only the C++ suite
# below; the Python front end's own tests always register.
enable_testing()

if(ALPHASHAPE_BUILD_TESTS)
    add_subdirectory(tests)
    if(ALPHASHAPE_BUILD_GUI)
        add_subdirectory(tests/gui)
    endif()
endif()

if(ALPHASHAPE_BUILD_PYTHON)
    add_subdirectory(python)
endif()

# ---------------------------------------------------------------------------
# Install layout and packages
#   Linux: .deb via CPack, AppImage from the same install tree
#   macOS: app bundle inputs for packaging/macos/build-app.sh
#   Windows: NSIS installer via CPack
# ---------------------------------------------------------------------------
if(ALPHASHAPE_BUILD_WHEEL)
    include(${CMAKE_SOURCE_DIR}/cmake/alphashape_wheel.cmake)
elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    include(${CMAKE_SOURCE_DIR}/cmake/alphashape_install.cmake)
elseif(APPLE)
    include(${CMAKE_SOURCE_DIR}/cmake/alphashape_macos_bundle.cmake)
elseif(WIN32 AND ALPHASHAPE_BUILD_INSTALLER)
    include(${CMAKE_SOURCE_DIR}/cmake/alphashape_windows_install.cmake)
endif()

# ---------------------------------------------------------------------------
# Source guards
# ---------------------------------------------------------------------------
# tools/check_rng_order.py flags seeded scenes whose draws the compiler is free
# to reorder (two draws in one argument list or initialiser) and the
# std::*_distribution uses that are not portable across libc++ and libstdc++.
# Both made the same seed build different scenes on macOS and Linux, so this
# runs with the suite instead of only when someone remembers to look.
find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND)
    # Resolved when the test runs, not baked in: CI configures on one runner
    # image and runs the tests on another, and this script is stdlib-only, so
    # any Python 3 will do (no version constraint).
    add_test(
        NAME rng_order_check
        COMMAND ${CMAKE_COMMAND}
            -DTEST_SCRIPT=${PROJECT_SOURCE_DIR}/tools/check_rng_order.py
            -DEXPECTED_VERSION=
            -DCONFIGURED_PYTHON=${Python3_EXECUTABLE}
            -DPYTHONPATH=
            "-DTEST_ARGS=${PROJECT_SOURCE_DIR}/src;${PROJECT_SOURCE_DIR}/tests"
            -P "${CMAKE_SOURCE_DIR}/cmake/run_python_test.cmake")
    set_tests_properties(rng_order_check PROPERTIES LABELS "source-guard")
endif()


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
message(STATUS "")
message(STATUS "alphashape ${ALPHASHAPE_DISPLAY_VERSION}")
message(STATUS "  build type ....... ${CMAKE_BUILD_TYPE}")
message(STATUS "  OpenMP ........... ${OpenMP_CXX_FOUND}")
message(STATUS "  tests ............ ${ALPHASHAPE_BUILD_TESTS}")
message(STATUS "  python bindings .. ${ALPHASHAPE_BUILD_PYTHON}")
message(STATUS "  CLI .............. ${ALPHASHAPE_BUILD_CLI}")
if(WIN32)
    message(STATUS "  installer ........ ${ALPHASHAPE_BUILD_INSTALLER} (NSIS via CPack)")
endif()
message(STATUS "  sanitizers ....... ${ALPHASHAPE_SANITIZE} (ASan+UBSan)")
message(STATUS "  Eigen NaN init ... ${ALPHASHAPE_EIGEN_NAN_INIT}")
message(STATUS "  CRS engine ....... ${ALPHASHAPE_USE_PROJ} (PROJ)")
message(STATUS "")
