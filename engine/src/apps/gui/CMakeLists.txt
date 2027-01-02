# alphashape-gui: the Qt 6 desktop front end. Only configured with ALPHASHAPE_BUILD_GUI.
#
# The code lives in a static library so the tests link exactly what the executable runs.
# Qt is linked dynamically (LGPL-3).

set(CMAKE_AUTOMOC ON)

set(ALPHASHAPE_DESIGN_DIR ${PROJECT_SOURCE_DIR}/../design/system)

add_library(alphashape_gui_lib STATIC
    accessibility.cpp
    command_line.cpp
    image_files.cpp
    drop_paths.cpp
    app.cpp
    job_manager.cpp
    jobs/estimate.cpp
    jobs/estimate_model.cpp
    jobs/memory_settings.cpp
    jobs/queue_model.cpp
    jobs/scratch_usage.cpp
    task_dialog.cpp
    calibration_dialog.cpp
    preferences.cpp
    preferences_dialog.cpp
    translations.cpp
    shortcuts_editor.cpp
    run_script_dialog.cpp
    crash_handler.cpp
    crash_dialog.cpp
    about_dialog.cpp
    help_browser.cpp
    model_manager_page.cpp
    generate_masks_dialog.cpp
    mask_tools.cpp
    transform_dialog.cpp
    dialogs/raster_calculator_dialog.cpp
    dialogs/transform_raster_dialog.cpp
    measure_dem.cpp
    marker_tools_dialogs.cpp
    match_graph_dialog.cpp
    match_graph_layout.cpp
    components_dialog.cpp
    camera_group_dialog.cpp
    workflow.cpp
    update_checker.cpp
    update_dialog.cpp
    sample_dialog.cpp
    update_source.cpp
    installer.cpp
    export_controller.cpp
    start_screen.cpp
    main_window.cpp
    workspace_model.cpp
    workspace_pane.cpp
    photos_model.cpp
    photos_pane.cpp
    photo_view.cpp
    views2d/tile_cache.cpp
    viewport/basemap.cpp
    views2d/ortho_view.cpp
    views2d/seam_editor.cpp
    views2d/dem_edit_tools.cpp
    properties_pane.cpp
    log_pane.cpp
    docks/console_pane.cpp
    docks/queue_pane.cpp
    python_host.cpp
    model_tools.cpp
    assign_image_dialog.cpp
    viewer/camera_controller.cpp
    viewer/cloud_tools.cpp
    viewer/region_gizmo.cpp
    viewer/scene.cpp
    viewer/texture_tools.cpp
    viewer/uv_view.cpp
    viewer/viewport_renderer.cpp
    viewer/viewport_widget.cpp
    theme/theme.cpp)
target_include_directories(alphashape_gui_lib PUBLIC ${ALPHASHAPE_INCLUDE_DIR})
target_link_libraries(alphashape_gui_lib
    PUBLIC Qt6::Widgets Qt6::Network alphashape_algorithms alphashape_core alphashape_update
           alphashape_gpu
    PRIVATE alphashape_warnings Qt6::GuiPrivate)

# The console embeds a Python interpreter running the very module the extension build ships
# (python/CMakeLists.txt: alphashape_python_bindings). It needs an embeddable libpython and
# pybind11; without them (or with -DALPHASHAPE_BUILD_PYTHON=OFF) the host compiles to a stub and
# the Python tab shows why it is disabled.
#
# ALPHASHAPE_GUI_EMBED_PYTHON is ON for development and CI builds (so the Console and Scripting
# tests run); those link the build machine's libpython. A packaged build also sets
# ALPHASHAPE_BUNDLE_PYTHON to a relocatable CPython 3.12 tree, which the install rules ship
# privately beside the executable, so a release starts on a machine with a different Python or
# none (python_host.cpp finds the tree relative to the executable). Windows embeds only in that
# bundled case: an embedded interpreter makes the executable depend on the python3 DLL, which a
# package supplies and a development tree does not.
option(ALPHASHAPE_GUI_EMBED_PYTHON "Embed a Python interpreter in the GUI (console, -r/--gui)" ON)
set(ALPHASHAPE_BUNDLE_PYTHON "" CACHE PATH
    "Relocatable CPython tree (python-build-standalone install_only) to ship privately with the GUI")
set(ALPHASHAPE_GUI_HAS_PYTHON OFF)
if(ALPHASHAPE_GUI_EMBED_PYTHON AND ALPHASHAPE_BUILD_PYTHON
   AND (NOT WIN32 OR ALPHASHAPE_BUNDLE_PYTHON))
    set(PYBIND11_FINDPYTHON ON)
    find_package(Python3 COMPONENTS Interpreter Development.Module Development.Embed QUIET)
    if(Python3_Development.Embed_FOUND)
        find_package(pybind11 CONFIG QUIET)
    endif()
    if(Python3_Development.Embed_FOUND AND pybind11_FOUND)
        set(ALPHASHAPE_GUI_HAS_PYTHON ON)
    endif()
endif()
# Visible to the install rules (cmake/alphashape_install.cmake and the Windows one).
set(ALPHASHAPE_GUI_PYTHON_EMBEDDED ${ALPHASHAPE_GUI_HAS_PYTHON} CACHE INTERNAL
    "The GUI embeds Python in this configuration")
if(ALPHASHAPE_GUI_HAS_PYTHON)
    execute_process(
        COMMAND ${Python3_EXECUTABLE} -c "import sys; print(sys.base_prefix)"
        OUTPUT_VARIABLE _alphashape_python_prefix OUTPUT_STRIP_TRAILING_WHITESPACE)
    target_sources(alphashape_gui_lib PRIVATE application_api.cpp)
    target_compile_definitions(alphashape_gui_lib PUBLIC ALPHASHAPE_GUI_PYTHON=1)
    if(_alphashape_python_prefix)
        # Backslashes in a Windows prefix would be read as C escapes in the string literal.
        file(TO_CMAKE_PATH "${_alphashape_python_prefix}" _alphashape_python_prefix)
        target_compile_definitions(alphashape_gui_lib PRIVATE
            ALPHASHAPE_PYTHON_BUILD_PREFIX="${_alphashape_python_prefix}")
    endif()
    target_link_libraries(alphashape_gui_lib PUBLIC alphashape_python_bindings pybind11::embed)
    message(STATUS "  gui python ........ embedded Python ${Python3_VERSION}")
    if(ALPHASHAPE_BUNDLE_PYTHON)
        message(STATUS "  gui python runtime  bundled from ${ALPHASHAPE_BUNDLE_PYTHON}")
    endif()
else()
    message(STATUS "  gui python ........ off (ALPHASHAPE_GUI_EMBED_PYTHON / ALPHASHAPE_BUILD_PYTHON off, Windows without a bundled runtime, or no embeddable Python)")
endif()

# The Reference pane renders the reference table, which is built only with the
# PROJ-backed coordinate engine. A -DALPHASHAPE_USE_PROJ=OFF build leaves the
# dock out entirely (main_window.cpp and the tests guard on the same macro).
if(TARGET alphashape_crs)
    target_sources(alphashape_gui_lib PRIVATE
        reference_model.cpp
        reference_pane.cpp
        crs_picker.cpp
        reference_settings_dialog.cpp)
endif()

# The engine uses `slots` and `signals` as ordinary identifiers (core/assets.hpp), which Qt's
# keyword macros would break, so Qt code here spells them Q_SLOTS / Q_SIGNALS / Q_EMIT.
target_compile_definitions(alphashape_gui_lib PUBLIC QT_NO_KEYWORDS)
target_compile_definitions(alphashape_gui_lib PRIVATE ALPHASHAPE_GUI_VERSION="${ALPHASHAPE_DISPLAY_VERSION}")

# The style sheets are generated from design/system/tokens.json by tools/theme/compile_qss.py
# and checked in; they are embedded so the binary has no files to find at run time.
qt_add_resources(alphashape_gui_lib alphashape_theme
    PREFIX /alphashape/theme
    BASE ${ALPHASHAPE_DESIGN_DIR}
    FILES
        ${ALPHASHAPE_DESIGN_DIR}/alphashape-dark.qss
        ${ALPHASHAPE_DESIGN_DIR}/alphashape-light.qss)

# Bundled fonts (SIL Open Font License 1.1; the licence texts ship beside them).
qt_add_resources(alphashape_gui_lib alphashape_fonts
    PREFIX /alphashape/fonts
    BASE ${CMAKE_CURRENT_SOURCE_DIR}/fonts
    FILES
        fonts/Inter-Variable.ttf
        fonts/JetBrainsMono-Variable.ttf
        fonts/OFL-Inter.txt
        fonts/OFL-JetBrainsMono.txt)

# The viewport shaders. GLSL 440 in, .qsb out: qsb (Qt Shader Tools) translates them to SPIR-V,
# HLSL and MSL at build time, so the renderer loads one resource per stage on every backend.
find_package(Qt6 REQUIRED COMPONENTS ShaderTools)
qt_add_shaders(alphashape_gui_lib alphashape_shaders
    PREFIX /alphashape/shaders
    BASE ${CMAKE_CURRENT_SOURCE_DIR}/viewer/shaders
    FILES
        viewer/shaders/mesh.vert
        viewer/shaders/mesh.frag
        viewer/shaders/points.vert
        viewer/shaders/points.frag
        viewer/shaders/lines.vert
        viewer/shaders/lines.frag)

add_executable(alphashape-gui main.cpp)
target_link_libraries(alphashape-gui PRIVATE alphashape_gui_lib alphashape_warnings)
target_compile_definitions(alphashape-gui PRIVATE ALPHASHAPE_GUI_VERSION="${ALPHASHAPE_DISPLAY_VERSION}")
# Windows gets a GUI subsystem, so starting the app from Explorer or a shortcut
# does not open a console window beside it. Qt's WinMain (Qt6::EntryPointPrivate,
# which Qt6::Core pulls in for a WIN32_EXECUTABLE target) calls the main() below,
# and the shim at the top of main.cpp adopts the parent's console when one
# launched the process, so --help, --version, --offscreen-smoke and the log stay
# visible from a terminal. The other platforms have no console subsystem and keep
# their ordinary executable. Every test that captures this binary's output runs
# through a pipe, where a GUI-subsystem process has valid inherited handles;
# engine/tests/gui/test_shell.cpp proves that.
if(WIN32)
    set_target_properties(alphashape-gui PROPERTIES WIN32_EXECUTABLE TRUE)
else()
    # Explicit rather than left to the default, so a future platform switch does
    # not silently take the console away from a test that reads stdout.
    set_target_properties(alphashape-gui PROPERTIES WIN32_EXECUTABLE FALSE)
endif()
