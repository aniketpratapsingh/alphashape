# Python bindings: the second front end onto the same task schema.
# The module dispatches through one shared parameter binder.
#
# The module is named `alphashape`. The parity test asserts that the parameter
# keys reachable here equal those written into doc.xml.

# PYBIND11_FINDPYTHON must be set BEFORE find_package(pybind11) so pybind11 uses
# FindPython (the same module we use below) instead of its own legacy probe.
# Without this the two can pick different interpreters — on a machine with more
# than one Python that produces a module linked against the wrong ABI.
set(PYBIND11_FINDPYTHON ON)

find_package(Python3 COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

# The module body is a static library so the GUI's embedded interpreter can register exactly the
# same module (src/apps/gui/python_host.cpp). The extension module below is a thin entry point.
add_library(alphashape_python_bindings STATIC
    bindings/module.cpp
    bindings/app_backend.cpp)
target_include_directories(alphashape_python_bindings PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/bindings)
target_link_libraries(alphashape_python_bindings
    PUBLIC pybind11::pybind11 alphashape_algorithms alphashape_core alphashape_image)
target_compile_definitions(alphashape_python_bindings PRIVATE
    ALPHASHAPE_PYTHON_VERSION="${ALPHASHAPE_DISPLAY_VERSION}")
set_target_properties(alphashape_python_bindings PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON)

pybind11_add_module(alphashape_python bindings/module_entry.cpp)

target_link_libraries(alphashape_python PRIVATE
    alphashape_python_bindings
    alphashape_algorithms
    alphashape_core
    alphashape_image)

set_target_properties(alphashape_python PROPERTIES
    OUTPUT_NAME alphashape
    # LIBRARY_OUTPUT_DIRECTORY is where a .so goes; a Windows .pyd is a DLL-like
    # module and CMake places it via RUNTIME_OUTPUT_DIRECTORY. Both are set to
    # build/python so the module is in one known place on every platform (the
    # tests below, packaging, and the installer all look there).
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/python
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/python)

# The .pyd/.so is loadable only by the CPython it was built against, and its
# file name carries no ABI tag off Linux. Packaging publishes this next to the
# installer so the smoke test can install the same interpreter instead of
# guessing one. Written from Python3_VERSION, which is the version pybind11 and
# the extension itself were configured with.
file(MAKE_DIRECTORY ${CMAKE_BINARY_DIR}/dist)
file(WRITE ${CMAKE_BINARY_DIR}/dist/PYTHON-ABI.txt "${Python3_VERSION}\n")
message(STATUS "  python module ..... alphashape for Python ${Python3_VERSION}")

# ---------------------------------------------------------------------------
# Tests. TESTS=OFF (the default for this build) suppresses the C++ suite in
# tests/, but these belong to the Python front end and run here regardless.
# ---------------------------------------------------------------------------
enable_testing()

set(ALPHASHAPE_PYTHON_DIR ${CMAKE_BINARY_DIR}/python)
set(ALPHASHAPE_DATA_DIR ${PROJECT_SOURCE_DIR}/data)

# The interpreter is resolved when the test runs, not baked in here: CI
# configures the build on one runner image and unpacks it on another, and the
# Homebrew Python the configure found may not exist there. The module is per
# minor version, so the resolver insists on ${Python3_VERSION_MAJOR}.${...MINOR}.
set(ALPHASHAPE_RUN_PYTHON "${CMAKE_SOURCE_DIR}/cmake/run_python_test.cmake")
set(ALPHASHAPE_PYTHON_MINOR "${Python3_VERSION_MAJOR}.${Python3_VERSION_MINOR}")

function(alphashape_add_python_test name script)
    cmake_parse_arguments(ARG "" "TIMEOUT" "" ${ARGN})
    add_test(
        NAME ${name}
        COMMAND ${CMAKE_COMMAND}
            "-DTEST_SCRIPT=${script}"
            "-DEXPECTED_VERSION=${ALPHASHAPE_PYTHON_MINOR}"
            "-DCONFIGURED_PYTHON=${Python3_EXECUTABLE}"
            "-DPYTHONPATH=${ALPHASHAPE_PYTHON_DIR}"
            -P "${ALPHASHAPE_RUN_PYTHON}")
    if(ARG_TIMEOUT)
        set_tests_properties(${name} PROPERTIES TIMEOUT ${ARG_TIMEOUT})
    endif()
endfunction()

# The parameter keys the module exposes must equal those written into doc.xml.
alphashape_add_python_test(python_parity ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_parity.py)

# The dense-product views (Chunk.depth_maps / Chunk.point_cloud) on the same
# three-view scene the parity test uses.
alphashape_add_python_test(python_dense ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_dense.py)

# The mesh view (Chunk.model) and the ExportModel / ExportPointCloud tasks on
# the same three-view scene.
alphashape_add_python_test(python_mesh ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_mesh.py)

# WP-12.7: Chunk.convertReference on the aerial block's EXIF references.
add_test(
    NAME python_reference_convert
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_reference_convert.py)
set_tests_properties(python_reference_convert PROPERTIES
    ENVIRONMENT "PYTHONPATH=${ALPHASHAPE_PYTHON_DIR}")

# WP-13.1: the six reference accuracy properties on Chunk.
add_test(
    NAME python_reference_settings
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_reference_settings.py)
set_tests_properties(python_reference_settings PROPERTIES
    ENVIRONMENT "PYTHONPATH=${ALPHASHAPE_PYTHON_DIR}")

# The DEM / orthomosaic views (Chunk.elevation, Chunk.orthomosaic), the four
# milestone-9 tasks through the Chunk shortcuts, and project persistence of
# both products, on the georeferenced aerial block.
alphashape_add_python_test(python_dem_ortho ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_dem_ortho.py
    TIMEOUT 600)

# The M11 multi-instance asset lists (Chunk.elevations and friends), the
# "builds append, last build is active" rule, the `label` parameters and
# ExportDem's `asset_id` selection, on the georeferenced aerial block.
alphashape_add_python_test(python_assets ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_assets.py
    TIMEOUT 600)

# The texture surface: multi-page UV, BuildTexture, texture_pages / uv_stats and
# the texture task shortcuts, with an export/import and save/re-open round trip.
alphashape_add_python_test(python_texture ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_texture.py
    TIMEOUT 600)

# The raster tools: orthomosaic coverage_area / camera / render_preview, the
# elevation edit and palette views, the DEM / ortho / raster task shortcuts, and
# the DEM -> contours -> TransformRaster -> GPKG and ortho -> seam edit ->
# UpdateOrthomosaic -> KMZ round trips, on the georeferenced aerial block.
alphashape_add_python_test(python_raster_tools
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_raster_tools.py
    TIMEOUT 600)

# Raster transforms, the primary channel and the NDVI pipeline: NDVI through
# the calculator and the built-in index, Camera.primary_channel, the
# RasterTransform value type, Chunk.raster_transform and an index/pseudocolour
# transform through ExportRaster / TransformRaster on an imported elevation.
alphashape_add_python_test(python_raster_tools_ndvi
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_raster_tools_ndvi.py
    TIMEOUT 300)

# Model groups (addModelGroup, Asset.group, undo) and mergeModels.
alphashape_add_python_test(python_model_groups ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_model_groups.py
    TIMEOUT 300)

# The chunk operations (WP-11.6): Document.duplicate_chunk / merge_chunks /
# append_project and the chunk-subset form of Document.save.
alphashape_add_python_test(python_chunk_ops ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_chunk_ops.py
    TIMEOUT 600)

# WP-11.11: the completed data model. Every container, the Marker / MarkerGroup
# / Scalebar / Asset views, command-backed setters with Document.undo/redo,
# chunk add/remove/copy/merge/append and the project round trips.
alphashape_add_python_test(python_data_model
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_data_model.py
    TIMEOUT 600)

# WP-15.5: the mask surface (Chunk.masks / Camera.mask views, generateMasks,
# invertMasks, resetMasks) and the invert-twice save/load digest round trip.
alphashape_add_python_test(python_masks ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_masks.py
    TIMEOUT 600)

# WP-15.16: the machine-learning surface: ModelManager / Application.models (a
# local file:// mirror, no network), classifyPoints / assignClass /
# resetClassification with a hand-written LightGBM model, and the reflectance
# panel wiring. The AI-mask case needs ONNX Runtime plus the verified u2net
# model and skips with the reason when either is absent (the manager and
# classifier need neither).
alphashape_add_python_test(python_ml ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_ml.py
    TIMEOUT 600)

# WP-13.18b: the film-normalised geometry properties on Sensor.
alphashape_add_python_test(python_film ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_film.py)

# WP-11.8: Chunk.group_cameras and Chunk.frame_stats.
alphashape_add_python_test(python_frames ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_frames.py)

# Marker-based chunk alignment (WP-11.7): Document.align_chunks, the marker
# surface, and the recorded similarity.
alphashape_add_python_test(python_align_chunks ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_align_chunks.py
    TIMEOUT 600)

# Alignment close-out: match -> align -> depth -> cloud through Python, the new
# alignment keywords, rolling-shutter and spherical sensor setters.
alphashape_add_python_test(python_alignment ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_alignment.py
    TIMEOUT 900)

# WP-13.4: manual marker placement (addMarker / setMarkerProjection /
# removeMarkerProjection) and marker import/export.
alphashape_add_python_test(python_markers ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_markers.py
    TIMEOUT 600)

# WP-13.12: Chunk.updateTransform (the UpdateTransform task) and its refusal
# contract (applied=0 plus a reason, geometry untouched).
alphashape_add_python_test(python_update_transform
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_update_transform.py
    TIMEOUT 600)

# Tie-point clean-up / thinning / filtering shortcuts and TiePoints.Filter.
alphashape_add_python_test(python_tiepoint_ops
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_tiepoint_ops.py
    TIMEOUT 600)

# WP-12.11: the Python CoordinateSystem surface, the undoable Chunk.crs setter,
# the geoid registry and BuildDem's `projection` parameter. Skips itself when
# the module was built without PROJ (the binding does not exist then).
alphashape_add_python_test(python_crs ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_crs.py
    TIMEOUT 600)

# WP-13.16: Calibration JSON save/load through the Python surface.
alphashape_add_python_test(python_calibration_io
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_calibration_io.py)

# WP-13.20: the calibration surface (Sensor.calibration/fixed_params,
# Calibration p3/p4/covariance and save/load, makeMaster, calibrateCamera,
# exportSTMap and detectFiducials).
alphashape_add_python_test(python_calibration
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_calibration.py
    TIMEOUT 600)

# WP-13.20: reference CSV import/export and the ground_control view.
alphashape_add_python_test(python_reference
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_reference.py
    TIMEOUT 600)

# WP-13.20: the synthetic GCP validation scenarios. The script aligns the
# 12-image fixture five times (no noise, reference noise only, projection noise
# only, consumer-GNSS only, and both noises), triangulates the markers and runs
# UpdateTransform + a bundle adjustment. It exits non-zero when the exact and
# GNSS-only check-point 3D totals exceed 2 mm, the spec scenario (1 cm control
# noise) exceeds 2 cm, or the noisy-image scenarios exceed 1.5x the first-order
# prediction propagated through the true geometry. That is five alignments of
# the same fixture the other light Python pipeline tests use, so it stays in
# the light lanes.
add_test(
    NAME python_gcp_validation
    COMMAND ${CMAKE_COMMAND}
        "-DTEST_SCRIPT=${PROJECT_SOURCE_DIR}/tests/run_gcp_validation.py"
        "-DTEST_ARGS=--synthetic;--ablations"
        "-DEXPECTED_VERSION=${ALPHASHAPE_PYTHON_MINOR}"
        "-DCONFIGURED_PYTHON=${Python3_EXECUTABLE}"
        "-DPYTHONPATH=${ALPHASHAPE_PYTHON_DIR}"
        -P "${ALPHASHAPE_RUN_PYTHON}")
# The heavy/light split is the name list in .github/ci/test-lanes.json (light
# is the default); LABELS records the same choice for any ctest filter.
set_tests_properties(python_gcp_validation PROPERTIES TIMEOUT 900
    LABELS "light")

# WP-13.20: the event-mark and capture-timing parsers the real-block GCP
# protocol's timing diagnostics use. Parsing only; the script's top-level
# `import alphashape` is satisfied by the module this configuration builds.
alphashape_add_python_test(python_gcp_timing
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_gcp_timing.py)

# WP-13.20: the block-doming diagnostics' least-squares fit, convex-hull area
# and variant option translation. Pure helpers; no chunk is built.
alphashape_add_python_test(python_gcp_diagnostics
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_gcp_diagnostics.py)

# WP-13.20: the real-block protocol's reference-frame test. The translation and
# 7-parameter Helmert between adjusted camera centres and stored RTK positions,
# the sign of the empirical correction, and the GPS-week capture epoch are pure
# helpers. The published ETRS89 <-> ITRF2014 check needs pyproj and skips when
# the test environment does not have it.
alphashape_add_python_test(python_gcp_frame
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_gcp_frame.py)

# WP-13.21: the camera reference attitude properties through Python.
alphashape_add_python_test(python_attitude_prior
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_attitude_prior.py)

# WP-13.17: printable marker and chessboard sheets (PDF/PNG by extension).
alphashape_add_python_test(python_marker_sheet
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_marker_sheet.py)

# The CLI end-to-end check needs the built CLI; guard on the option so a
# Python-only configure still works.
if(ALPHASHAPE_BUILD_CLI)
    add_test(
        NAME cli_e2e
        COMMAND ${CMAKE_COMMAND}
            -DCLI=$<TARGET_FILE:alphashape-cli>
            -DFIXTURES=${ALPHASHAPE_DATA_DIR}
            -DWORK=${CMAKE_CURRENT_BINARY_DIR}/cli_e2e_work
            -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/cli_e2e.cmake)
endif()

# Point-cloud and model editing through the Chunk shortcuts: classify ground,
# select, remove, undo, compact/restore, save and reload with the classes kept;
# decimate, smooth, close holes, selection edits, vertex transforms and the
# OBJ/PLY (including texture) import path.
alphashape_add_python_test(python_point_cloud_ops
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_point_cloud_ops.py
    TIMEOUT 300)
alphashape_add_python_test(python_mesh_ops
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_mesh_ops.py
    TIMEOUT 300)
