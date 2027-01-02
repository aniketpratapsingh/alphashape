find_package(GTest REQUIRED)

add_executable(alphashape_tests
    test_platform.cpp
    test_scratch_dir.cpp
    test_checkpoint.cpp
    test_tiled_raster_store.cpp
    test_depth_map_store.cpp
    test_depth_readers.cpp
    test_depth_tiles.cpp
    test_memory_budget.cpp
    test_params.cpp
    test_registry.cpp
    test_undo_stack.cpp
    test_model_commands.cpp
    test_data_model.cpp
    test_run_length_labels.cpp
    test_project_roundtrip.cpp
    test_update.cpp
    test_sample_project.cpp
    test_project_v2.cpp
    test_project_layout.cpp
    test_zip.cpp
    test_zip_stream.cpp
    test_job_db.cpp
    test_run_script.cpp
    test_detector.cpp
    test_detector_gpu.cpp
    test_image_io.cpp
    test_exif.cpp
    test_xmp.cpp
    test_camera_model.cpp
    test_downsample.cpp
    test_add_photos.cpp
    test_camera_groups.cpp
    test_two_view.cpp
    test_five_point.cpp
    test_fundamental.cpp
    test_ransac_equivalence.cpp
    test_matcher.cpp
    test_dog_scale_space.cpp
    test_descriptor_tree.cpp
    test_preselection.cpp
    test_tracks.cpp
    test_match_graph.cpp
    test_reduce_overlap.cpp
    test_tiepoint_ops.cpp
    test_render_images.cpp
    test_render.cpp
    test_match_photos.cpp
    test_match_verification.cpp
    test_guided_matching.cpp
    test_absolute_pose.cpp
    test_triangulation.cpp
    test_rig_constraints.cpp
    test_bundle_adjustment.cpp
    test_covariance.cpp
    test_structure_builder.cpp
    test_hierarchical_sfm.cpp
    test_align_cameras.cpp
    test_align_ops.cpp
    test_optimize_cameras.cpp
    test_antenna.cpp
    test_attitude_prior.cpp
    test_reference_alignment.cpp
    test_optimize_gcp.cpp
    test_geodesy.cpp
    test_similarity.cpp
    test_georeference.cpp
    test_pose_outliers.cpp
    test_georeference_antenna.cpp
    test_georeference_markers.cpp
    test_view_selection.cpp
    test_fusion.cpp
    test_depth_filter.cpp
    test_depth_filter_modes.cpp
    test_patch_match.cpp
    test_patch_match_kernels.cpp
    test_patch_match_pyramid.cpp
    test_census.cpp
    test_patch_match_gpu.cpp
    test_build_dense.cpp
    test_dense_determinism.cpp
    test_depth_reuse.cpp
    test_voxel_grid.cpp
    test_predicates.cpp
    test_delaunay2d.cpp
    test_sibson.cpp
    test_cell_fusion.cpp
    test_mesh_io.cpp
    test_marching_tetrahedra.cpp
    test_mesh_ops.cpp
    test_tv_fusion.cpp
    test_out_of_core_volume.cpp
    test_octree_sweep.cpp
    test_octree_meshing.cpp
    test_tv_fusion_gpu.cpp
    test_tgv_mesh.cpp
    test_adaptive_cubes.cpp
    test_poisson.cpp
    test_poisson_gpu.cpp
    test_matcher_gpu.cpp
    test_decimate.cpp
    test_mesh_smoothing.cpp
    test_refine_model.cpp
    test_mesh_metrics.cpp
    test_colorize_model.cpp
    test_import_model.cpp
    test_mesh_repair.cpp
    test_mesh_selection.cpp
    test_point_normals.cpp
    test_point_cleaning.cpp
    test_colorize.cpp
    test_classify_points_task.cpp
    test_point_select.cpp
    test_ground_classification.cpp
    test_point_cloud_sampling.cpp
    test_cloud_merge.cpp
    test_build_model.cpp
    test_build_model_heightfield.cpp
    test_graph_cuts.cpp
    test_block_model.cpp
    test_volumetric_masks.cpp
    test_export.cpp
    test_obj.cpp
    test_uv_charts.cpp
    test_atlas_pack.cpp
    test_multi_page.cpp
    test_mapping_modes.cpp
    test_texture_io.cpp
    test_delighting.cpp
    test_rasterize.cpp
    test_face_views.cpp
    test_bake.cpp
    test_tiled_bake.cpp
    test_pyramid.cpp
    test_texture_types.cpp
    test_natural_blending.cpp
    test_ghosting.cpp
    test_zncc_views.cpp
    test_radiometry.cpp
    test_texture_transfer.cpp
    test_build_texture.cpp
    test_multispectral_pages.cpp
    test_geotiff.cpp
    test_geotiff_cog.cpp
    test_geotiff_overviews.cpp
    test_raster_calculator.cpp
    test_pansharpen.cpp
    test_export_raster.cpp
    test_tile_writers.cpp
    test_contours.cpp
    test_interpolate.cpp
    test_tgv_denoise.cpp
    test_tgv_gpu.cpp
    test_step_edges.cpp
    test_aerial_fixture.cpp
    test_build_dem.cpp
    test_dem_sources.cpp
    test_dem_sample_spool.cpp
    test_dem_queries.cpp
    test_dem_tgv_tiled.cpp
    test_dem_tiled.cpp
    test_dem_edit.cpp
    test_ortho.cpp
    test_ortho_blend.cpp
    test_blend_gpu.cpp
    test_ortho_gain.cpp
    test_ortho_ghosting.cpp
    test_ortho_seam_costs.cpp
    test_seam_shapes.cpp
    test_ortho_texture_fill.cpp
    test_ortho_surfaces.cpp
    test_build_orthomosaic.cpp
    test_ortho_tiled.cpp
    test_ortho_export_stream.cpp
    test_project_open_cost.cpp
    test_project_lazy_load.cpp
    test_point_cloud_store.cpp
    test_band_preserve.cpp
    test_chunk_ops.cpp
    test_align_chunks.cpp
    test_chunk_alignment.cpp
    test_marker_placement.cpp
    test_marker_detector.cpp
    test_circular_decoder.cpp
    test_apriltag.cpp
    test_detect_markers.cpp
    test_mask_depth.cpp
    test_mask_ops.cpp
    test_generate_masks.cpp
    test_export_masks.cpp
    test_mask_matching.cpp
    test_mask_consumers.cpp
    test_image_quality.cpp
    test_defocus.cpp
    test_refine_markers.cpp
    test_track_markers.cpp
    test_board_detector.cpp
    test_fiducials.cpp
    test_film_geometry.cpp
    test_film_pipeline.cpp
    make_film_frame.cpp
    test_calibrate_camera.cpp
    test_stmap.cpp
    test_vignetting.cpp
    test_convert_images.cpp
    test_reflectance.cpp
    test_calibration_report.cpp
    test_calibration_io.cpp
    test_spherical_camera.cpp
    test_rolling_shutter.cpp
    test_model_manager.cpp
    test_http_https.cpp
    test_marker_sheet.cpp
    test_gpu.cpp
    test_kdtree.cpp
    test_lightgbm.cpp
    test_point_features.cpp
    test_classifier.cpp
    test_point_attributes.cpp
    test_eval_sfm.cpp
    real/test_eth3d_sfm.cpp
    real/test_tanks_and_temples.cpp
    real/test_refine_dtu.cpp
    real/test_vaihingen_classify.cpp
    scale/test_scale.cpp
)

# The ONNX Runtime wrapper tests (the library itself is dlopen'd, so they
# build everywhere and skip the model test when it is absent).
if(ALPHASHAPE_BUILD_ML)
    target_sources(alphashape_tests PRIVATE test_onnx_session.cpp test_u2net.cpp
                   test_generate_masks_ai.cpp)
endif()

# The PROJ-backed CRS suites only exist when PROJ is enabled (the CMake
# option gates the library, so the tests would have nothing to link).
if(ALPHASHAPE_USE_PROJ)
    target_sources(alphashape_tests PRIVATE
        test_crs_context.cpp
        test_crs.cpp
        test_crs_transform.cpp
        test_geotiff_crs.cpp
        test_datum_transform.cpp
        test_local_frame.cpp
        test_geoid.cpp
        test_euler_angles.cpp
        test_reference_convert.cpp
        test_reference_settings.cpp
        test_reference_table.cpp
        test_import_reference.cpp
        test_marker_reference_prediction.cpp
        test_surface_frame.cpp
        test_colorize_crs.cpp
        test_colorize_georef.cpp
        test_point_select_georef.cpp
        test_reproject.cpp
        test_transform_raster.cpp
        test_las.cpp
        test_vertical_heights.cpp)
    # PROJ is linked PRIVATE by alphashape_crs, and this test includes <proj.h>
    # directly for the raw-API assertions; linking the interface target keeps
    # the include directories available without a second package lookup.
    target_link_libraries(alphashape_tests PRIVATE alphashape_proj)
endif()

# test_geotiff_crs.cpp and test_stmap.cpp include <tiffio.h> directly, so the
# headers TIFF is a PRIVATE dependency of alphashape_model must be reachable
# from this suite as well.
target_link_libraries(alphashape_tests PRIVATE TIFF::TIFF)

# test_tile_writers.cpp reads the GeoPackage / MBTiles files back with SQLite
# itself; without SQLite those cases skip (the writers then throw).
if(SQLite3_FOUND)
    if(TARGET SQLite3::SQLite3)
        target_link_libraries(alphashape_tests PRIVATE SQLite3::SQLite3)
        target_compile_definitions(alphashape_tests PRIVATE ALPHASHAPE_USE_SQLITE3=1)
    elseif(TARGET SQLite::SQLite3)
        target_link_libraries(alphashape_tests PRIVATE SQLite::SQLite3)
        target_compile_definitions(alphashape_tests PRIVATE ALPHASHAPE_USE_SQLITE3=1)
    endif()
endif()

target_link_libraries(alphashape_tests PRIVATE
    alphashape_algorithms
    alphashape_update
    alphashape_sfm_eval
    Ceres::ceres
    GTest::gtest
    GTest::gtest_main)

# Where the checked-in fixtures live, for tests that compare against them.
# ALPHASHAPE_SOURCE_DIR is the engine root: the format-drift test reads
# docs/project-format-v2.md from the source tree, not from an installed copy.
target_compile_definitions(alphashape_tests PRIVATE
    ALPHASHAPE_TEST_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/fixtures"
    ALPHASHAPE_SOURCE_DIR="${PROJECT_SOURCE_DIR}")

# The GPU suite starts the real CLI once, to prove that a build with the GPU
# layer compiled in cannot fail to load when no Vulkan runtime is installed (the
# process either lists a device or explains why it cannot). Defined only when the
# CLI exists; the test skips itself otherwise.
if(ALPHASHAPE_BUILD_CLI AND TARGET alphashape-cli)
    # $<TARGET_FILE:...> expands to a forward-slash path on every platform (the
    # GUI suites bake $<TARGET_FILE:alphashape-gui> the same way), so the
    # literal has no backslashes to misread as escapes. $<SHELL_PATH:...> is
    # the wrong tool here: it produces the native cmd form, and the GitHub
    # runner's D:\a\... turned into \a and \s and failed under -Werror.
    target_compile_definitions(alphashape_tests PRIVATE
        "ALPHASHAPE_CLI_EXE=\"$<TARGET_FILE:alphashape-cli>\"")
    add_dependencies(alphashape_tests alphashape-cli)
endif()

# tests/make_v1_fixture.cpp -- regenerates tests/fixtures/v1_project.zip.
# Deliberately not part of the test binary: the fixture is checked in, and this
# target only exists so changing tests/v1_fixture.hpp can be followed by a
# rebuild of the bytes.
add_executable(make_v1_fixture EXCLUDE_FROM_ALL make_v1_fixture.cpp)
target_link_libraries(make_v1_fixture PRIVATE alphashape_algorithms)

# tests/fixtures/crs -- regenerating the checked-in CRS fixtures.
# Opt-in only: the helper is EXCLUDE_FROM_ALL and the custom target is not ALL,
# so this is never built by `all` and never registered as a ctest. Defined only
# for a PROJ build; the Python steps need an interpreter but the target still
# configures (and the skeleton step still works) without one.
if(ALPHASHAPE_USE_PROJ)
    set(_crs_fixture_dir "${CMAKE_CURRENT_SOURCE_DIR}/fixtures/crs")

    # make_skeletons.cpp includes tests/crs_wkt_skeleton.hpp and links PROJ.
    add_executable(make_crs_skeletons EXCLUDE_FROM_ALL
        "${_crs_fixture_dir}/make_skeletons.cpp")
    target_include_directories(make_crs_skeletons PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(make_crs_skeletons PRIVATE alphashape_proj)

    set(_crs_fixture_commands
        COMMAND "$<TARGET_FILE:make_crs_skeletons>"
                "${_crs_fixture_dir}/builtin_wkt_skeletons.txt")

    # The two Python generators download their source (cdn.proj.org and the NGS
    # service respectively); the tests themselves are offline.
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        list(APPEND _crs_fixture_commands
            COMMAND "${Python3_EXECUTABLE}" "${_crs_fixture_dir}/make_egm96_subset.py"
            COMMAND "${Python3_EXECUTABLE}" "${_crs_fixture_dir}/make_ngs_benchmarks.py")
    endif()

    # make_cs2cs_reference.sh needs a POSIX shell and cs2cs on PATH.
    if(UNIX)
        list(APPEND _crs_fixture_commands
            COMMAND sh "${CMAKE_CURRENT_SOURCE_DIR}/make_cs2cs_reference.sh")
    endif()

    add_custom_target(alphashape_crs_fixtures ${_crs_fixture_commands}
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        COMMENT "Regenerating engine/tests/fixtures/crs (EGM96/NGS need network)"
        VERBATIM)
    add_dependencies(alphashape_crs_fixtures make_crs_skeletons)
endif()

# Under ALPHASHAPE_SANITIZE two third-party environment fixes are needed, and
# both must apply to *discovery* as well: CMake's gtest_discover_tests() runs the
# binary with --gtest_list_tests --gtest_output=json:... at build time, and
# GoogleTest's JSON printer trips ASan's container-overflow check (a libc++
# over-allocation false positive, no frame of ours — see cmake/sanitizers/).
# TEST_LAUNCHER is honored by gtest_discover_tests() for both the discovery
# command and the real test invocations, so a single cmake -E env launcher
# covers both. LeakSanitizer is unavailable on macOS arm64, hence detect_leaks=0.
if(ALPHASHAPE_SANITIZE)
    set(_alphashape_asan_supp "${PROJECT_SOURCE_DIR}/cmake/sanitizers/asan.supp")
    # ASan's option parser splits an unquoted value at whitespace, and this
    # source tree lives under a path containing a space, so the suppressions
    # path is wrapped in single quotes — ASan strips them before opening it.
    # ALPHASHAPE_SANITIZE_ASAN_OPTIONS is the leading part of ASAN_OPTIONS (default
    # keeps LeakSanitizer off); the Linux sanitizer CI job passes
    # "detect_leaks=1:abort_on_error=1". lsan.supp only matters when leak detection is on.
    set(_alphashape_lsan_supp "${PROJECT_SOURCE_DIR}/cmake/sanitizers/lsan.supp")
    set_target_properties(alphashape_tests PROPERTIES TEST_LAUNCHER
        "${CMAKE_COMMAND};-E;env;ASAN_OPTIONS=${ALPHASHAPE_SANITIZE_ASAN_OPTIONS}:suppressions='${_alphashape_asan_supp}';LSAN_OPTIONS=suppressions='${_alphashape_lsan_supp}';UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1")
    # The instrumented Debug binary takes longer than the 5 s default just to
    # start up and enumerate its tests, and the slowest tests (StructureBuilder,
    # under ASan) run for several minutes.
    set(_alphashape_discovery_args DISCOVERY_TIMEOUT 120)
    set(_alphashape_test_args PROPERTIES TIMEOUT 3600)
endif()

include(GoogleTest)

# The GPU TV-L1 fusion port's suite is registered like the GPU
# Poisson port's. Every TvFusionGpu test either runs the device path or skips
# with a reason (no device), and on a software device the CPU fallback path is
# asserted. The variable stays until the remaining ports are registered.
set(_alphashape_gpu_ports_filter "")

gtest_discover_tests(alphashape_tests
    ${_alphashape_discovery_args}
    ${_alphashape_test_args}
    TEST_FILTER ${_alphashape_gpu_ports_filter})

# The 12 MP marker-detector timing needs the whole machine: its wall-clock bound
# is only meaningful when ctest is not running other tests beside it. The macOS
# heavy lane runs its tests with --parallel 3, so this one is marked RUN_SERIAL.
# gtest_discover_tests() creates the test at build time, so the property has to
# be attached from a file that CTest includes after test discovery.
set(_alphashape_serial_tests "${CMAKE_CURRENT_BINARY_DIR}/alphashape_serial_tests.cmake")
file(WRITE "${_alphashape_serial_tests}"
    "set_tests_properties(MarkerDetector.TwelveMegapixelTiming PROPERTIES RUN_SERIAL TRUE)\n"
    "set_tests_properties(Markers.AprilTagDecodeRenderedSet PROPERTIES RUN_SERIAL TRUE)\n"
    "set_tests_properties(Markers.DetectCircularTiming PROPERTIES RUN_SERIAL TRUE)\n"
    "set_tests_properties(Board.OneFrameUnderHalfSecond PROPERTIES RUN_SERIAL TRUE)\n"
    # Real-dataset validation: each test skips itself unless its ALPHASHAPE_*_DIR
    # environment variable is set, so the label only selects them (ctest -L real).
    "set_tests_properties(Sfm.Eth3dMedianReprojection Sfm.Eth3dRegistrationRate Sfm.TanksAndTemples Sfm.HierarchicalThousand ClassifyPoints.VaihingenHoldout PROPERTIES LABELS real)\n"
    # Scale validation: judges the results CSV of a run named by ALPHASHAPE_SCALE_DATA
    # and skips without it, so the label only selects them (ctest -L scale).
    "set_tests_properties(Scale.StagesWithinBudget Scale.NoScratchLeak Scale.DeterministicAcrossRuns PROPERTIES LABELS scale)\n")
set_property(DIRECTORY APPEND PROPERTY TEST_INCLUDE_FILES "${_alphashape_serial_tests}")

# geo::Projection (the hand-written Transverse Mercator selector) was deleted
# in favour of the PROJ-backed CRS engine. A stale copy of the
# header would silently let a caller keep using the parallel implementation, so
# this guard fails the configure/build step instead. It is slow-free (a
# configure-time test) and names the offending files.
file(GLOB_RECURSE _alphashape_removed_geo_headers
    "${PROJECT_SOURCE_DIR}/src/model/geo/projection.hpp"
    "${PROJECT_SOURCE_DIR}/src/model/geo/transverse_mercator.hpp")
if(_alphashape_removed_geo_headers)
    message(FATAL_ERROR
        "Removed geo::Projection and TransverseMercator "
        "(src/model/geo/projection.hpp, transverse_mercator.hpp); these files "
        "still exist: ${_alphashape_removed_geo_headers}. Use crs::CoordinateSystem "
        "and crs::CrsTransform instead.")
endif()
