# alphashape_algorithms — the pipeline stages, plus the built-in task
# registration block (builtin_tasks.cpp). Front ends link this target.
# v0 implements feature detection only; later stages add match/, sfm/,
# stereo/, depth/, elevation/.

add_library(alphashape_algorithms STATIC
    builtin_tasks.cpp
    chunk/align_chunks_task.cpp
    chunk/append_project_task.cpp
    chunk/duplicate_chunk_task.cpp
    chunk/merge_chunks_task.cpp
    photos/add_photos_task.cpp
    photos/focal_prior.cpp
    photos/camera_groups.cpp
    photos/analyze_images_task.cpp
    photos/image_quality.cpp
    photos/defocus.cpp
    photos/undistort_map.cpp
    photos/convert_images_task.cpp
    photos/reflectance.cpp
    photos/locate_panels_task.cpp
    photos/calibrate_reflectance_task.cpp
    photos/reduce_overlap_task.cpp
    reference/xmp_reference.cpp
    reference/reference_orientation.cpp
    reference/align_from_reference_task.cpp
    feature/dog_detector.cpp
    feature/dog_gpu.cpp
    feature/mldb_descriptor.cpp
    feature/mldb_gpu.cpp
    feature/detect_features_task.cpp
    jobs/run_script_task.cpp
    match/descriptor_tree.cpp
    match/rkdtree.cpp
    match/hctree.cpp
    match/hamming_matcher.cpp
    match/hamming_kernels.cpp
    match/hamming_gpu.cpp
    match/preselection.cpp
    match/tracks.cpp
    match/ransac_3d.cpp
    match/guided.cpp
    match/cluster_filter.cpp
    match/match_graph.cpp
    match/match_photos_task.cpp
    markers/project_markers.cpp
    markers/marker_detector.cpp
    markers/target_patterns.cpp
    markers/circular_decoder.cpp
    markers/tag_families.cpp
    markers/tag_family_data.cpp
    markers/apriltag_decoder.cpp
    markers/cross_decoder.cpp
    markers/detect_markers_task.cpp
    markers/refine_markers_task.cpp
    markers/track_markers_task.cpp
    markers/marker_sheet.cpp
    mask/depth_mask.cpp
    mask/mask_ops.cpp
    mask/mask_ops_task.cpp
    mask/generate_masks_task.cpp
    mask/mask_application.cpp
    calibration/board_detector.cpp
    calibration/fiducials.cpp
    calibration/calibrate.cpp
    calibration/calibrate_camera_task.cpp
    calibration/detect_fiducials_task.cpp
    calibration/calibrate_fiducials_task.cpp
    calibration/calibration_report.cpp
    calibration/export_stmap_task.cpp
    calibration/stmap.cpp
    calibration/estimate_vignetting_task.cpp
    calibration/calibration_io.cpp
    sfm/five_point.cpp
    sfm/essential.cpp
    sfm/fundamental.cpp
    sfm/absolute_pose.cpp
    sfm/triangulation.cpp
    sfm/bundle_adjustment.cpp
    sfm/rig_constraints.cpp
    sfm/covariance.cpp
    sfm/adaptive_fit.cpp
    sfm/structure_builder.cpp
    sfm/initial_poses.cpp
    sfm/hierarchical_builder.cpp
    sfm/graph_partition.cpp
    sfm/components.cpp
    sfm/align_cameras_task.cpp
    sfm/optimize_cameras_task.cpp
    sfm/triangulate_tie_points_task.cpp
    sfm/tiepoint_ops.cpp
    point_cloud/clean_tiepoints_task.cpp
    point_cloud/thin_tiepoints_task.cpp
    point_cloud/filter_tiepoints_task.cpp
    point_cloud/sampling.cpp
    point_cloud/filter_task.cpp
    point_cloud/merge.cpp
    point_cloud/merge_task.cpp
    point_cloud/build_tie_points_task.cpp
    point_cloud/select_task.cpp
    sfm/update_transform_task.cpp
    sfm/georeference.cpp
    sfm/pose_outliers.cpp
    sfm/similarity.cpp
    sfm/chunk_align.cpp
    stereo/view_selection.cpp
    stereo/census.cpp
    stereo/depth_pyramid.cpp
    stereo/patch_match.cpp
    stereo/patch_match_kernels.cpp
    stereo/tiled_patch_match.cpp
    stereo/patch_match_gpu.cpp
    stereo/depth_filter.cpp
    stereo/depth_repair.cpp
    stereo/depth_map_reader.cpp
    stereo/fusion.cpp
    stereo/build_depth_maps_task.cpp
    stereo/build_point_cloud_task.cpp
    mesh/histogram_ray.cpp
    mesh/tv_fusion.cpp
    mesh/out_of_core_mesher.cpp
    mesh/out_of_core_volume.cpp
    mesh/brick_histogram.cpp
    mesh/volume_halo_cache.cpp
    mesh/volume_sweep.cpp
    mesh/tv_fusion_gpu.cpp
    mesh/tgv_functional.cpp
    mesh/adaptive_cubes.cpp
    mesh/poisson.cpp
    mesh/poisson_gpu.cpp
    mesh/build_model_task.cpp
    mesh/height_field.cpp
    mesh/graph_cuts.cpp
    mesh/graph_cuts_source.cpp
    mesh/block_model.cpp
    mesh/volumetric_masks.cpp
    mesh/export_tasks.cpp
    mesh/render_images_task.cpp
    mesh/colorize.cpp
    mesh/colorize_task.cpp
    mesh/smooth.cpp
    mesh/smooth_task.cpp
    mesh/refine_view.cpp
    mesh/refine_cost.cpp
    mesh/refine.cpp
    mesh/refine_task.cpp
    mesh/decimate_task.cpp
    mesh/transfer.cpp
    mesh/import_model_task.cpp
    mesh/close_holes.cpp
    mesh/topology.cpp
    mesh/repair_tasks.cpp
    point_cloud/calculate_normals_task.cpp
    point_cloud/clean_task.cpp
    point_cloud/smooth_cloud_task.cpp
    point_cloud/colorize.cpp
    point_cloud/colorize_task.cpp
    point_cloud/classify_points_task.cpp
    point_cloud/classify_overlap_task.cpp
    texture/face_views.cpp
    texture/ghosting.cpp
    texture/focus_filter.cpp
    texture/bake.cpp
    texture/page_store.cpp
    texture/tiled_bake.cpp
    texture/page_layout.cpp
    texture/multispectral.cpp
    texture/uv_mapping_modes.cpp
    texture/pyramid.cpp
    texture/radiometry.cpp
    texture/texture_types.cpp
    texture/zncc_views.cpp
    texture/transfer.cpp
    texture/bake_gpu.cpp
    texture/build_uv_task.cpp
    texture/build_texture_task.cpp
    texture/resize.cpp
    texture/delighting.cpp
    texture/export_texture.cpp
    texture/import_texture.cpp
    texture/uv_stats.cpp
    elevation/interpolate.cpp
    elevation/cell_fusion.cpp
    elevation/sibson.cpp
    elevation/tgv_denoise.cpp
    elevation/tgv_tiled.cpp
    elevation/tgv_gpu.cpp
    elevation/dem_queries.cpp
    elevation/palette.cpp
    elevation/step_edges.cpp
    elevation/dem_sources.cpp
    elevation/dem_sample_spool.cpp
    elevation/surface_frame.cpp
    elevation/dem_builder.cpp
    elevation/dem_edit.cpp
    elevation/dem_edit_task.cpp
    elevation/build_dem_task.cpp
    elevation/export_crs.cpp
    elevation/height_label.cpp
    elevation/export_dem_task.cpp
    elevation/transform_raster.cpp
    elevation/transform_raster_task.cpp
    elevation/contours.cpp
    elevation/export_formats.cpp
    raster/raster_calculator.cpp
    raster/indices.cpp
    raster/raster_transform.cpp
    raster/panel_calibration.cpp
    raster/export_raster.cpp
    raster/export_raster_task.cpp
    raster/prescription.cpp
    raster/prescription_task.cpp
    ortho/orthorectify.cpp
    ortho/photo_tile_store.cpp
    ortho/seamlines.cpp
    ortho/seam_shapes.cpp
    ortho/seam_layer.cpp
    ortho/roof_edges.cpp
    ortho/blend.cpp
    ortho/blend_gpu.cpp
    ortho/gain.cpp
    ortho/colour_model.cpp
    ortho/ghosting.cpp
    ortho/texture_fill.cpp
    ortho/build_orthomosaic_task.cpp
    ortho/export_orthomosaic_task.cpp
    ortho/export_orthophotos_task.cpp
    ortho/render_model.cpp
    ortho/build_seamlines_task.cpp
    ortho/ortho_update_tasks.cpp
    ortho/pansharpen.cpp
    ortho/pansharpen_task.cpp
    mask/guided_filter.cpp
    ml/lightgbm_loader.cpp
    ml/gbdt_trainer.cpp
    point_cloud/features.cpp
    point_cloud/point_classification.cpp
    point_cloud/render.cpp
    point_cloud/statistics.cpp
    point_cloud/ground_common.cpp
    point_cloud/ground_axelsson.cpp
    point_cloud/ground_csf.cpp
    point_cloud/classify_ground_task.cpp
)

target_include_directories(alphashape_algorithms PUBLIC ${ALPHASHAPE_INCLUDE_DIR})
target_link_libraries(alphashape_algorithms PUBLIC
    alphashape_core
    alphashape_image
    alphashape_gpu)
target_link_libraries(alphashape_algorithms PRIVATE Ceres::ceres TIFF::TIFF)

# Where python/CMakeLists.txt puts the built module. RunScript
# prepends this to the child's PYTHONPATH; the CLI's --python-path overrides it
# at runtime through ALPHASHAPE_PYTHON_MODULE_DIR.
target_compile_definitions(alphashape_algorithms PRIVATE
    "ALPHASHAPE_PYTHON_MODULE_DIR=\"${CMAKE_BINARY_DIR}/python\"")

# The algorithms layer links the CRS engine explicitly (it already reaches
# it through alphashape_model, but DEM/ortho tasks call crs:: directly).
# PRIVATE: no algorithm header exposes PROJ or crs headers.
#
# The reference conversion is built only with the engine: with
# -DALPHASHAPE_USE_PROJ=OFF there is no CRS to convert into, and the header
# names crs:: types its caller cannot have. The PUBLIC link is what makes a
# consumer of `convert_reference` (the test binary, the Python module) link the
# engine that its signatures need; the engine is a static library whose headers
# carry no <proj.h>, so nothing PROJ-shaped enters the public include surface.
if(TARGET alphashape_crs)
    target_sources(alphashape_algorithms PRIVATE
        reference/convert_reference.cpp
        reference/reference_table.cpp
        reference/reference_xml.cpp
        reference/import_reference_task.cpp
        reference/export_reference_task.cpp)
    target_link_libraries(alphashape_algorithms PUBLIC alphashape_crs)
endif()

# LAS 1.0-1.4 / LAZ point-cloud import (and the LAS branch of ExportPointCloud). The
# coordinate-system records go through the CRS engine, so this is part of the PROJ build.
# LAZ compression is laz-perf (ALPHASHAPE_HAVE_LAZ, set where the library is configured);
# without it the codec still compiles and ".laz" fails with a message naming the library.
if(TARGET alphashape_crs)
    target_sources(alphashape_algorithms PRIVATE
        io/las_crs.cpp
        io/las_reader.cpp
        io/las_writer.cpp
        io/laz_codec.cpp
        io/import_point_cloud_task.cpp)
    if(ALPHASHAPE_HAVE_LAZ)
        target_link_libraries(alphashape_algorithms PRIVATE alphashape_lazperf)
        target_compile_definitions(alphashape_algorithms PRIVATE ALPHASHAPE_HAVE_LAZ=1)
    else()
        target_compile_definitions(alphashape_algorithms PRIVATE ALPHASHAPE_HAVE_LAZ=0)
    endif()
endif()

# Marker codecs and tasks need no CRS at all. They share only the
# locale-independent CSV helpers, which pull in no crs header, so they compile
# in a build without PROJ and ImportMarkers/ExportMarkers stay available there.
target_sources(alphashape_algorithms PRIVATE
    reference/reference_csv.cpp
    reference/markers_io.cpp
    reference/import_markers_task.cpp
    reference/export_markers_task.cpp)

# ONNX Runtime is loaded at run time (dlopen / LoadLibrary), never linked,
# so this adds no dependency: a machine without the library simply reports the AI
# features as unavailable. The tools/onnxruntime tree is one of the places the
# loader looks for a private copy.
if(ALPHASHAPE_BUILD_ML)
    target_sources(alphashape_algorithms PRIVATE
        ml/onnx_loader.cpp
        ml/onnx_session.cpp
        ml/u2net.cpp)
    # GenerateMasks' ai mode is compiled only where the session exists;
    # without it the mode is still accepted and fails with a clear message.
    target_compile_definitions(alphashape_algorithms PRIVATE
        ALPHASHAPE_HAVE_ML=1
        "ALPHASHAPE_ML_TOOLS_DIR=\"${PROJECT_SOURCE_DIR}/../tools/onnxruntime\"")
endif()

# The model manager (index, download, SHA-256 verification, licence gate) has no
# ONNX Runtime dependency, so it is always built; DownloadModels is registered
# unconditionally. The bundled index is compiled in from ml/model_index.json.
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/ml/model_index.json" ALPHASHAPE_MODEL_INDEX_JSON)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/ml/model_index.json")
configure_file(ml/model_index_data.cpp.in
    "${CMAKE_CURRENT_BINARY_DIR}/ml_generated/model_index_data.cpp" @ONLY)
target_sources(alphashape_algorithms PRIVATE
    ml/sha256.cpp
    ml/model_manager.cpp
    ml/download_models_task.cpp
    "${CMAKE_CURRENT_BINARY_DIR}/ml_generated/model_index_data.cpp")
