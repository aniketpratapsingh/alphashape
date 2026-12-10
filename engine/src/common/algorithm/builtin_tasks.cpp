// The built-in registration block.
//
// Every task is registered in one flat sequence at startup: one function, one
// line per task. It lives in the algorithms library,
// not core, so core never depends on concrete algorithms.

#include "common/algorithm/chunk/align_chunks_task.hpp"
#include "common/algorithm/calibration/calibrate_camera_task.hpp"
#include "common/algorithm/calibration/calibrate_fiducials_task.hpp"
#include "common/algorithm/calibration/detect_fiducials_task.hpp"
#include "common/algorithm/calibration/estimate_vignetting_task.hpp"
#include "common/algorithm/calibration/export_stmap_task.hpp"
#include "common/algorithm/chunk/append_project_task.hpp"
#include "common/algorithm/chunk/duplicate_chunk_task.hpp"
#include "common/algorithm/chunk/merge_chunks_task.hpp"
#include "common/algorithm/elevation/build_dem_task.hpp"
#include "common/algorithm/elevation/dem_edit_task.hpp"
#include "common/algorithm/elevation/export_dem_task.hpp"
#include "common/algorithm/elevation/transform_raster_task.hpp"
#include "common/algorithm/ortho/pansharpen_task.hpp"
#include "common/algorithm/feature/detect_features_task.hpp"
#include "common/algorithm/jobs/run_script_task.hpp"
#include "common/algorithm/markers/detect_markers_task.hpp"
#include "common/algorithm/mask/generate_masks_task.hpp"
#include "common/algorithm/mask/mask_ops_task.hpp"
#include "common/algorithm/markers/refine_markers_task.hpp"
#include "common/algorithm/markers/track_markers_task.hpp"
#include "common/algorithm/match/match_photos_task.hpp"
#include "common/algorithm/mesh/build_model_task.hpp"
#include "common/algorithm/mesh/colorize_task.hpp"
#include "common/algorithm/mesh/decimate_task.hpp"
#include "common/algorithm/mesh/export_tasks.hpp"
#include "common/algorithm/mesh/render_images_task.hpp"
#include "common/algorithm/mesh/refine_task.hpp"
#include "common/algorithm/mesh/import_model_task.hpp"
#include "common/algorithm/mesh/repair_tasks.hpp"
#include "common/algorithm/mesh/smooth_task.hpp"
#include "common/algorithm/ml/download_models_task.hpp"
#include "common/algorithm/ortho/build_orthomosaic_task.hpp"
#include "common/algorithm/ortho/build_seamlines_task.hpp"
#include "common/algorithm/ortho/ortho_update_tasks.hpp"
#include "common/algorithm/point_cloud/calculate_normals_task.hpp"
#include "common/algorithm/point_cloud/colorize_task.hpp"
#include "common/algorithm/point_cloud/classify_overlap_task.hpp"
#include "common/algorithm/point_cloud/classify_points_task.hpp"
#include "common/algorithm/point_cloud/classify_ground_task.hpp"
#include "common/algorithm/point_cloud/clean_task.hpp"
#include "common/algorithm/point_cloud/smooth_cloud_task.hpp"
#include "common/algorithm/ortho/export_orthomosaic_task.hpp"
#include "common/algorithm/ortho/export_orthophotos_task.hpp"
#include "common/algorithm/raster/export_raster_task.hpp"
#include "common/algorithm/raster/prescription_task.hpp"
#include "common/algorithm/photos/add_photos_task.hpp"
#include "common/algorithm/photos/analyze_images_task.hpp"
#include "common/algorithm/photos/calibrate_reflectance_task.hpp"
#include "common/algorithm/photos/locate_panels_task.hpp"
#include "common/algorithm/photos/convert_images_task.hpp"
#include "common/algorithm/photos/reduce_overlap_task.hpp"
#include "common/algorithm/point_cloud/clean_tiepoints_task.hpp"
#include "common/algorithm/point_cloud/build_tie_points_task.hpp"
#include "common/algorithm/point_cloud/filter_task.hpp"
#include "common/algorithm/point_cloud/merge_task.hpp"
#include "common/algorithm/point_cloud/select_task.hpp"
#include "common/algorithm/point_cloud/filter_tiepoints_task.hpp"
#include "common/algorithm/point_cloud/thin_tiepoints_task.hpp"
#include "common/algorithm/reference/align_from_reference_task.hpp"
#if defined(ALPHASHAPE_USE_PROJ)
#include "common/algorithm/io/import_point_cloud_task.hpp"
#include "common/algorithm/reference/export_markers_task.hpp"
#include "common/algorithm/reference/export_reference_task.hpp"
#include "common/algorithm/reference/import_markers_task.hpp"
#include "common/algorithm/reference/import_reference_task.hpp"
#endif
#include "common/algorithm/sfm/align_cameras_task.hpp"
#include "common/algorithm/sfm/optimize_cameras_task.hpp"
#include "common/algorithm/sfm/triangulate_tie_points_task.hpp"
#include "common/algorithm/sfm/update_transform_task.hpp"
#include "common/algorithm/stereo/build_depth_maps_task.hpp"
#include "common/algorithm/stereo/build_point_cloud_task.hpp"
#include "common/algorithm/texture/build_texture_task.hpp"
#include "common/algorithm/texture/build_uv_task.hpp"
#include "common/algorithm/texture/export_texture.hpp"
#include "common/algorithm/texture/import_texture.hpp"
#include "common/algorithm/texture/delighting.hpp"
#include "common/algorithm/texture/resize.hpp"
#include "common/tasks/registry.hpp"

namespace alphashape {

void register_builtin_tasks(TaskRegistry& registry) {
    if (registry.find("DetectFeatures") != nullptr) {
        return;  // already registered: calling twice is a no-op
    }
    registry.register_task(std::make_shared<AddPhotosTask>());
    registry.register_task(std::make_shared<AnalyzeImagesTask>());
    registry.register_task(std::make_shared<DetectFeaturesTask>());
    registry.register_task(std::make_shared<MatchPhotosTask>());
    registry.register_task(std::make_shared<AlignCamerasTask>());
    registry.register_task(std::make_shared<OptimizeCamerasTask>());
    registry.register_task(std::make_shared<AlignFromReferenceTask>());
    registry.register_task(std::make_shared<TriangulateTiePointsTask>());
    registry.register_task(std::make_shared<CalibrateCameraTask>());
    registry.register_task(std::make_shared<DetectFiducialsTask>());
    registry.register_task(std::make_shared<CalibrateFiducialsTask>());
    registry.register_task(std::make_shared<ExportSTMapTask>());
    registry.register_task(std::make_shared<EstimateVignettingTask>());
    registry.register_task(std::make_shared<ConvertImagesTask>());
    registry.register_task(std::make_shared<LocateReflectancePanelsTask>());
    registry.register_task(std::make_shared<CalibrateReflectanceTask>());
    registry.register_task(std::make_shared<ReduceOverlapTask>());
    registry.register_task(std::make_shared<CleanTiePointsTask>());
    registry.register_task(std::make_shared<ThinTiePointsTask>());
    registry.register_task(std::make_shared<FilterTiePointsTask>());
    registry.register_task(std::make_shared<FilterPointCloudTask>());
    registry.register_task(std::make_shared<MergeAssetsTask>());
    registry.register_task(std::make_shared<SplitPointCloudTask>());
    registry.register_task(std::make_shared<DuplicateAssetTask>());
    registry.register_task(std::make_shared<BuildTiePointsTask>());
    registry.register_task(std::make_shared<BuildPointCloudFromCamerasTask>());
    registry.register_task(std::make_shared<SelectPointsByMaskTask>());
    registry.register_task(std::make_shared<SelectPointsByColorTask>());
    registry.register_task(std::make_shared<SelectPointsByShapesTask>());
    registry.register_task(std::make_shared<SelectPointsByHeightTask>());
    registry.register_task(std::make_shared<SelectPointsByRegionTask>());
    registry.register_task(std::make_shared<InvertSelectionTask>());
    registry.register_task(std::make_shared<CropSelectedPointsTask>());
    registry.register_task(std::make_shared<RemoveSelectedPointsTask>());
    registry.register_task(std::make_shared<AssignClassTask>());
    registry.register_task(std::make_shared<UpdateTransformTask>());
    registry.register_task(std::make_shared<BuildDepthMapsTask>());
    registry.register_task(std::make_shared<BuildPointCloudTask>());
    registry.register_task(std::make_shared<BuildModelTask>());
    registry.register_task(std::make_shared<BuildUVTask>());
    registry.register_task(std::make_shared<BuildTextureTask>());
    registry.register_task(std::make_shared<CalibrateColorsTask>());
    registry.register_task(std::make_shared<ResizeTextureTask>());
    registry.register_task(std::make_shared<RemoveLightingTask>());
    registry.register_task(std::make_shared<ExportTextureTask>());
    registry.register_task(std::make_shared<ImportTextureTask>());
    registry.register_task(std::make_shared<BuildDemTask>());
    registry.register_task(std::make_shared<ExportDemTask>());
    registry.register_task(std::make_shared<DemFillTask>());
    registry.register_task(std::make_shared<DemEraseTask>());
    registry.register_task(std::make_shared<DemClipToPolygonTask>());
    registry.register_task(std::make_shared<DemUpdateTask>());
    registry.register_task(std::make_shared<DemMergeTask>());
    registry.register_task(std::make_shared<TransformRasterTask>());
    registry.register_task(std::make_shared<PansharpenOrthomosaicTask>());
    registry.register_task(std::make_shared<GeneratePrescriptionMapTask>());
    registry.register_task(std::make_shared<BuildOrthomosaicTask>());
    registry.register_task(std::make_shared<ExportOrthomosaicTask>());
    registry.register_task(std::make_shared<ExportOrthophotosTask>());
    // Unified raster export/import: one task each for every format.
    registry.register_task(std::make_shared<ExportRasterTask>());
    registry.register_task(std::make_shared<ImportRasterTask>());
    registry.register_task(std::make_shared<BuildSeamlinesTask>());
    registry.register_task(std::make_shared<UpdateOrthomosaicTask>());
    registry.register_task(std::make_shared<ResetOrthomosaicTask>());
    registry.register_task(std::make_shared<ExportModelTask>());
    registry.register_task(std::make_shared<RenderImagesTask>());
    registry.register_task(std::make_shared<ImportModelTask>());
    registry.register_task(std::make_shared<SmoothModelTask>());
    registry.register_task(std::make_shared<RefineModelTask>());
    registry.register_task(std::make_shared<DecimateModelTask>());
    registry.register_task(std::make_shared<ColorizeModelTask>());
    registry.register_task(std::make_shared<CleanModelTask>());
    registry.register_task(std::make_shared<CloseHolesTask>());
    registry.register_task(std::make_shared<FixTopologyTask>());
    registry.register_task(std::make_shared<RemoveComponentsTask>());
    registry.register_task(std::make_shared<CalculatePointNormalsTask>());
    registry.register_task(std::make_shared<SmoothPointCloudTask>());
    registry.register_task(std::make_shared<CleanPointCloudTask>());
    registry.register_task(std::make_shared<CompactPointCloudTask>());
    registry.register_task(std::make_shared<RestorePointsTask>());
    registry.register_task(std::make_shared<ColorizePointCloudTask>());
    registry.register_task(std::make_shared<ClassifyPointsTask>());
    registry.register_task(std::make_shared<ClassifyOverlapPointsTask>());
    registry.register_task(std::make_shared<ClassifyGroundPointsTask>());
    registry.register_task(std::make_shared<ExportPointCloudTask>());
    registry.register_task(std::make_shared<DuplicateChunkTask>());
    registry.register_task(std::make_shared<MergeChunksTask>());
    registry.register_task(std::make_shared<AppendProjectTask>());
    registry.register_task(std::make_shared<AlignChunksTask>());
    registry.register_task(std::make_shared<RunScriptTask>());
    // WP-13.4: marker projection import/export needs no CRS, so the tasks are
    // always registered (their sources are compiled unconditionally).
    registry.register_task(std::make_shared<ImportMarkersTask>());
    registry.register_task(std::make_shared<ExportMarkersTask>());
    registry.register_task(std::make_shared<DetectMarkersTask>());
    registry.register_task(std::make_shared<RefineMarkersTask>());
    registry.register_task(std::make_shared<TrackMarkersTask>());
    // WP-15.1: in-place mask edits.
    registry.register_task(std::make_shared<GenerateMasksTask>());
    registry.register_task(std::make_shared<InvertMasksTask>());
    registry.register_task(std::make_shared<ResetMasksTask>());
    registry.register_task(std::make_shared<ExportMasksTask>());
    // WP-15.7: model download, always built (no ONNX Runtime needed).
    registry.register_task(std::make_shared<DownloadModelsTask>());
#if defined(ALPHASHAPE_USE_PROJ)
    // WP-13.2: reference import/export depends on the CRS engine, so the tasks
    // exist only in a PROJ build (the sources are compiled in the same guard).
    registry.register_task(std::make_shared<ImportReferenceTask>());
    registry.register_task(std::make_shared<ExportReferenceTask>());
    // LAS / LAZ point-cloud import (the codec reads CRS records through the CRS engine).
    registry.register_task(std::make_shared<ImportPointCloudTask>());
#endif
    // Later milestones append here: ...
}

TaskRegistry& builtin_registry() {
    TaskRegistry& registry = TaskRegistry::instance();
    register_builtin_tasks(registry);
    return registry;
}

}  // namespace alphashape
