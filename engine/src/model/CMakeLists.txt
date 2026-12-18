# alphashape_model — geometry: mesh, camera model, georeferenced raster.
# The camera model landed at milestone 2; the mesh data model, its operators
# and the PLY writer arrive at milestone 7; the raster follows at milestone 9.

add_library(alphashape_model STATIC
    camera/calibration.cpp
    camera/film.cpp
    camera/rolling_shutter.cpp
    camera/film_geometry.cpp
    camera/vignetting.cpp
    cloud/cleaning.cpp
    cloud/cloud_ops.cpp
    cloud/normals.cpp
    cloud/point_attributes.cpp
    cloud/point_cloud_store.cpp
    cloud/smoothing.cpp
    geo/geodesy.cpp
    mesh/marching_tetrahedra.cpp
    mesh/mesh_ops.cpp
    mesh/metrics.cpp
    mesh/selection_ops.cpp
    mesh/decimate.cpp
    mesh/ply.cpp
    mesh/obj.cpp
    mesh/obj_reader.cpp
    mesh/ply_reader.cpp
    mesh/uv_charts.cpp
    mesh/atlas_pack.cpp
    mesh/rasterize.cpp
    mesh/render_depth.cpp
    mesh/render.cpp
    raster/geotiff.cpp
    raster/lzw.cpp
    raster/band_image.cpp
    raster/reproject.cpp
    raster/tile_codec.cpp
    raster/tiled_raster_store.cpp
    raster/writers/tile_pyramid.cpp
    raster/writers/geopackage.cpp
    raster/writers/mbtiles.cpp
    raster/writers/xyz.cpp
    raster/writers/kmz.cpp
    raster/writers/grid_text.cpp
)

target_include_directories(alphashape_model PUBLIC ${ALPHASHAPE_INCLUDE_DIR})

target_link_libraries(alphashape_model
    PUBLIC
        alphashape_base
        alphashape_image
        Eigen3::Eigen
    PRIVATE
        alphashape_warnings
        TIFF::TIFF)

# GeoPackage and MBTiles are SQLite containers. SQLite is optional (the job
# database falls back without it): a build that did not find it keeps the
# writers' signatures and they throw a clear error.
if(SQLite3_FOUND)
    if(TARGET SQLite3::SQLite3)
        set(_alphashape_model_sqlite SQLite3::SQLite3)
    elseif(TARGET SQLite::SQLite3)
        set(_alphashape_model_sqlite SQLite::SQLite3)
    endif()
endif()
if(DEFINED _alphashape_model_sqlite)
    target_compile_definitions(alphashape_model PRIVATE ALPHASHAPE_USE_SQLITE3=1)
    target_link_libraries(alphashape_model PRIVATE ${_alphashape_model_sqlite})
endif()

add_subdirectory(crs)

# The CRS engine is part of the model layer's public surface (later milestones
# put CoordinateSystem in Chunk), so model links it PRIVATE for now; a static
# library's private dependency still reaches the final link line.
if(TARGET alphashape_crs)
    target_link_libraries(alphashape_model PRIVATE alphashape_crs)
endif()
