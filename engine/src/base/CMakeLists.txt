# alphashape_base — foundation layer.
# No photogrammetry concepts here: utils, zip IO, the platform layer.

# The platform layer is a separate target so a grep for POSIX/Win32 headers has
# exactly one directory to look in (acceptance).
add_subdirectory(platform)

add_library(alphashape_base STATIC
    utils/log.cpp
    utils/error.cpp
    utils/http.cpp
    utils/rss_sampler.cpp
    io/zip.cpp
    io/lazy_source.cpp
    io/scratch_dir.cpp
    io/geotiff_tags.cpp
    io/pdf.cpp
    algorithm/predicates.cpp
    algorithm/delaunay2d.cpp
    algorithm/delaunay3d.cpp
    algorithm/voxel_grid.cpp
    algorithm/kdtree.cpp
    algorithm/maxflow.cpp
)

target_include_directories(alphashape_base PUBLIC ${ALPHASHAPE_INCLUDE_DIR})

# alphashape_sanitize is PUBLIC so the sanitizer flags and the Eigen NaN-init
# definition reach every in-tree target that transitively links base (image,
# model, core, algorithms, cli, tests) without instrumenting Homebrew libraries.
target_link_libraries(alphashape_base PUBLIC
    alphashape_warnings
    alphashape_sanitize
    alphashape_platform
    ALPHASHAPE_OMP
    Eigen3::Eigen
    ZLIB::ZLIB
    Threads::Threads)

# io/geotiff_tags.cpp is the process's single libtiff tag registration, shared by
# the raster reader/writer (model) and the geoid grid decoder (crs). It reaches
# base because crs sits below model and both need the same one extender. PRIVATE:
# no base header exposes a libtiff type, so nothing downstream inherits it.
target_link_libraries(alphashape_base PRIVATE TIFF::TIFF)

# https:// goes through libcurl (utils/http.cpp). The definition is PUBLIC so the tests can
# tell which behaviour to expect; libcurl itself stays a private link dependency.
if(ALPHASHAPE_HAVE_CURL)
    target_link_libraries(alphashape_base PRIVATE CURL::libcurl)
    target_compile_definitions(alphashape_base PUBLIC ALPHASHAPE_HAVE_CURL=1)
else()
    target_compile_definitions(alphashape_base PUBLIC ALPHASHAPE_HAVE_CURL=0)
endif()
