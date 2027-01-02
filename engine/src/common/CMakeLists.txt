# alphashape_core — the document model, task layer, command layer, project IO.
# This is the architectural heart.
#
# Core knows nothing about specific algorithms. The algorithms library depends
# on core (tasks implement AbstractTask) and owns the built-in registration
# block, so the dependency runs one way: core <- algorithms <- front ends.

add_library(alphashape_core STATIC
    core/types.cpp
    core/document.cpp
    core/chunk.cpp
    core/run_length_labels.cpp
    core/frame.cpp
    core/reflectance_panel.cpp
    core/assets.cpp
    core/lazy_asset.cpp
    core/chunk_ops.cpp
    core/chunk_geometry.cpp
    core/frame_stats.cpp
    core/sensor_film.cpp
    core/validate.cpp
    core/memory_budget.cpp
    core/budget_tile_gate.cpp
    core/depth_map_store.cpp
    tasks/registry.cpp
    tasks/checkpoint.cpp
    tasks/params.cpp
    commands/command.cpp
    commands/command_transaction.cpp
    commands/command_json.cpp
    commands/undo_stack.cpp
    commands/model_commands.cpp
    commands/model_group_commands.cpp
    commands/asset_commands.cpp
    commands/mesh_commands.cpp
    commands/mask_commands.cpp
    commands/dem_commands.cpp
    commands/cloud_commands.cpp
    io/project_io.cpp
    io/paths.cpp
    io/lock_file.cpp
    io/job_db.cpp
    io/doc_xml.cpp
    io/doc_xml_common.cpp
    io/doc_xml_v1.cpp
    io/doc_xml_v2.cpp
    io/sidecars.cpp
    io/camera_image.cpp
)

# Core carries texture pages on Chunk (common/core/chunk.hpp includes
# image/image.hpp), so it links alphashape_image PUBLIC. image depends only on
# base, so this stays acyclic: base <- image <- model/core <- algorithms.
target_include_directories(alphashape_core PUBLIC ${ALPHASHAPE_INCLUDE_DIR})
target_link_libraries(alphashape_core PUBLIC alphashape_base alphashape_model alphashape_image)

# SQLite when the configure found it, the JSON-lines fallback
# otherwise. The fallback class is compiled either way so its tests never skip.
if(SQLite3_FOUND)
    # Newer CMake names the target SQLite3::SQLite3 and deprecates the old
    # spelling; accept either so older and newer FindSQLite3 modules both work.
    if(TARGET SQLite3::SQLite3)
        set(_alphashape_sqlite_target SQLite3::SQLite3)
    elseif(TARGET SQLite::SQLite3)
        set(_alphashape_sqlite_target SQLite::SQLite3)
    endif()
endif()
if(DEFINED _alphashape_sqlite_target)
    target_compile_definitions(alphashape_core PRIVATE ALPHASHAPE_USE_SQLITE3=1)
    target_link_libraries(alphashape_core PRIVATE ${_alphashape_sqlite_target})
    message(STATUS "  job database ...... SQLite3 (WAL)")
else()
    message(STATUS "  job database ...... JSON-lines fallback")
endif()

# The CRS bridge in core/types.cpp is written against alphashape_crs; with
# -DALPHASHAPE_USE_PROJ=OFF the target does not exist and the bridge compiles
# out, leaving the DTO-only CRS that the legacy stub build expects.
if(TARGET alphashape_crs)
    target_link_libraries(alphashape_core PUBLIC alphashape_crs)
endif()

add_subdirectory(algorithm)

# ---------------------------------------------------------------------------
# Update checks: semantic versions, GitHub Releases JSON, asset choice
# and SHA-256 verification. Qt-free on purpose so the whole policy is unit
# tested without a QApplication or a network. The GUI adds the Qt networking
# and dialogs on top.
# ---------------------------------------------------------------------------
add_library(alphashape_update STATIC
    update/version.cpp
    update/json.cpp
    update/release.cpp
    update/checksum.cpp
    sample/sample_project.cpp)
target_include_directories(alphashape_update PUBLIC ${ALPHASHAPE_INCLUDE_DIR})
target_link_libraries(alphashape_update PUBLIC alphashape_base)
