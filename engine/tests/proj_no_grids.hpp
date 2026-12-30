#pragma once

// Run a callable on a thread whose PROJ context has the real proj.db but a grid
// search path that is an empty directory, so every geoid / datum grid is
// "not installed". PROJ contexts are per thread, so nothing else is affected.

#include <filesystem>
#include <string>
#include <system_error>
#include <thread>

#include <proj.h>

#include "base/platform/temp.hpp"
#include "model/crs/proj_context.hpp"

namespace alphashape::proj_test {

template <class Body>
void run_without_proj_grids(Body body) {
    namespace fs = std::filesystem;
    const fs::path database = crs::proj_data_info().database_path;
    const fs::path empty = platform::unique_temp_path("alphashape_nogrids_", "");
    std::error_code ec;
    fs::create_directories(empty, ec);
    std::thread worker([&] {
        PJ_CONTEXT* ctx = crs::thread_context();
        const std::string db = database.string();
        const std::string dir = empty.string();
        proj_context_set_database_path(ctx, db.c_str(), nullptr, nullptr);
        const char* paths[1] = {dir.c_str()};
        proj_context_set_search_paths(ctx, 1, paths);
        body();
    });
    worker.join();
    fs::remove_all(empty, ec);
}

}  // namespace alphashape::proj_test
