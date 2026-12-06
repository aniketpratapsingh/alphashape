#pragma once

// Helpers for the real-dataset SfM validation tests (label "real").
//
// These tests never download or ship data. Each reads a directory named by an
// environment variable and skips itself when the variable is unset or the
// directory has no usable scene:
//
//   ALPHASHAPE_ETH3D_DIR          ETH3D scenes
//   ALPHASHAPE_TNT_DIR            Tanks and Temples scenes
//   ALPHASHAPE_HIERARCHICAL_DIR   the thousand-image hierarchical scene
//
// A scene directory holds
//   project.psz | project.psx     our alignment result for the scene
//   reference/                    the benchmark's COLMAP model (text or binary)
// A variable may point at one scene directly or at a directory of scenes.

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

namespace alphashape::real {

struct Scene {
    std::string name;
    std::string project;
    std::string reference;
};

inline std::string env_path(const char* variable) {
    const char* v = std::getenv(variable);
    return v ? std::string(v) : std::string();
}

inline bool scene_at(const std::filesystem::path& dir, Scene& out) {
    namespace fs = std::filesystem;
    for (const char* name : {"project.psz", "project.psx"}) {
        const fs::path project = dir / name;
        const fs::path reference = dir / "reference";
        if (fs::exists(project) && fs::is_directory(reference)) {
            out.name = dir.filename().string();
            out.project = project.string();
            out.reference = reference.string();
            return true;
        }
    }
    return false;
}

/// Scenes under the directory named by `variable`; empty when it is unset or
/// holds none. Sorted by name so reports are stable.
inline std::vector<Scene> find_scenes(const char* variable) {
    namespace fs = std::filesystem;
    std::vector<Scene> scenes;
    const std::string root = env_path(variable);
    if (root.empty() || !fs::is_directory(root)) {
        return scenes;
    }
    Scene scene;
    if (scene_at(root, scene)) {
        scenes.push_back(scene);
        return scenes;
    }
    for (const fs::directory_entry& entry : fs::directory_iterator(root)) {
        if (entry.is_directory() && scene_at(entry.path(), scene)) {
            scenes.push_back(scene);
        }
    }
    std::sort(scenes.begin(), scenes.end(),
              [](const Scene& a, const Scene& b) { return a.name < b.name; });
    return scenes;
}

}  // namespace alphashape::real
