// eval_sfm -- score an estimated camera block against a benchmark's reference
// cameras (COLMAP text or binary model).
//
//   eval_sfm <project> <colmap-dir> [--chunk ID] [--json PATH|-]
//            [--centre-tol F] [--reproj-tol PX] [--ransac-tol F]
//
// Prints the metrics as text on stdout; --json also writes them as JSON ("-"
// writes the JSON to stdout instead of the text). Exit status 0 on success,
// 2 on a usage error, 1 when the evaluation itself fails.

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>

#include "base/utils/error.hpp"
#include "sfm_eval_project.hpp"

namespace {

int usage() {
    std::cerr << "usage: eval_sfm <project> <colmap-dir> [--chunk ID] [--json PATH|-]\n"
                 "                [--centre-tol F] [--reproj-tol PX] [--ransac-tol F]\n";
    return 2;
}

}  // namespace

int main(int argc, char** argv) {
    using namespace alphashape::eval;
    std::string project;
    std::string colmap;
    std::string json_path;
    int chunk_id = -1;
    SfmEvalOptions options;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const bool has_value = i + 1 < argc;
        if (a == "--chunk" && has_value) {
            chunk_id = std::atoi(argv[++i]);
        } else if (a == "--json" && has_value) {
            json_path = argv[++i];
        } else if (a == "--centre-tol" && has_value) {
            options.centre_tolerance = std::atof(argv[++i]);
        } else if (a == "--reproj-tol" && has_value) {
            options.reproj_tolerance_px = std::atof(argv[++i]);
        } else if (a == "--ransac-tol" && has_value) {
            options.ransac_threshold = std::atof(argv[++i]);
        } else if (!a.empty() && a[0] == '-') {
            return usage();
        } else if (project.empty()) {
            project = a;
        } else if (colmap.empty()) {
            colmap = a;
        } else {
            return usage();
        }
    }
    if (project.empty() || colmap.empty()) {
        return usage();
    }

    try {
        const SfmEvalResult result = evaluate_project(project, colmap, options, chunk_id);
        if (json_path == "-") {
            std::cout << format_json(result);
        } else {
            std::cout << format_text(result);
            if (!json_path.empty()) {
                std::ofstream out(json_path);
                if (!out) {
                    std::cerr << "cannot write " << json_path << '\n';
                    return 1;
                }
                out << format_json(result);
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "eval_sfm: " << e.what() << '\n';
        return 1;
    }
    return 0;
}
