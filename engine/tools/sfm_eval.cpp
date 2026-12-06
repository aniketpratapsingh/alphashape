#include "sfm_eval.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <map>
#include <sstream>

#include <Eigen/Geometry>

#include "base/utils/error.hpp"
#include "common/algorithm/sfm/similarity.hpp"

namespace alphashape::eval {

namespace {

// Stand-in error for an observation that cannot be projected at all (point
// behind the camera, projection undefined). Finite so the output stays valid.
constexpr double kUnprojectable = 1e9;

double median_of(std::vector<double> v) {
    if (v.empty()) {
        return 0.0;
    }
    const std::size_t mid = v.size() / 2;
    std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(mid), v.end());
    const double upper = v[mid];
    if (v.size() % 2 == 1) {
        return upper;
    }
    const double lower = *std::max_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(mid));
    return 0.5 * (lower + upper);
}

Eigen::Vector3d camera_centre(const Eigen::Matrix4d& pose) {
    const Eigen::Matrix3d R = pose.topLeftCorner<3, 3>();
    return -R.transpose() * pose.topRightCorner<3, 1>();
}

std::string json_number(double v) {
    std::ostringstream ss;
    ss << std::setprecision(10) << (std::isfinite(v) ? v : 0.0);
    return ss.str();
}

std::string json_string(const std::string& s) {
    std::string out = "\"";
    for (char c : s) {
        if (c == '"' || c == '\\') {
            out.push_back('\\');
            out.push_back(c);
        } else if (static_cast<unsigned char>(c) < 0x20) {
            out.push_back(' ');
        } else {
            out.push_back(c);
        }
    }
    out.push_back('"');
    return out;
}

}  // namespace

std::string image_stem(const std::string& name) {
    std::string base = name;
    const std::size_t slash = base.find_last_of("/\\");
    if (slash != std::string::npos) {
        base = base.substr(slash + 1);
    }
    const std::size_t dot = base.find_last_of('.');
    if (dot != std::string::npos && dot > 0) {
        base = base.substr(0, dot);
    }
    return base;
}

SfmEvalResult evaluate_sfm(const std::vector<EvalCamera>& ours, const ColmapModel& reference,
                           const SfmEvalOptions& options) {
    SfmEvalResult result;
    result.reference_images = reference.images.size();

    std::map<std::string, const EvalCamera*> by_stem;
    for (const EvalCamera& cam : ours) {
        if (cam.registered) {
            by_stem.emplace(image_stem(cam.name), &cam);
        }
    }

    // Scene extent: diagonal of the reference-centre bounding box.
    if (!reference.images.empty()) {
        Eigen::Vector3d lo = Eigen::Vector3d::Constant(std::numeric_limits<double>::max());
        Eigen::Vector3d hi = Eigen::Vector3d::Constant(std::numeric_limits<double>::lowest());
        for (const auto& [id, img] : reference.images) {
            lo = lo.cwiseMin(img.centre());
            hi = hi.cwiseMax(img.centre());
        }
        result.scene_extent = (hi - lo).norm();
    }

    struct Pair {
        const ColmapImage* ref;
        const EvalCamera* cam;
    };
    std::vector<Pair> pairs;
    result.cameras.reserve(reference.images.size());
    for (const auto& [id, img] : reference.images) {
        CameraEval ce;
        ce.name = img.name;
        const auto it = by_stem.find(image_stem(img.name));
        if (it != by_stem.end()) {
            ce.matched = true;
            pairs.push_back({&img, it->second});
        }
        result.cameras.push_back(ce);
    }
    result.matched_images = pairs.size();

    if (pairs.size() < 3 || result.scene_extent <= 0.0) {
        result.note = "fewer than 3 matched cameras or degenerate reference extent";
        return result;
    }

    std::vector<Eigen::Vector3d> src;
    std::vector<Eigen::Vector3d> dst;
    for (const Pair& p : pairs) {
        src.push_back(camera_centre(p.cam->pose));
        dst.push_back(p.ref->centre());
    }
    const sfm::SimilarityRansacResult fit = sfm::estimate_similarity_ransac(
        src, dst, options.ransac_threshold * result.scene_extent, options.seed);
    if (!fit.similarity) {
        result.note = "similarity fit failed (degenerate camera layout)";
        return result;
    }
    const sfm::Similarity sim = *fit.similarity;
    const sfm::Similarity inv = sim.inverse();
    result.aligned = true;
    result.scale = sim.scale;

    std::vector<double> centre_errors;
    std::vector<double> rot_errors;
    std::vector<double> all_reproj;
    double sq_sum = 0.0;

    // Cameras were pushed in the iteration order of reference.images; walk both
    // in step to attach results.
    std::size_t pair_index = 0;
    std::size_t cam_index = 0;
    for (const auto& [id, img] : reference.images) {
        CameraEval& ce = result.cameras[cam_index++];
        if (!ce.matched) {
            continue;
        }
        const EvalCamera& cam = *pairs[pair_index].cam;
        const Eigen::Vector3d c_aligned = sim.apply(src[pair_index]);
        ce.centre_error = (c_aligned - dst[pair_index]).norm();
        ++pair_index;

        const Eigen::Matrix3d R_ours = cam.pose.topLeftCorner<3, 3>();
        const Eigen::Vector3d t_ours = cam.pose.topRightCorner<3, 1>();
        const Eigen::Matrix3d R_rel = R_ours * sim.R.transpose() * img.R.transpose();
        ce.rotation_error_deg = Eigen::AngleAxisd(R_rel).angle() * 180.0 / 3.14159265358979323846;

        double sx = 1.0;
        double sy = 1.0;
        const auto cam_it = reference.cameras.find(img.camera_id);
        if (cam_it != reference.cameras.end() && cam.calibration.width > 0 &&
            cam.calibration.height > 0) {
            sx = static_cast<double>(cam_it->second.width) / cam.calibration.width;
            sy = static_cast<double>(cam_it->second.height) / cam.calibration.height;
        }
        std::vector<double> errs;
        for (const ColmapPoint2D& obs : img.points2d) {
            if (obs.point3d_id < 0) {
                continue;
            }
            const auto pt = reference.points.find(static_cast<std::uint64_t>(obs.point3d_id));
            if (pt == reference.points.end()) {
                continue;
            }
            const Eigen::Vector3d pc = R_ours * inv.apply(pt->second.xyz) + t_ours;
            double err = kUnprojectable;
            if (pc.z() > 0.0) {
                try {
                    const Eigen::Vector2d px = cam.calibration.project(pc);
                    const double dx = px.x() * sx - obs.x;
                    const double dy = px.y() * sy - obs.y;
                    err = std::sqrt(dx * dx + dy * dy);
                } catch (const Error&) {
                    err = kUnprojectable;
                }
            }
            errs.push_back(err);
        }
        ce.reproj_count = errs.size();
        ce.median_reproj_px = median_of(errs);
        all_reproj.insert(all_reproj.end(), errs.begin(), errs.end());

        ce.registered = ce.centre_error <= options.centre_tolerance * result.scene_extent &&
                        (errs.empty() || ce.median_reproj_px <= options.reproj_tolerance_px);
        if (ce.registered) {
            ++result.registered_images;
        }
        centre_errors.push_back(ce.centre_error);
        rot_errors.push_back(ce.rotation_error_deg);
        sq_sum += ce.centre_error * ce.centre_error;
    }

    const double n = static_cast<double>(centre_errors.size());
    result.centre_error_rms = std::sqrt(sq_sum / n);
    result.centre_error_median = median_of(centre_errors);
    result.centre_error_relative = result.centre_error_rms / result.scene_extent;
    result.rotation_error_median_deg = median_of(rot_errors);
    double rot_sum = 0.0;
    for (double r : rot_errors) {
        rot_sum += r;
    }
    result.rotation_error_mean_deg = rot_sum / n;
    result.median_reproj_px = median_of(all_reproj);
    result.reproj_observations = all_reproj.size();
    result.registration_recall = static_cast<double>(result.registered_images) /
                                 static_cast<double>(result.reference_images);
    return result;
}

std::string format_text(const SfmEvalResult& r) {
    std::ostringstream ss;
    ss << std::setprecision(6);
    ss << "reference images:        " << r.reference_images << '\n';
    ss << "matched (ours present):  " << r.matched_images << '\n';
    if (!r.aligned) {
        ss << "alignment failed: " << r.note << '\n';
        ss << "registration recall:     0\n";
        return ss.str();
    }
    ss << "registered:              " << r.registered_images << '\n';
    ss << "registration recall:     " << r.registration_recall << '\n';
    ss << "scene extent:            " << r.scene_extent << '\n';
    ss << "similarity scale:        " << r.scale << '\n';
    ss << "centre error rms:        " << r.centre_error_rms << '\n';
    ss << "centre error median:     " << r.centre_error_median << '\n';
    ss << "centre error / extent:   " << r.centre_error_relative << '\n';
    ss << "rotation error median:   " << r.rotation_error_median_deg << " deg\n";
    ss << "rotation error mean:     " << r.rotation_error_mean_deg << " deg\n";
    ss << "median reprojection:     " << r.median_reproj_px << " px (" << r.reproj_observations
       << " observations)\n";
    return ss.str();
}

std::string format_json(const SfmEvalResult& r) {
    std::ostringstream ss;
    ss << "{\n";
    ss << "  \"aligned\": " << (r.aligned ? "true" : "false") << ",\n";
    ss << "  \"note\": " << json_string(r.note) << ",\n";
    ss << "  \"reference_images\": " << r.reference_images << ",\n";
    ss << "  \"matched_images\": " << r.matched_images << ",\n";
    ss << "  \"registered_images\": " << r.registered_images << ",\n";
    ss << "  \"registration_recall\": " << json_number(r.registration_recall) << ",\n";
    ss << "  \"scene_extent\": " << json_number(r.scene_extent) << ",\n";
    ss << "  \"scale\": " << json_number(r.scale) << ",\n";
    ss << "  \"centre_error_rms\": " << json_number(r.centre_error_rms) << ",\n";
    ss << "  \"centre_error_median\": " << json_number(r.centre_error_median) << ",\n";
    ss << "  \"centre_error_relative\": " << json_number(r.centre_error_relative) << ",\n";
    ss << "  \"rotation_error_median_deg\": " << json_number(r.rotation_error_median_deg) << ",\n";
    ss << "  \"rotation_error_mean_deg\": " << json_number(r.rotation_error_mean_deg) << ",\n";
    ss << "  \"median_reproj_px\": " << json_number(r.median_reproj_px) << ",\n";
    ss << "  \"reproj_observations\": " << r.reproj_observations << ",\n";
    ss << "  \"cameras\": [";
    for (std::size_t i = 0; i < r.cameras.size(); ++i) {
        const CameraEval& c = r.cameras[i];
        ss << (i == 0 ? "\n" : ",\n");
        ss << "    {\"name\": " << json_string(c.name)
           << ", \"matched\": " << (c.matched ? "true" : "false")
           << ", \"registered\": " << (c.registered ? "true" : "false")
           << ", \"centre_error\": " << json_number(c.centre_error)
           << ", \"rotation_error_deg\": " << json_number(c.rotation_error_deg)
           << ", \"median_reproj_px\": " << json_number(c.median_reproj_px)
           << ", \"reproj_count\": " << c.reproj_count << "}";
    }
    ss << (r.cameras.empty() ? "]\n" : "\n  ]\n");
    ss << "}\n";
    return ss.str();
}

}  // namespace alphashape::eval
