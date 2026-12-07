#include "common/algorithm/mesh/refine_view.hpp"

#include <algorithm>
#include <cstddef>
#include <utility>

#include "base/utils/error.hpp"
#include "model/mesh/render.hpp"

namespace alphashape {
namespace {

/// Box-average `src` to `new_w` x `new_h`: each output pixel is the mean of the
/// source pixels whose indices fall inside its footprint.
FloatImage box_reduce(const FloatImage& src, int new_w, int new_h) {
    FloatImage out(new_w, new_h);
    const long long w = src.width();
    const long long h = src.height();
    for (int y = 0; y < new_h; ++y) {
        const int y0 = static_cast<int>(static_cast<long long>(y) * h / new_h);
        const int y1 = std::min(
            static_cast<int>(h),
            std::max(y0 + 1, static_cast<int>(static_cast<long long>(y + 1) * h / new_h)));
        for (int x = 0; x < new_w; ++x) {
            const int x0 = static_cast<int>(static_cast<long long>(x) * w / new_w);
            const int x1 = std::min(
                static_cast<int>(w),
                std::max(x0 + 1, static_cast<int>(static_cast<long long>(x + 1) * w / new_w)));
            double sum = 0.0;
            for (int yy = y0; yy < y1; ++yy) {
                for (int xx = x0; xx < x1; ++xx) {
                    sum += static_cast<double>(src.at(xx, yy));
                }
            }
            const int count = std::max(1, (y1 - y0) * (x1 - x0));
            out.at(x, y) = static_cast<float>(sum / static_cast<double>(count));
        }
    }
    return out;
}

}  // namespace

RefineView make_refine_view(const Image& image, const Calibration& calibration,
                            const Eigen::Matrix3d& R, const Eigen::Vector3d& t, int max_side,
                            std::int32_t camera_id) {
    if (image.empty()) {
        throw ValueError("make_refine_view: the image is empty");
    }
    if (image.width() != calibration.width || image.height() != calibration.height) {
        throw ValueError("make_refine_view: the image size does not match the calibration");
    }
    if (max_side < 16) {
        throw ValueError("make_refine_view: max_side must be at least 16");
    }
    check_calibration_values(calibration, "make_refine_view");

    RefineView view;
    view.camera_id = camera_id;
    view.R = R;
    view.t = t;
    view.centre = -R.transpose() * t;

    FloatImage gray = image.to_luminance();
    const int longest = std::max(image.width(), image.height());
    if (longest > max_side) {
        const int factor = (longest + max_side - 1) / max_side;
        const Calibration reduced =
            scale_calibration(calibration, 1.0 / static_cast<double>(factor));
        view.gray = box_reduce(gray, reduced.width, reduced.height);
        view.calibration = reduced;
    } else {
        view.gray = std::move(gray);
        view.calibration = calibration;
        view.calibration.covariance = Eigen::MatrixXd();
        view.calibration.covariance_params.clear();
    }
    return view;
}

}  // namespace alphashape
