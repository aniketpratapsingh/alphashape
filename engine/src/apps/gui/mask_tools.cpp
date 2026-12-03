#include "apps/gui/mask_tools.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <queue>
#include <string>
#include <utility>
#include <vector>

#include "base/utils/error.hpp"

namespace alphashape::gui {

namespace {

/// The pixel a continuous coordinate falls in, clamped to [0, limit - 1].
int to_pixel(double value, int limit) {
    const double clamped = std::clamp(std::floor(value), 0.0, static_cast<double>(limit - 1));
    return static_cast<int>(clamped);
}

/// Largest Euclidean distance between two RGB colours (black to white).
constexpr double kMaxRgbDistance = 441.6729559300637;

struct Rgb {
    int r = 0;
    int g = 0;
    int b = 0;
};

Rgb colour_at(const Image& image, int x, int y) {
    Rgb colour;
    if (image.channels() >= 3) {
        colour.r = image.at(x, y, 0);
        colour.g = image.at(x, y, 1);
        colour.b = image.at(x, y, 2);
    } else {
        const int value = image.at(x, y, 0);
        colour = Rgb{value, value, value};
    }
    return colour;
}

double distance_squared(const Rgb& a, const Rgb& b) {
    const double dr = static_cast<double>(a.r - b.r);
    const double dg = static_cast<double>(a.g - b.g);
    const double db = static_cast<double>(a.b - b.b);
    return dr * dr + dg * dg + db * db;
}

}  // namespace

// --- Live wire -----------------------------------------------------------------------------

std::vector<MaskPoint> live_wire_path(const Image& image, MaskPoint from, MaskPoint to) {
    const std::vector<MaskPoint> straight{from, to};
    if (image.empty() || image.width() < 2 || image.height() < 2) {
        return straight;
    }
    const int width = image.width();
    const int height = image.height();
    const int factor = std::max(1, (std::max(width, height) + kLiveWireMaxSide - 1) /
                                       kLiveWireMaxSide);
    const int sw = (width + factor - 1) / factor;
    const int sh = (height + factor - 1) / factor;
    if (sw < 2 || sh < 2) {
        return straight;
    }
    const auto at = [sw](int x, int y) {
        return static_cast<std::size_t>(y) * static_cast<std::size_t>(sw) +
               static_cast<std::size_t>(x);
    };

    // Luminance of the reduced image (block mean).
    std::vector<float> luminance(static_cast<std::size_t>(sw) * static_cast<std::size_t>(sh),
                                 0.0F);
    for (int by = 0; by < sh; ++by) {
        for (int bx = 0; bx < sw; ++bx) {
            double sum = 0.0;
            int count = 0;
            const int y_end = std::min(height, (by + 1) * factor);
            const int x_end = std::min(width, (bx + 1) * factor);
            for (int y = by * factor; y < y_end; ++y) {
                for (int x = bx * factor; x < x_end; ++x) {
                    const Rgb c = colour_at(image, x, y);
                    sum += 0.2126 * static_cast<double>(c.r) + 0.7152 * static_cast<double>(c.g) +
                           0.0722 * static_cast<double>(c.b);
                    ++count;
                }
            }
            luminance[at(bx, by)] = static_cast<float>(sum / static_cast<double>(count));
        }
    }

    // Sobel gradient magnitude, borders clamped.
    std::vector<float> gradient(luminance.size(), 0.0F);
    float gradient_max = 0.0F;
    const auto lum = [&](int x, int y) {
        return luminance[at(std::clamp(x, 0, sw - 1), std::clamp(y, 0, sh - 1))];
    };
    for (int y = 0; y < sh; ++y) {
        for (int x = 0; x < sw; ++x) {
            const float gx = (lum(x + 1, y - 1) + 2.0F * lum(x + 1, y) + lum(x + 1, y + 1)) -
                             (lum(x - 1, y - 1) + 2.0F * lum(x - 1, y) + lum(x - 1, y + 1));
            const float gy = (lum(x - 1, y + 1) + 2.0F * lum(x, y + 1) + lum(x + 1, y + 1)) -
                             (lum(x - 1, y - 1) + 2.0F * lum(x, y - 1) + lum(x + 1, y - 1));
            const float magnitude = std::sqrt(gx * gx + gy * gy);
            gradient[at(x, y)] = magnitude;
            gradient_max = std::max(gradient_max, magnitude);
        }
    }
    if (gradient_max <= 0.0F) {
        return straight;  // a flat image has no edge to follow
    }

    const auto to_node = [&](const MaskPoint& point, int& nx, int& ny) {
        nx = std::clamp(static_cast<int>(std::floor(point.x / static_cast<double>(factor))), 0,
                        sw - 1);
        ny = std::clamp(static_cast<int>(std::floor(point.y / static_cast<double>(factor))), 0,
                        sh - 1);
    };
    int start_x = 0;
    int start_y = 0;
    int goal_x = 0;
    int goal_y = 0;
    to_node(from, start_x, start_y);
    to_node(to, goal_x, goal_y);
    if (start_x == goal_x && start_y == goal_y) {
        return straight;
    }

    // The search window: the two end nodes plus a margin, so a click chain costs the size of
    // the segment, not of the image.
    const int span = std::max(std::abs(goal_x - start_x), std::abs(goal_y - start_y));
    const int margin = std::max(16, span / 2);
    const int wx0 = std::max(0, std::min(start_x, goal_x) - margin);
    const int wy0 = std::max(0, std::min(start_y, goal_y) - margin);
    const int wx1 = std::min(sw - 1, std::max(start_x, goal_x) + margin);
    const int wy1 = std::min(sh - 1, std::max(start_y, goal_y) + margin);
    const int ww = wx1 - wx0 + 1;
    const int wh = wy1 - wy0 + 1;
    const auto local = [ww](int x, int y) {
        return static_cast<std::size_t>(y) * static_cast<std::size_t>(ww) +
               static_cast<std::size_t>(x);
    };

    constexpr float kInfinity = std::numeric_limits<float>::infinity();
    std::vector<float> cost(static_cast<std::size_t>(ww) * static_cast<std::size_t>(wh),
                            kInfinity);
    std::vector<int> parent(cost.size(), -1);
    using Entry = std::pair<float, int>;  // (cost so far, local index)
    std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> queue;
    const int start_local = static_cast<int>(local(start_x - wx0, start_y - wy0));
    const int goal_local = static_cast<int>(local(goal_x - wx0, goal_y - wy0));
    cost[static_cast<std::size_t>(start_local)] = 0.0F;
    queue.emplace(0.0F, start_local);
    while (!queue.empty()) {
        const Entry top = queue.top();
        queue.pop();
        if (top.second == goal_local) {
            break;
        }
        if (top.first > cost[static_cast<std::size_t>(top.second)]) {
            continue;
        }
        const int cx = top.second % ww;
        const int cy = top.second / ww;
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0) {
                    continue;
                }
                const int nx = cx + dx;
                const int ny = cy + dy;
                if (nx < 0 || ny < 0 || nx >= ww || ny >= wh) {
                    continue;
                }
                // Entering a pixel is cheap on a strong edge and dear on flat ground.
                const float edge = gradient[at(wx0 + nx, wy0 + ny)] / gradient_max;
                const float step = (0.02F + (1.0F - edge)) * ((dx != 0 && dy != 0) ? 1.4142F : 1.0F);
                const float total = top.first + step;
                const std::size_t neighbour = local(nx, ny);
                if (total < cost[neighbour]) {
                    cost[neighbour] = total;
                    parent[neighbour] = top.second;
                    queue.emplace(total, static_cast<int>(neighbour));
                }
            }
        }
    }
    if (parent[static_cast<std::size_t>(goal_local)] < 0) {
        return straight;
    }

    std::vector<MaskPoint> path;
    for (int node = goal_local; node >= 0; node = parent[static_cast<std::size_t>(node)]) {
        const int nx = wx0 + node % ww;
        const int ny = wy0 + node / ww;
        path.push_back(MaskPoint{(static_cast<double>(nx) + 0.5) * static_cast<double>(factor),
                                 (static_cast<double>(ny) + 0.5) * static_cast<double>(factor)});
    }
    std::reverse(path.begin(), path.end());
    // The ends are the clicks themselves, not the centres of the reduced cells they fall in.
    path.front() = from;
    path.back() = to;
    return path;
}

// --- Session -------------------------------------------------------------------------------

MaskEditSession::MaskEditSession(int width, int height, std::vector<std::uint8_t> bytes,
                                 bool invert)
    : width_(width), height_(height), invert_(invert), original_(std::move(bytes)) {
    if (width_ <= 0 || height_ <= 0 ||
        original_.size() != static_cast<std::size_t>(width_) * static_cast<std::size_t>(height_)) {
        throw ValueError("mask edit: the mask bytes do not match its size");
    }
    working_ = original_;
}

std::uint8_t MaskEditSession::byte_for(MaskEditMode mode) const {
    const bool masked = mode == MaskEditMode::Add;
    // A byte >= 128 means "use" without inversion; with inversion it means "masked".
    const bool write_set = masked == invert_;
    return write_set ? std::uint8_t{255} : std::uint8_t{0};
}

void MaskEditSession::set_pixel(int x, int y, std::uint8_t target, double alpha) {
    std::uint8_t& byte = working_[index(x, y)];
    if (alpha >= 1.0) {
        byte = target;
        return;
    }
    const double old_value = static_cast<double>(byte);
    const double blended = old_value + (static_cast<double>(target) - old_value) * alpha;
    byte = static_cast<std::uint8_t>(std::clamp(std::lround(blended), 0L, 255L));
}

std::size_t MaskEditSession::fill_rect(MaskPoint a, MaskPoint b, MaskEditMode mode) {
    const int x0 = std::min(to_pixel(a.x, width_), to_pixel(b.x, width_));
    const int x1 = std::max(to_pixel(a.x, width_), to_pixel(b.x, width_));
    const int y0 = std::min(to_pixel(a.y, height_), to_pixel(b.y, height_));
    const int y1 = std::max(to_pixel(a.y, height_), to_pixel(b.y, height_));
    const std::uint8_t target = byte_for(mode);
    for (int y = y0; y <= y1; ++y) {
        for (int x = x0; x <= x1; ++x) {
            working_[index(x, y)] = target;
        }
    }
    return static_cast<std::size_t>(x1 - x0 + 1) * static_cast<std::size_t>(y1 - y0 + 1);
}

void MaskEditSession::stamp(MaskPoint centre, double radius, double hardness,
                            MaskEditMode mode) {
    const double r = std::max(radius, 0.5);
    const double soft = std::clamp(hardness, 0.0, 1.0);
    const double inner = r * soft;
    const int x0 = std::max(0, static_cast<int>(std::floor(centre.x - r)));
    const int x1 = std::min(width_ - 1, static_cast<int>(std::ceil(centre.x + r)));
    const int y0 = std::max(0, static_cast<int>(std::floor(centre.y - r)));
    const int y1 = std::min(height_ - 1, static_cast<int>(std::ceil(centre.y + r)));
    const std::uint8_t target = byte_for(mode);
    for (int y = y0; y <= y1; ++y) {
        for (int x = x0; x <= x1; ++x) {
            const double dx = static_cast<double>(x) + 0.5 - centre.x;
            const double dy = static_cast<double>(y) + 0.5 - centre.y;
            const double distance = std::sqrt(dx * dx + dy * dy);
            if (distance > r) {
                continue;
            }
            double alpha = 1.0;
            if (distance > inner && r > inner) {
                alpha = (r - distance) / (r - inner);
            }
            set_pixel(x, y, target, alpha);
        }
    }
}

void MaskEditSession::stroke(MaskPoint from, MaskPoint to, double radius, double hardness,
                             MaskEditMode mode) {
    const double spacing = std::max(0.5, radius / 4.0);
    const double length = std::hypot(to.x - from.x, to.y - from.y);
    const int steps = std::max(1, static_cast<int>(std::ceil(length / spacing)));
    for (int i = 0; i <= steps; ++i) {
        const double t = static_cast<double>(i) / static_cast<double>(steps);
        stamp(MaskPoint{from.x + (to.x - from.x) * t, from.y + (to.y - from.y) * t}, radius,
              hardness, mode);
    }
}

std::size_t MaskEditSession::flood_select(MaskPoint seed, const Image& image, double tolerance,
                                          bool contiguous, MaskEditMode mode) {
    if (image.width() != width_ || image.height() != height_ || image.empty()) {
        throw ValueError("mask wand: the image does not have the mask's size");
    }
    const int seed_x = to_pixel(seed.x, width_);
    const int seed_y = to_pixel(seed.y, height_);
    const double limit = std::clamp(tolerance, 0.0, 100.0) / 100.0 * kMaxRgbDistance;
    const double limit_squared = limit * limit;
    const Rgb reference = colour_at(image, seed_x, seed_y);
    const std::uint8_t target = byte_for(mode);
    const auto matches = [&](int x, int y) {
        return distance_squared(colour_at(image, x, y), reference) <= limit_squared;
    };

    std::size_t selected = 0;
    if (!contiguous) {
        for (int y = 0; y < height_; ++y) {
            for (int x = 0; x < width_; ++x) {
                if (matches(x, y)) {
                    working_[index(x, y)] = target;
                    ++selected;
                }
            }
        }
        return selected;
    }

    std::vector<std::uint8_t> visited(working_.size(), std::uint8_t{0});
    std::vector<std::pair<int, int>> stack;
    stack.emplace_back(seed_x, seed_y);
    visited[index(seed_x, seed_y)] = 1;
    while (!stack.empty()) {
        const std::pair<int, int> at = stack.back();
        stack.pop_back();
        working_[index(at.first, at.second)] = target;
        ++selected;
        static constexpr int kSteps[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
        for (const auto& step : kSteps) {
            const int nx = at.first + step[0];
            const int ny = at.second + step[1];
            if (nx < 0 || ny < 0 || nx >= width_ || ny >= height_) {
                continue;
            }
            const std::size_t slot = index(nx, ny);
            if (visited[slot] != 0 || !matches(nx, ny)) {
                continue;
            }
            visited[slot] = 1;
            stack.emplace_back(nx, ny);
        }
    }
    return selected;
}

std::size_t MaskEditSession::fill_polygon(const std::vector<MaskPoint>& outline,
                                          MaskEditMode mode) {
    if (outline.size() < 3) {
        return 0;
    }
    double y_min = outline.front().y;
    double y_max = outline.front().y;
    for (const MaskPoint& point : outline) {
        y_min = std::min(y_min, point.y);
        y_max = std::max(y_max, point.y);
    }
    const int row_first = std::max(0, static_cast<int>(std::floor(y_min)));
    const int row_last = std::min(height_ - 1, static_cast<int>(std::ceil(y_max)));
    const std::uint8_t target = byte_for(mode);
    std::size_t filled = 0;
    std::vector<double> crossings;
    for (int y = row_first; y <= row_last; ++y) {
        const double sample = static_cast<double>(y) + 0.5;
        crossings.clear();
        for (std::size_t i = 0; i < outline.size(); ++i) {
            const MaskPoint& a = outline[i];
            const MaskPoint& b = outline[(i + 1) % outline.size()];
            if ((a.y <= sample) == (b.y <= sample)) {
                continue;
            }
            crossings.push_back(a.x + (sample - a.y) * (b.x - a.x) / (b.y - a.y));
        }
        std::sort(crossings.begin(), crossings.end());
        for (std::size_t i = 0; i + 1 < crossings.size(); i += 2) {
            const int x_first = std::max(0, static_cast<int>(std::ceil(crossings[i] - 0.5)));
            const int x_last =
                std::min(width_ - 1, static_cast<int>(std::ceil(crossings[i + 1] - 0.5)) - 1);
            for (int x = x_first; x <= x_last; ++x) {
                working_[index(x, y)] = target;
                ++filled;
            }
        }
    }
    return filled;
}

bool MaskEditSession::changed() const { return working_ != original_; }

MaskRect MaskEditSession::changed_rect() const {
    int x_min = width_;
    int y_min = height_;
    int x_max = -1;
    int y_max = -1;
    for (int y = 0; y < height_; ++y) {
        const std::size_t row = index(0, y);
        for (int x = 0; x < width_; ++x) {
            const std::size_t slot = row + static_cast<std::size_t>(x);
            if (working_[slot] == original_[slot]) {
                continue;
            }
            x_min = std::min(x_min, x);
            x_max = std::max(x_max, x);
            y_min = std::min(y_min, y);
            y_max = std::max(y_max, y);
        }
    }
    if (x_max < 0) {
        return MaskRect{};
    }
    return MaskRect{x_min, y_min, x_max - x_min + 1, y_max - y_min + 1};
}

namespace {

std::vector<std::uint8_t> crop(const std::vector<std::uint8_t>& bytes, int width,
                               const MaskRect& rect) {
    std::vector<std::uint8_t> out;
    if (rect.empty()) {
        return out;
    }
    out.reserve(static_cast<std::size_t>(rect.width) * static_cast<std::size_t>(rect.height));
    for (int y = rect.y; y < rect.y + rect.height; ++y) {
        const std::size_t row = static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
                                static_cast<std::size_t>(rect.x);
        out.insert(out.end(), bytes.begin() + static_cast<std::ptrdiff_t>(row),
                   bytes.begin() + static_cast<std::ptrdiff_t>(row) + rect.width);
    }
    return out;
}

}  // namespace

std::vector<std::uint8_t> MaskEditSession::original_in(const MaskRect& rect) const {
    return crop(original_, width_, rect);
}

std::vector<std::uint8_t> MaskEditSession::working_in(const MaskRect& rect) const {
    return crop(working_, width_, rect);
}

void MaskEditSession::discard() { working_ = original_; }

}  // namespace alphashape::gui
