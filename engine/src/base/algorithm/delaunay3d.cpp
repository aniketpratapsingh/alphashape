// Incremental 3-D Delaunay tetrahedralisation -- see delaunay3d.hpp.

#include "base/algorithm/delaunay3d.hpp"

#include <algorithm>
#include <cstdint>
#include <utility>

#include "base/algorithm/predicates.hpp"

namespace alphashape {
namespace {

using Tet = Delaunay3d::Tet;

/// Spreads the low 16 bits of `v` so there are two zero bits between each.
std::uint64_t spread_bits(std::uint64_t v) {
    v &= 0xFFFFu;
    v = (v | (v << 16)) & 0x0000FFFF0000FFFFull;
    v = (v | (v << 8)) & 0x00FF00FF00FF00FFull;
    v = (v | (v << 4)) & 0x0F0F0F0F0F0F0F0Full;
    v = (v | (v << 2)) & 0x3333333333333333ull;
    v = (v | (v << 1)) & 0x5555555555555555ull;
    return v;
}

/// The visibility walk shared by the builder and Delaunay3d::locate. `alive`
/// may be null (every tet is live). Returns -1 when `p` is outside the super
/// tetrahedron.
int walk(const std::vector<Eigen::Vector3d>& vertices, const std::vector<Tet>& tets,
         const std::vector<char>* alive, const Eigen::Vector3d& p, int start) {
    const int count = static_cast<int>(tets.size());
    auto live = [&](int t) { return alive == nullptr || (*alive)[static_cast<std::size_t>(t)] != 0; };
    int cur = start;
    if (cur < 0 || cur >= count || !live(cur)) {
        cur = -1;
        for (int t = 0; t < count; ++t) {
            if (live(t)) {
                cur = t;
                break;
            }
        }
        if (cur < 0) {
            return -1;
        }
    }
    const std::size_t limit = tets.size() + 16;
    unsigned rot = 0;
    for (std::size_t step = 0; step < limit; ++step) {
        const Tet& t = tets[static_cast<std::size_t>(cur)];
        int next = -1;
        bool outside = false;
        for (int j = 0; j < 4; ++j) {
            const int k = static_cast<int>((static_cast<unsigned>(j) + rot) & 3u);
            Eigen::Vector3d q[4];
            for (int i = 0; i < 4; ++i) {
                q[i] = vertices[static_cast<std::size_t>(t.v[i])];
            }
            q[k] = p;
            if (orient3d(q[0], q[1], q[2], q[3]) < 0) {
                if (t.n[k] < 0) {
                    outside = true;
                } else {
                    next = t.n[k];
                    break;
                }
            }
        }
        if (next < 0) {
            return outside ? -1 : cur;
        }
        cur = next;
        rot += 1u;
    }
    // The walk cycled (only possible through a degenerate cell sequence): scan.
    for (int t = 0; t < count; ++t) {
        if (!live(t)) {
            continue;
        }
        const Tet& tt = tets[static_cast<std::size_t>(t)];
        bool ok = true;
        for (int k = 0; k < 4 && ok; ++k) {
            Eigen::Vector3d q[4];
            for (int i = 0; i < 4; ++i) {
                q[i] = vertices[static_cast<std::size_t>(tt.v[i])];
            }
            q[k] = p;
            ok = orient3d(q[0], q[1], q[2], q[3]) >= 0;
        }
        if (ok) {
            return t;
        }
    }
    return -1;
}

struct NewTet {
    int v[4];
    int outer;      ///< neighbour across the face opposite the new point
    int old_tet;    ///< the cavity tet that owned that face
};

struct EdgeRef {
    std::uint64_t key;
    int tet;
    int slot;
    bool operator<(const EdgeRef& o) const {
        return key != o.key ? key < o.key : (tet != o.tet ? tet < o.tet : slot < o.slot);
    }
};

class Builder {
public:
    explicit Builder(std::vector<Eigen::Vector3d>& vertices) : vertices_(vertices) {}

    void init(int s0, int s1, int s2, int s3) {
        Tet t;
        t.v[0] = s0;
        t.v[1] = s1;
        t.v[2] = s2;
        t.v[3] = s3;
        for (int& n : t.n) {
            n = -1;
        }
        const Eigen::Vector3d* p = vertices_.data();
        if (orient3d(p[s0], p[s1], p[s2], p[s3]) < 0) {
            std::swap(t.v[0], t.v[1]);
        }
        tets_.push_back(t);
        alive_.push_back(1);
        in_cavity_.push_back(0);
        known_outside_.push_back(0);
        last_ = 0;
    }

    /// Inserts vertex `pi`. Returns false when it was skipped.
    bool insert(int pi) {
        const Eigen::Vector3d& p = vertices_[static_cast<std::size_t>(pi)];
        const int t0 = walk(vertices_, tets_, &alive_, p, last_);
        if (t0 < 0) {
            return false;
        }
        for (int i = 0; i < 4; ++i) {
            if (vertices_[static_cast<std::size_t>(tets_[static_cast<std::size_t>(t0)].v[i])] == p) {
                return false;  // duplicate of an existing vertex
            }
        }
        // -- cavity ----------------------------------------------------------
        cavity_.clear();
        touched_.clear();
        add_to_cavity(t0);
        for (std::size_t head = 0; head < cavity_.size(); ++head) {
            const Tet t = tets_[static_cast<std::size_t>(cavity_[head])];
            for (int k = 0; k < 4; ++k) {
                const int nb = t.n[k];
                if (nb < 0 || in_cavity_[static_cast<std::size_t>(nb)] != 0 ||
                    known_outside_[static_cast<std::size_t>(nb)] != 0) {
                    continue;
                }
                if (in_sphere(nb, p)) {
                    add_to_cavity(nb);
                } else {
                    known_outside_[static_cast<std::size_t>(nb)] = 1;
                    touched_.push_back(nb);
                }
            }
        }
        // -- make the cavity star-shaped from p -------------------------------
        bool star = false;
        for (int iteration = 0; iteration < 64 && !star; ++iteration) {
            star = true;
            boundary_.clear();
            for (std::size_t c = 0; c < cavity_.size(); ++c) {
                const int t = cavity_[c];
                for (int k = 0; k < 4; ++k) {
                    const int nb = tets_[static_cast<std::size_t>(t)].n[k];
                    if (nb >= 0 && in_cavity_[static_cast<std::size_t>(nb)] != 0) {
                        continue;
                    }
                    int f[3];
                    delaunay3d_face(tets_[static_cast<std::size_t>(t)], k, f);
                    if (orient3d(vertices_[static_cast<std::size_t>(f[0])],
                                 vertices_[static_cast<std::size_t>(f[1])],
                                 vertices_[static_cast<std::size_t>(f[2])], p) <= 0) {
                        if (nb < 0) {
                            clear_marks();
                            return false;
                        }
                        // The point is not strictly on the cavity side: take the
                        // tet behind the face into the cavity as well.
                        add_to_cavity(nb);
                        star = false;
                    } else {
                        boundary_.push_back({t, k});
                    }
                }
            }
        }
        if (!star) {
            clear_marks();
            return false;
        }
        // -- cone of the boundary over p ---------------------------------------
        std::vector<NewTet> fresh;
        fresh.reserve(boundary_.size());
        for (const auto& [t, k] : boundary_) {
            const Tet& tt = tets_[static_cast<std::size_t>(t)];
            int f[3];
            delaunay3d_face(tt, k, f);
            NewTet nt;
            nt.v[0] = f[0];
            nt.v[1] = f[1];
            nt.v[2] = f[2];
            nt.v[3] = pi;
            nt.outer = tt.n[k];
            nt.old_tet = t;
            fresh.push_back(nt);
        }
        std::vector<int> ids(fresh.size());
        for (std::size_t i = 0; i < fresh.size(); ++i) {
            ids[i] = allocate();
            Tet& t = tets_[static_cast<std::size_t>(ids[i])];
            for (int j = 0; j < 4; ++j) {
                t.v[j] = fresh[i].v[j];
                t.n[j] = -1;
            }
            t.n[3] = fresh[i].outer;
        }
        for (std::size_t i = 0; i < fresh.size(); ++i) {
            const int nb = fresh[i].outer;
            if (nb < 0) {
                continue;
            }
            Tet& other = tets_[static_cast<std::size_t>(nb)];
            for (int j = 0; j < 4; ++j) {
                if (other.n[j] == fresh[i].old_tet) {
                    other.n[j] = ids[i];
                    break;
                }
            }
        }
        // Link the new tets to each other through the shared boundary edges.
        edges_.clear();
        for (std::size_t i = 0; i < fresh.size(); ++i) {
            const int* v = fresh[i].v;
            const int pairs[3][2] = {{v[1], v[2]}, {v[0], v[2]}, {v[0], v[1]}};
            for (int slot = 0; slot < 3; ++slot) {
                const std::uint64_t lo = static_cast<std::uint32_t>(std::min(pairs[slot][0], pairs[slot][1]));
                const std::uint64_t hi = static_cast<std::uint32_t>(std::max(pairs[slot][0], pairs[slot][1]));
                edges_.push_back({(lo << 32) | hi, ids[i], slot});
            }
        }
        std::sort(edges_.begin(), edges_.end());
        for (std::size_t i = 0; i + 1 < edges_.size(); ++i) {
            if (edges_[i].key == edges_[i + 1].key) {
                tets_[static_cast<std::size_t>(edges_[i].tet)].n[edges_[i].slot] = edges_[i + 1].tet;
                tets_[static_cast<std::size_t>(edges_[i + 1].tet)].n[edges_[i + 1].slot] = edges_[i].tet;
                ++i;
            }
        }
        // -- retire the cavity ---------------------------------------------------
        for (const int t : cavity_) {
            alive_[static_cast<std::size_t>(t)] = 0;
            free_.push_back(t);
        }
        clear_marks();
        last_ = ids.empty() ? last_ : ids[0];
        return true;
    }

    /// The live tets, compacted, with neighbour indices remapped.
    std::vector<Tet> finish() const {
        std::vector<int> remap(tets_.size(), -1);
        int count = 0;
        for (std::size_t i = 0; i < tets_.size(); ++i) {
            if (alive_[i] != 0) {
                remap[i] = count++;
            }
        }
        std::vector<Tet> out;
        out.reserve(static_cast<std::size_t>(count));
        for (std::size_t i = 0; i < tets_.size(); ++i) {
            if (alive_[i] == 0) {
                continue;
            }
            Tet t = tets_[i];
            for (int& n : t.n) {
                n = n < 0 ? -1 : remap[static_cast<std::size_t>(n)];
            }
            out.push_back(t);
        }
        return out;
    }

private:
    bool in_sphere(int t, const Eigen::Vector3d& p) const {
        const Tet& tt = tets_[static_cast<std::size_t>(t)];
        return insphere(vertices_[static_cast<std::size_t>(tt.v[0])],
                        vertices_[static_cast<std::size_t>(tt.v[1])],
                        vertices_[static_cast<std::size_t>(tt.v[2])],
                        vertices_[static_cast<std::size_t>(tt.v[3])], p) > 0;
    }

    void add_to_cavity(int t) {
        const std::size_t ts = static_cast<std::size_t>(t);
        if (in_cavity_[ts] != 0) {
            return;
        }
        in_cavity_[ts] = 1;
        known_outside_[ts] = 0;
        cavity_.push_back(t);
    }

    void clear_marks() {
        for (const int t : cavity_) {
            in_cavity_[static_cast<std::size_t>(t)] = 0;
        }
        for (const int t : touched_) {
            known_outside_[static_cast<std::size_t>(t)] = 0;
        }
        cavity_.clear();
        touched_.clear();
    }

    int allocate() {
        if (!free_.empty()) {
            // A slot freed by an EARLIER insertion (this insertion's cavity is
            // only retired after the cone is built).
            const int t = free_.back();
            free_.pop_back();
            alive_[static_cast<std::size_t>(t)] = 1;
            return t;
        }
        tets_.emplace_back();
        alive_.push_back(1);
        in_cavity_.push_back(0);
        known_outside_.push_back(0);
        return static_cast<int>(tets_.size()) - 1;
    }

    std::vector<Eigen::Vector3d>& vertices_;
    std::vector<Tet> tets_;
    std::vector<char> alive_;
    std::vector<char> in_cavity_;
    std::vector<char> known_outside_;
    std::vector<int> free_;
    std::vector<int> cavity_;
    std::vector<int> touched_;
    std::vector<std::pair<int, int>> boundary_;
    std::vector<EdgeRef> edges_;
    int last_ = 0;
};

}  // namespace

void delaunay3d_face(const Delaunay3d::Tet& tet, int k, int out[3]) {
    int c = 0;
    for (int i = 0; i < 4; ++i) {
        if (i != k) {
            out[c++] = tet.v[i];
        }
    }
    if (k % 2 == 0) {
        std::swap(out[1], out[2]);
    }
}

int Delaunay3d::locate(const Eigen::Vector3d& p, int hint) const {
    return walk(vertices, tets, nullptr, p, hint);
}

Delaunay3d delaunay3d(const std::vector<Eigen::Vector3d>& points,
                      const Eigen::Vector3d& bounds_min, const Eigen::Vector3d& bounds_max) {
    Delaunay3d out;
    out.point_count = points.size();
    out.vertices = points;
    out.inserted.assign(points.size(), 0);

    const Eigen::Vector3d centre = 0.5 * (bounds_min + bounds_max);
    double radius = 0.5 * (bounds_max - bounds_min).maxCoeff();
    if (!(radius > 0.0)) {
        radius = 1.0;
    }
    radius *= 1.01;
    const double m = 20.0 * radius;
    out.vertices.push_back(centre + m * Eigen::Vector3d(1, 1, 1));
    out.vertices.push_back(centre + m * Eigen::Vector3d(1, -1, -1));
    out.vertices.push_back(centre + m * Eigen::Vector3d(-1, 1, -1));
    out.vertices.push_back(centre + m * Eigen::Vector3d(-1, -1, 1));
    const int base = static_cast<int>(points.size());

    // Morton order over the points' own bounding box.
    std::vector<std::pair<std::uint64_t, int>> order;
    order.reserve(points.size());
    if (!points.empty()) {
        Eigen::Vector3d lo = points[0];
        Eigen::Vector3d hi = points[0];
        for (const Eigen::Vector3d& p : points) {
            lo = lo.cwiseMin(p);
            hi = hi.cwiseMax(p);
        }
        Eigen::Vector3d extent = hi - lo;
        for (int k = 0; k < 3; ++k) {
            if (!(extent[k] > 0.0)) {
                extent[k] = 1.0;
            }
        }
        for (std::size_t i = 0; i < points.size(); ++i) {
            std::uint64_t code = 0;
            for (int k = 0; k < 3; ++k) {
                const double u = (points[i][k] - lo[k]) / extent[k];
                const std::uint64_t q =
                    static_cast<std::uint64_t>(std::min(65535.0, std::max(0.0, u * 65535.0)));
                code |= spread_bits(q) << k;
            }
            order.emplace_back(code, static_cast<int>(i));
        }
        std::sort(order.begin(), order.end());
    }

    Builder builder(out.vertices);
    builder.init(base, base + 1, base + 2, base + 3);
    for (const auto& entry : order) {
        if (builder.insert(entry.second)) {
            out.inserted[static_cast<std::size_t>(entry.second)] = 1;
        }
    }
    out.tets = builder.finish();
    return out;
}

}  // namespace alphashape
