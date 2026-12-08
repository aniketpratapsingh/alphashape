#include "model/mesh/selection_ops.hpp"

#include <cmath>
#include <cstddef>
#include <utility>

#include <Eigen/LU>

#include "base/utils/error.hpp"
#include "model/mesh/mesh_ops.hpp"

namespace alphashape {

SelectionType parse_selection_type(const std::string& text) {
    if (text == "face") {
        return SelectionType::Face;
    }
    if (text == "vertex") {
        return SelectionType::Vertex;
    }
    throw ValueError("selection_type must be \"face\" or \"vertex\" (got \"" + text + "\")");
}

SelectionMode parse_selection_mode(const std::string& text) {
    if (text == "any") {
        return SelectionMode::Any;
    }
    if (text == "all") {
        return SelectionMode::All;
    }
    throw ValueError("mode must be \"any\" or \"all\" (got \"" + text + "\")");
}

std::vector<std::uint8_t> selected_faces(const Mesh& mesh,
                                         const std::vector<std::uint8_t>& selected,
                                         SelectionType type, SelectionMode mode) {
    const std::size_t face_count = mesh.faces.size();
    std::vector<std::uint8_t> flags(face_count, 0);
    if (type == SelectionType::Face) {
        if (selected.size() != face_count) {
            throw ValueError("face selection has " + std::to_string(selected.size()) +
                             " entries but the mesh has " + std::to_string(face_count) +
                             " faces");
        }
        for (std::size_t f = 0; f < face_count; ++f) {
            flags[f] = selected[f] != 0 ? 1 : 0;
        }
        return flags;
    }
    const std::size_t vertex_count = mesh.vertices.size();
    if (selected.size() != vertex_count) {
        throw ValueError("vertex selection has " + std::to_string(selected.size()) +
                         " entries but the mesh has " + std::to_string(vertex_count) +
                         " vertices");
    }
    for (std::size_t f = 0; f < face_count; ++f) {
        int hits = 0;
        for (int corner = 0; corner < 3; ++corner) {
            const int v = mesh.faces[f][corner];
            if (v >= 0 && static_cast<std::size_t>(v) < vertex_count &&
                selected[static_cast<std::size_t>(v)] != 0) {
                ++hits;
            }
        }
        flags[f] = (mode == SelectionMode::Any ? hits >= 1 : hits == 3) ? 1 : 0;
    }
    return flags;
}

std::vector<std::uint8_t> invert_selection(const std::vector<std::uint8_t>& selected) {
    std::vector<std::uint8_t> out(selected.size());
    for (std::size_t i = 0; i < selected.size(); ++i) {
        out[i] = selected[i] == 0 ? 1 : 0;
    }
    return out;
}

void remove_faces(Mesh& mesh, const std::vector<std::uint8_t>& face_flags) {
    if (face_flags.size() != mesh.faces.size()) {
        throw ValueError("face flags have " + std::to_string(face_flags.size()) +
                         " entries but the mesh has " + std::to_string(mesh.faces.size()) +
                         " faces");
    }
    const bool has_uv_faces = mesh.uv_faces.size() == mesh.faces.size();
    std::vector<Eigen::Vector3i> faces;
    std::vector<Eigen::Vector3i> uv_faces;
    const bool has_uv_page = mesh.uv_page.size() == mesh.faces.size();
    std::vector<std::int32_t> uv_page;
    faces.reserve(mesh.faces.size());
    for (std::size_t f = 0; f < mesh.faces.size(); ++f) {
        if (face_flags[f] != 0) {
            continue;
        }
        faces.push_back(mesh.faces[f]);
        if (has_uv_faces) {
            uv_faces.push_back(mesh.uv_faces[f]);
        }
        if (has_uv_page) {
            uv_page.push_back(mesh.uv_page[f]);
        }
    }
    mesh.faces = std::move(faces);
    mesh.uv_page = has_uv_page ? std::move(uv_page) : std::vector<std::int32_t>{};
    if (has_uv_faces) {
        mesh.uv_faces = std::move(uv_faces);
    }
    remove_unreferenced_vertices(mesh);

    // Compact the texture pool to the coordinates the surviving faces use.
    if (has_uv_faces && !mesh.uvs.empty()) {
        const std::size_t pool = mesh.uvs.size();
        std::vector<int> remap(pool, -1);
        std::vector<Eigen::Vector2f> uvs;
        for (Eigen::Vector3i& corners : mesh.uv_faces) {
            for (int i = 0; i < 3; ++i) {
                const int u = corners[i];
                if (u < 0 || static_cast<std::size_t>(u) >= pool) {
                    continue;
                }
                int& slot = remap[static_cast<std::size_t>(u)];
                if (slot < 0) {
                    slot = static_cast<int>(uvs.size());
                    uvs.push_back(mesh.uvs[static_cast<std::size_t>(u)]);
                }
                corners[i] = slot;
            }
        }
        mesh.uvs = std::move(uvs);
    }
}

void keep_faces(Mesh& mesh, const std::vector<std::uint8_t>& face_flags) {
    remove_faces(mesh, invert_selection(face_flags));
}

void transform_vertices(Mesh& mesh, const Eigen::Matrix4d& matrix) {
    if (!matrix.allFinite()) {
        throw ValueError("transform matrix must be finite");
    }
    if (matrix(3, 0) != 0.0 || matrix(3, 1) != 0.0 || matrix(3, 2) != 0.0 ||
        matrix(3, 3) != 1.0) {
        throw ValueError("transform matrix must be affine (last row 0 0 0 1)");
    }
    const Eigen::Matrix3d linear = matrix.topLeftCorner<3, 3>();
    const double det = linear.determinant();
    if (!(std::abs(det) > 0.0)) {
        throw ValueError("transform matrix is singular");
    }
    const Eigen::Vector3d shift = matrix.topRightCorner<3, 1>();
    for (Eigen::Vector3d& v : mesh.vertices) {
        v = linear * v + shift;
    }
    if (det < 0.0) {
        for (Eigen::Vector3i& f : mesh.faces) {
            std::swap(f[1], f[2]);
        }
        if (mesh.uv_faces.size() == mesh.faces.size()) {
            for (Eigen::Vector3i& f : mesh.uv_faces) {
                std::swap(f[1], f[2]);
            }
        }
    }
}

}  // namespace alphashape
