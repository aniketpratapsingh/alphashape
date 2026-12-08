#include "model/mesh/obj.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "base/utils/error.hpp"

namespace alphashape {
namespace {

/// The OBJ file's stem with `.mtl` appended and any directory preserved, e.g.
/// "/tmp/a/b.obj" -> "/tmp/a/b.mtl" and "c.obj" -> "c.mtl". A path with no dot
/// in its final component simply gets ".mtl" appended.
std::string mtl_path_for(const std::string& obj_path) {
    const std::size_t slash = obj_path.find_last_of("/\\");
    const std::size_t dot = obj_path.find_last_of('.');
    if (dot == std::string::npos || (slash != std::string::npos && dot < slash)) {
        return obj_path + ".mtl";
    }
    return obj_path.substr(0, dot) + ".mtl";
}

/// The final path component, e.g. "/tmp/a/b.mtl" -> "b.mtl". Used for the
/// `mtllib` line so the OBJ stays valid when the pair is moved together.
std::string basename_of(const std::string& path) {
    const std::size_t slash = path.find_last_of("/\\");
    return slash == std::string::npos ? path : path.substr(slash + 1);
}

/// A double formatted to round-trip exactly through a decimal parser.
void append_double(std::string& out, double value) {
    char buffer[40];
    const int n = std::snprintf(buffer, sizeof buffer, "%.17g", value);
    out.append(buffer, static_cast<std::size_t>(n));
}

/// A float formatted to round-trip within its own precision.
void append_float(std::string& out, float value) {
    char buffer[24];
    // snprintf's variadic promotion would raise -Wdouble-promotion, so the
    // widening is made explicit and deliberate.
    const int n = std::snprintf(buffer, sizeof buffer, "%.9g", static_cast<double>(value));
    out.append(buffer, static_cast<std::size_t>(n));
}

void append_index(std::string& out, int one_based) {
    out += std::to_string(one_based);
}

/// Write `text` to `path`, throwing ProjectIOError on any failure so a partial
/// file is never reported as success.
void write_text_file(const std::string& path, const std::string& text) {
    std::FILE* file = std::fopen(path.c_str(), "wb");
    if (file == nullptr) {
        throw ProjectIOError("write_obj: cannot open '" + path + "' for writing");
    }
    std::size_t written = 0;
    if (!text.empty()) {
        written = std::fwrite(text.data(), 1, text.size(), file);
    }
    const int close_result = std::fclose(file);
    if (written != text.size() || close_result != 0) {
        throw ProjectIOError("write_obj: failed to write '" + path + "'");
    }
}

/// Reject a mesh whose attribute arrays cannot be interpreted before any output
/// is produced. Mirrors the PLY writer's ValueError-on-bad-argument stance.
void validate(const Mesh& mesh) {
    const std::size_t n = mesh.vertices.size();
    if (!mesh.colours.empty() && mesh.colours.size() != n * 3U) {
        throw ValueError("write_obj: colours size is not 3 bytes per vertex");
    }
    if (!mesh.uv_faces.empty() && mesh.uv_faces.size() != mesh.faces.size()) {
        throw ValueError("write_obj: uv_faces size does not match the face count");
    }
    for (std::size_t f = 0; f < mesh.uv_faces.size(); ++f) {
        const Eigen::Vector3i& uv = mesh.uv_faces[f];
        for (int k = 0; k < 3; ++k) {
            if (uv[k] < 0 || static_cast<std::size_t>(uv[k]) >= mesh.uvs.size()) {
                throw ValueError("write_obj: uv_faces index out of range of the uv pool");
            }
        }
    }
    for (const Eigen::Vector3i& face : mesh.faces) {
        for (int k = 0; k < 3; ++k) {
            if (face[k] < 0 || static_cast<std::size_t>(face[k]) >= n) {
                throw ValueError("write_obj: face vertex index out of range");
            }
        }
    }
}

Eigen::Vector3d transform_point(const Eigen::Matrix4d& m, const Eigen::Vector3d& p) {
    return (m * Eigen::Vector4d(p.x(), p.y(), p.z(), 1.0)).head<3>();
}

}  // namespace

namespace {

/// The shared writer. `texture_files` has one entry (single page: the historical
/// output, one material, no per-face material switches) or one per page.
void write_obj_impl(const std::string& obj_path, const Mesh& mesh,
                    const std::vector<std::string>& texture_files, const Eigen::Matrix4d* transform) {
    validate(mesh);
    const bool multi = texture_files.size() > 1;
    if (multi) {
        if (mesh.uv_page.size() != mesh.faces.size()) {
            throw ValueError("write_obj: the page table does not match the face count");
        }
        for (const std::int32_t page : mesh.uv_page) {
            if (page < 0 || static_cast<std::size_t>(page) >= texture_files.size()) {
                throw ValueError("write_obj: a face names a texture page without a file");
            }
        }
    }
    const std::string& texture_file = texture_files.empty() ? std::string() : texture_files[0];

    const bool writes_uv = !mesh.uv_faces.empty();
    const bool writes_mtl = writes_uv && !texture_file.empty();
    const std::string mtl_path = mtl_path_for(obj_path);

    std::string out;
    out += "# generated by alphashape\n";
    if (writes_mtl) {
        out += "mtllib " + basename_of(mtl_path) + "\n";
        if (!multi) {
            out += "usemtl alphashape_model\n";
        }
    }

    // Positions, with colours appended when present. The colour block is a
    // conventional extension; readers that do not understand it ignore the
    // extra three fields on each `v`.
    const bool writes_colours = !mesh.colours.empty();
    for (std::size_t i = 0; i < mesh.vertices.size(); ++i) {
        const Eigen::Vector3d p = transform != nullptr
                                      ? transform_point(*transform, mesh.vertices[i])
                                      : mesh.vertices[i];
        out += "v ";
        append_double(out, p.x());
        out += ' ';
        append_double(out, p.y());
        out += ' ';
        append_double(out, p.z());
        if (writes_colours) {
            out += ' ';
            append_float(out, static_cast<float>(mesh.colours[i * 3U]) / 255.0F);
            out += ' ';
            append_float(out, static_cast<float>(mesh.colours[i * 3U + 1U]) / 255.0F);
            out += ' ';
            append_float(out, static_cast<float>(mesh.colours[i * 3U + 2U]) / 255.0F);
        }
        out += '\n';
    }

    // Texture coordinates, with v flipped into OBJ's bottom-left origin.
    if (writes_uv) {
        for (const Eigen::Vector2f& uv : mesh.uvs) {
            out += "vt ";
            append_float(out, uv.x());
            out += ' ';
            append_float(out, 1.0F - uv.y());
            out += '\n';
        }
    }

    std::int32_t current_page = -1;
    for (std::size_t f = 0; f < mesh.faces.size(); ++f) {
        const Eigen::Vector3i& face = mesh.faces[f];
        if (multi && writes_mtl && mesh.uv_page[f] != current_page) {
            current_page = mesh.uv_page[f];
            out += "usemtl alphashape_model_" + std::to_string(current_page) + "\n";
        }
        out += "f";
        for (int k = 0; k < 3; ++k) {
            out += ' ';
            append_index(out, face[k] + 1);
            if (writes_uv) {
                out += '/';
                append_index(out, mesh.uv_faces[f][k] + 1);
            }
        }
        out += '\n';
    }

    write_text_file(obj_path, out);

    if (writes_mtl) {
        std::string mtl;
        mtl += "# generated by alphashape\n";
        if (!multi) {
            mtl += "newmtl alphashape_model\n";
            mtl += "Ka 1 1 1\nKd 1 1 1\nKs 0 0 0\n";
            mtl += "d 1\nillum 1\n";
            mtl += "map_Kd " + texture_file + "\n";
        } else {
            for (std::size_t p = 0; p < texture_files.size(); ++p) {
                mtl += "newmtl alphashape_model_" + std::to_string(p) + "\n";
                mtl += "Ka 1 1 1\nKd 1 1 1\nKs 0 0 0\n";
                mtl += "d 1\nillum 1\n";
                mtl += "map_Kd " + texture_files[p] + "\n";
            }
        }
        write_text_file(mtl_path, mtl);
    }
}

}  // namespace

void write_obj(const std::string& obj_path, const Mesh& mesh, const std::string& texture_file,
               const Eigen::Matrix4d* transform) {
    write_obj_impl(obj_path, mesh, std::vector<std::string>{texture_file}, transform);
}

void write_obj_pages(const std::string& obj_path, const Mesh& mesh,
                     const std::vector<std::string>& texture_files,
                     const Eigen::Matrix4d* transform) {
    write_obj_impl(obj_path, mesh, texture_files, transform);
}

}  // namespace alphashape
