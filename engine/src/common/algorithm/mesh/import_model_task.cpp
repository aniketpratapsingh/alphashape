#include "common/algorithm/mesh/import_model_task.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <fstream>
#include <memory>
#include <string>
#include <utility>

#include <Eigen/Core>
#include <Eigen/LU>

#include "base/utils/error.hpp"
#include "base/utils/log.hpp"
#include "common/algorithm/mesh/transfer.hpp"
#include "common/commands/model_commands.hpp"
#include "common/core/assets.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "image/io/image_io.hpp"
#include "model/mesh/mesh.hpp"
#include "model/mesh/obj_reader.hpp"
#include "model/mesh/ply_reader.hpp"

namespace alphashape {
namespace {

std::string lower(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return text;
}

/// "obj" or "ply" for `path`: the explicit `format` when given, else the PLY
/// magic bytes, else the file extension.
std::string resolve_format(const std::string& path, const std::string& requested) {
    const std::string wanted = lower(requested);
    if (wanted == "obj" || wanted == "ply") {
        return wanted;
    }
    if (!wanted.empty()) {
        throw ValueError("ImportModel: unsupported format '" + requested +
                         "'; valid formats: obj, ply (or empty to detect)");
    }
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw ProjectIOError("ImportModel: cannot open '" + path + "' for reading");
    }
    char magic[3] = {0, 0, 0};
    file.read(magic, 3);
    if (file.gcount() == 3 && magic[0] == 'p' && magic[1] == 'l' && magic[2] == 'y') {
        return "ply";
    }
    const std::size_t dot = path.find_last_of('.');
    const std::string extension = dot == std::string::npos ? "" : lower(path.substr(dot + 1));
    if (extension == "obj" || extension == "ply") {
        return extension;
    }
    throw ValueError("ImportModel: cannot tell the format of '" + path +
                     "'; set format to 'obj' or 'ply'");
}

}  // namespace

void ImportModelTask::declare_params(Params& params) const {
    params.declare({"path", ParamType::String, std::string{}, "File to import (OBJ or PLY)."});
    params.declare({"format", ParamType::String, std::string{},
                    "File format: 'obj' or 'ply'; empty detects it from the file."});
    params.declare({"replace_asset", ParamType::Bool, true,
                    "Replace the active model asset; false adds a new model asset."});
    params.declare({"transfer_texture", ParamType::Bool, true,
                    "Import the texture image, re-baking it onto the chunk's UV layout when it "
                    "has one for the same faces."});
    params.declare({"transfer_uv", ParamType::Bool, false,
                    "Keep the imported UV coordinates instead of the chunk's UV layout."});
    params.declare({"align", ParamType::String, std::string("none"),
                    "'none': coordinates are chunk-local; 'chunk_transform': coordinates are "
                    "world coordinates and the chunk transform is undone."});
}

std::vector<Stage> ImportModelTask::stages() const {
    return {Stage{"read", 0}, Stage{"transfer", 0}, Stage{"install", 0}};
}

void ImportModelTask::apply(Document& document, Params& params, const Progress& progress) {
    const std::string path = params.get_string("path");
    if (path.empty()) {
        throw ValueError("ImportModel: path is required");
    }
    const std::string align = params.get_string("align");
    if (align != "none" && align != "chunk_transform") {
        throw ValueError("ImportModel: align must be 'none' or 'chunk_transform'");
    }
    const bool replace_asset = params.get_bool("replace_asset");
    const bool want_texture = params.get_bool("transfer_texture");
    const bool keep_uv = params.get_bool("transfer_uv");

    Chunk* chunk = document.active_chunk();
    if (chunk == nullptr) {
        throw Error("ImportModel needs an active chunk");
    }

    progress.update("read", 0.0);
    const std::string format = resolve_format(path, params.get_string("format"));
    Mesh mesh;
    std::string texture_path;
    if (format == "obj") {
        ObjContents contents = read_obj(path);
        mesh = std::move(contents.mesh);
        texture_path = std::move(contents.texture_path);
    } else {
        mesh = read_ply_mesh(path);
    }
    if (mesh.empty()) {
        throw ValueError("ImportModel: '" + path + "' contains no faces");
    }
    progress.update("read", 1.0);

    if (align == "chunk_transform") {
        const Eigen::Matrix4d inverse = chunk->transform().inverse();
        for (Eigen::Vector3d& v : mesh.vertices) {
            v = (inverse * Eigen::Vector4d(v.x(), v.y(), v.z(), 1.0)).head<3>();
        }
    }

    progress.update("transfer", 0.0);
    std::vector<Image> textures;
    if (want_texture && !texture_path.empty() && !mesh.uv_faces.empty()) {
        try {
            Image image = read_image(texture_path);
            if (!image.empty()) {
                textures.push_back(std::move(image));
            }
        } catch (const Error& error) {
            if (Log::enabled(LogLevel::Warn)) {
                log(LogLevel::Warn) << "ImportModel: texture '" << texture_path
                                    << "' not loaded: " << error.what();
            }
        }
    }

    // Re-bake onto the chunk's own UV layout when it is a layout of these faces.
    const Mesh& current = static_cast<const Chunk*>(chunk)->model();
    const bool layout_fits = !keep_uv && !textures.empty() && !current.uv_faces.empty() &&
                             current.faces.size() == mesh.faces.size() &&
                             current.uv_faces.size() == current.faces.size();
    if (layout_fits) {
        const Image& source = textures.front();
        // Same pixel size as the source image; the layout, not the size, changes.
        Image baked = transfer_texture(current, mesh, source, source.width(), source.height());
        mesh.uvs = current.uvs;
        mesh.uv_faces = current.uv_faces;
        textures.clear();
        textures.push_back(std::move(baked));
    } else if (!want_texture && !keep_uv) {
        mesh.uvs.clear();
        mesh.uv_faces.clear();
    }
    progress.update("transfer", 1.0);

    progress.update("install", 0.0);
    ModelAsset asset;
    asset.data = std::make_shared<Mesh>(std::move(mesh));
    asset.textures = std::move(textures);
    const Mesh& installed = *asset.data;
    const std::size_t face_count = installed.faces.size();
    const std::size_t vertex_count = installed.vertices.size();

    std::unique_ptr<AbstractCommand> command;
    const bool has_active = find_asset(chunk->models(), chunk->active_model_id()) != nullptr;
    if (replace_asset && has_active) {
        command = make_replace_model_asset_command(chunk->id(), std::move(asset), "Import Model");
    } else {
        command = make_add_asset_command(chunk->id(), std::move(asset), "");
    }
    command->apply(document);
    progress.update("install", 1.0);

    if (Log::enabled(LogLevel::Info)) {
        log(LogLevel::Info) << "ImportModel: " << face_count << " faces, " << vertex_count
                            << " vertices from " << path << " (" << format << ")";
    }
}

}  // namespace alphashape
