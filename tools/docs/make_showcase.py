#!/usr/bin/env python3
"""Run the engine on the sample dataset and render the landing-page showcase images.

    python3 tools/docs/make_showcase.py --cli alphashape-cli --images DIR --out DIR

--images is a folder of JPEG photographs (the workflow uses the OpenDroneMap brighton beach
sample). The dense stages use the same reduced settings as the quality fixture
(tools/bench/datasets.json, odm-brighton-beach), to fit a regular runner. --out
receives ortho.png, dem.png, pointcloud.png, mesh.png (whichever could be produced) and
showcase.json with the steps that ran. A failing step is reported and the later steps that do not
depend on it still run, but the script then exits 1: a run in which any task ended in failure, or
that produced no image, is a failed run. (A task retried with other options counts by its last try.)

The pipeline runs on the CPU (ALPHASHAPE_GPU=0) unless the machine has a real GPU: a hosted
runner only has a software Vulkan driver, which is far slower than the CPU code it would replace.
--gpu on|off overrides the detection; an ALPHASHAPE_GPU already in the environment is respected.

Needs numpy and Pillow. Images come only from real engine output: a GeoTIFF from the orthomosaic
and DEM exports, and renders of the exported PLY point cloud and OBJ mesh (a small orthographic
renderer, since the command-line tool has no offscreen render task).
"""

import argparse
import json
import os
import pathlib
import subprocess
import sys
import time

import numpy as np
from PIL import Image, ImageDraw

MAX_SIDE = 1000
STEPS = []
ENV = None  # environment for the engine processes; set in main()


def real_gpu_present():
    """True when a hardware GPU is visible. Linux: a DRM render node or the NVIDIA control
    device (a hosted runner has neither; its Vulkan device is the llvmpipe CPU driver).
    Other systems always have a GPU or a vendor driver in front of it."""
    if not sys.platform.startswith("linux"):
        return True
    root = pathlib.Path("/dev")
    return (root / "nvidiactl").exists() or any((root / "dri").glob("renderD*"))


def engine_environment(mode):
    env = dict(os.environ)
    if mode == "off" or (mode == "auto" and "ALPHASHAPE_GPU" not in env and not real_gpu_present()):
        env["ALPHASHAPE_GPU"] = "0"
    elif mode == "on":
        env.pop("ALPHASHAPE_GPU", None)
    return env


def failed_tasks():
    """Tasks whose last attempt failed."""
    last = {}
    for step in STEPS:
        last[step["task"]] = step["exit"]
    return sorted(task for task, code in last.items() if code != 0)


def run(cli, project, task, *settings):
    cmd = [cli, "--project", str(project), "--task", task]
    for item in settings:
        cmd += ["--set", item]
    started = time.time()
    done = subprocess.run(cmd, capture_output=True, text=True, env=ENV)
    STEPS.append({"task": task, "settings": list(settings), "exit": done.returncode,
                  "seconds": round(time.time() - started, 1)})
    print(f"{task} {' '.join(settings)} -> {done.returncode}", flush=True)
    if done.returncode != 0:
        print((done.stderr or done.stdout)[-1500:], flush=True)
    return done.returncode == 0


def fit(image):
    image = image.convert("RGB")
    scale = MAX_SIDE / max(image.size)
    if scale < 1:
        image = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))),
                             Image.LANCZOS)
    return image


def save(image, out, name):
    fit(image).save(out / f"{name}.png", optimize=True)
    print(f"wrote {name}.png", flush=True)


def export_image(cli, project, work, out, task, name, *options):
    tif = work / f"{name}.tif"
    for extra in (options + ("compression=none",), options):
        if run(cli, project, task, f"path={tif}", *extra) and tif.is_file():
            try:
                with Image.open(tif) as image:
                    save(image, out, name)
                return True
            except OSError as error:
                print(f"{tif.name}: cannot be read by Pillow: {error}", flush=True)
                break
    return False


def read_ply(path):
    """Vertices (and faces, when present) of a PLY file: ascii or binary little endian."""
    raw = path.read_bytes()
    end = raw.index(b"end_header") + len(b"end_header")
    end += 2 if raw[end:end + 2] == b"\r\n" else 1
    header = raw[:end].decode("ascii", "replace").splitlines()
    fmt = next(line.split()[1] for line in header if line.startswith("format"))
    elements = []
    for line in header:
        words = line.split()
        if words[:1] == ["element"]:
            elements.append([words[1], int(words[2]), []])
        elif words[:1] == ["property"] and elements:
            elements[-1][2].append(words[1:])
    kinds = {"float": "f4", "float32": "f4", "double": "f8", "float64": "f8", "uchar": "u1",
             "uint8": "u1", "char": "i1", "int8": "i1", "short": "i2", "int16": "i2",
             "ushort": "u2", "uint16": "u2", "int": "i4", "int32": "i4", "uint": "u4",
             "uint32": "u4"}
    result = {}
    offset = end
    if fmt == "ascii":
        lines = raw[end:].decode("ascii", "replace").splitlines()
        cursor = 0
        for name, count, props in elements:
            rows = [lines[cursor + i].split() for i in range(count)]
            cursor += count
            if name == "vertex":
                result["vertex"] = {p[-1]: np.array([float(r[i]) for r in rows])
                                    for i, p in enumerate(props)}
            elif name == "face":
                result["faces"] = np.array([[int(v) for v in r[1:4]] for r in rows if int(r[0]) == 3])
        return result
    if fmt != "binary_little_endian":
        raise ValueError(f"unsupported PLY format {fmt}")
    for name, count, props in elements:
        if any(p[0] == "list" for p in props):
            if name != "face":
                raise ValueError("list property outside faces")
            count_type, index_type = kinds[props[0][1]], kinds[props[0][2]]
            chunks = []
            data = memoryview(raw)
            cs, is_ = np.dtype(count_type).itemsize, np.dtype(index_type).itemsize
            for _ in range(count):
                n = int(np.frombuffer(data[offset:offset + cs], dtype=count_type)[0])
                idx = np.frombuffer(data[offset + cs:offset + cs + n * is_], dtype=index_type)
                offset += cs + n * is_
                if n == 3:
                    chunks.append(idx.astype(np.int64))
            result["faces"] = np.array(chunks)
        else:
            dtype = np.dtype([(p[-1], "<" + kinds[p[0]]) for p in props])
            table = np.frombuffer(raw, dtype=dtype, count=count, offset=offset)
            offset += dtype.itemsize * count
            if name == "vertex":
                result["vertex"] = {key: table[key].astype(np.float64) for key in dtype.names}
    return result


def camera(points, azimuth=35.0, elevation=50.0):
    """Rotate so the view looks down at `elevation`, return screen x, y and depth (larger = nearer)."""
    centre = (points.min(axis=0) + points.max(axis=0)) / 2
    p = points - centre
    a, e = np.radians(azimuth), np.radians(elevation)
    x = p[:, 0] * np.cos(a) + p[:, 1] * np.sin(a)
    y0 = -p[:, 0] * np.sin(a) + p[:, 1] * np.cos(a)
    y = y0 * np.sin(e) + p[:, 2] * np.cos(e)
    depth = p[:, 2] * np.sin(e) - y0 * np.cos(e)
    return x, y, depth


def render_points(ply, out):
    data = read_ply(ply)["vertex"]
    points = np.stack([data["x"], data["y"], data["z"]], axis=1)
    if all(k in data for k in ("red", "green", "blue")):
        colours = np.stack([data["red"], data["green"], data["blue"]], axis=1).astype(np.uint8)
    else:
        z = (points[:, 2] - points[:, 2].min()) / max(np.ptp(points[:, 2]), 1e-9)
        colours = (np.stack([z, 0.6 * np.ones_like(z), 1 - z], axis=1) * 255).astype(np.uint8)
    x, y, depth = camera(points)
    size, pad = 1000, 30
    scale = (size - 2 * pad) / max(np.ptp(x), np.ptp(y), 1e-9)
    px = ((x - x.min()) * scale + pad).astype(int)
    py = (size - ((y - y.min()) * scale + pad)).astype(int)
    image = np.full((size, size, 3), 24, dtype=np.uint8)
    order = np.argsort(depth)  # far first, so nearer points are written last
    for dx in (0, 1):
        for dy in (0, 1):
            ix = np.clip(px[order] + dx, 0, size - 1)
            iy = np.clip(py[order] + dy, 0, size - 1)
            image[iy, ix] = colours[order]
    save(Image.fromarray(image), out, "pointcloud")


def read_obj(path):
    vertices, uvs, faces = [], [], []
    material = None
    for line in path.read_text(errors="replace").splitlines():
        words = line.split()
        if not words:
            continue
        if words[0] == "v":
            vertices.append([float(w) for w in words[1:4]])
        elif words[0] == "vt":
            uvs.append([float(w) for w in words[1:3]])
        elif words[0] == "mtllib":
            material = path.parent / " ".join(words[1:])
        elif words[0] == "f":
            refs = [w.split("/") for w in words[1:]]
            v = [int(r[0]) for r in refs]
            t = [int(r[1]) if len(r) > 1 and r[1] else 0 for r in refs]
            for i in range(1, len(v) - 1):
                faces.append((v[0], v[i], v[i + 1], t[0], t[i], t[i + 1]))
    texture = None
    if material is not None and material.is_file():
        for line in material.read_text(errors="replace").splitlines():
            if line.strip().startswith("map_Kd"):
                candidate = path.parent / line.split(None, 1)[1].strip()
                if candidate.is_file():
                    texture = Image.open(candidate).convert("RGB")
                break
    return np.array(vertices), np.array(uvs), np.array(faces), texture


def render_mesh(obj, out):
    vertices, uvs, faces, texture = read_obj(obj)
    vi = faces[:, :3] - 1
    tri = vertices[vi]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    normal[normal[:, 2] < 0] *= -1  # a height field is lit from above whichever way faces wind
    light = np.array([-0.4, -0.5, 0.75])
    light /= np.linalg.norm(light)
    shade = 0.45 + 0.55 * np.clip(normal @ light, 0, 1)
    if texture is not None and len(uvs) and (faces[:, 3:] > 0).all():
        uv = uvs[faces[:, 3:] - 1].mean(axis=1)
        tx = np.clip((uv[:, 0] * (texture.width - 1)).astype(int), 0, texture.width - 1)
        ty = np.clip(((1 - uv[:, 1]) * (texture.height - 1)).astype(int), 0, texture.height - 1)
        base = np.asarray(texture)[ty, tx].astype(float)
    else:
        base = np.full((len(faces), 3), 170.0)
    colours = np.clip(base * shade[:, None], 0, 255).astype(np.uint8)
    x, y, depth = camera(vertices)
    size, pad, ss = 1000, 30, 2
    scale = (size - 2 * pad) / max(np.ptp(x), np.ptp(y), 1e-9) * ss
    sx = (x - x.min()) * scale + pad * ss
    sy = size * ss - ((y - y.min()) * scale + pad * ss)
    image = Image.new("RGB", (size * ss, size * ss), (24, 24, 24))
    draw = ImageDraw.Draw(image)
    for f in np.argsort(depth[vi].mean(axis=1)):
        a, b, c = vi[f]
        draw.polygon([(sx[a], sy[a]), (sx[b], sy[b]), (sx[c], sy[c])], fill=tuple(int(v) for v in colours[f]))
    save(image.resize((size, size), Image.LANCZOS), out, "mesh")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", default="alphashape-cli")
    parser.add_argument("--images", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--gpu", choices=("auto", "on", "off"), default="auto",
                        help="auto: use the GPU only when a real one is present (default)")
    args = parser.parse_args()
    global ENV
    ENV = engine_environment(args.gpu)
    print(f"engine GPU layer: {'off (ALPHASHAPE_GPU=0)' if ENV.get('ALPHASHAPE_GPU') == '0' else 'default'}",
          flush=True)

    images = sorted(str(p) for p in args.images.iterdir() if p.suffix.lower() in (".jpg", ".jpeg"))
    if not images:
        print(f"no photographs in {args.images}")
        return 1
    args.out.mkdir(parents=True, exist_ok=True)
    work = args.out / "work"
    work.mkdir(exist_ok=True)
    project = work / "showcase.psx"
    cli = args.cli

    made = []
    created = subprocess.run([cli, "--new", str(project), "--add-images", *images],
                             capture_output=True, text=True, env=ENV)
    print(f"create project -> {created.returncode}", flush=True)
    if created.returncode != 0:
        print(created.stderr[-1500:])
        return 1
    alive = run(cli, project, "MatchPhotos") and run(cli, project, "AlignCameras")
    alive = alive and run(cli, project, "BuildDepthMaps", "downscale=8") and run(cli, project, "BuildPointCloud")
    if alive:
        ply = work / "cloud.ply"
        if run(cli, project, "ExportPointCloud", f"path={ply}", "format=ply") and ply.is_file():
            try:
                render_points(ply, args.out)
                made.append("pointcloud")
            except Exception as error:  # a renderer bug must not stop the other images
                print(f"point cloud render failed: {error!r}")
        if run(cli, project, "BuildModel", "face_count=low") and run(cli, project, "BuildUV") \
                and run(cli, project, "BuildTexture"):
            obj = work / "mesh.obj"
            if run(cli, project, "ExportModel", f"path={obj}", "format=obj") and obj.is_file():
                try:
                    render_mesh(obj, args.out)
                    made.append("mesh")
                except Exception as error:
                    print(f"mesh render failed: {error!r}")
        if run(cli, project, "BuildDem"):
            if export_image(cli, project, work, args.out, "ExportDem", "dem",
                            "palette=terrain", "hillshade=true"):
                made.append("dem")
            if run(cli, project, "BuildOrthomosaic", "resolution=0.1", "refine_seamlines=false") and export_image(
                    cli, project, work, args.out, "ExportOrthomosaic", "ortho", "alpha=false"):
                made.append("ortho")
    failed = failed_tasks()
    (args.out / "showcase.json").write_text(
        json.dumps({"images": made, "failed": failed, "steps": STEPS}, indent=2))
    print(f"images produced: {made}")
    if failed:
        print(f"FAILED tasks: {failed}")
    return 0 if made and not failed else 1


if __name__ == "__main__":
    sys.exit(main())
