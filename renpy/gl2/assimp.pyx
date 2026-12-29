# Copyright 2004-2026 Tom Rothamel <pytom@bishoujo.us>
#
# Permission is hereby granted, free of charge, to any person
# obtaining a copy of this software and associated documentation files
# (the "Software"), to deal in the Software without restriction,
# including without limitation the rights to use, copy, modify, merge,
# publish, distribute, sublicense, and/or sell copies of the Software,
# and to permit persons to whom the Software is furnished to do so,
# subject to the following conditions:
#
# The above copyright notice and this permission notice shall be
# included in all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
# EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
# MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
# NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE
# LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
# OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION
# WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.


import array
import base64
import collections
import functools
import hashlib
import io
import json
import math
import os
import struct
import sys
import threading
import time
import weakref
from libc.math cimport fminf, fmaxf, isfinite, sqrt, fabs
from libc.stdlib cimport malloc, free
from libc.string cimport memset, memcpy
cimport cython

from typing import Iterable, Literal

from renpy.pygame.iostream cimport IOFileLike, open_io
from renpy.pygame.sdl cimport SDL_IOStream

from assimpapi cimport (
    aiProcessPreset_TargetRealtime_Quality,
    aiProcess_CalcTangentSpace,
    aiProcess_FlipUVs,
    aiProcess_FlipWindingOrder,
    aiProcess_RemoveRedundantMaterials,
    aiProcess_FindInvalidData,
    aiProcess_ValidateDataStructure,
    aiProcess_SplitLargeMeshes,
    aiProcess_FindDegenerates,
    aiProcess_JoinIdenticalVertices,
    aiProcess_ImproveCacheLocality,

    aiScene,
    aiMesh,
    aiMatrix4x4,
    aiFace,
    aiNode,
    aiPrimitiveType_TRIANGLE,
    aiPrimitiveType_LINE,
    aiPrimitiveType_POINT,

    aiTexture,
    aiTextureType,
    aiGetMaterialTextureCount,
    aiGetMaterialTexture,
    aiTextureType_NONE,
    aiTextureType_DIFFUSE,
    aiTextureType_SPECULAR,
    aiTextureType_AMBIENT,
    aiTextureType_EMISSIVE,
    aiTextureType_HEIGHT,
    aiTextureType_NORMALS,
    aiTextureType_SHININESS,
    aiTextureType_OPACITY,
    aiTextureType_DISPLACEMENT,
    aiTextureType_LIGHTMAP,
    aiTextureType_REFLECTION,
    aiTextureType_BASE_COLOR,
    aiTextureType_NORMAL_CAMERA,
    aiTextureType_EMISSION_COLOR,
    aiTextureType_METALNESS,
    aiTextureType_DIFFUSE_ROUGHNESS,
    aiTextureType_AMBIENT_OCCLUSION,
    aiTextureType_UNKNOWN,
    aiTextureType_SHEEN,
    aiTextureType_CLEARCOAT,
    aiTextureType_TRANSMISSION,

    aiPTI_Float,
    aiPTI_Double,
    aiPTI_Integer,
    aiPTI_Buffer,

    aiReturn,
    aiString,
    aiMaterial,
    aiGetMaterialFloatArray,
    aiGetMaterialIntegerArray,
    aiGetMaterialString,
    aiReleaseImport,
    assimp_get_error,

)

cdef extern from "assimpio.h":
    const aiScene *assimpio_import(const char *filename, unsigned int flags) noexcept nogil

from typing import Callable, Iterable

import renpy

from renpy.display.displayable import Displayable
from renpy.display.matrix import Matrix
from renpy.display.matrix cimport Matrix as CMatrix
from renpy.display.render import IDENTITY, Render
from renpy.display.render cimport Render as CRender, MATRIX_VIEW, MATRIX_PROJECTION
from renpy.display.im import Data, unoptimized_texture, render_for_texture
from renpy.gl2.gl2mesh3 cimport Mesh3, Point3
from renpy.gl2.gl2model import GL2Model


# A map from texture types to the corresponding assimp constants.
TEXTURE_TYPES = {
    "u_tex_none": aiTextureType_NONE,
    "u_tex_diffuse": aiTextureType_DIFFUSE,
    "u_tex_specular": aiTextureType_SPECULAR,
    "u_tex_ambient": aiTextureType_AMBIENT,
    "u_tex_emissive": aiTextureType_EMISSIVE,
    "u_tex_height": aiTextureType_HEIGHT,
    "u_tex_normals": aiTextureType_NORMALS,
    "u_tex_shininess": aiTextureType_SHININESS,
    "u_tex_opacity": aiTextureType_OPACITY,
    "u_tex_displacement": aiTextureType_DISPLACEMENT,
    "u_tex_lightmap": aiTextureType_LIGHTMAP,
    "u_tex_reflection": aiTextureType_REFLECTION,
    "u_tex_base_color": aiTextureType_BASE_COLOR,
    "u_tex_normal_camera": aiTextureType_NORMAL_CAMERA,
    "u_tex_emission_color": aiTextureType_EMISSION_COLOR,
    "u_tex_metalness": aiTextureType_METALNESS,
    "u_tex_diffuse_roughness": aiTextureType_DIFFUSE_ROUGHNESS,
    "u_tex_ambient_occlusion": aiTextureType_AMBIENT_OCCLUSION,
    "u_tex_unknown": aiTextureType_UNKNOWN,
    "u_tex_sheen": aiTextureType_SHEEN,
    "u_tex_clearcoat": aiTextureType_CLEARCOAT,
    "u_tex_transmission": aiTextureType_TRANSMISSION,
}

# Standard glTF slots, their JSON locations, and their color-space interpretation.
MATERIAL_TEXTURES = {
    "u_tex_base_color": ("baseColorTexture", aiTextureType_BASE_COLOR, True, 0),
    "u_tex_metalness": ("metallicRoughnessTexture", aiTextureType_METALNESS, False, 0),
    "u_tex_normals": ("normalTexture", aiTextureType_NORMALS, False, 0),
    "u_tex_lightmap": ("occlusionTexture", aiTextureType_LIGHTMAP, False, 0),
    "u_tex_emissive": ("emissiveTexture", aiTextureType_EMISSIVE, True, 0),
    "u_tex_transmission": ("transmissionTexture", aiTextureType_TRANSMISSION, False, 0),
    "u_tex_thickness": ("thicknessTexture", aiTextureType_TRANSMISSION, False, 1),
    "u_tex_specular": ("specularTexture", -1, False, 0),
    "u_tex_specular_color": ("specularColorTexture", -1, True, 0),
    "u_tex_clearcoat": ("clearcoatTexture", -1, False, 0),
    "u_tex_clearcoat_roughness": ("clearcoatRoughnessTexture", -1, False, 0),
    "u_tex_clearcoat_normals": ("clearcoatNormalTexture", -1, False, 0),
    "u_tex_sheen_color": ("sheenColorTexture", -1, True, 0),
    "u_tex_sheen_roughness": ("sheenRoughnessTexture", -1, False, 0),
}

MATERIAL_TEXTURE_EXTENSIONS = {
    "transmissionTexture": "KHR_materials_transmission", "thicknessTexture": "KHR_materials_volume",
    "specularTexture": "KHR_materials_specular", "specularColorTexture": "KHR_materials_specular",
    "clearcoatTexture": "KHR_materials_clearcoat", "clearcoatRoughnessTexture": "KHR_materials_clearcoat",
    "clearcoatNormalTexture": "KHR_materials_clearcoat", "sheenColorTexture": "KHR_materials_sheen",
    "sheenRoughnessTexture": "KHR_materials_sheen",
}


def _local_file(filename):
    """Assimp passes glTF URIs to the loader without percent-decoding them."""
    if renpy.loader.loadable(filename):
        return filename
    from urllib.parse import unquote
    return unquote(filename)


def _material_document(filename, data=None):
    """Read only the JSON chunk of a GLB; geometry and images remain Assimp's responsibility."""
    with (renpy.loader.load(filename) if data is None else io.BytesIO(data)) as f:
        header = f.read(12)
        if header[:4] == b"glTF":
            if len(header) != 12:
                raise ValueError(f"Truncated GLB header: {filename}")
            magic, version, size = struct.unpack("<4sII", header)
            chunk = f.read(8)
            if version != 2 or len(chunk) != 8:
                raise ValueError(f"Invalid GLB JSON header: {filename}")
            length, kind = struct.unpack("<I4s", chunk)
            if kind != b"JSON" or length > size - 20:
                raise ValueError(f"Invalid GLB JSON chunk: {filename}")
            data = f.read(length)
            if len(data) != length:
                raise ValueError(f"Truncated GLB JSON chunk: {filename}")
            document = json.loads(data)
        else:
            f.seek(0)
            document = json.load(f)
    if not isinstance(document, dict):
        raise ValueError(f"Expected a glTF object: {filename}")
    return document


def _material_vector(value, size, name):
    """Reject invalid material vectors before sending their components to native code or GLSL."""
    if not isinstance(value, (list, tuple)) or len(value) != size:
        raise ValueError(f"{name} must contain {size} numbers.")
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in value):
        raise ValueError(f"{name} must contain finite numbers.")
    return tuple(value)


def _standard_overrides(values):
    """Use the same texture contract for whole-model and named-material overrides."""
    uniforms, textures = {}, {}
    for name, value in values.items():
        if not isinstance(name, str):
            raise ValueError("Material setting names must be strings.")
        if name.startswith("u_tex_"):
            image = renpy.easy.displayable(value)
            if not isinstance(image, renpy.display.im.ImageBase):
                raise ValueError("Standard material textures require image filenames or image manipulators.")
            textures[name] = renpy.display.im.UnoptimizedTexture(image, premultiply=False,
                srgb=MATERIAL_TEXTURES.get(name, (None, None, False))[2])
            if name in MATERIAL_TEXTURES:
                uniforms.setdefault("u_material_" + name[6:] + "_present", 1.0)
        elif name.startswith("u_"):
            uniforms[name] = tuple(value) if isinstance(value, (list, tuple)) else value
        else:
            raise ValueError(f"Unknown material setting {name!r}. Uniforms must start with 'u_'.")
    return uniforms, textures


def _is_null_texture(image):
    """Returns True for 1x1 constant Null textures that need no background decode."""
    src = image
    while isinstance(src, renpy.display.im.UnoptimizedTexture):
        src = src.image
    return isinstance(src, renpy.display.im.Null)


def _file_size(filename):
    """Read compressed byte size from stat or archive index without loading image bytes."""
    name = renpy.loader.lower_map.get(filename.lower(), filename)
    name = renpy.config.renamed_files.get(name.lower(), name)
    if not renpy.config.force_archives:
        try:
            return os.path.getsize(renpy.loader.transfn(name)), name
        except Exception:
            pass
    for _afn, index in renpy.loader.archives:
        entry = index.get(name)
        if entry:
            return sum(len(part[0]) if len(part) == 1 else part[1] for part in entry), name
    return None, name


def _texture_cost(image):
    """Estimate decode and upload weight from metadata only so lightest textures stream first."""
    src = image
    while isinstance(src, renpy.display.im.UnoptimizedTexture):
        src = src.image
    if isinstance(src, renpy.display.im.Null):
        return (0, 0)
    filename = ""
    size = None
    if isinstance(src, renpy.display.im.Data):
        filename = src.filename
        size = len(src.data)
    elif isinstance(src, renpy.display.im.Image):
        filename = src.filename
        loader_obj = getattr(renpy.display.draw, "texture_loader", None)
        if getattr(loader_obj, "compressed_formats", None):
            ktx2 = filename.rpartition(".")[0] + ".ktx2"
            if ktx2 != filename:
                size, resolved = _file_size(ktx2)
                if size is not None:
                    filename = resolved
        if size is None:
            size, resolved = _file_size(filename)
            if size is not None:
                filename = resolved
    if size is None:
        return (2, sys.maxsize)
    lower = filename.lower()
    # KTX2 skips CPU decode and mipmap generation; QOI decodes much faster than PNG/JPEG, and RLZ4 faster still.
    if lower.endswith(".ktx2"):
        weight = size // 4
    elif lower.endswith(".qoi"):
        weight = size // 2
    elif lower.endswith(".rlz4"):
        weight = size // 8
    else:
        weight = size
    return (1, weight)


def _ordered_textures(mesh_info_list, mesh_textures, root_textures):
    """Order unique textures by lightest mesh total first so quick props complete together."""
    all_textures = list(dict.fromkeys([
        *root_textures.values(),
        *(tex for mi in mesh_info_list for tex in mesh_textures[mi].values()),
    ]))
    costs = {tex: _texture_cost(tex) for tex in all_textures}

    def mesh_weight(mi):
        real = [costs[tex] for tex in mesh_textures[mi].values() if costs[tex][0] > 0]
        if not real:
            return (0, 0)
        return (max(tier for tier, _ in real), sum(weight for _, weight in real))

    ordered = sorted(root_textures.values(), key=lambda tex: costs[tex])
    for mi in sorted(mesh_info_list, key=mesh_weight):
        ordered.extend(sorted(mesh_textures[mi].values(), key=lambda tex: costs[tex]))
    return list(dict.fromkeys(ordered))


_PLACEHOLDER_TEXTURES = {}


def _unoptimized_null(color, srgb=False):
    key = (color, bool(srgb))
    rv = _PLACEHOLDER_TEXTURES.get(key)
    if rv is None:
        rv = renpy.display.im.UnoptimizedTexture(renpy.display.im.Null(color), premultiply=False, srgb=bool(srgb))
        _PLACEHOLDER_TEXTURES[key] = rv
    return rv


def _placeholder_texture(uniform_name, material):
    """Tiny neutral stand-in bound while a mesh's real textures stream in."""
    if uniform_name in ("u_tex_normals", "u_tex_clearcoat_normals"):
        return _unoptimized_null("#8080ff")
    if uniform_name == "u_tex_emissive":
        return _unoptimized_null("#000", srgb=material)
    if uniform_name in ("u_tex_base_color", "u_tex_diffuse"):
        return _unoptimized_null("#808080", srgb=material)
    return _unoptimized_null("#fff")


cdef void _collect_scene_descend(
    object node,
    CMatrix model,
    CMatrix view,
    CMatrix projection,
    dict uniforms,
    dict properties,
    list meshes,
    list lights,
    bint imported,
    dict merge_uniforms,
    object vector_fn,
    object unit_fn,
    CMatrix identity,
    int depth,
    int recursion_limit,
) except *:
    if depth >= recursion_limit:
        raise RecursionError("maximum recursion depth exceeded")
    if not isinstance(node, CRender):
        return
    cdef CRender r = <CRender> node
    cdef dict local_properties = r.properties
    if local_properties is not None and local_properties.get("gltf_scene", False):
        return

    cdef CMatrix reverse = r.reverse
    cdef int kind = r.matrix_kind
    cdef dict props = local_properties if (local_properties is not None and not properties) else (properties | local_properties if local_properties else properties)
    if reverse is not None and kind == MATRIX_PROJECTION:
        props = props | {"gltf_camera_projection": True}

    cdef dict values = uniforms
    if r.uniforms:
        if not uniforms:
            values = r.uniforms
        elif not merge_uniforms or not any(key in merge_uniforms for key in uniforms):
            values = uniforms | r.uniforms
        else:
            values = dict(uniforms)
            for key, value in r.uniforms.items():
                if key in values and key in merge_uniforms:
                    values[key] = merge_uniforms[key](values[key], value)
                else:
                    values[key] = value

    cdef CMatrix matrix
    if local_properties is not None and (imported or not local_properties.get("gltf_imported_lights", False)):
        for light, local in local_properties.get("gltf_lights", ()):
            matrix = <CMatrix> (model * local)
            position = matrix.transform(*light.position, components=3)
            direction = (matrix.transform(*light.direction, w=0, components=3)
                if light.kind != "point" else light.direction)
            lights.append((light, vector_fn(position, "light position"), unit_fn(direction)))

    cdef CMatrix m, v, p
    if isinstance(r.mesh, Mesh3):
        if reverse is None:
            meshes.append((r, model, view, projection, values, props))
        else:
            m = reverse if model is identity else <CMatrix> (model * reverse)
            if kind == MATRIX_PROJECTION:
                meshes.append((r, identity, identity, projection * view * m, values, props))
            elif kind == MATRIX_VIEW:
                meshes.append((r, identity, view * m, projection, values, props))
            else:
                meshes.append((r, m, view, projection, values, props))
        return

    cdef CMatrix cm = None
    cdef CMatrix cv = None
    cdef CMatrix cp = None
    cdef object item
    cdef object child
    cdef double x, y

    for item in r.children:
        child, x, y, _focus, _main = item
        if x or y:
            m = <CMatrix> (model * CMatrix.coffset(x, y, 0))
            if reverse is None:
                v, p = view, projection
            else:
                m = <CMatrix> (m * reverse)
                if kind == MATRIX_PROJECTION:
                    m, v, p = identity, identity, <CMatrix> (projection * view * m)
                elif kind == MATRIX_VIEW:
                    m, v, p = identity, <CMatrix> (view * m), projection
                else:
                    v, p = view, projection
        else:
            if cm is None:
                if reverse is None:
                    cm, cv, cp = model, view, projection
                else:
                    m = reverse if model is identity else <CMatrix> (model * reverse)
                    if kind == MATRIX_PROJECTION:
                        cm, cv, cp = identity, identity, <CMatrix> (projection * view * m)
                    elif kind == MATRIX_VIEW:
                        cm, cv, cp = identity, <CMatrix> (view * m), projection
                    else:
                        cm, cv, cp = m, view, projection
            m, v, p = cm, cv, cp
        _collect_scene_descend(
            child, m, v, p, values, props, meshes, lights,
            imported, merge_uniforms, vector_fn, unit_fn, identity, depth + 1, recursion_limit,
        )


def collect_scene_fast(root, int width, int height, bint imported=True):
    """Typed Cython implementation of gltf.collect_scene without per-node closure allocations."""
    cdef list meshes = []
    cdef list lights = []
    cdef CMatrix identity = <CMatrix> IDENTITY
    cdef CMatrix proj = CMatrix.ctexture_projection(max(width, 1), max(height, 1))
    gltf_mod = renpy.gl2.gltf
    _collect_scene_descend(
        root, identity, identity, proj, {}, {}, meshes, lights,
        imported, renpy.config.merge_uniforms, gltf_mod.vector, gltf_mod.unit, identity, 0, sys.getrecursionlimit(),
    )
    return meshes, lights


def _reveal_plane(mesh, world):
    """Map mesh-local positions to a normalized [0, 1] top-to-bottom sweep, independent of parent Transforms."""
    bounds = getattr(mesh, "bounds", None)
    if bounds is None:
        return (0.0, 0.0, 0.0, 0.5)
    ax = world.ydx + 0.25 * world.zdx
    ay = world.ydy + 0.25 * world.zdy
    az = world.ydz + 0.25 * world.zdz
    values = [
        ax * x + ay * y + az * z
        for x in (bounds[0], bounds[3])
        for y in (bounds[1], bounds[4])
        for z in (bounds[2], bounds[5])
    ]
    lo, hi = min(values), max(values)
    span = hi - lo
    if span <= 0.0001:
        return (0.0, 0.0, 0.0, 0.5)
    inv = 1.0 / span
    return (ax * inv, ay * inv, az * inv, -lo * inv)


def clear_settled_renders():
    _settled_renders.clear()
    _settled_casters.clear()


def free_memory(recovering=False):
    global cache_generation
    global _predict_generation
    global _preload_order
    global _preload_cursor
    global _preload_key
    with cache_lock:
        cache_generation += 1
        _predict_generation += 1
        _preload_order = None
        _preload_cursor = 0
        _preload_key = None
        _async_ordered_keys.clear()
        if recovering:
            _recovery_sync.update(_settled_progressive)
        else:
            _recovery_sync.clear()
            _async_failed.clear()
        _pending_shader_parents.clear()
        cache.clear()
        in_flight = list(loading.values())
    for ev in in_flight:
        ev.wait()
    _late_rendered.clear()
    clear_settled_renders()


def get_diagnostics():
    """Snapshots native storage and estimated scene metadata, excluding decoded images and GPU buffers."""

    predicted_keys = { i.cache_key for i in predicted } if predicted is not None else set()
    with cache_lock:
        models = [
            { "filename": key[0], "bytes": data.memory_size, "predicted": key in predicted_keys,
              "scene_metadata_bytes": getattr(data, "scene_memory_size", 0),
              "deformation_bytes": data.deformation_bytes(),
              "meshes": len(data.mesh_info), "draws": len(data.blit_info),
              "triangles": sum(mi.mesh.triangles for mi in data.mesh_info) }
            for key, data in cache.items()
        ]
    return { "models": models, "native_bytes": sum(m["bytes"] - m["scene_metadata_bytes"] for m in models),
        "scene_metadata_bytes": sum(m["scene_metadata_bytes"] for m in models),
        "inactive_bytes": sum(m["bytes"] for m in models if not m["predicted"]) }


class MeshInfo:
    """
    This stores the information used to blit a texture.
    """

    deformation = None

    mesh: Mesh3
    "The mesh that's being loaded."

    uniforms: dict[str, object]
    """
    A dictionary of uniforms that are set by the material.
    """

    texture_uniforms: dict[str, Displayable]
    """
    A dictionary of texture uniforms that are set by the material.
    """

    twosided: bool
    """
    True of the mesh is two-sided, and should be rendered with backface culling disabled.
    """

    def __init__(self, Loader loader, Mesh3 mesh, int material_index, textures: Iterable[str]):

        self.mesh = mesh
        # Material overrides use document indices; native material reads use Assimp's.
        self.material_index = loader.material_map[material_index]

        self.uniforms = loader.get_material_uniforms(material_index)
        self.properties = { }
        if loader.material:
            self.properties["gltf_winding"] = True
        self.texture_uniforms = loader.get_texture_uniforms(material_index, self.uniforms, self.properties)
        self.twosided = loader.get_twosided(material_index)


class BlitInfo:
    """
    This stores the information used to blit a texture.
    """

    def __init__(self, reverse: Matrix, forward: Matrix, mesh_info: MeshInfo, node_index=-1):
        """
        Initializes the BlitInfo.
        """

        self.reverse: Matrix = reverse
        self.forward: Matrix = forward
        self.mesh_info: MeshInfo = mesh_info
        self.node_index = node_index

        if self.mesh_info is None:
            raise ValueError("MeshInfo cannot be None.")

class ModelData:
    """
    Represents the information about a model after it's been loaded.
    """

    filename: str
    "The filename of the model."

    embedded_textures: dict[str, Data]
    "The embedded textures in the model."

    blit_info: list[BlitInfo]
    "Information required to blit each mesh in the model."

    mesh_info: list[MeshInfo]
    "A list of MeshInfo objects used by the blit_info objects."

    memory_size: int
    "Native buffers, compressed embedded images, and estimated scene metadata; excludes image-cache textures."

    def __init__(self):
        self.memory_size = 0
        self.embedded_textures = { }
        self.blit_info = [ ]
        self.lights = ()
        self.asset = None
        self.scene_memory_size = 0
        self.prepared = weakref.WeakKeyDictionary()
        self.deformed = weakref.WeakKeyDictionary()
        self.deformed_frames = weakref.WeakKeyDictionary()
        self.reveal = weakref.WeakKeyDictionary()

    def deformation_bytes(self):
        """Latest per-instance poses belong to the same import-cache budget and disappear with weak owners."""
        # Preload threads total this while the render thread adds poses; list() copies each dict without yielding the GIL.
        return sum(mesh.points * (3 + mesh.layout.stride) * 4 + mesh.triangles * 12
            for entries in list(self.deformed.data.values()) for signature, mesh in list(entries.values()))

    @property
    def memory_size(self):
        return self._memory_size + self.deformation_bytes()

    @memory_size.setter
    def memory_size(self, value):
        self._memory_size = value


    def report(self):
        """
        Prints a report of the model data.
        """

        def log(msg: str):
            """
            Prints a message to the log.
            """

            renpy.display.log.write("%s", msg)

        log("")
        log(f"GLTFModel {self.filename!r}")
        log(f"  Light instances: {len(self.lights)}")
        if self.asset is not None:
            log(f"  Scene nodes: {len(self.asset.order)}, animation clips: {len(self.asset.animations)}")
            log(f"  Estimated scene metadata: {self.scene_memory_size} bytes")
            info = self.asset.info()
            for node in info["nodes"]:
                if node["active"]:
                    log(f"    Node {node['index']}: {node['name']!r}, parent={node['parent']}, mesh={node['mesh']}")
            for material in info["materials"]:
                log(f"    Material {material['index']}: {material['name']!r}")
            for clip in info["animations"]:
                log(f"    Animation {clip['index']}: {clip['name']!r}, {clip['duration']:g} seconds, {clip['channels']} channels")
            for warning in self.asset.warnings:
                log(f"  Warning: {warning}")
        if not self.mesh_info:
            return

        minx = miny = minz = float("inf")
        maxx = maxy = maxz = float("-inf")

        for bi in self.blit_info:
            for x, y, z, w in bi.mesh_info.mesh.get_points():

                x, y, z = bi.reverse.transform(x, y, z, components=3)

                minx = min(minx, x)
                miny = min(miny, y)
                minz = min(minz, z)

                maxx = max(maxx, x)
                maxy = max(maxy, y)
                maxz = max(maxz, z)

        log(f"  Bounding box (after zoom):")

        log(f"    X: {minx:.3f} to {maxx:.3f}")
        log(f"    Y: {miny:.3f} to {maxy:.3f}")
        log(f"    Z: {minz:.3f} to {maxz:.3f}")

        uniform_sets = [ ]

        min_values = { }
        max_values = { }

        types: dict[str, str] = {}

        def recursive_min(a, b):
            """
            Returns the minimum of a and b. If a and b are tuples, it returns a tuple of the minimums.
            """

            if isinstance(a, tuple) and isinstance(b, tuple):
                return tuple(recursive_min(x, y) for x, y in zip(a, b))
            else:
                return min(a, b)

        def recursive_max(a, b):
            """
            Returns the maximum of a and b. If a and b are tuples, it returns a tuple of the maximums.
            """
            if isinstance(a, tuple) and isinstance(b, tuple):
                return tuple(recursive_max(x, y) for x, y in zip(a, b))
            else:
                return max(a, b)


        def recursive_format(v):
            """
            Formats a value for display. If it's a tuple, it formats each element.
            """

            if v is None:
                return "N/A"

            if isinstance(v, tuple):
                return "(" + ", ".join(f"{x:.5g}" for x in v) + ")"
            else:
                return f"{v:.5g}"

        for i in self.mesh_info:
            uniform_sets.append(set(i.uniforms) | set(i.texture_uniforms))

            for k, v in i.uniforms.items():
                if k not in min_values:
                    min_values[k] = v
                    max_values[k] = v
                else:
                    min_values[k] = recursive_min(min_values[k], v)
                    max_values[k] = recursive_max(max_values[k], v)

                if isinstance(v, float):
                    types[k] = "float"
                elif isinstance(v, int):
                    types[k] = "int"
                elif isinstance(v, tuple):
                    types[k] = f"vec{len(v)}"
                else:
                    types[k] = "unknown"

            for k, v in i.texture_uniforms.items():
                types[k] = "sampler2D"


        any_uniforms = set.union(*uniform_sets)
        all_uniforms = set.intersection(*uniform_sets)
        all_uniforms.add("u_tex_diffuse")

        log("  Uniforms:")

        for u in sorted(any_uniforms):

            min_value = min_values.get(u, None)
            max_value = max_values.get(u, None)

            comments = [ ]

            if min_value is not None:
                comments.append(f"range {recursive_format(min_value)} to {recursive_format(max_value)}")

            if u not in all_uniforms:
                comments.append("not in all meshes")

            uniform_type = types.get(u, "unknown")

            comment = "; ".join(comments)
            if comment:
                comment = " // " + comment


            log(f"    uniform {uniform_type} {u};{comment}")


cache: collections.OrderedDict[tuple, ModelData] = collections.OrderedDict()
"Imported models by GLTFModel.cache_key, ordered from least to most recently loaded or rendered."

cache_lock = threading.Lock()
"Protects cache membership and recency without waiting for native imports."

predicted: dict[GLTFModel, None]|None = None
"The models predicted to be loaded, in prediction order."

new_predicted: dict[GLTFModel, None] = {}
"The same, but before finish_predict() is called."

_late_rendered = weakref.WeakSet()
_post_predict_set = None
_async_loading = set()
_async_ordered_keys = set()
_async_failed = weakref.WeakSet()
_settled_progressive = weakref.WeakSet()
_recovery_sync = weakref.WeakSet()
_pending_shader_parents = weakref.WeakKeyDictionary()
_settled_renders = weakref.WeakKeyDictionary()
_settled_casters = {}
_predict_generation: int = 0
_preload_order = None
_preload_cursor: int = 0
_preload_key = None
_preload_flushing: bool = False
_IMMUTABLE_UNIFORM_TYPES = (int, float, bool, str, tuple, type(None))


def _enqueue_loaded_model_assets(models, data):
    """Queue material shader variants and static Mesh3 VBOs once model data is loaded."""
    shader_combos = []
    with cache_lock:
        for model in models:
            parents = _pending_shader_parents.pop(model, None)
            if not parents:
                continue
            for parent_shaders in parents:
                shader_combos.extend(model._shader_variant_tuples(data, parent_shaders))

    for combo in shader_combos:
        renpy.gl2.gl2shadercache.enqueue_predicted_shader(combo)

    texture_loader = getattr(renpy.display.draw, "texture_loader", None)
    if texture_loader is not None and data.mesh_info:
        queue_mesh = getattr(texture_loader, "queue_mesh", None)
        if callable(queue_mesh):
            for mi in data.mesh_info:
                if mi.deformation is None and mi.mesh.points >= 64:
                    queue_mesh(mi.mesh)


def _flush_ordered_preloads():
    """Flush contiguous ready models in prediction order without holding cache_lock during callbacks."""
    global _preload_cursor
    global _preload_flushing

    with cache_lock:
        if _preload_flushing:
            return
        _preload_flushing = True

    try:
        while True:
            ready = []
            with cache_lock:
                order = _preload_order
                if order is None:
                    _preload_flushing = False
                    return
                while _preload_cursor < len(order):
                    model, key = order[_preload_cursor]
                    data = cache.get(key)
                    if data is not None:
                        ready.append((model, data))
                        _preload_cursor += 1
                    elif key in _async_loading or key in loading:
                        break
                    else:
                        _preload_cursor += 1
                if not ready:
                    _preload_flushing = False
                    return
            for model, data in ready:
                _enqueue_loaded_model_assets((model,), data)
                # Instances sharing an import differ in texture overrides, so each instance still preloads its own.
                for d in model._prepared(data)[3]:
                    renpy.display.im.cache.preload_image(d)
    except BaseException:
        with cache_lock:
            _preload_flushing = False
        raise


def _async_load_models(models, key):
    """Import one uncached model key off the main thread and queue textures in prediction order."""
    data = None
    try:
        data = models[0].load()
    except Exception:
        with cache_lock:
            _async_failed.update(models)
        renpy.display.log.write("Async GLTFModel load failed for %r:", models[0].filename)
        renpy.display.log.exception()
    finally:
        with cache_lock:
            _async_loading.discard(key)
            ordered = key in _async_ordered_keys
            _async_ordered_keys.discard(key)
            has_order = _preload_order is not None
        if ordered or has_order:
            if has_order:
                _flush_ordered_preloads()
        elif data is not None:
            _enqueue_loaded_model_assets(models, data)
            for model in models:
                for d in model._prepared(data)[3]:
                    renpy.display.im.cache.preload_image(d)
        renpy.display.im.wake_texture_upload()


cdef void _record_rendered(model):
    if new_predicted is _post_predict_set:
        _late_rendered.add(model)
    else:
        new_predicted[model] = None

@cython.boundscheck(False)
@cython.wraparound(False)
def _deform_geometry(source, weights, matrices, Mesh3 out=None):
    """Morph before linear-blend skinning; reuse `out` when caller requests an in-place pose update."""
    if len(weights) != source.target_count:
        raise ValueError("Morph weights must match the target count.")
    cdef bint skin = bool(matrices)
    cdef int num_bones = len(matrices)
    # The importer records the largest index; rescanning it per pose costs milliseconds on large skins.
    if skin and source.max_joint_index >= num_bones:
        raise ValueError("Vertex joint index exceeds the skin's joint count.")
    cdef const float[::1] positions = source.positions
    cdef const float[::1] attributes = source.attributes
    cdef const float[::1] targets = source.targets
    cdef const float[::1] signs = source.handedness
    cdef const unsigned int[::1] starts = source.joint_starts
    cdef const unsigned int[::1] joints = source.joint_indices
    cdef const float[::1] influences = source.joint_weights
    cdef double morph_stack[64]
    cdef double *morph_ptr = morph_stack
    cdef float bone_stack[128 * 12]
    cdef float *bones_ptr = bone_stack
    cdef int count = source.count, stride = renpy.gl2.gl2mesh.GLTF_T_LAYOUT.stride
    cdef int tri_count = len(source.triangles) // 3
    cdef int target_count = source.target_count, vertex, target, component, offset, at, bone, bi
    cdef unsigned int influence
    cdef double values[9]
    cdef double transform[12]
    cdef double normal[3]
    cdef double tangent[3]
    cdef double x, y, z, weight, determinant, length, projection, handedness
    cdef float minx = float("inf"), miny = minx, minz = minx
    cdef float maxx = -minx, maxy = maxx, maxz = maxx
    cdef CMatrix mat
    cdef Mesh3 mesh
    cdef bint reused = False
    cdef bint use_flat = bool(source.flat_normals)

    try:
        if target_count > 64:
            morph_ptr = <double *> malloc(target_count * sizeof(double))
            if morph_ptr == NULL:
                raise MemoryError()
        for target in range(target_count):
            morph_ptr[target] = <double> weights[target]

        if skin:
            if num_bones > 128:
                bones_ptr = <float *> malloc(num_bones * 12 * sizeof(float))
                if bones_ptr == NULL:
                    raise MemoryError()
            for bi in range(num_bones):
                mat = matrices[bi]
                at = bi * 12
                bones_ptr[at + 0] = mat.xdx
                bones_ptr[at + 1] = mat.xdy
                bones_ptr[at + 2] = mat.xdz
                bones_ptr[at + 3] = mat.xdw
                bones_ptr[at + 4] = mat.ydx
                bones_ptr[at + 5] = mat.ydy
                bones_ptr[at + 6] = mat.ydz
                bones_ptr[at + 7] = mat.ydw
                bones_ptr[at + 8] = mat.zdx
                bones_ptr[at + 9] = mat.zdy
                bones_ptr[at + 10] = mat.zdz
                bones_ptr[at + 11] = mat.zdw

        if (
            not use_flat
            and out is not None
            and out.allocated_points >= count
            and out.allocated_triangles >= tri_count
            and out.layout is renpy.gl2.gl2mesh.GLTF_T_LAYOUT
            and out.points == count
            and out.triangles == tri_count
        ):
            mesh = out
            reused = True
        else:
            mesh = Mesh3(renpy.gl2.gl2mesh.GLTF_T_LAYOUT, count, tri_count)
            mesh.points, mesh.triangles = count, tri_count
            mesh.set_triangle_data(source.triangles)

        with nogil:
            if not reused:
                memcpy(mesh.attribute, &attributes[0], count * stride * sizeof(float))
            for vertex in range(count):
                for component in range(3):
                    values[component] = positions[vertex * 3 + component]
                    values[component + 3] = attributes[vertex * stride + 2 + component]
                    values[component + 6] = attributes[vertex * stride + 5 + component]
                for target in range(target_count):
                    weight = morph_ptr[target]
                    if weight == 0:
                        continue
                    offset = (target * count + vertex) * 9
                    for component in range(9):
                        values[component] += weight * targets[offset + component]
                determinant = 1.0
                if skin:
                    for component in range(12):
                        transform[component] = 0
                    for influence in range(starts[vertex], starts[vertex + 1]):
                        bone = joints[influence] * 12
                        weight = influences[influence]
                        for component in range(12):
                            transform[component] += weight * bones_ptr[bone + component]
                    x = transform[0] * values[0] + transform[1] * values[1] + transform[2] * values[2] + transform[3]
                    y = transform[4] * values[0] + transform[5] * values[1] + transform[6] * values[2] + transform[7]
                    z = transform[8] * values[0] + transform[9] * values[1] + transform[10] * values[2] + transform[11]
                    normal[0] = transform[5]*transform[10] - transform[6]*transform[9]
                    normal[1] = transform[6]*transform[8] - transform[4]*transform[10]
                    normal[2] = transform[4]*transform[9] - transform[5]*transform[8]
                    determinant = transform[0]*normal[0] + transform[1]*normal[1] + transform[2]*normal[2]
                    normal[0] = normal[0]*values[3] + normal[1]*values[4] + normal[2]*values[5]
                    normal[1] = (transform[2]*transform[9] - transform[1]*transform[10])*values[3] + (transform[0]*transform[10] - transform[2]*transform[8])*values[4] + (transform[1]*transform[8] - transform[0]*transform[9])*values[5]
                    normal[2] = (transform[1]*transform[6] - transform[2]*transform[5])*values[3] + (transform[2]*transform[4] - transform[0]*transform[6])*values[4] + (transform[0]*transform[5] - transform[1]*transform[4])*values[5]
                    if determinant < 0:
                        for component in range(3):
                            normal[component] = -normal[component]
                    for component in range(3):
                        at = component * 4
                        tangent[component] = transform[at]*values[6] + transform[at + 1]*values[7] + transform[at + 2]*values[8]
                else:
                    x, y, z = values[0], values[1], values[2]
                    for component in range(3):
                        normal[component], tangent[component] = values[component + 3], values[component + 6]
                if not (isfinite(x) and isfinite(y) and isfinite(z)) or fabs(x) > 3e38 or fabs(y) > 3e38 or fabs(z) > 3e38:
                    raise ValueError("Deformation produced a non-finite float32 position.")
                mesh.point[vertex].x, mesh.point[vertex].y, mesh.point[vertex].z = x, y, z
                minx, miny, minz = fminf(minx, x), fminf(miny, y), fminf(minz, z)
                maxx, maxy, maxz = fmaxf(maxx, x), fmaxf(maxy, y), fmaxf(maxz, z)
                length = sqrt(normal[0]*normal[0] + normal[1]*normal[1] + normal[2]*normal[2])
                if length < 1e-20:
                    normal[0], normal[1], normal[2], length = 0, 0, 1, 1
                for component in range(3):
                    normal[component] /= length
                projection = normal[0]*tangent[0] + normal[1]*tangent[1] + normal[2]*tangent[2]
                for component in range(3):
                    tangent[component] -= projection * normal[component]
                length = sqrt(tangent[0]*tangent[0] + tangent[1]*tangent[1] + tangent[2]*tangent[2])
                if length < 1e-20:
                    length = 1
                for component in range(3):
                    tangent[component] /= length
                    mesh.attribute[vertex * stride + 2 + component] = normal[component]
                    mesh.attribute[vertex * stride + 5 + component] = tangent[component]
                handedness = signs[vertex] * (-1.0 if determinant < 0 else 1.0)
                mesh.attribute[vertex * stride + 8] = (normal[1]*tangent[2] - normal[2]*tangent[1]) * handedness
                mesh.attribute[vertex * stride + 9] = (normal[2]*tangent[0] - normal[0]*tangent[2]) * handedness
                mesh.attribute[vertex * stride + 10] = (normal[0]*tangent[1] - normal[1]*tangent[0]) * handedness
        mesh.bounds = (minx, miny, minz, maxx, maxy, maxz)
        if reused:
            mesh.point_version = (mesh.point_version + 1) or 2
            mesh.attribute_version = (mesh.attribute_version + 1) or 2
        else:
            mesh.point_version = mesh.attribute_version = 1
        if use_flat:
            return _flat_deform_mesh(mesh, out=out)
        return mesh
    finally:
        if morph_ptr != morph_stack:
            free(morph_ptr)
        if bones_ptr != bone_stack:
            free(bones_ptr)


cdef Mesh3 _flat_deform_mesh(Mesh3 mesh, Mesh3 out=None):
    """Split shared corners and derive each face normal from the posed triangle."""
    cdef int count = mesh.triangles * 3, stride = mesh.layout.stride
    cdef Mesh3 flat
    cdef bint reused = False
    if (
        out is not None
        and out.allocated_points >= count
        and out.allocated_triangles >= mesh.triangles
        and out.layout is mesh.layout
        and out.points == count
        and out.triangles == mesh.triangles
    ):
        flat = out
        reused = True
    else:
        flat = Mesh3(mesh.layout, count, mesh.triangles)
    cdef int i, j, source
    cdef Point3 a, b, c
    cdef double ux, uy, uz, vx, vy, vz, nx, ny, nz, length
    if flat.point == NULL or flat.attribute == NULL or flat.triangle == NULL:
        raise MemoryError("Could not allocate flat glTF vertex normals.")

    with nogil:
        for i in range(0, count, 3):
            # Render indices reverse the authored winding in Ren'Py coordinates.
            a, b, c = mesh.point[mesh.triangle[i]], mesh.point[mesh.triangle[i + 2]], mesh.point[mesh.triangle[i + 1]]
            ux, uy, uz = <double> b.x - a.x, <double> b.y - a.y, <double> b.z - a.z
            vx, vy, vz = <double> c.x - a.x, <double> c.y - a.y, <double> c.z - a.z
            nx, ny, nz = uy*vz - uz*vy, uz*vx - ux*vz, ux*vy - uy*vx
            length = sqrt(nx*nx + ny*ny + nz*nz)
            if length == 0:
                nx, ny, nz, length = 0, 0, 1, 1
            for j in range(i, i + 3):
                source = mesh.triangle[j]
                if not reused:
                    flat.triangle[j] = j
                flat.point[j] = mesh.point[source]
                if reused:
                    memcpy(&flat.attribute[j * stride + 2], &mesh.attribute[source * stride + 2], 9 * sizeof(float))
                else:
                    memcpy(&flat.attribute[j * stride], &mesh.attribute[source * stride], stride * sizeof(float))
                flat.attribute[j * stride + 2] = nx / length
                flat.attribute[j * stride + 3] = ny / length
                flat.attribute[j * stride + 4] = nz / length

    flat.bounds = mesh.bounds
    if reused:
        flat.point_version = (flat.point_version + 1) or 2
        flat.attribute_version = (flat.attribute_version + 1) or 2
    else:
        flat.points, flat.triangles = count, mesh.triangles
        flat.point_version = flat.attribute_version = flat.triangle_version = 1
    return flat


@cython.boundscheck(False)
@cython.wraparound(False)
def _pack_deform_vertices(Py_ssize_t count, const double[::1] normals, const float[::1] tangents,
        const float[::1] uv0, const float[::1] uv1, const float[::1] colors, int color_width):
    """Interleave GLTF_T_LAYOUT attributes and tangent signs; bitangents use double precision, as before."""
    cdef Py_ssize_t stride = renpy.gl2.gl2mesh.GLTF_T_LAYOUT.stride, vertex, o
    cdef double nx, ny, nz, tx, ty, tz, sign
    if (stride != 17 or color_width not in (3, 4) or normals.shape[0] != count * 3 or tangents.shape[0] != count * 4
            or uv0.shape[0] != count * 2 or uv1.shape[0] != count * 2 or colors.shape[0] != count * color_width):
        raise ValueError("Deformation vertex streams must have identical counts.")
    attributes = array.array("f", bytes(count * stride * 4))
    handedness = array.array("f", bytes(count * 4))
    cdef float[::1] out = attributes
    cdef float[::1] signs = handedness
    for vertex in range(count):
        sign = tangents[vertex * 4 + 3]
        if fabs(fabs(sign) - 1.0) > 0.001:
            raise ValueError("Tangent handedness must be -1 or 1.")
        nx, ny, nz = normals[vertex * 3], normals[vertex * 3 + 1], normals[vertex * 3 + 2]
        tx, ty, tz = tangents[vertex * 4], tangents[vertex * 4 + 1], tangents[vertex * 4 + 2]
        o = vertex * stride
        out[o], out[o + 1] = uv0[vertex * 2], uv0[vertex * 2 + 1]
        out[o + 2], out[o + 3], out[o + 4] = <float> nx, <float> ny, <float> nz
        out[o + 5], out[o + 6], out[o + 7] = <float> tx, <float> ty, <float> tz
        out[o + 8] = <float> ((ny * tz - nz * ty) * sign)
        out[o + 9] = <float> ((nz * tx - nx * tz) * sign)
        out[o + 10] = <float> ((nx * ty - ny * tx) * sign)
        out[o + 11], out[o + 12] = uv1[vertex * 2], uv1[vertex * 2 + 1]
        out[o + 13] = colors[vertex * color_width]
        out[o + 14] = colors[vertex * color_width + 1]
        out[o + 15] = colors[vertex * color_width + 2]
        out[o + 16] = colors[vertex * color_width + 3] if color_width == 4 else 1.0
        signs[vertex] = <float> sign
    return attributes, handedness


@cython.boundscheck(False)
@cython.wraparound(False)
def _interleave_targets(Py_ssize_t count, const float[::1] positions, const float[::1] normals, const float[::1] tangents):
    """One morph target as per-vertex position, normal and tangent deltas."""
    cdef Py_ssize_t vertex, component
    if positions.shape[0] != count * 3 or normals.shape[0] != count * 3 or tangents.shape[0] != count * 3:
        raise ValueError("Morph streams must match the base vertex count.")
    result = array.array("f", bytes(count * 36))
    cdef float[::1] out = result
    for vertex in range(count):
        for component in range(3):
            out[vertex * 9 + component] = positions[vertex * 3 + component]
            out[vertex * 9 + 3 + component] = normals[vertex * 3 + component]
            out[vertex * 9 + 6 + component] = tangents[vertex * 3 + component]
    return result


@cython.boundscheck(False)
@cython.wraparound(False)
def _pack_skin(Py_ssize_t count, Py_ssize_t sets, const double[::1] joints, const double[::1] weights):
    """Nonzero influences per vertex, set by set, normalized by their double-precision sum."""
    cdef Py_ssize_t vertex, set_index, k, position, filled = 0, size = count * 4 * sets
    cdef double weight, total
    cdef long max_joint = -1
    if joints.shape[0] != size or weights.shape[0] != size:
        raise ValueError("Skin weights must be between zero and one and match the vertex count.")
    for position in range(size):
        if not 0.0 <= weights[position] <= 1.0:
            raise ValueError("Skin weights must be between zero and one and match the vertex count.")
        if <long> joints[position] > max_joint:
            max_joint = <long> joints[position]
    starts = array.array("I", bytes((count + 1) * 4))
    indices = array.array("I", bytes(size * 4))
    normalized = array.array("f", bytes(size * 4))
    cdef unsigned int[::1] start_view = starts
    cdef unsigned int[::1] index_view = indices
    cdef float[::1] weight_view = normalized
    for vertex in range(count):
        total = 0.0
        for set_index in range(sets):
            for k in range(4):
                total += weights[(set_index * count + vertex) * 4 + k]
        if sets and total == 0.0:
            raise ValueError("Every skinned vertex requires a nonzero joint weight.")
        for set_index in range(sets):
            for k in range(4):
                position = (set_index * count + vertex) * 4 + k
                weight = weights[position]
                if weight != 0.0:
                    index_view[filled] = <unsigned int> joints[position]
                    weight_view[filled] = <float> (weight / total)
                    filled += 1
        start_view[vertex + 1] = <unsigned int> filled
    return starts, indices[:filled], normalized[:filled], max_joint


cdef str _preprocessed_geometry_digest(file):
    # Reduce read and GIL handoffs while the prediction thread hashes a large bake.
    buffer = memoryview(bytearray(2 * 1024 * 1024))
    digest = hashlib.sha256()
    while count := file.readinto(buffer):
        digest.update(buffer[:count])
    return digest.hexdigest()


class _ImportFileView:
    """Keep an independent cursor on the primary file held open by the loader."""

    def __init__(self, file):
        self.file = file
        self.position = 0

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        if whence == 1:
            offset += self.position
            whence = 0
        self.position = self.file.seek(offset, whence)
        return self.position

    def readinto(self, buffer):
        self.file.seek(self.position)
        count = self.file.readinto(buffer)
        self.position += count
        return count


cdef class Loader:

    cdef public str dirname
    "The directory that the asset was loaded from."

    cdef const aiScene *scene
    "The scene that has been loaded."

    cdef public object model_data
    "The ModelData object that is being filled in."

    cdef public dict mesh_info
    "A dictionary mapping mesh indices to MeshInfo objects."

    cdef public bint tangents
    "True if tangents should be included in the mesh."

    cdef bint material_alpha
    cdef bint material
    cdef dict document

    # One buffer reader per import, so extension images in a shared buffer read it once.
    cdef object accessors

    cdef public set uniforms
    "A list of the uniforms being set by materials."

    cdef public dict textures
    "A map from material and texture type to the texture displayable."

    cdef public object filename
    "The name of the file being loaded."

    cdef public object import_data
    cdef public object import_file
    cdef public object raw_data

    cdef public list material_map
    "Document material indices by Assimp material index; Assimp's default maps past the authored materials."


    def load(
        self,
        model_data: ModelData,
        filename: str,
        tangents: bool,
        zoom: float,
        material_alpha: bool = False,
        material: bool = False,
        scene: bool = False) -> None:

        if not renpy.loader.loadable(filename):
            raise FileNotFoundError(f"GLTFModel not loadable: {filename}")

        self.filename = filename

        self.tangents = tangents
        self.material_alpha = material_alpha
        self.material = material
        # A digest verified for a plain model does not establish material or scene parity.
        verified = False
        raw = None
        if material and filename.lower().endswith(".glb"):
            with renpy.loader.load(filename) as source:
                raw = source.read()
            if not tangents:
                cfg = renpy.config.gltf_preprocessed_geometry
                if isinstance(cfg, dict):
                    expected = cfg.get((filename, "scene" if scene else "material"))
                    if isinstance(expected, str):
                        verified = hashlib.sha256(raw).hexdigest() == expected
        self.raw_data = raw
        try:
            self.document = _material_document(filename, raw) if material else { }
            if scene:
                model_data.asset = renpy.gl2.gltfscene.Asset(self.document, filename, raw)
                model_data.scene_memory_size = model_data.asset.memory_size()
                model_data.memory_size += model_data.scene_memory_size
                if renpy.config.developer:
                    for warning in model_data.asset.warnings:
                        renpy.display.log.write("GLTFModel %r: %s", filename, warning)
            model_data.lights = renpy.gl2.gltf.import_lights(self.document, zoom) if material else ()
            self.uniforms = set()

            self.textures = { }
            if material and (model_data.lights or scene) and not self.document.get("meshes"):
                model_data.filename = filename
                model_data.mesh_info = [ ]
                self.document = { }
                self.raw_data = None
                return
        except Exception:
            self.raw_data = None
            raise

        self.dirname = filename.rpartition("/")[0]

        # Load the scene.
        filename_bytes = filename.encode()
        cdef const char *filename_c = filename_bytes
        cdef unsigned int flags = aiProcessPreset_TargetRealtime_Quality | aiProcess_FlipUVs | aiProcess_FlipWindingOrder
        if not tangents:
            flags &= ~aiProcess_CalcTangentSpace
        if material:
            # Preserve authored material indices and valid constant UV/color attributes.
            flags &= ~(aiProcess_RemoveRedundantMaterials | aiProcess_FindInvalidData)
            flags |= aiProcess_ValidateDataStructure
        geometry = scene and model_data.asset.geometries
        if geometry:
            # Source primitive identities must survive; FindDegenerates splits off triangles collapsed at rest.
            flags &= ~(aiProcess_SplitLargeMeshes | aiProcess_FindDegenerates)

        # Assimp numbers only referenced materials, in first-use order; distinct names map them back.
        materials = self.document.get("materials", [ ])
        names = [m.get("name") for m in materials]
        self.import_data = raw
        # aiString holds 1023 bytes, so longer names come back truncated.
        if geometry or not (all(type(n) is str and n and len(n.encode()) < 1024 for n in names) and len(set(names)) == len(names)):
            document = renpy.gl2.gltfscene.material_import_document(self.document) if geometry else dict(self.document)
            if materials:
                names = [str(i) for i in range(len(materials))]
                document["materials"] = [dict(m, name=n) for m, n in zip(materials, names)]
            self.import_data = renpy.gl2.gltfscene.import_bytes(document, filename, raw)

        try:
            if verified and not geometry:
                # Material imports can still need vertex welding and index reordering.
                flags &= ~aiProcess_ValidateDataStructure
            elif not (scene or material or tangents) and filename.lower().endswith(".glb"):
                cfg = renpy.config.gltf_preprocessed_geometry
                if cfg is True:
                    expected = True
                elif isinstance(cfg, dict):
                    expected = cfg.get(filename)
                elif isinstance(cfg, (set, frozenset, list, tuple)):
                    expected = True if filename in cfg else None
                else:
                    expected = None
                if expected is True:
                    flags &= ~(aiProcess_JoinIdenticalVertices | aiProcess_FindDegenerates | aiProcess_ImproveCacheLocality)
                elif expected is not None:
                    # Keep the same file open across verification and import, including files in archives.
                    self.import_file = renpy.loader.load(filename)
                    if _preprocessed_geometry_digest(self.import_file) == expected:
                        flags &= ~(aiProcess_JoinIdenticalVertices | aiProcess_FindDegenerates | aiProcess_ImproveCacheLocality)

            # File callbacks reacquire the GIL; native import and postprocessing need not hold it.
            with nogil:
                self.scene = assimpio_import(filename_c, flags)
        finally:
            self.import_data = None
            if self.import_file is not None:
                file = self.import_file
                self.import_file = None
                file.close()

        if not self.scene:
            self.document = { }
            self.raw_data = None
            # shortcut: Assimp's aiGetErrorString() is process-global; switch to C++ Assimp::Importer to isolate errors per thread.
            if error := assimp_get_error():
                raise Exception("Error loading %s: %s" % (filename, error))
            else:
                raise Exception("Error loading %s: Unknown error" % filename)

        try:

            self.model_data = model_data
            self.mesh_info = { }
            self.material_map = self.document_materials(names) if self.material else list(range(self.scene.mNumMaterials))

            self.load_textures()

            # The base matrix uses scale and rotate to move the model into the Ren'Py coordinate system,
            # and then scales it.
            m = Matrix.scale(-1, -1, -1) * Matrix.rotate(0, 180, 0) *  Matrix.scale(zoom, zoom, zoom)

            if scene:
                roots = model_data.asset.roots
                if len(roots) == 1:
                    self.load_node(self.scene.mRootNode, m, roots[0])
                elif roots:
                    if self.scene.mRootNode.mNumChildren != len(roots):
                        raise ValueError("Assimp changed the source glTF root hierarchy.")
                    for i, root in enumerate(roots):
                        self.load_node(self.scene.mRootNode.mChildren[i], m, root)
            else:
                self.load_node(self.scene.mRootNode, m)

            self.model_data.filename = filename
            self.model_data.mesh_info = list(self.mesh_info.values())

            return self.model_data

        finally:
            self.mesh_info = { }
            self.model_data = None
            self.uniforms = set()
            self.document = { }
            self.accessors = None
            self.raw_data = None

            aiReleaseImport(self.scene)
            self.scene = NULL


    def load_textures(self) -> None:
        """
        Loads the textures from the scene.
        """

        cdef aiTexture *texture
        cdef char *texbytes

        for i in range(self.scene.mNumTextures):
            texture = self.scene.mTextures[i]

            key = f"*{i}"
            format = texture.achFormatHint.decode()

            if texture.mHeight == 0:
                texbytes = <char *>texture.pcData
                data = texbytes[:texture.mWidth]
                self.model_data.memory_size += len(data)

                filename = key + "." + format

                self.model_data.embedded_textures[key] = unoptimized_texture(
                    Data(data, filename), premultiply=not self.material_alpha)

            else:
                raise Exception(f"{format} textures are not (yet) supported.")

    def get_texture(self, material_index: int, texture_type: int, texture_index: int = 0) -> Displayable | None:
        """
        Given a material index and a texture type, returns the path to the texture. This
        may also be *0 (etc) for embedded textures.
        """

        key = (material_index, texture_type, texture_index)

        if key in self.textures:
            return self.textures[key]

        cdef aiString path_string
        cdef aiMaterial *material = self.scene.mMaterials[material_index]

        if aiGetMaterialTextureCount(material, <aiTextureType>texture_type) == 0:
            rv = None
        else:
            status = aiGetMaterialTexture(
                material,
                <aiTextureType>texture_type,
                texture_index,
                &path_string,
                NULL,
                NULL,
                NULL,
                NULL,
                NULL,
                NULL)
            if status:
                self.textures[key] = None
                return None
            path = path_string.data[:path_string.length].decode()

            if path.startswith("*"):
                d = self.model_data.embedded_textures[path]

            else:
                d = renpy.easy.displayable(_local_file(self.dirname + "/" + path))

            rv = unoptimized_texture(d, premultiply=not self.material_alpha)

        self.textures[key] = rv

        return rv

    def document_texture(self, texture_index):
        """Read extension images directly, independent of the installed Assimp version's extension coverage."""
        from urllib.parse import unquote, urlsplit
        import posixpath
        images = self.document.get("images", [])
        texture = self.document["textures"][texture_index]
        image_index = renpy.gl2.gltfscene.index(texture.get("source"), images, "image")
        key = ("image", image_index)
        if key in self.textures:
            return self.textures[key]
        image = images[image_index]
        uri = image.get("uri")
        if uri is not None and not isinstance(uri, str):
            raise ValueError("Material image URI must be a string.")
        data = None
        if uri is not None and not uri.startswith("data:"):
            parts = urlsplit(uri)
            path = unquote(parts.path)
            if parts.scheme or parts.netloc or parts.query or parts.fragment or path.startswith("/") or ":" in path or "\\" in path:
                raise ValueError("Material images require relative local resource URIs.")
            rv = unoptimized_texture(renpy.display.im.Image(posixpath.normpath(posixpath.join(self.dirname, path))),
                premultiply=False)
        else:
            if uri is not None:
                head, separator, encoded = uri.partition(",")
                if not separator or not head.endswith(";base64"):
                    raise ValueError("Material image data URIs must use base64 encoding.")
                data = base64.b64decode(encoded, validate=True)
            else:
                views = self.document.get("bufferViews", [])
                view = views[renpy.gl2.gltfscene.index(image.get("bufferView"), views, "image bufferView")]
                if self.accessors is None:
                    self.accessors = renpy.gl2.gltfscene.Accessors(self.document, self.filename, self.raw_data)
                buffer = self.accessors.buffer(view.get("buffer"))
                start, length = view.get("byteOffset", 0), view.get("byteLength")
                if type(start) is not int or type(length) is not int or start < 0 or length <= 0 or start + length > len(buffer):
                    raise ValueError("Material image exceeds its buffer view.")
                data = bytes(buffer[start:start+length])
            suffix = ".png" if data.startswith(b"\x89PNG\r\n\x1a\n") else ".jpg" if data.startswith(b"\xff\xd8\xff") else None
            if suffix is None:
                raise ValueError("Embedded material images require PNG or JPEG data.")
            rv = None
            for existing in self.model_data.embedded_textures.values():
                source = existing
                while isinstance(source, renpy.display.im.UnoptimizedTexture):
                    source = source.image
                if isinstance(source, Data) and source.data == data:
                    rv = existing
                    break
            if rv is None:
                rv = unoptimized_texture(Data(data, "gltf-image" + suffix), premultiply=False)
                self.model_data.embedded_textures[f"image:{image_index}"] = rv
                self.model_data.memory_size += len(data)
        self.textures[key] = rv
        return rv

    def get_texture_uniforms(
        self, material_index: int, material_uniforms: dict, properties: dict
    ) -> dict[str, Displayable]:
        """
        Given a material index, returns a dictionary of texture uniforms that
        should be set for the material.
        """

        uniforms = { }

        if self.material:
            source = self.get_material(material_index)
            pbr = source.get("pbrMetallicRoughness", { })
            for uniform, (name, texture_type, srgb, texture_index) in MATERIAL_TEXTURES.items():
                location = pbr if name in ("baseColorTexture", "metallicRoughnessTexture") else source
                if name in MATERIAL_TEXTURE_EXTENSIONS:
                    location = source.get("extensions", { }).get(MATERIAL_TEXTURE_EXTENSIONS[name], { })
                info = location.get(name)
                binding = "u_material_" + uniform[6:]
                material_uniforms[binding + "_present"] = float(info is not None)
                coord = 0
                transform = { }
                sampler = { }
                if info is not None:
                    textures = self.document.get("textures", [ ])
                    index = info["index"]
                    if type(index) is not int or not 0 <= index < len(textures):
                        raise ValueError(f"Invalid {name} texture index: {index!r}")
                    texture = textures[index]
                    if "sampler" in texture:
                        samplers = self.document.get("samplers", [ ])
                        index = texture["sampler"]
                        if type(index) is not int or not 0 <= index < len(samplers):
                            raise ValueError(f"Invalid {name} sampler index: {index!r}")
                        sampler = samplers[index]
                    transform = info.get("extensions", { }).get("KHR_texture_transform", { })
                    coord = transform.get("texCoord", info.get("texCoord", 0))
                    if type(coord) is not int or coord not in (0, 1):
                        raise ValueError(f"{name} requires unsupported UV set {coord!r}; supported sets are 0 and 1.")

                offset = _material_vector(transform.get("offset", (0, 0)), 2, name + " offset")
                scale = _material_vector(transform.get("scale", (1, 1)), 2, name + " scale")
                angle = transform.get("rotation", 0)
                if type(angle) not in (int, float) or not math.isfinite(angle):
                    raise ValueError(f"{name} rotation must be finite.")
                c, s = math.cos(angle), math.sin(angle)
                material_uniforms[binding + "_texcoord"] = float(coord)
                material_uniforms[binding + "_uv0"] = (c * scale[0], -s * scale[1], offset[0])
                material_uniforms[binding + "_uv1"] = (s * scale[0], c * scale[1], offset[1])

                wrap = (sampler.get("wrapS", 10497), sampler.get("wrapT", 10497))
                mag, min_filter = sampler.get("magFilter", 9729), sampler.get("minFilter", 9987)
                if any(v not in (10497, 33071, 33648) for v in wrap):
                    raise ValueError(f"Invalid {name} wrap modes: {wrap!r}")
                if mag not in (9728, 9729) or min_filter not in (9728, 9729, 9984, 9985, 9986, 9987):
                    raise ValueError(f"Invalid {name} texture filters: {(mag, min_filter)!r}")
                suffix = uniform[2:]
                properties["texture_wrap_" + suffix] = wrap
                properties["texture_scaling_" + suffix] = (mag, min_filter)

                d = ((self.document_texture(info["index"]) if texture_type < 0
                    else self.get_texture(material_index, texture_type, texture_index)) if info is not None else None)
                if info is not None and d is None:
                    raise ValueError(f"Assimp could not load {name} in {self.filename!r}.")
                if d is None:
                    d = renpy.display.im.Null("#8080ff" if name in ("normalTexture", "clearcoatNormalTexture") else "#fff")
                # GL2 sampler state belongs to the texture, so distinct samplers need distinct cached textures.
                uniforms[uniform] = renpy.display.im.UnoptimizedTexture(
                    d, premultiply=False, srgb=srgb, mipmap=min_filter >= 9984,
                    texture_sampler=wrap + (mag, min_filter))
            return uniforms

        for uniform, texture_type in TEXTURE_TYPES.items():

            d = self.get_texture(material_index, texture_type)
            if d is not None:
                uniforms[uniform] = d

        return uniforms

    def document_materials(self, names):
        """Map each Assimp material to its document index by name; Assimp leaves its default material unnamed."""
        cdef aiString name
        index = {n: i for i, n in enumerate(names)}
        rv = [ ]
        for i in range(self.scene.mNumMaterials):
            if aiGetMaterialString(self.scene.mMaterials[i], "?mat.name", 0, 0, &name):
                rv.append(len(names))
                continue
            n = name.data[:name.length].decode()
            if n not in index:
                raise ValueError(f"Assimp renamed glTF material {n!r} in {self.filename!r}.")
            rv.append(index[n])
        return rv

    def get_material(self, material_index: int):
        """Takes an Assimp material index; Assimp's default material has no document entry."""
        materials = self.document.get("materials", [ ])
        i = self.material_map[material_index]
        return materials[i] if i < len(materials) else { }

    def get_material_uniforms(self, material_index: int):

        cdef float[4] values
        cdef int ivalue
        cdef unsigned int pmax
        cdef aiString alpha_mode

        cdef aiMaterial *material = self.scene.mMaterials[material_index]

        uniforms = { }

        if self.material_alpha:
            uniforms.update(u_material_gltf_alphamode=0.0, u_material_gltf_alphacutoff=0.5)
            if not aiGetMaterialString(material, "$mat.gltf.alphaMode", 0, 0, &alpha_mode):
                mode = alpha_mode.data[:alpha_mode.length].decode()
                uniforms["u_material_gltf_alphamode"] = { "OPAQUE": 0.0, "MASK": 1.0, "BLEND": 2.0 }.get(mode, 0.0)

        for i in range(material.mNumProperties):
            pmax = 4

            prop = material.mProperties[i]

            key = prop.mKey.data[:prop.mKey.length].decode()

            prefix, _, suffix = key.partition(".")
            suffix = suffix.lower().replace(".", "_")

            if prop.mType != aiPTI_Float and prop.mType != aiPTI_Double and prop.mType != aiPTI_Integer and prop.mType != aiPTI_Buffer:
                continue

            if prefix == "$mat":
                name = f"u_material_{suffix}"
            elif prefix == "$clr":
                name = f"u_color_{suffix}"
            else:
                continue

            pmax = 4
            if aiGetMaterialFloatArray(material, prop.mKey.data, 0, 0, &values[0], &pmax):
                continue

            if pmax == 1:
                value = values[0]
            elif pmax == 2:
                value = (values[0], values[1])
            elif pmax == 3:
                value = (values[0], values[1], values[2])
            elif pmax == 4:
                value = (values[0], values[1], values[2], values[3])
            else:
                continue

            uniforms[name] = value

        if self.material:
            source = self.get_material(material_index)
            pbr = source.get("pbrMetallicRoughness", { })
            uniforms["u_color_base"] = _material_vector(pbr.get("baseColorFactor", (1, 1, 1, 1)), 4, "baseColorFactor")
            uniforms["u_material_metallicfactor"] = pbr.get("metallicFactor", 1.0)
            uniforms["u_material_roughnessfactor"] = pbr.get("roughnessFactor", 1.0)
            uniforms["u_material_emissivefactor"] = _material_vector(
                source.get("emissiveFactor", (0, 0, 0)), 3, "emissiveFactor")
            emission = source.get("extensions", { }).get("KHR_materials_emissive_strength", { })
            if not isinstance(emission, dict):
                raise ValueError("KHR_materials_emissive_strength must be an object.")
            uniforms["u_material_emissive_strength"] = _material_vector(
                (emission.get("emissiveStrength", 1.0),), 1, "emissiveStrength")[0]
            if uniforms["u_material_emissive_strength"] < 0:
                raise ValueError("emissiveStrength must be nonnegative.")
            if ("KHR_materials_emissive_strength" in source.get("extensions", { })
                    and "KHR_materials_unlit" in source.get("extensions", { })):
                raise ValueError("KHR_materials_emissive_strength cannot be combined with KHR_materials_unlit.")
            uniforms["u_material_normal_scale"] = source.get("normalTexture", { }).get("scale", 1.0)
            uniforms["u_material_occlusion_strength"] = source.get("occlusionTexture", { }).get("strength", 1.0)
            uniforms["u_material_unlit"] = float("KHR_materials_unlit" in source.get("extensions", { }))
            uniforms["u_material_twosided"] = float(source.get("doubleSided", False))
            uniforms["u_material_receive_shadows"] = 1.0
            extensions = source.get("extensions", { })
            for extension in ("KHR_materials_transmission", "KHR_materials_volume", "KHR_materials_ior",
                    "KHR_materials_specular", "KHR_materials_clearcoat", "KHR_materials_sheen"):
                if extension in extensions and not isinstance(extensions[extension], dict):
                    raise ValueError(f"{extension} must be an object.")
                if extension in extensions and "KHR_materials_unlit" in extensions:
                    raise ValueError(f"{extension} cannot be combined with KHR_materials_unlit.")
            transmission = extensions.get("KHR_materials_transmission", { })
            volume = extensions.get("KHR_materials_volume", { })
            uniforms["u_material_transmission_factor"] = renpy.gl2.gltf.number(
                transmission.get("transmissionFactor", 0), "transmissionFactor", 0, 1)
            uniforms["u_material_ior"] = renpy.gl2.gltf.number(
                extensions.get("KHR_materials_ior", { }).get("ior", 1.5), "ior", 0)
            if 0.0 < uniforms["u_material_ior"] < 1.0:
                raise ValueError("ior must be zero or at least one.")
            uniforms["u_material_thickness_factor"] = renpy.gl2.gltf.number(
                volume.get("thicknessFactor", 0), "thicknessFactor", 0)
            attenuation = 0.0
            if "attenuationDistance" in volume:
                attenuation = renpy.gl2.gltf.number(volume["attenuationDistance"], "attenuationDistance", 0)
                if not attenuation:
                    raise ValueError("attenuationDistance must be positive.")
            uniforms["u_material_attenuation_distance"] = attenuation
            absorption = renpy.gl2.gltf.vector(volume.get("attenuationColor", (1, 1, 1)), "attenuationColor")
            if min(absorption) < 0 or max(absorption) > 1:
                raise ValueError("attenuationColor must be between zero and one.")
            uniforms["u_material_attenuation_color"] = absorption
            specular = extensions.get("KHR_materials_specular", {})
            coat = extensions.get("KHR_materials_clearcoat", {})
            sheen = extensions.get("KHR_materials_sheen", {})
            for name, value in (
                ("specular_factor", specular.get("specularFactor", 1.0)),
                ("clearcoat_factor", coat.get("clearcoatFactor", 0.0)),
                ("clearcoat_roughness_factor", coat.get("clearcoatRoughnessFactor", 0.0)),
                ("sheen_roughness_factor", sheen.get("sheenRoughnessFactor", 0.0)),
            ):
                uniforms["u_material_" + name] = renpy.gl2.gltf.number(value, name, 0, 1)
            for name, value, maximum in (
                ("specular_color_factor", specular.get("specularColorFactor", (1, 1, 1)), None),
                ("sheen_color_factor", sheen.get("sheenColorFactor", (0, 0, 0)), 1),
            ):
                color = renpy.gl2.gltf.vector(value, name)
                if min(color) < 0 or (maximum is not None and max(color) > maximum):
                    raise ValueError(f"{name} is outside its supported range.")
                uniforms["u_material_" + name] = color
            uniforms["u_material_clearcoat_normal_scale"] = renpy.gl2.gltf.number(
                coat.get("clearcoatNormalTexture", {}).get("scale", 1), "clearcoat normal scale")
            for name in ("u_material_metallicfactor", "u_material_roughnessfactor",
                         "u_material_normal_scale", "u_material_occlusion_strength"):
                uniforms[name] = _material_vector((uniforms[name],), 1, name)[0]
        return uniforms

    def get_twosided(self, material_index: int) -> bool:
        """
        Returns True if the material with the given index is two-sided.
        """

        cdef aiMaterial *material = self.scene.mMaterials[material_index]
        cdef int ivalue

        if aiGetMaterialIntegerArray(material, "$mat.twosided", 0, 0, &ivalue, NULL):
            return False

        return ivalue != 0


    cdef load_node(self, aiNode *node, matrix: Matrix, int source_index=-1):
        cdef unsigned int i

        node_matrix = Matrix((
            node.mTransformation.a1, node.mTransformation.a2, node.mTransformation.a3, node.mTransformation.a4,
            node.mTransformation.b1, node.mTransformation.b2, node.mTransformation.b3, node.mTransformation.b4,
            node.mTransformation.c1, node.mTransformation.c2, node.mTransformation.c3, node.mTransformation.c4,
            node.mTransformation.d1, node.mTransformation.d2, node.mTransformation.d3, node.mTransformation.d4,
            ))

        matrix = matrix * node_matrix

        source_mesh = self.model_data.asset.nodes[source_index].get("mesh") if source_index >= 0 else None
        direct = source_mesh is not None and any(key[0] == source_mesh for key in self.model_data.asset.geometries)
        if direct and node.mNumMeshes != len(self.model_data.asset.meshes[source_mesh]["primitives"]):
            raise ValueError("Assimp changed a deforming glTF primitive's source identity.")
        for i in range(node.mNumMeshes):
            key = source_mesh, i
            mesh_info = (self.load_source_mesh(key, self.scene.mMeshes[node.mMeshes[i]].mMaterialIndex)
                if direct and key in self.model_data.asset.geometries else self.load_mesh(node.mMeshes[i]))

            if mesh_info is None:
                continue

            self.model_data.blit_info.append(BlitInfo(
                matrix,
                matrix.inverse(),
                mesh_info, source_index))

        if source_index >= 0:
            children = self.model_data.asset.nodes[source_index].get("children", [])
            if node.mNumChildren != len(children):
                raise ValueError("Assimp changed the source glTF node hierarchy.")
        for i in range(node.mNumChildren):
            self.load_node(node.mChildren[i], matrix, children[i] if source_index >= 0 else -1)


    def load_source_mesh(self, key, material_index):
        """Keep morph/joint identities independent of native vertex deduplication and bone limits."""
        cache_key = ("source", key)
        if cache_key in self.mesh_info:
            return self.mesh_info[cache_key]
        source = self.model_data.asset.geometries[key]
        mesh = _deform_geometry(source, (0,) * source.target_count, ())
        info = MeshInfo(self, mesh, material_index, self.textures)
        info.deformation = source
        for uniform in info.texture_uniforms:
            binding = "u_material_" + uniform[6:]
            if info.uniforms[binding + "_present"] and int(info.uniforms[binding + "_texcoord"]) not in source.uv_sets:
                raise ValueError(f"{self.filename!r}: {uniform} requires a missing UV set.")
        self.model_data.memory_size += mesh.points * (3 + mesh.layout.stride) * sizeof(float) + len(source.triangles) * 4
        self.mesh_info[cache_key] = info
        return info


    def load_mesh(self, mesh_index: int) -> MeshInfo:
        """
        Loads the mesh with index `mesh_index` from the scene.
        """

        cached = self.mesh_info.get(mesh_index, None)
        if cached is not None:
            return cached

        if mesh_index < 0 or mesh_index >= self.scene.mNumMeshes:
            raise Exception("Invalid mesh index %d." % mesh_index)

        cdef aiMesh *mesh = self.scene.mMeshes[mesh_index]

        def log(msg: str):
            if renpy.config.developer:
                renpy.display.log.write("%s", msg)

        if mesh.mPrimitiveTypes == aiPrimitiveType_LINE:
            log(f"Warning: {self.filename!r}, mesh {mesh_index} is a line mesh, which is not supported. Skipping.")
            return

        if mesh.mPrimitiveTypes == aiPrimitiveType_POINT:
            log(f"Warning: {self.filename!r}, mesh {mesh_index} is a point mesh, which is not supported. Skipping.")
            return

        if mesh.mPrimitiveTypes != aiPrimitiveType_TRIANGLE:
            log(f"Warning: {self.filename!r}, mesh {mesh_index} is not a triangle mesh (type={mesh.mPrimitiveTypes}). Skipping.")
            return

        if self.tangents:
            layout = renpy.gl2.gl2mesh.GLTF_T_LAYOUT if self.material else renpy.gl2.gl2mesh.MODEL_NT_LAYOUT
        else:
            layout = renpy.gl2.gl2mesh.GLTF_LAYOUT if self.material else renpy.gl2.gl2mesh.MODEL_N_LAYOUT
        cdef int stride = layout.stride

        cdef Mesh3 m = Mesh3(layout, mesh.mNumVertices, mesh.mNumFaces)
        m.points = mesh.mNumVertices
        m.triangles = mesh.mNumFaces

        cdef Point3 *point = m.point
        cdef float *attribute = m.attribute

        cdef unsigned int i
        cdef int component
        cdef unsigned int *triangle = m.triangle
        cdef bint tangents = self.tangents
        cdef int extra = 11 if tangents else 5
        cdef float minx = float("inf"), miny = minx, minz = minx
        cdef float maxx = -minx, maxy = maxx, maxz = maxx

        # The copies are plain C, so the main thread can draw while a preload thread imports.
        with nogil:
            # Missing UVs, normals, or tangents read as zero rather than uninitialized heap memory.
            memset(attribute, 0, mesh.mNumVertices * stride * sizeof(float))
            for i in range(mesh.mNumVertices):
                point[i].x = mesh.mVertices[i].x
                point[i].y = mesh.mVertices[i].y
                point[i].z = mesh.mVertices[i].z
                minx = fminf(minx, point[i].x)
                miny = fminf(miny, point[i].y)
                minz = fminf(minz, point[i].z)
                maxx = fmaxf(maxx, point[i].x)
                maxy = fmaxf(maxy, point[i].y)
                maxz = fmaxf(maxz, point[i].z)

                # a_tex_coord
                if mesh.mTextureCoords[0]:
                    attribute[0] = mesh.mTextureCoords[0][i].x
                    attribute[1] = mesh.mTextureCoords[0][i].y

                # a_normal
                if mesh.mNormals:
                    attribute[2] = mesh.mNormals[i].x
                    attribute[3] = mesh.mNormals[i].y
                    attribute[4] = mesh.mNormals[i].z

                if tangents:
                    # a_tangent
                    if mesh.mTangents:
                        attribute[5] = mesh.mTangents[i].x
                        attribute[6] = mesh.mTangents[i].y
                        attribute[7] = mesh.mTangents[i].z

                    # a_bitangent
                    if mesh.mBitangents:
                        attribute[8] = mesh.mBitangents[i].x
                        attribute[9] = mesh.mBitangents[i].y
                        attribute[10] = mesh.mBitangents[i].z

                if self.material:
                    if mesh.mTextureCoords[1]:
                        attribute[extra] = mesh.mTextureCoords[1][i].x
                        attribute[extra + 1] = mesh.mTextureCoords[1][i].y
                    attribute[extra + 2] = attribute[extra + 3] = attribute[extra + 4] = attribute[extra + 5] = 1.0
                    if mesh.mColors[0]:
                        attribute[extra + 2] = mesh.mColors[0][i].r
                        attribute[extra + 3] = mesh.mColors[0][i].g
                        attribute[extra + 4] = mesh.mColors[0][i].b
                        attribute[extra + 5] = mesh.mColors[0][i].a
                    if not (isfinite(point[i].x) and isfinite(point[i].y) and isfinite(point[i].z)):
                        raise ValueError("glTF positions must contain finite numbers.")
                    for component in range(stride):
                        if not isfinite(attribute[component]):
                            raise ValueError("glTF vertex attributes must contain finite numbers.")

                attribute += stride

            for i in range(mesh.mNumFaces):
                triangle[0] = mesh.mFaces[i].mIndices[0]
                triangle[1] = mesh.mFaces[i].mIndices[1]
                triangle[2] = mesh.mFaces[i].mIndices[2]

                triangle += 3

        m.point_version = 1
        m.bounds = (minx, miny, minz, maxx, maxy, maxz)
        m.attribute_version = 1
        m.triangle_version = 1

        self.model_data.memory_size += (
            mesh.mNumVertices * (sizeof(Point3) + stride * sizeof(float))
            + mesh.mNumFaces * 3 * sizeof(unsigned int))

        info = MeshInfo(
            self,
            m,
            mesh.mMaterialIndex,
            self.textures)

        if self.material:
            for uniform in info.texture_uniforms:
                binding = "u_material_" + uniform[6:]
                if info.uniforms[binding + "_present"]:
                    coord = int(info.uniforms[binding + "_texcoord"])
                    if not mesh.mTextureCoords[coord]:
                        raise ValueError(f"{self.filename!r}: {uniform} requires missing UV set {coord}.")

        self.mesh_info[mesh_index] = info
        return info

loader = None
"Optional loader override for tests; normal imports use a per-thread Loader."

loader_lock = threading.Lock()
"Legacy lock retained for external cache helpers (such as WeatherBake); parallel imports no longer contend on it."

_thread_loader = threading.local()
"Per-thread Loader instances so distinct glTF files import in parallel."

loading = {}
"In-flight cache keys mapped to threading.Event instances under cache_lock."

cache_generation = 0
"Incremented by free_memory() so in-flight imports do not repopulate a cleared cache."

class GLTFModel(Displayable):
    """
    :doc: assimp

    A displayable that loads a 3D Model in the GLTF format. This format is supported by many 3D tools. Ren'Py
    uses the `Open Asset Importer (assimp) library <https://github.com/assimp/assimp>`_ to load GLTF models.

    For the purposes of Ren'Py's 2D layout system, a GLTFModel has zero width and height. By default, the model
    is loaded at the size found in the file that contains it. If required, the `zoom` may be used to scale it.

    When multiple models are in use, the ``gl_depth True`` property should be supplied to the camera, so that
    depth testing is enabled. By default every mesh is submitted for drawing.

    `filename`
        The filename of the model to display.

    `shader`
        Either a string or tuple of strings, giving the name of the shader to use.
        With `material` True, omitting this selects ``renpy.gltf.unlit``.

    `tangents`
        If True, tangents are generated when needed and included in the mesh. Otherwise, tangent generation is skipped.
        The built-in PBR shader always enables this.

    `zoom`
        A zoom factor that will be applied to the model. Many models naturally use the range -1 to 1, and so this
        may need to be quite large to make the model visible.

    `report`
        If true, a report of the model will be printed to the log. This includes the uniforms that are used by
        the model.

    `frustum_cull`
        If True, skips meshes whose imported bounds are outside the camera's view.
        Leave False for shaders that move vertices beyond those bounds.

    `material_alpha`
        If True, loads material textures without alpha premultiplication and sorts
        blended meshes back to front within the enclosing ``gl_depth`` scene.
        The shader must handle the material alpha modes and produce premultiplied
        output, as in the example below. False preserves the existing texture and
        drawing behavior.

    `material`
        If True, uses the standard glTF material contract, including two UV sets,
        vertex colors, per-texture transforms and samplers, linear data textures,
        and sRGB color textures. This implies `material_alpha` True. If no shader
        is supplied, selects the built-in unlit material. Explicit model uniforms
        and texture overrides take precedence over imported material values.
        Selecting ``renpy.gltf.unlit`` or ``renpy.gltf.pbr`` also enables this option.
        The PBR shader requires an enclosing :class:`GLTFScene`.

    `light_overrides`
        Optional dictionary keyed by the names of imported glTF lights. Each
        value is a dictionary overriding ``color``, ``intensity``, ``range``,
        ``inner_cone_angle``, ``outer_cone_angle``, or ``cast_shadows``.
        Requires the standard material import path. Unknown names raise an
        error; overrides do not mutate the shared import.

    `cast_shadows`, `receive_shadows`
        Whether this model casts and receives shadows in a :class:`GLTFScene`.
        Both default to True. Blended and optically transmitting texels do
        not cast shadows.

    `scene`
        If True, retains named nodes, material identities, skinning, morph targets, and animation
        from the active glTF scene. Implies `material` True. The default False
        preserves the original static import. Use ``model.scene_info()`` to
        inspect source indices, names, hierarchy, clips, durations, and warnings.

    `node_overrides`
        Dictionary keyed by a unique node name or numeric source index. Values
        override local ``translation``, XYZW quaternion ``rotation``, ``scale``,
        a column-major 16-number ``matrix``, morph ``weights``, or boolean ``visible``. Local values
        use glTF coordinates and units before model zoom. Hidden nodes hide
        their descendants, including lights. Overrides take precedence over
        animation. Matrix and TRS cannot be combined on a node.

    `material_overrides`
        Dictionary keyed by a unique material name or numeric source index.
        Values supply ``u_`` uniforms and ``u_tex_`` texture overrides using
        the standard material contract. They override whole-model settings.
        Both override dictionaries automatically enable `scene` and are
        copied during construction. Recreate the displayable to change them.

    `animation`
        Optional clip name or numeric index. Automatically enables `scene`.
        Plays node translation, rotation, scale, and morph weights from shown-time,
        using STEP, LINEAR, or CUBICSPLINE interpolation. Joint nodes drive
        linear-blend skinning. Animation-pointer extensions are unsupported.

    `animation_time`
        Optional fixed clip time in seconds, for seeking or paused poses.
        None (the default) plays automatically. Fixed time bypasses speed and
        offset. Clips clamp at their first/last key unless looping is enabled.

    `animation_loop`, `animation_speed`, `animation_offset`
        Looping defaults to False. Speed defaults to 1 and may be negative;
        offset defaults to 0 seconds. Automatic clip time is elapsed shown-time
        times speed plus offset. A running saved instance resumes from its
        saved elapsed time; Ren'Py can re-execute a show statement on load.

    `animation_blend`
        Optional ``(secondary clip name/index, weight)`` pair. Weight ranges
        from zero to one. Missing channels blend with their bind-pose values.
        Rotations use shortest-path spherical interpolation. Enables `scene`.

    `animation_blend_time`
        Optional fixed secondary clip time. None shares the primary clip time.

    `animation_blend_duration`
        Nonnegative crossfade duration in elapsed shown seconds. Zero applies
        the requested weight immediately; positive values ramp from zero to
        that weight, independently of clip speed and pinned animation times.

    `progressive_textures`
        If True, renders opaque geometry immediately with a clay grey base
        while textures decode and upload cooperatively in the background,
        lightest meshes first. Alpha-masked and transparent meshes stay hidden
        until their textures are GPU-resident, then dissolve in. Already-cached
        textures display immediately without playing the clay reveal.

    `texture_reveal_duration`
        Nonnegative duration in seconds for each mesh's clay-to-textured
        dissolve once its textures finish uploading (default 0.35). Zero swaps
        in immediately.
    """

    filename: str
    "The filename of the model to display."

    frustum_cull = False
    material_alpha = False
    material = False
    light_overrides = ()
    cast_shadows = True
    scene = False
    node_overrides = ()
    material_overrides = ()
    animation = None
    animation_time = None
    animation_loop = False
    animation_speed = 1.0
    animation_offset = 0.0
    animation_blend = None
    animation_blend_time = None
    animation_blend_duration = 0.0
    progressive_textures = False
    texture_reveal_duration = 0.35
    _animation_elapsed = 0.0
    _animation_resume = 0.0
    _animation_origin = 0.0
    _animation_rebase = False

    shaders: Iterable[str]
    "The shaders to use."

    tangents: bool
    "True if tangents should be included in the mesh."

    zoom: float
    "The zoom level of the model."

    uniforms: dict[str, object]
    """
    A dictionary of uniforms that are set by the model.
    """

    texture_uniforms: dict[str, Displayable]
    """
    A dictionary of texture uniforms.
    """

    report: bool
    """
    Should a report of the model be printed to the log? This includes the uniforms that are used by the model.
    """

    def __init__(
        self,
        filename: str,
        shader: str|tuple[str] = tuple(),
        tangents: bool = False,
        zoom: float = 1.0,
        report: bool = False,
        *,
        frustum_cull: bool = False,
        material_alpha: bool = False,
        material: bool = False,
        light_overrides=None,
        cast_shadows=True,
        receive_shadows=True,
        scene=False,
        node_overrides=None,
        material_overrides=None,
        animation=None,
        animation_time=None,
        animation_loop=False,
        animation_speed=1.0,
        animation_offset=0.0,
        animation_blend=None,
        animation_blend_time=None,
        animation_blend_duration=0.0,
        progressive_textures=False,
        texture_reveal_duration=0.35,
        **kwargs):

        super().__init__()

        if isinstance(shader, str):
            shaders = (shader, )
        else:
            shaders = shader

        if type(scene) is not bool or type(animation_loop) is not bool or type(progressive_textures) is not bool:
            raise TypeError("scene, animation_loop, and progressive_textures must be bools.")
        self.progressive_textures = progressive_textures
        self.texture_reveal_duration = renpy.gl2.gltf.number(
            texture_reveal_duration, "texture_reveal_duration", 0)
        if animation is not None and type(animation) not in (str, int):
            raise TypeError("animation must be a clip name or numeric index.")
        self.animation_blend = renpy.gl2.gltfscene.blend_clip(animation_blend)
        self.animation_blend_time = (None if animation_blend_time is None
            else renpy.gl2.gltf.number(animation_blend_time, "animation_blend_time"))
        self.animation_blend_duration = renpy.gl2.gltf.number(animation_blend_duration, "animation_blend_duration", 0)
        if self.animation_blend is None and (animation_blend_time is not None or animation_blend_duration):
            raise ValueError("Blend time and duration require animation_blend.")
        self.scene = scene or bool(node_overrides) or bool(material_overrides) or animation is not None or self.animation_blend is not None
        self.node_overrides = renpy.gl2.gltfscene.node_overrides(node_overrides)
        if material_overrides is not None and not isinstance(material_overrides, dict):
            raise TypeError("material_overrides must be a dictionary.")
        if any(type(key) not in (str, int) or not isinstance(values, dict)
               for key, values in (material_overrides or {}).items()):
            raise ValueError("Material overrides need a name/index and a dictionary of uniforms and textures.")
        self.material_overrides = tuple((key, *_standard_overrides(values))
            for key, values in (material_overrides or {}).items())
        self.animation = animation
        self.animation_time = (None if animation_time is None
            else renpy.gl2.gltf.number(animation_time, "animation_time"))
        self.animation_loop = animation_loop
        self.animation_speed = renpy.gl2.gltf.number(animation_speed, "animation_speed")
        self.animation_offset = renpy.gl2.gltf.number(animation_offset, "animation_offset")
        self._duplicatable = (animation is not None or self.animation_blend is not None) and (animation_time is None or self.animation_blend_duration > 0)
        self._save_target = self._duplicatable
        material = material or self.scene or any(i in shaders for i in ("renpy.gltf.unlit", "renpy.gltf.pbr"))
        if material and not shaders:
            shaders = ("renpy.gltf.unlit", )
        if not shaders:
            raise ValueError("At least one shader must be specified for GLTFModel. Consider 'renpy.texture' to start with.")

        self.filename = filename
        self.shaders = shaders
        self.tangents = tangents or "renpy.gltf.pbr" in shaders
        if not 0 < zoom < float("inf"):
            raise ValueError(f"GLTFModel zoom must be a positive finite number, not {zoom!r}.")
        self.zoom = zoom
        self.report = report
        self.frustum_cull = frustum_cull
        self.material_alpha = material_alpha
        self.material = material
        if light_overrides is not None and not isinstance(light_overrides, dict):
            raise ValueError("light_overrides must be a dictionary keyed by light name.")
        if light_overrides and not material:
            raise ValueError("light_overrides requires the standard material import path.")
        if any(not isinstance(name, str) or not isinstance(values, dict)
               for name, values in (light_overrides or {}).items()):
            raise ValueError("Each light override needs a string name and a dictionary of settings.")
        self.light_overrides = tuple((name, tuple(values.items())) for name, values in (light_overrides or {}).items())
        if type(cast_shadows) is not bool or type(receive_shadows) is not bool:
            raise ValueError("cast_shadows and receive_shadows must be bools.")
        self.cast_shadows = cast_shadows
        if material:
            self.material_alpha = True

        self.uniforms = { }
        if material:
            self.uniforms["u_material_receive_shadows"] = float(receive_shadows)
        self.texture_uniforms = { }

        if material:
            uniforms, self.texture_uniforms = _standard_overrides(kwargs)
            self.uniforms.update(uniforms)
            kwargs = { }
        if not material:
            kwargs.setdefault("u_tex_diffuse", renpy.display.im.Null("#fff"))

        for k, v in kwargs.items():

            if k.startswith("u_tex_"):
                d = renpy.easy.displayable(v)
                self.texture_uniforms[k] = renpy.display.im.unoptimized_texture(d, premultiply=not material_alpha)
            elif k.startswith("u_"):
                self.uniforms[k] = v
            else:
                raise ValueError(f"Unknown keyword argument {k!r} for GLTFModel. Uniforms must start with 'u_'.")

        if report:
            self.load().report()
            self.report = False

    @property
    def cache_key(self):
        """
        The import options that determine the imported data, so equal models share one import.
        """

        key = (self.filename, self.tangents, self.zoom, self.material_alpha, self.material)
        return key + (True,) if self.scene else key

    def load(self):
        """
        Loads the AssimpModel, including its meshes and textures.
        """

        key = self.cache_key

        while True:
            with cache_lock:
                model_data = cache.get(key)
                if model_data is not None:
                    cache.move_to_end(key)
                    return model_data
                if not self.scene and self.zoom:
                    for other_key, base in cache.items():
                        if (
                            len(other_key) == 5
                            and other_key[0] == key[0]
                            and other_key[1] == key[1]
                            and other_key[3] == key[3]
                            and other_key[4] == key[4]
                            and other_key[2]
                            and isinstance(base, ModelData)
                            and getattr(base, "filename", None) is not None
                        ):
                            ratio = self.zoom / other_key[2]
                            scale_m = Matrix.scale(ratio, ratio, ratio)
                            inv_scale_m = Matrix.scale(1.0 / ratio, 1.0 / ratio, 1.0 / ratio)
                            cloned = ModelData()
                            cloned.filename = base.filename
                            cloned.mesh_info = base.mesh_info
                            cloned.embedded_textures = base.embedded_textures
                            cloned.blit_info = [
                                BlitInfo(scale_m * bi.reverse, bi.forward * inv_scale_m, bi.mesh_info, bi.node_index)
                                for bi in base.blit_info
                            ]
                            cloned.lights = (
                                tuple((light, scale_m * lm) for light, lm in base.lights)
                                if base.lights else ()
                            )
                            cloned.memory_size = base._memory_size
                            cache[key] = cloned
                            return cloned
                ev = loading.get(key)
                if ev is None:
                    ev = threading.Event()
                    loading[key] = ev
                    gen = cache_generation
                    break
            ev.wait()

        try:
            active_loader = loader
            if active_loader is None:
                active_loader = getattr(_thread_loader, "loader", None)
                if active_loader is None:
                    active_loader = Loader()
                    _thread_loader.loader = active_loader

            model_data = ModelData()
            options = (self.filename, self.tangents, self.zoom, self.material_alpha, self.material)
            if self.scene:
                options += (True,)

            prev_loader = getattr(_thread_loader, "current", None)
            _thread_loader.current = active_loader
            try:
                active_loader.load(model_data, *options)
            finally:
                _thread_loader.current = prev_loader

            with cache_lock:
                if cache_generation == gen:
                    cache[key] = model_data
        finally:
            with cache_lock:
                if loading.get(key) is ev:
                    del loading[key]
            ev.set()

        return model_data

    def _materials(self, model_data):
        if not self.material_overrides:
            return {}
        return {renpy.gl2.gltfscene.resolve(key, model_data.asset.materials, "material"): (uniforms, textures)
            for key, uniforms, textures in self.material_overrides}

    def _prepared(self, model_data):
        """Keep binding wrappers in unsaved import data, with weak ownership by their model instance."""
        key = (tuple(self.texture_uniforms.items()), self.material_overrides)
        previous = model_data.prepared.get(self)
        if previous is not None and previous[0] == key:
            return previous[1]
        materials = self._materials(model_data)
        mesh_textures = {mi: self._mesh_textures(mi, materials.get(mi.material_index, ({}, {}))[1])
            for mi in model_data.mesh_info}
        # Material bindings supply their sampler and color space; the replaced parent copy is never sampled.
        root_textures = {name: texture for name, texture in self.texture_uniforms.items()
            if model_data.mesh_info and (not self.material
                or not all(name in mesh_textures[mi] for mi in model_data.mesh_info))}
        textures = _ordered_textures(model_data.mesh_info, mesh_textures, root_textures)
        result = materials, mesh_textures, root_textures, textures
        model_data.prepared[self] = (key, result)
        return result

    def scene_info(self):
        """Return independent source diagnostics. Requires ``scene=True``; see the scene controls in :doc:`model`."""
        if not self.scene:
            raise ValueError("scene_info requires scene=True on the model.")
        return self.load().asset.info()

    def after_setstate(self):
        # Shown-time can restart after loading; save elapsed seconds rather than an absolute process clock.
        self._animation_resume = self._animation_elapsed
        self._animation_rebase = True

    def _duplicate(self, args):
        if args and args.args:
            args.extraneous()
        if not self._duplicatable:
            return self
        rv = self._copy(args)
        # A new show starts its own playback, even when the image's prototype was rendered directly.
        rv._animation_elapsed = 0.0
        rv.after_setstate()
        rv._unique()
        return rv

    def _mesh_textures(self, mesh_info, material_textures=None):
        """Resolve model overrides with the binding's sampler so shared images cannot share conflicting GL state."""
        if not self.material or not (self.texture_uniforms or material_textures):
            return mesh_info.texture_uniforms
        overrides = dict(self.texture_uniforms)
        overrides.update(material_textures or {})
        textures = dict(mesh_info.texture_uniforms)
        for name, texture in textures.items():
            if name in overrides:
                textures[name] = renpy.display.im.UnoptimizedTexture(
                    overrides[name], premultiply=False, srgb=texture.srgb,
                    mipmap=texture.mipmap, texture_sampler=texture.texture_sampler)
        # Names the source material lacks, such as custom samplers, have no root binding to fall back on.
        for name, texture in (material_textures or {}).items():
            textures.setdefault(name, texture)
        return textures

    def _pose(self, model_data, st, redraw_target=None, include_weights=False):
        """The camera and mesh traversal share the saved playback clock and source hierarchy."""
        matrices, visible, weights = {}, {}, {}
        if self.scene:
            elapsed = st
            animated = self.animation is not None or self.animation_blend is not None
            if animated and (self.animation_time is None or self.animation_blend_duration > 0):
                if self._animation_rebase:
                    self._animation_origin = st
                    self._animation_rebase = False
                elapsed = st - self._animation_origin + self._animation_resume
                self._animation_elapsed = elapsed
            time = self.animation_time if self.animation_time is not None else elapsed * self.animation_speed + self.animation_offset
            blend = None
            running = self.animation_blend_duration > 0 and elapsed < self.animation_blend_duration
            clips = [(self.animation, time, self.animation_time is None)]
            if self.animation_blend is not None:
                name, weight = self.animation_blend
                if self.animation_blend_duration:
                    weight *= min(max(elapsed / self.animation_blend_duration, 0), 1)
                blend_time = time if self.animation_blend_time is None else self.animation_blend_time
                blend = name, weight, blend_time
                clips.append((name, blend_time, self.animation_time is None and self.animation_blend_time is None))
            matrices, visible, weights = model_data.asset.pose(self.node_overrides, self.animation, time,
                self.animation_loop, self.zoom, blend, True)
            for name, clip_time, dynamic in clips:
                if name is not None and dynamic and self.animation_speed:
                    clip = model_data.asset.animations[renpy.gl2.gltfscene.resolve(name, model_data.asset.animations, "animation")]
                    running |= bool(clip["duration"] and (self.animation_loop or
                        (clip_time < clip["duration"] if self.animation_speed > 0 else clip_time > 0)))
            if running:
                renpy.display.render.redraw(self if redraw_target is None else redraw_target, 0)
        return (matrices, visible, weights) if include_weights else (matrices, visible)

    def render(self, width, height, st, at):
        _record_rendered(self)
        progressive = self.progressive_textures
        recovering_sync = False
        if progressive and self in _recovery_sync:
            _recovery_sync.discard(self)
            progressive = False
            recovering_sync = True

        model_data = None
        if progressive and not renpy.emscripten and loader is None:
            key = self.cache_key
            wait_async = False
            with cache_lock:
                model_data = cache.get(key)
                if model_data is not None:
                    cache.move_to_end(key)
                elif key in loading or key in _async_loading:
                    wait_async = True
            if wait_async:
                # Wait for the next frame while the in-flight background preload finishes.
                renpy.display.render.redraw(self, 0)
                rv = Render(0, 0)
                rv.add_property("depth", True)
                return rv
            if model_data is None:
                # Cold unpreloaded models load synchronously so frame 1 shows clay and initializes reveal state.
                model_data = self.load()
        else:
            model_data = self.load()

        materials, mesh_textures, root_textures, textures = self._prepared(model_data)
        im_cache = renpy.display.im.cache
        tex_loader_gen = getattr(getattr(renpy.display.draw, "texture_loader", None), "generation", 0)
        static_eligible = (
            not recovering_sync
            and (
                not self.scene
                or (
                    self.animation is None
                    and self.animation_blend is None
                    and not any(mi.deformation is not None for mi in model_data.mesh_info)
                )
            )
            and all(isinstance(t, (renpy.display.im.UnoptimizedTexture, renpy.display.im.ImageBase)) for t in textures)
            and (
                self.material
                or isinstance(self.texture_uniforms.get("u_tex_diffuse", renpy.display.im.Null("#fff")),
                    (renpy.display.im.UnoptimizedTexture, renpy.display.im.ImageBase))
            )
            and all(type(v) in _IMMUTABLE_UNIFORM_TYPES for v in self.uniforms.values())
        )
        settled_key = None
        if static_eligible:
            settled_key = (
                im_cache.clear_generation,
                tex_loader_gen,
                tuple(self.shaders),
                self.cast_shadows,
                self.frustum_cull,
                self.material_alpha,
                self.material,
                progressive,
                self.light_overrides,
                tuple(self.uniforms.items()),
                tuple(self.texture_uniforms.items()),
                self.material_overrides,
                self.node_overrides if self.scene else (),
            )
            cached = _settled_renders.get(self)
            if cached is not None:
                cache_ok = (
                    cached[0]() is model_data
                    and cached[1] == settled_key
                    and not any(r.killed for r in cached[5])
                )
                tex_entries = cached[6]
                if cache_ok and tex_entries:
                    for t, ce in tex_entries:
                        if im_cache.cache.get(t) is not ce or ce.texture is None:
                            cache_ok = False
                            break
                        if progressive and not im_cache._texture_loaded(ce.texture):
                            cache_ok = False
                            break
                    if cache_ok and cached[7] != im_cache.time:
                        with im_cache.lock:
                            for t, ce in tex_entries:
                                if im_cache.cache.get(t) is not ce or ce.texture is None:
                                    cache_ok = False
                                    break
                            if cache_ok:
                                cur_time = im_cache.time
                                for t, ce in tex_entries:
                                    ce.time = cur_time
                                    im_cache.shown.add(t)
                                cached[7] = cur_time
                if cache_ok:
                    rv = Render(0, 0)
                    rv.properties = dict(cached[3])
                    if cached[4]:
                        for k, v in cached[4].items():
                            rv.add_uniform(k, v)
                    for cr in cached[2]:
                        rv.blit(cr, (0, 0))
                    if self.progressive_textures:
                        _settled_progressive.add(self)
                    return rv
                _settled_renders.pop(self, None)

        matrices, visible, weights = self._pose(model_data, st, include_weights=True)
        deformed = model_data.deformed.setdefault(self, {}) if self.scene else {}
        deformed_frames = model_data.deformed_frames.setdefault(self, {}) if self.scene else {}
        frame_token = (getattr(renpy.display.interface, "frame_time", 0.0), renpy.config.frames)
        skins = {}

        use_reveal_shader = progressive and ("renpy.gltf.pbr" in self.shaders or "renpy.gltf.unlit" in self.shaders)
        pending_any = False
        revealing_any = False
        ready = None
        reveal_state = None
        if progressive:
            ready = {t: (_is_null_texture(t) or im_cache.texture_ready(t)) for t in textures}
            for t in textures:
                if not ready[t]:
                    im_cache.preload_image(t)
                    pending_any = True
            reveal_state = model_data.reveal.setdefault(self, {})
        else:
            im_cache.get_textures(textures)

        rv = Render(0, 0)
        rv.add_property("gltf_cast_shadows", self.cast_shadows)
        if self.material and (model_data.lights or self.light_overrides):
            overrides = dict(self.light_overrides)
            names = { light.light_name for light, _matrix in model_data.lights }
            if set(overrides) - names:
                raise ValueError(f"Unknown imported light override: {set(overrides) - names!r}")
            lights = model_data.lights
            if self.scene:
                lights = tuple((light, matrices[i]) for i, (light, _matrix)
                    in zip(model_data.asset.light_nodes, lights) if visible[i])
            rv.add_property("gltf_lights", tuple((light.replaced(overrides[light.light_name])
                if light.light_name in overrides else light, matrix)
                for light, matrix in lights))
            rv.add_property("gltf_imported_lights", True)

        for k, v in self.uniforms.items():
            rv.add_uniform(k, v)

        for k, v in root_textures.items():
            tex = v if (not progressive or ready.get(v, True)) else _placeholder_texture(k, self.material)
            tr = renpy.display.im.render_for_texture(tex, width, height, st, at)
            rv.add_uniform(k, tr)

        for bi in model_data.blit_info:
            if self.scene and not visible[bi.node_index]:
                continue
            mi = bi.mesh_info
            uniforms = mi.uniforms
            if self.material:
                uniforms = dict(uniforms)
                uniforms.update(self.uniforms)
                uniforms.update(materials.get(mi.material_index, ({}, {}))[0])

            mi_textures = mesh_textures[mi] if self.material else mi.texture_uniforms
            mesh_ready = True
            reveal = 1.0
            if progressive:
                mesh_ready = all(ready.get(tex, True) for tex in mi_textures.values())
                if mesh_ready and root_textures:
                    mesh_ready = all(ready.get(tex, True)
                        for name, tex in root_textures.items() if name not in mi_textures)
                if not mesh_ready:
                    reveal_state[mi] = None
                    alphamode = uniforms.get("u_material_gltf_alphamode", 0.0)
                    is_masked = self.material_alpha and 0.5 <= alphamode < 1.5
                    is_blended = self.material_alpha and alphamode >= 1.5
                    is_transmissive = ("renpy.gltf.pbr" in self.shaders
                        and uniforms.get("u_material_transmission_factor", 0.0) > 0.0)
                    if is_masked or is_blended or is_transmissive:
                        continue
                    reveal = 0.0
                elif mi in reveal_state:
                    started = reveal_state[mi]
                    if started is None:
                        if self.texture_reveal_duration > 0.0:
                            reveal_state[mi] = st
                            reveal = 0.0
                            revealing_any = True
                        else:
                            del reveal_state[mi]
                            reveal = 1.0
                    else:
                        elapsed = st - started
                        if elapsed < 0.0 or elapsed >= self.texture_reveal_duration:
                            del reveal_state[mi]
                            reveal = 1.0
                        else:
                            reveal = elapsed / self.texture_reveal_duration
                            revealing_any = True

            cr = Render(0, 0)
            mesh = mi.mesh
            world = matrices[bi.node_index] if self.scene else bi.reverse
            if mi.deformation is not None:
                skin = model_data.asset.nodes[bi.node_index].get("skin")
                bones = ()
                if skin is not None and mi.deformation.joint_indices:
                    if skin not in skins:
                        definition = model_data.asset.skins[skin]
                        root = matrices[definition["root"]]
                        # A collapsed skeleton still produces collapsed geometry; do not invert a zero-scale root.
                        determinant = renpy.gl2.gltf.dot(renpy.gl2.gltf.cross(
                            (root.xdx, root.xdy, root.xdz), (root.ydx, root.ydy, root.ydz)), (root.zdx, root.zdy, root.zdz))
                        if determinant == 0:
                            root = Matrix.scale(self.zoom, -self.zoom, self.zoom)
                        inverse = root.inverse()
                        bones = tuple(inverse * matrices[joint] * bind for joint, bind in zip(definition["joints"], definition["inverse"]))
                        skins[skin] = root, bones
                    world, bones = skins[skin]
                morph = weights.get(bi.node_index, ())
                if bones or any(morph):
                    signature = morph, tuple(renpy.gl2.gltf.matrix_values(i) for i in bones)
                    previous = deformed.get(bi)
                    if previous is not None and previous[0] == signature:
                        mesh = previous[1]
                    else:
                        reuse = (
                            previous[1]
                            if previous is not None and (
                                deformed_frames.get(bi) != frame_token
                                or not getattr(renpy.display.interface, "started", False)
                            )
                            else None
                        )
                        try:
                            mesh = _deform_geometry(mi.deformation, morph, bones, reuse)
                        except Exception:
                            deformed.pop(bi, None)
                            deformed_frames.pop(bi, None)
                            raise
                        deformed[bi] = signature, mesh
                        deformed_frames[bi] = frame_token
            cr.mesh = mesh
            if self.frustum_cull:
                cr.add_property("frustum_cull", True)
            if self.material_alpha and uniforms.get("u_material_gltf_alphamode", 0.0) == 2.0:
                cr.add_property("transparent", True)
            if "renpy.gltf.pbr" in self.shaders and uniforms.get("u_material_transmission_factor", 0.0) > 0.0:
                cr.add_property("gltf_transmission", True)
                cr.add_property("transparent", True)
            if self.material:
                for k, v in mi.properties.items():
                    cr.add_property(k, v)
            cr.reverse = world
            cr.forward = cr.reverse.inverse() if self.scene else bi.forward

            # Imports are shared between models, so the shaders come from this one.
            for i in self.shaders:
                cr.add_shader(i)
            if "renpy.gltf.pbr" in self.shaders:
                for part in renpy.gl2.gltf.material_parts(uniforms):
                    cr.add_shader(part)
            if use_reveal_shader:
                cr.add_shader("renpy.gltf.reveal")

            for k, v in uniforms.items():
                cr.add_uniform(k, v)
            if progressive:
                cr.add_uniform("u_gltf_texture_reveal", reveal)
                if use_reveal_shader:
                    cr.add_uniform("u_gltf_reveal_plane",
                        _reveal_plane(mesh, world) if 0.0 < reveal < 1.0 else (0.0, 0.0, 0.0, 0.5))

            if ((uniforms.get("u_material_twosided", 0.0) > 0.5 if self.material else mi.twosided)
                    or (self.material and uniforms.get("u_material_thickness_factor", 0.0) > 0.0)):
                cr.add_property("cull_face", "both" if self.material else None)

            has_diffuse = False

            for k, i in mi_textures.items():
                tex = i if mesh_ready else _placeholder_texture(k, self.material)
                tr = renpy.display.im.render_for_texture(tex, width, height, st, at)
                cr.add_uniform(k, tr)

                if k == ("u_tex_base_color" if self.material else "u_tex_diffuse"):
                    cr.blit(tr, (0, 0))
                    has_diffuse = True

            if not has_diffuse:
                fallback = (self.texture_uniforms.get("u_tex_diffuse", renpy.display.im.Null("#fff"))
                    if mesh_ready else _placeholder_texture("u_tex_diffuse", False))
                tr = renpy.display.im.render_for_texture(fallback, width, height, st, at)
                cr.blit(tr, (0, 0))

            rv.blit(cr, (0, 0))

        if pending_any or revealing_any:
            renpy.display.render.redraw(self, 0)

        if self.progressive_textures:
            if recovering_sync or (not pending_any and not revealing_any):
                _settled_progressive.add(self)
            else:
                _settled_progressive.discard(self)

        rv.add_property("depth", True)
        rv.add_property("texture_wrap", (renpy.uguu.GL_REPEAT, renpy.uguu.GL_REPEAT))
        rv.add_property("cull_face", "ccw")

        if static_eligible and not pending_any and not revealing_any:
            crs = tuple(item[0] for item in rv.children)
            render_seen = set()
            render_list = []
            for cr in crs:
                rid = id(cr)
                if rid not in render_seen:
                    render_seen.add(rid)
                    render_list.append(cr)
                if cr.children:
                    for item in cr.children:
                        child_r = item[0]
                        if isinstance(child_r, CRender):
                            cid = id(child_r)
                            if cid not in render_seen:
                                render_seen.add(cid)
                                render_list.append(child_r)
                if cr.uniforms:
                    for uval in cr.uniforms.values():
                        if isinstance(uval, CRender):
                            uid = id(uval)
                            if uid not in render_seen:
                                render_seen.add(uid)
                                render_list.append(uval)
            if rv.uniforms:
                for uval in rv.uniforms.values():
                    if isinstance(uval, CRender):
                        uid = id(uval)
                        if uid not in render_seen:
                            render_seen.add(uid)
                            render_list.append(uval)

            tex_seen = set()
            cache_textures = []
            for t in textures:
                if isinstance(t, renpy.display.im.ImageBase) and t.cache and not _is_null_texture(t) and t not in tex_seen:
                    tex_seen.add(t)
                    cache_textures.append(t)
            if not self.material:
                fallback_tex = self.texture_uniforms.get("u_tex_diffuse")
                if (
                    isinstance(fallback_tex, renpy.display.im.ImageBase)
                    and fallback_tex.cache
                    and not _is_null_texture(fallback_tex)
                    and fallback_tex not in tex_seen
                ):
                    tex_seen.add(fallback_tex)
                    cache_textures.append(fallback_tex)

            tex_entries = []
            tex_all_live = True
            for t in cache_textures:
                ce = im_cache.cache.get(t)
                if ce is None or ce.texture is None:
                    tex_all_live = False
                    break
                tex_entries.append((t, ce))

            if tex_all_live:
                _settled_renders[self] = [
                    weakref.ref(model_data),
                    settled_key,
                    crs,
                    dict(rv.properties or {}),
                    dict(rv.uniforms or {}),
                    tuple(render_list),
                    tuple(tex_entries),
                    im_cache.time,
                ]
                if len(_settled_casters) > 8192:
                    _settled_casters.clear()
                for cr in crs:
                    if isinstance(cr.mesh, Mesh3):
                        _settled_casters[id(cr)] = (weakref.ref(self), weakref.ref(cr.mesh), cr.uniforms, cr.properties)

        return rv

    def visit(self):
        with cache_lock:
            model_data = cache.get(self.cache_key)
        if model_data is not None:
            return list(self._prepared(model_data)[3])
        else:
            return [ ]

    def _shader_variant_tuples(self, data, shaders):
        reveal = (("renpy.gltf.reveal",)
            if self.progressive_textures and ("renpy.gltf.pbr" in self.shaders or "renpy.gltf.unlit" in self.shaders)
            else ())
        variants = {tuple(self.shaders) + reveal}
        if "renpy.gltf.pbr" in self.shaders and data is not None:
            materials = self._prepared(data)[0]
            for mesh in data.mesh_info:
                values = dict(mesh.uniforms)
                values.update(self.uniforms)
                values.update(materials.get(mesh.material_index, ({}, {}))[0])
                variants.add(tuple(self.shaders) + renpy.gl2.gltf.material_parts(values) + reveal)
        parents = [shaders]
        if "renpy.gltf.peel_color" in shaders:
            base = tuple(part for part in shaders if part != "renpy.gltf.peel_color")
            depth = base + ("renpy.gltf.peel_depth",)
            parents.extend((base, depth, depth + ("renpy.gltf.peel_full_coverage",)))
        if "renpy.gltf.sample_jitter" in shaders:
            parents.append(tuple(part for part in shaders if part != "renpy.gltf.sample_jitter"))
        if "renpy.gltf.alpha_to_coverage" in shaders:
            plain = [tuple(part for part in p if part != "renpy.gltf.alpha_to_coverage") for p in parents]
            if "renpy.alpha" in shaders or not {"renpy.gltf.pbr", "renpy.gltf.unlit"}.intersection(self.shaders):
                parents = plain
            else:
                parents.extend(plain)
        return [parent + variant for parent in parents for variant in variants]

    def predict_shaders(self, shaders):
        data = None
        if "renpy.gltf.pbr" in self.shaders:
            with cache_lock:
                data = cache.get(self.cache_key)
                if data is None:
                    _pending_shader_parents.setdefault(self, set()).add(shaders)
                else:
                    _pending_shader_parents.pop(self, None)
        for combo in self._shader_variant_tuples(data, shaders):
            renpy.gl2.gl2shadercache.predict_shader(combo)
        return ()

    def predict_one(self):
        new_predicted[self] = None

    def __hash__(self):
        return id(self)

    def __eq__(self, other):
        return self is other


class GLTFCamera(Displayable):
    """
    :doc: assimp

    Render through a camera authored in a ``GLTFModel(..., scene=True)``.
    Use this instead of a separate perspective Transform, and wrap it in
    ``GLTFScene`` for PBR lighting. Objects and lights use the source model's
    scaled scene coordinates; no manual centering offset is needed.

    `source`
        The GLTFModel supplying camera definitions, node overrides and animation.

    `child`
        Optional scene contents. Defaults to the source model itself.

    `camera`
        Camera definition name or numeric source index. None selects the first
        camera instance in the active scene.

    `node`
        Optional camera node name/index, required when an explicitly selected
        camera definition has multiple instances. Camera pose follows its node
        hierarchy and the source model's animation. Node scale does not change
        field of view. Degenerate camera axes raise an error.

    Perspective field of view, finite/infinite far planes, and orthographic
    magnification are imported. Authored aspect ratios fit within the available
    rectangle, leaving transparent bars. Missing perspective aspect ratios use
    the offered rectangle. Recreate the camera to change saved selection.
    """

    # The centered viewport's offset from the last render, for event positions.
    offset = (0, 0)

    camera = None
    node = None

    def __init__(self, source, child=None, *, camera=None, node=None, **properties):
        super().__init__(**properties)
        if not isinstance(source, GLTFModel) or not source.scene:
            raise ValueError("GLTFCamera requires a GLTFModel with scene=True.")
        if any(value is not None and type(value) not in (str, int) for value in (camera, node)):
            raise ValueError("Camera and node selection require a name or numeric index.")
        self.source = source
        self.child = source if child is None else renpy.easy.displayable(child)
        self.camera, self.node = camera, node
        self._duplicatable = self.child._duplicatable or source._duplicatable
        self._save_target = self.child._save_target or source._save_target

    def _duplicate(self, args):
        source = self.source._duplicate(args)
        child = source if self.child is self.source else self.child._duplicate(args)
        if child is self.child and source is self.source:
            return self
        rv = self._copy(args)
        rv.source, rv.child, rv._duplicatable = source, child, False
        source._unique()
        child._unique()
        return rv

    def _in_current_store(self):
        source = self.source._in_current_store()
        child = source if self.child is self.source else self.child._in_current_store()
        if source is self.source and child is self.child:
            return self
        rv = self._copy()
        rv.source, rv.child = source, child
        return rv

    def render(self, width, height, st, at):
        width, height = max(width, 1), max(height, 1)
        # A camera-only source may never be drawn, but its import must stay predicted.
        _record_rendered(self.source)
        data = self.source.load()
        node = data.asset.camera_node(self.camera, self.node)
        definition = data.asset.cameras[data.asset.nodes[node]["camera"]]
        matrices, _visible = self.source._pose(data, st, redraw_target=self)
        view, projection, size = renpy.gl2.gltfscene.camera_matrices(
            definition, matrices[node], width, height, self.source.zoom)
        camera = Render(*size)
        camera.blit(renpy.display.render.render(self.child, *size, st, at), (0, 0))
        camera.reverse, camera.forward = view, view.inverse()
        camera.matrix_kind = renpy.gl2.gl2draw.MATRIX_KINDS[0]
        camera.add_property("depth", True)
        camera.add_uniform("u_gltf_orthographic_camera", float(definition["type"] == "orthographic"))
        projected = Render(*size)
        projected.reverse, projected.forward = projection, projection.inverse()
        projected.matrix_kind = renpy.gl2.gl2draw.MATRIX_KINDS[1]
        projected.blit(camera, (0, 0))
        viewport = Render(*size)
        viewport.xclipping = viewport.yclipping = True
        viewport.add_property("gltf_camera_viewport", True)
        viewport.blit(projected, (0, 0))
        rv = Render(width, height)
        self.offset = ((width - size[0]) / 2, (height - size[1]) / 2)
        rv.blit(viewport, self.offset)
        return rv

    def visit(self):
        return [self.child] if self.child is self.source else [self.child, self.source]

    def event(self, ev, x, y, st):
        stack = renpy.display.render._projective_event_stack
        same_event = bool(stack) and stack[-1][0] is ev
        matrices = renpy.display.render.get_projective_matrices(self)
        if matrices is not None:
            if same_event:
                _, sx, sy = stack[-1]
            else:
                sx, sy = matrices[0].transform(x, y)
            stack.append((ev, sx, sy))
            try:
                pt = renpy.display.render.unproject_matrix(matrices[1], sx, sy)
                if pt is None:
                    cx, cy = -1000000.0, -1000000.0
                else:
                    cx, cy = pt
                return self.child.event(ev, cx, cy, st)
            finally:
                stack.pop()
        return self.child.event(ev, x - self.offset[0], y - self.offset[1], st)

    def _handles_event(self, event):
        return self.child._handles_event(event)


class GLTFReflectionProbe(renpy.object.Object):
    """
    :doc: assimp

    A static equirectangular reflection map captured at `position`, with
    parallax correction inside the scene-coordinate box `box_min`, `box_max`.
    Its image accepts the same formats as :class:`GLTFScene`'s environment.
    `intensity` is nonnegative; `rotation` is in degrees about Y. `fade` is
    a nonnegative distance over which its lighting fades at the box edges.
    Up to two probes may be passed to ``GLTFScene(reflection_probes=...)``.
    Probes supply lighting and reflections, not visible geometry or backgrounds.
    """

    def __init__(self, environment, *, position, box_min, box_max, intensity=1.0, rotation=0.0, fade=0.0):
        self.position = _material_vector(position, 3, "probe position")
        self.box_min = _material_vector(box_min, 3, "probe box_min")
        self.box_max = _material_vector(box_max, 3, "probe box_max")
        if any(not lo < point < hi
                for lo, hi, point in zip(self.box_min, self.box_max, self.position)):
            raise ValueError("A reflection probe needs a nonempty box containing its capture position.")
        self.intensity = renpy.gl2.gltf.number(intensity, "probe intensity", 0)
        self.rotation = renpy.gl2.gltf.number(rotation, "probe rotation")
        self.fade = renpy.gl2.gltf.number(fade, "probe fade", 0)
        self.environment = renpy.easy.displayable(environment)
        if not isinstance(self.environment, renpy.display.im.ImageBase):
            raise ValueError("A reflection probe requires an image filename or image manipulator.")


def _environment_model(environment, quality):
    """Keep image decoding and bounded GPU filtering identical for global and local environment maps."""
    settings = {"low": (256, 64), "medium": (256, 128), "high": (512, 256)}
    if quality not in settings:
        raise ValueError("environment_quality must be low, medium, or high.")
    image = renpy.easy.displayable(environment)
    if not isinstance(image, renpy.display.im.ImageBase):
        raise ValueError("An environment requires an image filename or image manipulator.")
    source = image
    while isinstance(source, renpy.display.im.UnoptimizedTexture):
        source = source.image
    is_hdr = isinstance(source, renpy.display.im.Image) and source.filename.lower().endswith(".hdr")
    image = renpy.display.im.UnoptimizedTexture(image, premultiply=False, srgb=not is_hdr, mipmap=True)
    width, samples = settings[quality]
    model = (renpy.display.model.Model(size=(width, width * 4)).shader("renpy.gltf.environment")
        .property("drawable_resolution", False).property("mipmap", False)
        .uniform("u_gltf_filter_samples", float(samples)).uniform("u_gltf_filter_region", 0.0))
    model.textures.append(renpy.display.model.Texture(image, False, False, False,
        (renpy.uguu.GL_REPEAT, renpy.uguu.GL_CLAMP_TO_EDGE), False))
    return model


class _EnvironmentLookup(Displayable):
    """Keep a pending lookup render shareable without saving renderer-owned cache tokens."""

    def __init__(self, model, signature):
        super().__init__()
        self.model = model._copy()
        self.model.uniforms = dict(model.uniforms, u_gltf_filter_region=2.0)
        self.signature = signature

    def visit(self):
        return [self.model]

    def render(self, width, height, st, at):
        cache = renpy.display.draw.texture_loader.environment_cache
        rv = Render(*self.model.size)
        rv.blit(renpy.display.render.render(self.model, *self.model.size, st, at), (0, 0))
        rv.add_property("gltf_target", {"hdr": True, "mipmap": False, "drawable_resolution": False})
        rv.add_property("gltf_target_store", (cache, (cache.epoch, cache.owner(cache),
            ("lookup", self.signature), self.signature)))
        return rv


def _environment_signature(model):
    return (model.size, tuple(model.uniforms.items()), model.textures[0].displayable)


def _environment_render(model, st, at, shared_lookup=False):
    """Retain GPU results on the renderer, never Render objects or native textures on saved scenes."""
    cache = renpy.display.draw.texture_loader.environment_cache
    owner = cache.owner(cache)
    signature = _environment_signature(model)
    slot = ("filtered", signature)
    cached = cache.get(owner, slot, signature)
    if cached is not None:
        return cached
    rv = Render(*model.size)
    # Older saved models have no region uniform and must still select the full filter.
    rv.add_uniform("u_gltf_filter_region", 0.0)
    if shared_lookup and model.size[0] * model.size[1] * 8 <= cache.limit:
        lookup_signature = (model.size, model.uniforms["u_gltf_filter_samples"])
        slot = ("lookup", lookup_signature)
        lookup = cache.get(cache.owner(cache), slot, lookup_signature)
        if lookup is None:
            if not hasattr(cache, "environment_pending"):
                cache.environment_pending = weakref.WeakValueDictionary()
            key = (cache.epoch, lookup_signature)
            pending = cache.environment_pending.get(key)
            if pending is None:
                pending = _EnvironmentLookup(model, lookup_signature)
                cache.environment_pending[key] = pending
            lookup = renpy.display.render.render(pending, *model.size, st, at)
        radiance = model._copy()
        radiance.uniforms = dict(model.uniforms, u_gltf_filter_region=1.0)
        rv.blit(renpy.display.render.render(radiance, *model.size, st, at), (0, 0))
        sample = Render(*model.size)
        sample.mesh = True
        sample.add_shader("renpy.texture")
        sample.blit(lookup, (0, 0))
        rv.blit(sample, (0, 0))
    else:
        rv.blit(renpy.display.render.render(model, *model.size, st, at), (0, 0))
    rv.add_property("gltf_target", {"hdr": True, "mipmap": False, "drawable_resolution": False})
    rv.add_property("gltf_target_store", (cache, (cache.epoch, owner, ("filtered", signature), signature)))
    return rv


_GLTF_TONE_MAPPERS = (None, "reinhard", "agx", "pbr_neutral")


class GLTFScene(Displayable):
    """
    :doc: assimp

    Lights a scene containing ``GLTFModel`` displayables with the
    ``renpy.gltf.pbr`` shader. Wrap the camera or perspective transform in
    this displayable. The scene blends in linear, half-float HDR before
    exposure, Reinhard tone mapping, and conversion to Ren'Py's sRGB output.
    Place ordinary UI outside this displayable.

    `child`
        The camera and its models. Enable ``gl_depth True`` on their shared
        camera to sort transparent meshes across models.

    `light_direction`
        A nonzero vector pointing from surfaces toward a directional light,
        in scene coordinates: X right, Y down, Z toward the viewer.

    `light_color`
        Linear RGB irradiance. Values above 1 are allowed; zero disables
        this manual directional light. Imported and explicit lights remain.

    `import_lights`
        If True (the default), uses ``KHR_lights_punctual`` lights imported
        with standard-material models in the child scene.

    `lights`
        Additional :class:`GLTFLight` displayables in scene coordinates.
        Alternatively, place lights beside the models inside the camera.
        At most eight active lights are supported, including the manual
        directional light. Muted lights do not count toward this limit.

    `meters_per_unit`
        Positive physical scale for distances. For glTF assets in meters
        loaded with ``zoom=100``, use ``0.01``. The default is 1.

    `shadows`
        If True (the default), builds depth-map shadows for active lights.
        Directional and spot lights use one tile; point lights use six.

    `shadow_size`
        Requested pixels per tile, an integer from 64 to 2048 (default 512).
        Tiles shrink when necessary to fit the renderer's texture limits.

    `shadow_bias`
        Depth bias from 0 to 0.05 (default 0.0005). Raise it to reduce
        self-shadowing artifacts; excessive bias detaches shadows.

    `shadow_cascades`, `shadow_distance`
        Directional lights use one world-bounds map by default. Select 2 or 4
        cascades for camera-frustum maps with stable texel grids and blended
        transitions. Cascades require one shared camera. `shadow_distance`
        limits their camera depth in meters (default 50); the final interval
        fades to unshadowed lighting. Point and spot lights keep their maps.

    `shadow_cache`
        Reuse unchanged shadow maps (default True). False rebuilds every
        frame, for comparison. The renderer bounds retained GPU storage
        with :var:`config.gltf_shadow_cache_size_mb`.

    `colored_shadows`
        False by default. True retains two transmitting/alpha-blended
        surfaces per light ray, including base tint, specular Fresnel and
        volume absorption. Adds two fragment samplers and an HDR/depth atlas.
        Light rays stay straight; caustics require the separate quality option.

    `caustics`
        False by default. True also enables colored shadows and moves light
        through the nearest transmitting surface to the first opaque receiver.
        A 64-cell light-space grid uses 32 ray steps and six refinements;
        brightening is capped at four times direct light. Adds one sampler.
        This is a single-interface approximation with geometric normals,
        limited by the light atlas's visible depth and face boundaries.

    `transmission`
        If True (the default), enables ``KHR_materials_transmission``,
        volume absorption, and screen-space refraction in PBR materials.
        False renders these materials using their opaque PBR response.

    `refraction_batch`
        Reuse the framebuffer copy for disjoint smooth, zero-thickness panes
        (default True). Overlapping, rough, displaced, or custom-shader panes
        retain separate copies. False provides the original path for comparison.

    `transparency_layers`
        Enable per-pixel depth peeling for intersecting transparent materials
        with an integer from 1 to 8. The default 0 sorts mesh centers. Peeling
        shades the nearest requested number of transparent surfaces against
        completed farther layers; remaining farther surfaces are omitted.
        Requires one shared camera and built-in glTF material shaders.

    `refraction_margin`
        Extra view width/height on each edge, from 0 to 0.5. The default 0
        samples the visible frame only. Positive values render an expanded
        view for nearby offscreen refraction, then crop to the original camera
        framing and coverage. Margins shrink to the GPU's texture limits.

    `depth_output`
        Retain the scene's geometry depth for :class:`GLTFDepthOfField`
        and for shaders applied above the scene, which can call
        ``gltf_scene_distance(uv)`` for the camera distance in meters. The
        default False avoids its extra depth texture when not needed.

    `environment`
        An optional equirectangular sRGB image filename, image manipulator,
        or linear Radiance ``.hdr`` image filename.
        The top faces -Y, the center faces +X, and three quarters across
        faces +Z. It supplies lighting and reflections, not a background.
        Filtering is cached while the image remains unchanged.

    `environment_intensity`
        A nonnegative multiplier for environment lighting.

    `environment_rotation`
        Rotation of the environment about the scene's Y axis, in degrees.

    `environment_quality`
        ``"low"`` uses 64 samples at 256 pixels per roughness band,
        ``"medium"`` uses 128 samples at that resolution, and ``"high"``
        uses 256 samples at 512 pixels. The default is ``"low"``.

    `physical_lighting`
        If true, filters shadows with a rotated disk and accounts for multiple
        scattering and specular occlusion in environment lighting.

    `shadow_softness`
        Maximum PCSS search radius in texels at a 512-pixel shadow-map tile,
        from 0 (disabled) to 32. The filter grows with the distance from the
        blocker to the receiving surface.

    `gtao_radius`
        Radius in meters for half-resolution screen-space contact occlusion.
        Zero (the default) disables it. Requires a shared scene projection
        and is skipped for refraction, depth peeling, and guarded viewports.

    `alpha_to_coverage`
        If true, softens glTF MASK edges in an MSAA framebuffer on desktop OpenGL.

    `reflection_probes`
        A sequence of at most two :class:`GLTFReflectionProbe` objects. Probes
        fade into the global environment outside their boxes. Overlapping
        probes blend with normalized weights. Filtering and atlas storage
        share a renderer-owned 64 MiB cache, cleared with the GPU context.

    `exposure`
        A nonnegative multiplier applied to the scene before tone mapping.

    `tone_mapping`
        Selects ``"reinhard"`` (default), ``"agx"`` for filmic contrast,
        or ``"pbr_neutral"`` for a neutral highlight rolloff. None clips
        color at 1.0, which preserves display-referred input such as models
        drawn with ``renpy.gltf.baked_srgb`` at unit exposure.

    `msaa`
        Multisample anti-aliasing sample count for the scene render target:
        ``0`` (default, disabled), ``2``, ``4``, or ``8``. Clamped to the
        GPU's supported sample count and skipped when ``transparency_layers``
        depth peeling is active.

    `mipmap`
        If true, generates mipmaps on the resolved HDR scene texture so
        post-process shaders (such as :class:`GLTFDepthOfField` with
        ``mode="painterly"``) can sample smooth filtered levels. The default
        is False.

    `resting_supersample`
        If true, accumulates four Halton-jittered color samples over
        successive frames once the input render has been unchanged for
        0.12 seconds. While the input changes, uses the configured MSAA.
        Depth stays at the unjittered pixel centers. Refraction and depth
        peeling keep their usual path.

    Supported on desktop only. Requires OpenGL 3.0 and half-float color attachments.
    Unsupported renderers raise an error rather than silently clipping HDR.
    """

    import_lights = False
    lights = ()
    meters_per_unit = 1.0
    shadows = False
    shadow_size = 512
    shadow_bias = 0.0005
    shadow_cascades = 1
    shadow_distance = 50.0
    colored_shadows = False
    caustics = False
    transmission = False
    shadow_cache = True
    refraction_batch = True
    transparency_layers = 0
    refraction_margin = 0.0
    depth_output = False
    environment_quality = "low"
    environment_fallback = None
    reflection_probes = ()
    reflection_models = ()
    tone_mapping = "reinhard"
    physical_lighting = False
    shadow_softness = 0.0
    gtao_radius = 0.0
    alpha_to_coverage = False
    msaa = 0
    mipmap = False
    resting_supersample = False
    _resting_input = None
    _resting_since = None
    _resting_color = None
    _resting_depth = None
    _resting_generation = None
    _resting_count = 0
    nosave = Displayable.nosave + [
        "_resting_input", "_resting_since", "_resting_color",
        "_resting_depth", "_resting_generation", "_resting_count",
    ]

    def __init__(self, child, *, light_direction=(0, -1, 1), light_color=(3, 3, 3),
                 environment=None, environment_intensity=1.0, environment_rotation=0.0, exposure=1.0,
                 import_lights=True, lights=(), meters_per_unit=1.0, shadows=True,
                 shadow_size=512, shadow_bias=0.0005, transmission=True, shadow_cache=True,
                 refraction_batch=True, depth_output=False, environment_quality="low", reflection_probes=(),
                 transparency_layers=0, refraction_margin=0.0, shadow_cascades=1, shadow_distance=50.0,
                 colored_shadows=False, caustics=False, tone_mapping="reinhard", msaa=0, mipmap=False,
                 physical_lighting=False, alpha_to_coverage=False, resting_supersample=False, shadow_softness=0.0,
                 gtao_radius=0.0,
                 **properties):
        super().__init__(**properties)
        self.child = renpy.easy.displayable(child)
        self._duplicatable = self.child._duplicatable
        self._save_target = self.child._save_target
        lights = tuple(lights)
        if type(import_lights) is not bool or any(not isinstance(i, renpy.gl2.gltf.GLTFLight) for i in lights):
            raise ValueError("import_lights must be a bool and lights must contain GLTFLight objects.")
        self.import_lights = import_lights
        self.lights = lights
        self.meters_per_unit = renpy.gl2.gltf.number(meters_per_unit, "meters_per_unit", 0.000000001)
        if type(shadows) is not bool or type(shadow_size) is not int or not 64 <= shadow_size <= 2048:
            raise ValueError("shadows must be a bool and shadow_size an integer from 64 to 2048.")
        self.shadows = shadows
        self.shadow_size = shadow_size
        self.shadow_bias = renpy.gl2.gltf.number(shadow_bias, "shadow_bias", 0, 0.05)
        self.shadow_softness = renpy.gl2.gltf.number(shadow_softness, "shadow_softness", 0, 32)
        self.gtao_radius = renpy.gl2.gltf.number(gtao_radius, "gtao_radius", 0)
        if type(shadow_cascades) is not int or shadow_cascades not in (1, 2, 4):
            raise ValueError("shadow_cascades must be 1, 2, or 4.")
        self.shadow_cascades = shadow_cascades
        self.shadow_distance = renpy.gl2.gltf.number(shadow_distance, "shadow_distance", 0.000001)
        renpy.gl2.gltf.number(self.shadow_distance / self.meters_per_unit, "shadow distance in scene units", 0)
        if type(colored_shadows) is not bool or type(caustics) is not bool:
            raise ValueError("colored_shadows and caustics must be bools.")
        self.caustics = caustics
        self.colored_shadows = colored_shadows or caustics
        if type(transmission) is not bool:
            raise ValueError("transmission must be a bool.")
        self.transmission = transmission
        if type(shadow_cache) is not bool:
            raise ValueError("shadow_cache must be a bool.")
        self.shadow_cache = shadow_cache
        if type(refraction_batch) is not bool:
            raise ValueError("refraction_batch must be a bool.")
        self.refraction_batch = refraction_batch
        if type(transparency_layers) is not int or not 0 <= transparency_layers <= 8:
            raise ValueError("transparency_layers must be an integer from 0 to 8.")
        self.transparency_layers = transparency_layers
        self.refraction_margin = renpy.gl2.gltf.number(refraction_margin, "refraction_margin", 0, 0.5)
        if type(depth_output) is not bool:
            raise ValueError("depth_output must be a bool.")
        self.depth_output = depth_output
        direction = _material_vector(light_direction, 3, "light_direction")
        length = math.hypot(*direction)
        if not length or not math.isfinite(length):
            raise ValueError("light_direction must be nonzero.")
        self.light_direction = tuple(i / length for i in direction)
        self.light_color = _material_vector(light_color, 3, "light_color")
        self.environment_intensity, self.environment_rotation, self.exposure = _material_vector(
            (environment_intensity, environment_rotation, exposure), 3, "environment/exposure")
        if min(*self.light_color, self.environment_intensity, self.exposure) < 0:
            raise ValueError("Light color, environment intensity, and exposure must be nonnegative.")
        if tone_mapping not in _GLTF_TONE_MAPPERS:
            raise ValueError('tone_mapping must be "reinhard", "agx", "pbr_neutral", or None.')
        self.tone_mapping = tone_mapping
        if type(physical_lighting) is not bool:
            raise ValueError("physical_lighting must be a bool.")
        self.physical_lighting = physical_lighting
        if type(alpha_to_coverage) is not bool:
            raise ValueError("alpha_to_coverage must be a bool.")
        self.alpha_to_coverage = alpha_to_coverage
        if type(msaa) is not int or msaa not in (0, 2, 4, 8):
            raise ValueError("msaa must be 0, 2, 4, or 8.")
        self.msaa = msaa
        if type(mipmap) is not bool:
            raise ValueError("mipmap must be a bool.")
        self.mipmap = mipmap
        if type(resting_supersample) is not bool:
            raise ValueError("resting_supersample must be a bool.")
        self.resting_supersample = resting_supersample

        self.environment_quality = environment_quality
        if environment_quality not in ("low", "medium", "high"):
            raise ValueError("environment_quality must be low, medium, or high.")
        self.environment = _environment_model(environment, environment_quality) if environment is not None else None
        self.environment_fallback = None
        self.reflection_probes = tuple(reflection_probes)
        if len(self.reflection_probes) > 2 or any(not isinstance(i, GLTFReflectionProbe) for i in self.reflection_probes):
            raise ValueError("reflection_probes must contain at most two GLTFReflectionProbe objects.")
        self.reflection_models = tuple(_environment_model(i.environment, environment_quality) for i in self.reflection_probes)

    def _reset_resting(self):
        self._resting_input = None
        self._resting_since = None
        self._resting_color = None
        self._resting_depth = None
        self._resting_generation = None
        self._resting_count = 0

    def _duplicate(self, args):
        child = self.child._duplicate(args)
        if child is self.child:
            return self
        child._unique()
        rv = self._copy(args)
        rv.child = child
        rv._duplicatable = False
        if isinstance(rv, GLTFScene):
            rv._reset_resting()
        return rv

    def _in_current_store(self):
        child = self.child._in_current_store()
        if child is self.child:
            return self
        rv = self._copy()
        rv.child = child
        rv._duplicatable = child._duplicatable
        if isinstance(rv, GLTFScene):
            rv._reset_resting()
        return rv

    def _resting_scene(self, source, scene, st, need_depth=False):
        loader = getattr(renpy.display.draw, "texture_loader", None)
        gen = loader.generation if loader is not None else 0
        stale = (
            self._resting_generation != gen
            or (self._resting_color is not None and getattr(self._resting_color, "killed", False))
            or (need_depth and (self._resting_depth is None or getattr(self._resting_depth, "killed", False)))
        )
        if stale or self._resting_input is not source or self._resting_since is None or st < self._resting_since:
            self._resting_input = source
            self._resting_since = st
            self._resting_color = None
            self._resting_depth = scene
            self._resting_generation = gen
            self._resting_count = 0
            renpy.display.render.redraw(self, 0.12)
            return scene
        remaining = 0.12 - (st - self._resting_since)
        if remaining > 0.0001:
            self._resting_depth = scene
            renpy.display.render.redraw(self, remaining)
            return scene
        if self._resting_count < 4:
            size = scene.get_size()
            # The first four Halton (2, 3) pairs, centered about their mean.
            halton = ((0.5, 1 / 3), (0.25, 2 / 3), (0.75, 1 / 9), (0.125, 4 / 9))
            x, y = halton[self._resting_count]
            sample = Render(*size)
            sample.add_property("gltf_target", {"hdr": True, "mipmap": False})
            sample.add_shader("renpy.gltf.sample_jitter")
            sample.add_uniform("u_gltf_jitter_px", (x - 0.40625, y - 7 / 18))
            sample.blit(scene, (0, 0), focus=False)
            self._resting_count += 1
            color = Render(*size)
            color.blit(sample, (0, 0), focus=False)
            color.mesh = True
            color.add_property("mesh_oversample", False)
            color.add_property("gltf_target", {"hdr": True, "mipmap": self.mipmap})
            if self._resting_color is not None:
                color.add_shader("renpy.gltf.sample_average")
                color.add_uniform("u_gltf_sample_history", self._resting_color)
                color.add_uniform("u_gltf_sample_weight", 1 / self._resting_count)
            else:
                color.add_shader("renpy.texture")
            self._resting_color = color
            if self._resting_count < 4:
                renpy.display.render.redraw(self, 0)
        return self._resting_color

    def _apply_gtao(self, color, depth_uniforms):
        width, height = color.get_size()
        half_width, half_height = max(1, round(width / 2)), max(1, round(height / 2))
        occlusion = Render(half_width, half_height)
        occlusion.mesh = renpy.gl2.gl2mesh2.Mesh2.texture_rectangle(0, 0, half_width, half_height, 0, 0, 1, 1)
        occlusion.add_shader("renpy.geometry")
        occlusion.add_shader("renpy.gltf.gtao")
        occlusion.add_property("gltf_target", {"hdr": False, "msaa": 0, "mipmap": False})
        for name, value in depth_uniforms.items():
            occlusion.add_uniform(name, value)
        occlusion.add_uniform("u_gltf_gtao_radius", self.gtao_radius)
        occlusion.add_property("texture_wrap_gltf_scene_depth", (renpy.uguu.GL_CLAMP_TO_EDGE, renpy.uguu.GL_CLAMP_TO_EDGE))
        occlusion.add_property("texture_scaling_gltf_scene_depth", (renpy.uguu.GL_NEAREST, renpy.uguu.GL_NEAREST))
        shaded = Render(width, height)
        shaded.mesh = True
        shaded.blit(color, (0, 0), focus=False)
        shaded.add_property("mesh_oversample", False)
        shaded.add_property("gltf_target", {"hdr": True, "mipmap": self.mipmap, "msaa": 0})
        shaded.add_shader("renpy.gltf.scene_depth")
        shaded.add_shader("renpy.gltf.gtao_apply")
        for name, value in depth_uniforms.items():
            shaded.add_uniform(name, value)
        shaded.add_uniform("u_gltf_gtao_radius", self.gtao_radius)
        shaded.add_uniform("u_gltf_gtao", occlusion)
        shaded.add_property("texture_scaling_gltf_scene_depth", (renpy.uguu.GL_NEAREST, renpy.uguu.GL_NEAREST))
        shaded.add_property("texture_scaling_gltf_gtao", (renpy.uguu.GL_NEAREST, renpy.uguu.GL_NEAREST))
        return shaded

    def render(self, width, height, st, at):
        if renpy.mobile or renpy.emscripten:
            raise RuntimeError("GLTFScene lighting, shadows, and refraction are supported only on desktop.")
        profiler = getattr(renpy.display.draw, "gltf_profile", None)
        if profiler is not None:
            started = time.perf_counter()
        child = source = renpy.display.render.render(self.child, width, height, st, at)
        original_size = child.get_size()
        coverage, region = None, (0, 0, 1, 1)
        if self.refraction_margin:
            child, coverage, region = renpy.gl2.gltf.refraction_guard(child, self.refraction_margin)
        width, height = child.get_size()
        meshes, lights = renpy.gl2.gltf.collect_scene(child, width, height, self.import_lights)
        if coverage is not None and any(not record[5].get("gltf_camera_projection", False) for record in meshes):
            raise ValueError("Refraction margins require a camera projection transform.")
        if coverage is not None and len({(renpy.gl2.gltf.matrix_values(r[2]), renpy.gl2.gltf.matrix_values(r[3])) for r in meshes}) > 1:
            raise ValueError("Refraction margins require one shared camera view and projection.")
        lights.extend((light, light.position, light.direction) for light in self.lights)
        if any(self.light_color):
            light = renpy.gl2.gltf.GLTFLight("directional", direction=tuple(-i for i in self.light_direction),
                color=self.light_color, name="_directional")
            lights.insert(0, (light, light.position, light.direction))
        lights = [entry for entry in lights if entry[0].intensity and any(entry[0].color)]
        scene = Render(width, height)
        scene_msaa = 0 if self.transparency_layers else self.msaa
        if self.alpha_to_coverage and scene_msaa:
            scene.add_property("gltf_alpha_to_coverage", True)
        if coverage is not None:
            scene.add_property("gltf_pixel_resolution", True)
            scene.add_property("gltf_target", {"hdr": True, "depth_texture": True,
                "gltf_depth_required": True, "mipmap": self.mipmap, "msaa": scene_msaa,
                "drawable_resolution": False})
        scene.add_property("gltf_refraction_batch", self.refraction_batch)
        scene.blit(child, (0, 0))
        scene.add_uniform("u_gltf_light_direction", self.light_direction)
        scene.add_uniform("u_gltf_linear", 1.0)
        scene.add_uniform("u_gltf_light_color", self.light_color)
        if self.shadow_cascades > 1:
            scene.add_shader("renpy.gltf.cascades")
        if self.physical_lighting:
            scene.add_shader("renpy.gltf.advanced_lighting")
        if self.shadows and self.shadow_softness:
            scene.add_shader("renpy.gltf.contact_soft_shadows")
            scene.add_uniform("u_gltf_shadow_softness", self.shadow_softness)
        for name, value in renpy.gl2.gltf.light_uniforms(lights, self.meters_per_unit).items():
            scene.add_uniform(name, value)
        shadow_plan = {} if self.colored_shadows and self.shadows and self.transmission else None
        shadow_atlas, shadow_uniforms = renpy.gl2.gltf.shadow_uniforms(
            meshes, lights, self.shadow_size, self.shadow_bias, self.meters_per_unit, self.shadows, self.transmission,
            renpy.display.draw.texture_loader.shadow_cache if self.shadow_cache else None, self,
            cascades=self.shadow_cascades, distance=self.shadow_distance, plan=shadow_plan)
        scene.add_uniform("u_gltf_shadow", shadow_atlas)
        for name, value in shadow_uniforms.items():
            scene.add_uniform(name, value)
        scene.add_property("texture_wrap_gltf_shadow", (renpy.uguu.GL_CLAMP_TO_EDGE, renpy.uguu.GL_CLAMP_TO_EDGE))
        scene.add_property("texture_scaling_gltf_shadow", (renpy.uguu.GL_NEAREST, renpy.uguu.GL_NEAREST))
        if shadow_plan is not None:
            glass = renpy.gl2.gltf.glass_shadows(meshes, shadow_plan, shadow_atlas, self.meters_per_unit,
                renpy.display.draw.texture_loader.shadow_cache if self.shadow_cache else None, self)
            scene.add_shader("renpy.gltf.colored_shadows")
            scene.add_uniform("u_gltf_glass_color", glass)
            scene.add_uniform("u_gltf_glass_depth", glass)
            scene.add_property("texture_scaling_gltf_glass_color", (renpy.uguu.GL_NEAREST, renpy.uguu.GL_NEAREST))
            scene.add_property("texture_scaling_gltf_glass_depth", (renpy.uguu.GL_NEAREST, renpy.uguu.GL_NEAREST))
            if self.caustics:
                caustic = renpy.gl2.gltf.caustic_shadows(meshes, shadow_plan, shadow_atlas, glass, self.meters_per_unit,
                    renpy.display.draw.texture_loader.shadow_cache if self.shadow_cache else None, self)
                scene.add_shader("renpy.gltf.caustics")
                scene.add_uniform("u_gltf_caustics", caustic)
                scene.add_property("texture_scaling_gltf_caustics", (renpy.uguu.GL_LINEAR, renpy.uguu.GL_LINEAR))
        refractive = self.transmission and any(record[5].get("gltf_transmission", False) for record in meshes)
        scene.add_uniform("u_gltf_transmission_enabled", float(refractive))
        if refractive and not self.transparency_layers:
            background = Render(width, height)
            background.add_property("depth", True)
            background.add_property("gltf_target", {"hdr": True, "depth_texture": True,
                "gltf_depth_required": True, "mipmap": True, "drawable_resolution": coverage is None})
        else:
            background = render_for_texture(_unoptimized_null("#0000"), 1, 1, st, at)
        scene.add_uniform("u_gltf_background", background)
        scene.add_uniform("u_gltf_background_depth", background)
        scene.add_property("texture_wrap_gltf_background", (renpy.uguu.GL_CLAMP_TO_EDGE, renpy.uguu.GL_CLAMP_TO_EDGE))
        scene.add_property("texture_wrap_gltf_background_depth", (renpy.uguu.GL_CLAMP_TO_EDGE, renpy.uguu.GL_CLAMP_TO_EDGE))
        scene.add_property("texture_scaling_gltf_background_depth", (renpy.uguu.GL_NEAREST, renpy.uguu.GL_NEAREST))
        scene.add_uniform("u_gltf_environment_intensity", self.environment_intensity if self.environment or self.reflection_probes else 0.0)
        scene.add_uniform("u_gltf_environment_rotation", math.radians(self.environment_rotation))
        scene.add_property("hdr", True)
        scene.add_property("mipmap", False)
        scene.add_property("drawable_resolution", False)
        scene.add_property("texture_wrap_tex_environment", (renpy.uguu.GL_CLAMP_TO_EDGE, renpy.uguu.GL_CLAMP_TO_EDGE))
        scene.add_property("texture_scaling_tex_environment", (renpy.uguu.GL_LINEAR, renpy.uguu.GL_LINEAR))
        if self.environment is not None or self.reflection_probes or any("renpy.gltf.sheen" in record[0].shaders for record in meshes):
            model = self.environment or self.environment_fallback
            if model is None:
                model = self.environment_fallback = _environment_model(
                    renpy.display.im.Null("#000"), self.environment_quality)
            if self.reflection_probes:
                cache = renpy.display.draw.texture_loader.environment_cache
                owner = cache.owner(cache)
                signature = tuple(_environment_signature(i) for i in (model,) + self.reflection_models)
                environment = cache.get(owner, ("atlas", signature), signature)
                if environment is None:
                    maps = [_environment_render(i, st, at, shared_lookup=True) for i in (model,) + self.reflection_models]
                    environment = Render(model.size[0] * len(maps), model.size[1])
                    for i, image in enumerate(maps):
                        environment.blit(image, (model.size[0] * i, 0))
                    environment.add_property("gltf_target", {"hdr": True, "mipmap": False, "drawable_resolution": False})
                    environment.add_property("gltf_target_store", (cache, (cache.epoch, owner, ("atlas", signature), signature)))
            else:
                environment = _environment_render(model, st, at)
        else:
            environment = render_for_texture(_unoptimized_null("#000"), 1, 1, st, at)
        scene.add_uniform("u_tex_environment", environment)
        scene.add_uniform("u_gltf_environment_pages", float(1 + len(self.reflection_probes)))
        scene.add_uniform("u_gltf_probe_count", float(len(self.reflection_probes)))
        probes = self.reflection_probes + (None,) * (2 - len(self.reflection_probes))
        scene.add_uniform("u_gltf_probe_min", tuple((*p.box_min, p.fade) if p else (0, 0, 0, 0) for p in probes))
        scene.add_uniform("u_gltf_probe_max", tuple((*p.box_max, p.intensity) if p else (0, 0, 0, 0) for p in probes))
        scene.add_uniform("u_gltf_probe_origin", tuple((*p.position, math.radians(p.rotation)) if p else (0, 0, 0, 0) for p in probes))

        if self.transparency_layers and any(record[5].get("transparent", False) for record in meshes):
            scene = renpy.gl2.gltf.peeled_scene(scene, meshes, self.transparency_layers, refractive)

        color = scene
        gtao = self.gtao_radius > 0 and not (refractive or coverage is not None or self.transparency_layers)
        if self.depth_output or gtao:
            projection = meshes[0][3] if meshes else Matrix.texture_projection(width, height)
            if any(renpy.gl2.gltf.matrix_values(record[3]) != renpy.gl2.gltf.matrix_values(projection) for record in meshes):
                if self.depth_output:
                    raise ValueError("GLTFScene depth output requires one shared camera projection.")
                gtao = False
        if self.resting_supersample and not (refractive or coverage is not None or self.transparency_layers):
            color = self._resting_scene(source, scene, st, need_depth=self.depth_output or gtao)
        elif self._resting_input is not None:
            self._reset_resting()
        if self.depth_output or gtao:
            depth_source = self._resting_depth if (color is not scene and self._resting_depth is not None) else scene
            if depth_source is scene:
                scene.add_property("gltf_target", {"hdr": True, "depth_texture": True,
                    "gltf_depth_required": True, "mipmap": self.mipmap, "msaa": scene_msaa,
                    "drawable_resolution": coverage is None})
            depth_uniforms = {
                "u_gltf_scene_depth": depth_source,
                "u_gltf_depth_inverse": projection.inverse(),
                "u_gltf_depth_perspective": float(abs(projection.wdz) > 0.000001),
                "u_gltf_depth_scale": self.meters_per_unit,
            }
            if gtao:
                color = self._apply_gtao(color, depth_uniforms)
        rv = Render(*original_size)
        rv.blit(color, (0, 0), focus=coverage is None and color is scene)
        if coverage is not None or color is not scene:
            # Cropped or accumulated output still gets focus from the original child.
            rv.depends_on(source, focus=True)
        rv.mesh = True
        rv.add_shader("renpy.gltf.output")
        if coverage is not None:
            rv.add_shader("renpy.gltf.guard")
            rv.add_uniform("u_gltf_output_mask", coverage)
            rv.add_uniform("u_gltf_output_region", region)
            rv.add_property("texture_scaling_gltf_output_mask", (renpy.uguu.GL_NEAREST, renpy.uguu.GL_NEAREST))
        rv.add_uniform("u_gltf_exposure", self.exposure)
        rv.add_uniform("u_gltf_tone_mapping", float(_GLTF_TONE_MAPPERS.index(self.tone_mapping)))
        rv.add_property("hdr", True)
        rv.add_property("mipmap", self.mipmap)
        if scene_msaa and color is scene:
            rv.add_property("msaa", scene_msaa)
        if self.mipmap:
            rv.add_property("texture_scaling_tex0", (renpy.uguu.GL_LINEAR, renpy.uguu.GL_LINEAR_MIPMAP_LINEAR))
        if refractive:
            rv.add_property("depth_texture", True)
            rv.add_property("gltf_depth_required", True)
        if refractive or coverage is not None:
            # Refraction copies and guard regions are sized in drawable pixels, so can't be oversampled.
            rv.add_property("mesh_oversample", False)
        rv.add_property("gltf_scene", True)
        if self.depth_output:
            rv.add_shader("renpy.gltf.scene_depth")
            for name, value in depth_uniforms.items():
                rv.add_uniform(name, value)
            if color is not scene:
                rv.add_uniform("u_gltf_scene_color", color)
            # Shaders above the scene map a_tex_coord through this onto a guarded depth texture.
            rv.add_uniform("u_gltf_output_region", region)
            rv.add_property("texture_wrap_gltf_scene_depth", (renpy.uguu.GL_CLAMP_TO_EDGE, renpy.uguu.GL_CLAMP_TO_EDGE))
            rv.add_property("texture_scaling_gltf_scene_depth", (renpy.uguu.GL_NEAREST, renpy.uguu.GL_NEAREST))
        if profiler is not None:
            profiler.record("scene_prepare", time.perf_counter() - started)
        return rv

    def visit(self):
        return [self.child] + ([self.environment] if self.environment is not None else
            [self.environment_fallback] if self.environment_fallback is not None else []) + list(self.reflection_models)

    def event(self, ev, x, y, st):
        return self.child.event(ev, x, y, st)

    def _handles_event(self, event):
        return self.child._handles_event(event)

    def predict_shaders(self, shaders):
        output = ("renpy.gltf.output",) + (("renpy.gltf.guard",) if self.refraction_margin else ())
        output += ("renpy.gltf.scene_depth",) if self.depth_output else ()
        renpy.gl2.gl2shadercache.predict_shader(shaders + output)
        if self.resting_supersample:
            renpy.gl2.gl2shadercache.predict_shader(("renpy.gltf.sample_average",))
        if self.gtao_radius:
            renpy.gl2.gl2shadercache.predict_shader(("renpy.gltf.gtao",))
            renpy.gl2.gl2shadercache.predict_shader(("renpy.gltf.scene_depth", "renpy.gltf.gtao_apply"))
        # Environment maps and shadow tiles draw in their own targets, without the scene's inherited parts.
        if self.environment is not None or self.environment_fallback is not None or self.reflection_probes:
            renpy.gl2.gl2shadercache.predict_shader(("renpy.gltf.environment",))
        if self.shadows:
            renpy.gl2.gl2shadercache.predict_shader(("renpy.gltf.shadow",))
            renpy.gl2.gl2shadercache.predict_shader(("renpy.gltf.shadow_opaque",))
            renpy.gl2.gl2shadercache.predict_shader(("renpy.gltf.shadow_opaque_radial",))
            renpy.gl2.gl2shadercache.predict_shader(("renpy.gltf.shadow_copy",))
        inherited = ("renpy.gltf.cascades",) if self.shadow_cascades > 1 else ()
        if self.physical_lighting:
            inherited += ("renpy.gltf.advanced_lighting",)
        if self.shadows and self.shadow_softness:
            inherited += ("renpy.gltf.contact_soft_shadows",)
        if self.colored_shadows and self.shadows and self.transmission:
            inherited += ("renpy.gltf.colored_shadows",)
            renpy.gl2.gl2shadercache.predict_shader(("renpy.gltf.shadow", "renpy.gltf.shadow_glass"))
            renpy.gl2.gl2shadercache.predict_shader(("renpy.gltf.depth_copy",))
            if self.caustics:
                inherited += ("renpy.gltf.caustics",)
                renpy.gl2.gl2shadercache.predict_shader(("renpy.gltf.shadow", "renpy.gltf.shadow_glass", "renpy.gltf.caustic_data"))
                renpy.gl2.gl2shadercache.predict_shader(("renpy.gltf.caustic_scatter",))
        if self.transparency_layers:
            renpy.gl2.gl2shadercache.predict_shader(("renpy.gltf.peel_depth",))
            renpy.gl2.gl2shadercache.predict_shader(("renpy.gltf.depth_copy",))
            inherited += ("renpy.gltf.peel_color",)
        else:
            if self.msaa and self.alpha_to_coverage:
                inherited += ("renpy.gltf.alpha_to_coverage",)
            if self.resting_supersample and not self.refraction_margin:
                inherited += ("renpy.gltf.sample_jitter",)
        if self.refraction_margin:
            renpy.gl2.gl2shadercache.predict_shader(("renpy.gltf.coverage",))
        return inherited


class GLTFDepthOfField(Displayable):
    """
    :doc: assimp

    Depth-aware blur of a :class:`GLTFScene` constructed with
    ``depth_output=True``. Filtering takes place in linear HDR before
    exposure and tone mapping. Place UI outside this displayable.

    `child`
        The scene, or an image name resolving to that scene. All scene
        geometry must use one shared camera projection.

    `focus_distance`
        Positive distance from the camera in meters, using the scene's
        ``meters_per_unit``. The default is 5 meters.

    `focus_range`
        Positive distance in meters over which blur reaches ``max_blur``.
        The default is 1 meter.

    `max_blur`
        Maximum blur radius in drawable pixels, from 0 to 32 (default 8).
        Zero reproduces the ordinary scene output. The 16-sample gather
        rejects closer surfaces at depth discontinuities; it approximates
        defocus and does not trace a physical camera aperture.

    `mode`
        ``"blur"`` (default) uses a 16-sample depth-gated gather.
        ``"painterly"`` combines a foreground-safe mip pre-blur with
        hexagonal per-channel brush dilation in linear HDR; pair with
        ``GLTFScene(..., depth_output=True, mipmap=True)`` for smooth
        high-radius brushwork.
        ``"layered"`` separates far blur from near blur so defocused
        foreground can soften across the silhouette of what it occludes.
        ``"layered_painterly"`` aligns those blur samples with local edges.
    """

    focus_distance = 5.0
    focus_range = 1.0
    max_blur = 8.0
    mode = "blur"

    def __init__(self, child, *, focus_distance=5.0, focus_range=1.0, max_blur=8.0, mode="blur", **properties):
        super().__init__(**properties)
        self.child = renpy.easy.displayable(child)
        self._duplicatable, self._save_target = self.child._duplicatable, self.child._save_target
        self.focus_distance = renpy.gl2.gltf.number(focus_distance, "focus_distance", 0.000001)
        self.focus_range = renpy.gl2.gltf.number(focus_range, "focus_range", 0.000001)
        self.max_blur = renpy.gl2.gltf.number(max_blur, "max_blur", 0, 32)
        if mode not in ("blur", "painterly", "layered", "layered_painterly"):
            raise ValueError('mode must be "blur", "painterly", "layered", or "layered_painterly".')
        self.mode = mode

    _duplicate = GLTFScene._duplicate
    _in_current_store = GLTFScene._in_current_store
    event = GLTFScene.event
    _handles_event = GLTFScene._handles_event

    def render(self, width, height, st, at):
        # Image references wrap their target's render, hiding the scene's depth uniforms.
        source = renpy.display.render.render(self.child._target(), width, height, st, at)
        uniforms = source.uniforms or {}
        scene = uniforms.get("u_gltf_scene_depth")
        if scene is None:
            raise ValueError("GLTFDepthOfField requires a GLTFScene with depth_output=True.")
        rv = Render(*source.get_size())
        rv.depends_on(source, focus=True)
        color = uniforms.get("u_gltf_scene_color", scene)
        depth_uniforms = ("u_gltf_scene_depth", "u_gltf_depth_inverse", "u_gltf_depth_perspective", "u_gltf_depth_scale")
        focus = (self.focus_distance, self.focus_range, self.max_blur)
        guarded = "u_gltf_output_mask" in uniforms
        if self.mode.startswith("layered") and self.max_blur > 0:
            far = Render(*color.get_size())
            far.blit(color, (0, 0), focus=False)
            far.mesh = True
            far.add_shader("renpy.gltf.scene_depth")
            far.add_shader("renpy.gltf.dof_far")
            for name in depth_uniforms:
                far.add_uniform(name, uniforms[name])
            far.add_uniform("u_gltf_dof_focus", focus)
            far.add_uniform("u_gltf_dof_brush", float(self.mode == "layered_painterly"))
            far.add_property("mesh_oversample", False)
            far.add_property("gltf_target", {"hdr": True, "mipmap": False, "drawable_resolution": not guarded})
            far.add_property("texture_wrap_gltf_scene_depth", (renpy.uguu.GL_CLAMP_TO_EDGE, renpy.uguu.GL_CLAMP_TO_EDGE))
            far.add_property("texture_scaling_gltf_scene_depth", (renpy.uguu.GL_NEAREST, renpy.uguu.GL_NEAREST))
            rv.blit(far, (0, 0), focus=False)
            rv.add_uniform("u_gltf_dof_source", color)
            rv.add_uniform("u_gltf_dof_brush", float(self.mode == "layered_painterly"))
            shader = "renpy.gltf.dof_near"
        else:
            rv.blit(color, (0, 0), focus=False)
            shader = "renpy.gltf.dof_painterly" if self.mode == "painterly" else "renpy.gltf.dof"
        rv.mesh = True
        rv.add_shader(shader)
        if self.mode == "painterly":
            rv.add_property("texture_scaling_tex0", (renpy.uguu.GL_LINEAR, renpy.uguu.GL_LINEAR_MIPMAP_LINEAR))
        if source.properties is not None and "mesh_oversample" in source.properties:
            rv.add_property("mesh_oversample", source.properties["mesh_oversample"])
        rv.add_shader("renpy.gltf.scene_depth")
        if guarded:
            rv.add_shader("renpy.gltf.guard")
            rv.add_uniform("u_gltf_output_mask", source.uniforms["u_gltf_output_mask"])
            rv.add_uniform("u_gltf_output_region", source.uniforms["u_gltf_output_region"])
            rv.add_property("texture_scaling_gltf_output_mask", (renpy.uguu.GL_NEAREST, renpy.uguu.GL_NEAREST))
        for name in depth_uniforms:
            rv.add_uniform(name, uniforms[name])
        rv.add_uniform("u_gltf_dof_focus", focus)
        rv.add_uniform("u_gltf_exposure", source.uniforms["u_gltf_exposure"])
        rv.add_uniform("u_gltf_tone_mapping", source.uniforms["u_gltf_tone_mapping"])
        rv.add_property("texture_wrap_gltf_scene_depth", (renpy.uguu.GL_CLAMP_TO_EDGE, renpy.uguu.GL_CLAMP_TO_EDGE))
        rv.add_property("texture_scaling_gltf_scene_depth", (renpy.uguu.GL_NEAREST, renpy.uguu.GL_NEAREST))
        rv.add_property("gltf_pass", "depth_of_field")
        rv.add_property("gltf_scene", True)
        return rv

    def visit(self):
        return [self.child]

    def predict_shaders(self, shaders):
        if self.mode.startswith("layered") and self.max_blur > 0:
            renpy.gl2.gl2shadercache.predict_shader(("renpy.gltf.dof_far", "renpy.gltf.scene_depth"))
            shader = "renpy.gltf.dof_near"
        else:
            shader = "renpy.gltf.dof_painterly" if self.mode == "painterly" else "renpy.gltf.dof"
        renpy.gl2.gl2shadercache.predict_shader(shaders + (shader, "renpy.gltf.scene_depth"))
        child = self.child._target()
        if getattr(child, "refraction_margin", 0):
            renpy.gl2.gl2shadercache.predict_shader(shaders + (shader, "renpy.gltf.scene_depth", "renpy.gltf.guard"))
        return ()


def reset_predict():
    """Clear per-tick predicted models at interaction start so skipped interactions don't leak."""

    global new_predicted
    global _post_predict_set

    new_predicted = {}
    _post_predict_set = None
    _late_rendered.clear()


def finish_predict():
    """
    Called to finish the prediction process.
    """

    global predicted
    global new_predicted
    global _post_predict_set
    global _predict_generation
    global _preload_order
    global _preload_cursor
    global _preload_key

    changed = predicted is None or list(new_predicted) != list(predicted)
    _post_predict_set = {}
    predicted, new_predicted = new_predicted, _post_predict_set
    _late_rendered.clear()
    if changed:
        with cache_lock:
            _predict_generation += 1
            _preload_order = None
            _preload_cursor = 0
            _preload_key = None
        renpy.display.im.cache.start_prediction()


def preload():
    """
    Called to preload predicted models.
    """

    global _preload_order
    global _preload_cursor
    global _preload_key

    if predicted is None:
        return

    active = list(predicted)
    # Keep models rendered this tick until finish_predict() rotates new_predicted into predicted.
    predicted_keys = (
        { i.cache_key for i in active }
        | { i.cache_key for i in list(new_predicted) }
        | { i.cache_key for i in list(_late_rendered) }
    )

    with cache_lock:
        budget = max(0, renpy.config.gltf_model_cache_size_mb) * 1024 * 1024
        inactive = [i for i in cache if i not in predicted_keys]
        retained = sum(cache[i].memory_size for i in inactive)
        for i in inactive:
            if budget and retained <= budget:
                break
            retained -= cache[i].memory_size
            del cache[i]

    pool = renpy.display.im.cache.get_decode_pool() if loader is None else None
    if pool is not None:
        ordered = [i for i in active if isinstance(i, GLTFModel)]
        im_time = getattr(renpy.display.im.cache, "time", 0)
        misses = {}
        with cache_lock:
            pass_key = (im_time, _predict_generation, tuple(ordered))
            if _preload_key != pass_key:
                _preload_key = pass_key
                _preload_order = [(i, i.cache_key) for i in ordered]
                _preload_cursor = 0
            for i in ordered:
                key = i.cache_key
                if key not in cache and key not in _async_loading and key not in loading:
                    misses.setdefault(key, []).append(i)
            for key in misses:
                _async_loading.add(key)
                _async_ordered_keys.add(key)

        for key, models in misses.items():
            try:
                pool.submit(_async_load_models, models, key)
            except RuntimeError:
                with cache_lock:
                    _async_loading.discard(key)
                    _async_ordered_keys.discard(key)
        _flush_ordered_preloads()
        return

    for i in active:
        data = i.load()
        _enqueue_loaded_model_assets((i,), data)
        # Instances sharing an import differ in texture overrides, so a cache hit still preloads its own.
        for d in i._prepared(data)[3]:
            renpy.display.im.cache.preload_image(d)


cdef public SDL_IOStream *assimp_load(const char *filename) nogil:
    """
    Loads the model from the given filename.
    """

    with gil:

        # A Python exception can't cross this C callback, so undecodable names fail as missing files.
        fn = filename.decode("utf-8", "replace")

        try:
            active = getattr(_thread_loader, "current", None) or loader
            if active is not None and (active.import_file is not None or active.import_data is not None) and fn.replace("\\", "/") == active.filename.replace("\\", "/"):
                if active.import_file is not None:
                    return IOFileLike(_ImportFileView(active.import_file)).take()
                import io
                f = io.BytesIO(active.import_data)
            else:
                f = renpy.loader.load(_local_file(fn))
            return open_io(f).take()
        except Exception as e:
            renpy.display.log.write("Unable to load Assimp file %r: %s", fn, e)

    return NULL
