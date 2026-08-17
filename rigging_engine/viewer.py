from __future__ import annotations
import ctypes
import math
import os
import json
from typing import Any, Callable
import numpy as np
import pyglet
from pyglet.gl import *
from pyglet.graphics.shader import Shader, ShaderProgram
from PIL import Image
import io

from .gltf_exporter import load_glb, BONE_HIERARCHY
from .config import unity_bone_name as _unity_bone_name

# Texture wrap mode for the baked character atlas. CLAMP_TO_EDGE is required so
# UV coordinates at a packed-island edge never wrap to the opposite edge of the
# atlas (which would pull a different body part's texels across the seam and show
# a one-sided leg/foot split under GL_REPEAT).
TEXTURE_WRAP_MODE = GL_CLAMP_TO_EDGE

VERT_SHADER_SRC = """
#version 330 core
layout(location = 0) in vec3 in_pos;
layout(location = 1) in vec3 in_nrm;
layout(location = 2) in vec2 in_uv;
layout(location = 3) in vec3 in_vcolor;
uniform mat4 u_mvp;
uniform mat4 u_model;
uniform int u_has_uv;
uniform int u_has_vcolor;
out vec3 v_normal;
out vec3 v_pos;
out vec2 v_uv;
out vec3 v_vcolor;
void main() {
    vec4 world = u_model * vec4(in_pos, 1.0);
    v_pos = world.xyz;
    v_normal = normalize(mat3(u_model) * in_nrm);
    v_uv = in_uv;
    v_vcolor = in_vcolor;
    gl_Position = u_mvp * vec4(in_pos, 1.0);
}
"""

FRAG_SHADER_SRC = """
#version 330 core
in vec3 v_normal;
in vec3 v_pos;
in vec2 v_uv;
in vec3 v_vcolor;
    uniform vec3 u_light_dir;
    uniform vec3 u_light2_dir;
    uniform vec3 u_color;
    uniform vec3 u_view_dir;
    uniform vec3 u_rim_color;
    uniform vec3 u_emissive;
    uniform float u_specular;
    uniform float u_is_skin;
    uniform int u_has_uv;
    uniform int u_has_vcolor;
    uniform int u_has_normal;
    uniform sampler2D u_tex;
    uniform sampler2D u_normal_tex;
    out vec4 frag_color;
    void main() {
        vec3 n = normalize(v_normal);
        // Approximate tangent space from screen-space derivatives of position/uv
        // so we can apply the tangent-space normal map without precomputed tangents.
        if (u_has_normal == 1 && u_has_uv == 1) {
            vec3 dpdx = dFdx(v_pos);
            vec3 dpdy = dFdy(v_pos);
            vec2 duvdx = dFdx(v_uv);
            vec2 duvdy = dFdy(v_uv);
            vec3 dpdu = duvdx.x * dpdx + duvdx.y * dpdy;
            vec3 dpdv = duvdy.x * dpdx + duvdy.y * dpdy;
            float invmax = inversesqrt(max(dot(dpdu, dpdu), dot(dpdv, dpdv)));
            vec3 tangent = normalize(dpdu * invmax);
            vec3 bitangent = normalize(dpdv * invmax);
            vec3 map_n = texture(u_normal_tex, v_uv).rgb * 2.0 - 1.0;
            n = normalize(n + (map_n.x * tangent + map_n.y * bitangent + map_n.z * n) * 0.6);
        }
        vec3 V = normalize(u_view_dir - v_pos);

        // Key light (warm) + fill light (cool, opposite side) for a 3/4-game look.
        vec3 L1 = normalize(u_light_dir);
        vec3 L2 = normalize(u_light2_dir);
        float ndl1 = dot(n, L1);
        float ndl2 = dot(n, L2);

        // Wrap diffuse on the key light (soft terminator → SSS-ish skin / toon).
        float wrap = max((ndl1 + 0.4) / 1.4, 0.0);
        float key = mix(max(ndl1, 0.0), wrap, u_is_skin) * 0.85;
        float fill = max(ndl2, 0.0) * 0.30;   // cool bounce from the other side

        // Hemisphere ambient: sky from above, ground bounce from below → the
        // character no longer reads as floating in a flat void.
        float hemi = 0.5 + 0.5 * n.y;
        vec3 ambient = mix(vec3(0.18, 0.19, 0.24), vec3(0.32, 0.31, 0.30), hemi);

        float diff = key + fill;
        vec3 light = ambient + diff;

        // Fresnel rim — bright silhouette edge (game toon look).
        float rim = pow(1.0 - max(dot(n, V), 0.0), 3.0);

        // Specular lobe (Blinn-Phong) for wet/cloth glints.
        vec3 H = normalize(L1 + V);
        float spec = pow(max(dot(n, H), 0.0), 32.0) * u_specular;

        // Subsurface tint: warm glow where the key light wraps (fleshy, not plastic).
        vec3 sss = vec3(0.55, 0.18, 0.14) * max(wrap * wrap, 0.0) * u_is_skin;

        vec3 base = u_color;
        if (u_has_uv == 1) {
            vec4 tex_color = texture(u_tex, v_uv);
            base = mix(base, tex_color.rgb, tex_color.a);
        }
        if (u_has_vcolor == 1) {
            base = mix(base, v_vcolor, 0.7);
        }
        vec3 col = base * light + sss + spec * vec3(1.0) + rim * u_rim_color;
        col += u_emissive;
        frag_color = vec4(col, 1.0);
    }
    """

LINE_VERT_SRC = """
#version 330 core
layout(location = 0) in vec3 in_pos;
uniform mat4 u_mvp;
void main() {
    gl_Position = u_mvp * vec4(in_pos, 1.0);
}
"""

LINE_FRAG_SRC = """
#version 330 core
uniform vec3 u_color;
out vec4 frag_color;
void main() {
    frag_color = vec4(u_color, 1.0);
}
"""

OVERLAY_VERT_SRC = """
#version 330 core
layout(location = 0) in vec2 in_pos;
uniform mat4 u_proj;
void main() {
    gl_Position = u_proj * vec4(in_pos, 0.0, 1.0);
}
"""

OVERLAY_FRAG_SRC = """
#version 330 core
uniform vec4 u_color;
out vec4 frag_color;
void main() {
    frag_color = u_color;
}
"""


def _perspective(fov_y, aspect, near, far):
    f = 1.0 / math.tan(math.radians(fov_y) / 2.0)
    nf = 1.0 / (near - far)
    return np.array([
        [f/aspect, 0, 0, 0],
        [0, f, 0, 0],
        [0, 0, (far+near)*nf, 2*far*near*nf],
        [0, 0, -1, 0],
    ], dtype=float)


def _look_at(eye, target, up):
    fwd = target - eye
    fwd_norm = np.linalg.norm(fwd)
    if fwd_norm < 1e-8:
        return np.eye(4)
    fwd /= fwd_norm
    right = np.cross(fwd, up)
    rnorm = np.linalg.norm(right)
    if rnorm < 1e-8:
        right = np.array([1, 0, 0], dtype=float)
    else:
        right /= rnorm
    up = np.cross(right, fwd)
    m = np.eye(4)
    m[0, :3] = right
    m[1, :3] = up
    m[2, :3] = -fwd
    m[:3, 3] = -m[:3, :3] @ eye
    return m


def _accessor_data(gltf: dict, acc_idx: int, bin_data: bytes) -> np.ndarray:
    acc = gltf["accessors"][acc_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    offset = bv["byteOffset"] + acc.get("byteOffset", 0)
    comp_type = acc["componentType"]
    count = acc["count"]
    type_str = acc["type"]
    type_sizes = {5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4}
    comp_size = type_sizes[comp_type]
    num_comps = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}.get(type_str, 1)
    dtypes = {5120: "b", 5121: "B", 5122: "h", 5123: "H", 5125: "I", 5126: "f"}
    dt = dtypes[comp_type]
    raw = bin_data[offset : offset + count * num_comps * comp_size]
    return np.frombuffer(raw, dtype=dt).reshape(count, num_comps).copy()


class MeshGroup:
    def __init__(self, name: str, color: tuple[float, float, float], mat_idx: int = -1):
        self.name = name
        self.color = color
        self.mat_idx = mat_idx
        self.positions: np.ndarray = np.zeros((0, 3), dtype=float)
        self.normals: np.ndarray = np.zeros((0, 3), dtype=float)
        self.uvs: np.ndarray = np.zeros((0, 2), dtype=float)
        self.indices: np.ndarray = np.zeros(0, dtype=int)
        self.joints: np.ndarray = np.zeros((0, 4), dtype=int)
        self.weights: np.ndarray = np.zeros((0, 4), dtype=float)
        self.colors: np.ndarray = np.zeros((0, 3), dtype=float)
        self.flat_positions: np.ndarray = np.zeros(0, dtype=float)
        self.flat_normals: np.ndarray = np.zeros(0, dtype=float)
        self.flat_uvs: np.ndarray = np.zeros(0, dtype=float)
        self.flat_colors: np.ndarray = np.zeros(0, dtype=float)
        self.vao = GLuint()
        self.vbo_pos = GLuint()
        self.vbo_nrm = GLuint()
        self.vbo_uv = GLuint()
        self.vbo_vcolor = GLuint()
        self.vbo_idx = GLuint()
        self.index_count = 0
        self.tex_id = GLuint(0)
        self.texture_loaded = False
        self.normal_tex_id = GLuint(0)
        self.normal_loaded = False
        self.emissive: list[float] = [0.0, 0.0, 0.0]
        self.is_skin: float = 0.0
        self.specular: float = 0.25
        self.rim_color: list[float] = [0.4, 0.5, 0.7]


class SceneData:
    def __init__(self, gltf: dict, bin_data: bytes):
        self.gltf = gltf
        self.bin = bin_data
        self.mesh_groups: list[MeshGroup] = []
        self._bone_edit_rotations: dict[int, np.ndarray] = {}
        self.images: list[bytes] = []
        self.material_tex_index: list[int] = []
        self.material_normal_index: list[int] = []
        self._parse_nodes()
        self._parse_meshes()
        self._parse_images()
        self._parse_animation()

    def _parse_nodes(self):
        nodes_data = self.gltf.get("nodes", [])
        self.node_names = [n.get("name", f"node_{i}") for i, n in enumerate(nodes_data)]
        self.node_parents = [-1] * len(nodes_data)
        self.node_children: list[list[int]] = [[] for _ in nodes_data]
        for i, n in enumerate(nodes_data):
            for c in n.get("children", []):
                self.node_parents[c] = i
                self.node_children[i].append(c)
        self.node_transforms: list[np.ndarray] = []
        for n in nodes_data:
            if "matrix" in n:
                m = np.array(n["matrix"], dtype=float).reshape(4, 4).T
            else:
                t = n.get("translation", [0, 0, 0])
                r = n.get("rotation", [0, 0, 0, 1])
                s = n.get("scale", [1, 1, 1])
                m = np.eye(4)
                m[:3, 3] = t
                m[:3, :3] = _quat_to_mat(r)
                m[:3, 0] *= s[0]
                m[:3, 1] *= s[1]
                m[:3, 2] *= s[2]
            self.node_transforms.append(m)

    def _get_mesh_color(self, mesh_idx: int) -> tuple[float, float, float]:
        meshes_data = self.gltf.get("meshes", [])
        if mesh_idx >= len(meshes_data):
            return (0.7, 0.7, 0.8)
        mesh = meshes_data[mesh_idx]
        prims = mesh.get("primitives", [])
        if not prims:
            return (0.7, 0.7, 0.8)
        mat_idx = prims[0].get("material")
        if mat_idx is None:
            return (0.7, 0.7, 0.8)
        mats = self.gltf.get("materials", [])
        if mat_idx >= len(mats):
            return (0.7, 0.7, 0.8)
        pbr = mats[mat_idx].get("pbrMetallicRoughness", {})
        base_color = pbr.get("baseColorFactor", [0.7, 0.7, 0.8, 1.0])
        return (base_color[0], base_color[1], base_color[2])

    def _parse_meshes(self):
        mesh_nodes = [(i, n["mesh"]) for i, n in enumerate(self.gltf.get("nodes", [])) if "mesh" in n]
        if not mesh_nodes:
            return
        for node_idx, midx in mesh_nodes:
            name = self.node_names[node_idx] if node_idx < len(self.node_names) else f"mesh_{midx}"
            meshes_data = self.gltf.get("meshes", [])
            prim = meshes_data[midx].get("primitives", [{}])[0]
            mat_idx = prim.get("material", -1)
            color = self._get_mesh_color(midx)
            mg = MeshGroup(name, color, mat_idx)
            mesh = self.gltf["meshes"][midx]
            prim = mesh.get("primitives", [{}])[0]
            attrs = prim.get("attributes", {})
            if "POSITION" in attrs:
                mg.positions = _accessor_data(self.gltf, attrs["POSITION"], self.bin)
            if "NORMAL" in attrs:
                mg.normals = _accessor_data(self.gltf, attrs["NORMAL"], self.bin)
            if "JOINTS_0" in attrs:
                j = _accessor_data(self.gltf, attrs["JOINTS_0"], self.bin)
                mg.joints = j.astype(int)
            if "WEIGHTS_0" in attrs:
                mg.weights = _accessor_data(self.gltf, attrs["WEIGHTS_0"], self.bin)
            if "TEXCOORD_0" in attrs:
                mg.uvs = _accessor_data(self.gltf, attrs["TEXCOORD_0"], self.bin)
            if "COLOR_0" in attrs:
                c = _accessor_data(self.gltf, attrs["COLOR_0"], self.bin)
                if c.shape[1] >= 3:
                    mg.colors = c[:, :3].astype(float)
            # Viewer shading hints: skin wrap-diffuse + rim + specular + emissive.
            extras = prim.get("extras", {})
            if name in ("body", "face"):
                mg.is_skin = 1.0
            elif extras.get("is_skin"):
                mg.is_skin = float(extras["is_skin"])
            if extras.get("specular") is not None:
                mg.specular = float(extras["specular"])
            if extras.get("emissive"):
                mg.emissive = [float(extras["emissive"])] * 3
            # Fall back to the material's emissiveFactor if present (GLB path).
            if mat_idx >= 0:
                mats = self.gltf.get("materials", [])
                if mat_idx < len(mats):
                    ef = mats[mat_idx].get("emissiveFactor")
                    if ef:
                        mg.emissive = [float(ef[0]), float(ef[1]), float(ef[2])]
            if "indices" in prim:
                idx = _accessor_data(self.gltf, prim["indices"], self.bin).flatten()
                max_valid = mg.positions.shape[0]
                idx = idx[:len(idx) - len(idx) % 3]
                idx_tris = idx.reshape(-1, 3)
                valid = np.all(idx_tris < max_valid, axis=1)
                mg.indices = idx_tris[valid].flatten().astype(int)
            mg.flat_positions = mg.positions.flatten()
            mg.flat_normals = mg.normals.flatten()

            if mg.uvs.size > 0:
                mg.flat_uvs = mg.uvs.flatten()
            if mg.colors.size > 0:
                mg.flat_colors = mg.colors.flatten()
            mg.index_count = len(mg.indices)
            self.mesh_groups.append(mg)

    def _parse_images(self):
        images_data = self.gltf.get("images", [])
        bvs = self.gltf.get("bufferViews", [])
        for img in images_data:
            bvi = img.get("bufferView")
            if bvi is not None and bvi < len(bvs):
                bv = bvs[bvi]
                voff = bv.get("byteOffset", 0)
                vlen = bv.get("byteLength", 0)
                self.images.append(self.bin[voff:voff+vlen])
            else:
                self.images.append(b"")
        mats = self.gltf.get("materials", [])
        textures_data = self.gltf.get("textures", [])
        for mat in mats:
            pbr = mat.get("pbrMetallicRoughness", {})
            bct = pbr.get("baseColorTexture")
            if bct is not None:
                tex_idx = bct.get("index", -1)
                if 0 <= tex_idx < len(textures_data):
                    img_idx = textures_data[tex_idx].get("source", -1)
                    self.material_tex_index.append(img_idx)
                else:
                    self.material_tex_index.append(-1)
            else:
                self.material_tex_index.append(-1)
            nrm = mat.get("normalTexture")
            if nrm is not None:
                tex_idx = nrm.get("index", -1)
                if 0 <= tex_idx < len(textures_data):
                    self.material_normal_index.append(textures_data[tex_idx].get("source", -1))
                else:
                    self.material_normal_index.append(-1)
            else:
                self.material_normal_index.append(-1)
        self.inverse_bind_matrices: list[np.ndarray] = []
        self.skin_joint_nodes: list[int] = []
        self.skin_node_to_bone: dict[int, int] = {}
        skins = self.gltf.get("skins", [])
        if skins:
            skin = skins[0]
            ibm_data = _accessor_data(self.gltf, skin["inverseBindMatrices"], self.bin)
            jnodes = skin.get("joints", [])
            self.skin_joint_nodes = jnodes
            # Map each skin joint's NODE index back to its bone-order index (k),
            # so per-vertex joints (which store node indices) index M_all[k].
            self.skin_node_to_bone = {node_idx: k for k, node_idx in enumerate(jnodes)}
            self.inverse_bind_matrices = [ibm_data[i].reshape(4, 4) for i in range(ibm_data.shape[0])]

    def _parse_animation(self):
        self.anim_times: list[float] = []
        self.anim_rotations: dict[int, list[np.ndarray]] = {}
        self.anim_translations: dict[int, list[np.ndarray]] = {}
        anims = self.gltf.get("animations", [])
        if not anims:
            return
        anim = anims[0]
        for ch in anim.get("channels", []):
            sampler = anim["samplers"][ch["sampler"]]
            target_node = ch["target"]["node"]
            path = ch["target"]["path"]
            input_data = _accessor_data(self.gltf, sampler["input"], self.bin).flatten()
            output_data = _accessor_data(self.gltf, sampler["output"], self.bin)
            if not self.anim_times:
                self.anim_times = input_data.tolist()
            if path == "rotation":
                self.anim_rotations[target_node] = [output_data[i] for i in range(output_data.shape[0])]
            elif path == "translation":
                self.anim_translations[target_node] = [output_data[i] for i in range(output_data.shape[0])]

    def _update_group_skin(self, mg: MeshGroup, frame_idx: int):
        if mg.positions.size == 0 or mg.weights.size == 0 or not self.inverse_bind_matrices:
            return
        pos = mg.positions
        n = pos.shape[0]
        globals = self._compute_global_matrices(frame_idx)
        # Build skinning matrices only for skin joints
        M_all = np.array([
            globals[j] @ self.inverse_bind_matrices[i]
            for i, j in enumerate(self.skin_joint_nodes)
        ])
        p_h = np.column_stack([pos, np.ones(n)])
        skinned = np.zeros((n, 4), dtype=np.float64)
        for wi in range(4):
            j = mg.joints[:, wi]
            w = mg.weights[:, wi]
            # mg.joints stores NODE indices; map to bone-order indices for M_all.
            b = np.array([self.skin_node_to_bone.get(int(jj), -1) for jj in j], dtype=int)
            valid = (w >= 1e-6) & (b >= 0) & (b < len(self.skin_joint_nodes))
            v_idx = np.where(valid)[0]
            if len(v_idx) == 0:
                continue
            M_batch = M_all[b[v_idx]]
            w_v = w[v_idx]
            p_batch = p_h[v_idx]
            result = np.einsum('nij,nj->ni', M_batch, p_batch)
            skinned[v_idx] += w_v[:, None] * result
        pos_skinned = skinned[:, :3] / np.maximum(skinned[:, 3:4], 1e-8)
        mg.flat_positions = pos_skinned.flatten()
        idx = mg.indices
        if len(idx) >= 3:
            idx = idx[:len(idx) - len(idx) % 3]
        nrm = np.zeros_like(pos_skinned)
        v0 = pos_skinned[idx[0::3]]
        v1 = pos_skinned[idx[1::3]]
        v2 = pos_skinned[idx[2::3]]
        face_normals = np.cross(v1 - v0, v2 - v0)
        norms = np.linalg.norm(face_normals, axis=1, keepdims=True)
        mask = norms.squeeze(-1) > 1e-8
        face_normals[mask] /= norms[mask]
        tri_indices = idx.reshape(-1, 3)
        for k in range(3):
            np.add.at(nrm, tri_indices[:, k], face_normals)
        n_norms = np.linalg.norm(nrm, axis=1, keepdims=True)
        mask2 = n_norms.squeeze(-1) > 1e-8
        nrm[mask2] /= n_norms[mask2]
        mg.flat_normals = nrm.flatten()

    def _compute_global_matrices(self, frame_idx: int) -> list[np.ndarray]:
        num_nodes = len(self.node_names)
        local = [np.eye(4) for _ in range(num_nodes)]
        for ni in range(num_nodes):
            local[ni] = self.node_transforms[ni].copy()
            if ni in self.anim_rotations and frame_idx < len(self.anim_rotations[ni]):
                q = self.anim_rotations[ni][frame_idx]
                local[ni][:3, :3] = _quat_to_mat(q)
                local[ni][:3, 3] = self.node_transforms[ni][:3, 3]
            if ni in self.anim_translations and frame_idx < len(self.anim_translations[ni]):
                t = self.anim_translations[ni][frame_idx]
                local[ni][:3, 3] = t
            if ni in self._bone_edit_rotations:
                local[ni][:3, :3] = self._bone_edit_rotations[ni] @ local[ni][:3, :3]
        # Compose globals order-independently: the node list is NOT guaranteed to
        # be topologically sorted (e.g. the Mixamo rig JSON places leaf bones like
        # LeftToeBase at a low index while their ancestors sit at high indices). A
        # simple increasing-index pass would read a not-yet-computed (identity)
        # parent global and corrupt the whole subtree. Resolve each node via a
        # memoized walk up its parent chain instead.
        global_mats: list[np.ndarray | None] = [None] * num_nodes

        def _resolve(ni: int) -> np.ndarray:
            cached = global_mats[ni]
            if cached is not None:
                return cached
            parent = self.node_parents[ni]
            if parent >= 0:
                g = _resolve(parent) @ local[ni]
            else:
                g = local[ni]
            global_mats[ni] = g
            return g

        for ni in range(num_nodes):
            _resolve(ni)
        return global_mats

    def get_skeleton_points(self, frame_idx: int) -> np.ndarray:
        globals = self._compute_global_matrices(frame_idx)
        lines = []
        for ni in range(len(self.node_names)):
            if self.node_parents[ni] >= 0:
                p1 = globals[self.node_parents[ni]][:3, 3]
                p2 = globals[ni][:3, 3]
                lines.extend([p1[0], p1[1], p1[2], p2[0], p2[1], p2[2]])
        return np.array(lines, dtype=float)


def _quat_to_mat(q):
    x, y, z, w = q
    xx, yy, zz = x*x, y*y, z*z
    xy, xz, xw = x*y, x*z, x*w
    yz, yw, zw = y*z, y*w, z*w
    return np.array([
        [1 - 2*(yy + zz), 2*(xy - zw), 2*(xz + yw)],
        [2*(xy + zw), 1 - 2*(xx + zz), 2*(yz - xw)],
        [2*(xz - yw), 2*(yz + xw), 1 - 2*(xx + yy)],
    ], dtype=float)


def _mat_to_quat(m: np.ndarray) -> list[float]:
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0:
        s = 0.5 / math.sqrt(trace + 1.0)
        return [(m[2, 1] - m[1, 2]) * s, (m[0, 2] - m[2, 0]) * s, (m[1, 0] - m[0, 1]) * s, 0.25 / s]
    if m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        return [(m[1, 0] + m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s, s / 4.0]
    if m[1, 1] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        return [(m[1, 0] + m[0, 1]) / s, (m[2, 1] + m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, s / 4.0]
    s = 2.0 * math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
    return [(m[0, 2] + m[2, 0]) / s, (m[2, 1] + m[1, 2]) / s, (m[1, 0] - m[0, 1]) / s, s / 4.0]


def _euler_to_quat(rx: float, ry: float) -> np.ndarray:
    cx, sx = math.cos(rx * 0.5), math.sin(rx * 0.5)
    cy, sy = math.cos(ry * 0.5), math.sin(ry * 0.5)
    return np.array([
        [cy, 0, sy],
        [sx*sy, cx, -sx*cy],
        [-cx*sy, sx, cx*cy],
    ], dtype=float)


_DEFAULT_SUBMESH_COLORS: dict[str, tuple[float, float, float]] = {
    "body": (0.85, 0.65, 0.55),
    "clothing": (0.4, 0.4, 0.8),
    "face": (0.85, 0.65, 0.55),
    "hair": (0.1, 0.1, 0.1),
    "accessories": (0.6, 0.4, 0.2),
}


def _build_scene_from_submeshes(
    submeshes: list[dict[str, Any]],
    skeleton: tuple[dict[str, tuple[float, float, float]], dict[str, int]] | None = None,
    texture_pngs: list[dict[str, Any]] | None = None,
) -> SceneData:
    """Create a SceneData with one MeshGroup per sub-mesh — no file I/O.
    If skeleton is provided (rest_3d, node_indices), adds bone hierarchy nodes,
    inverse bind matrices, JOINTS_0/WEIGHTS_0 skinning data, and a skins entry.

    If *texture_pngs* is provided (list of ``{"kind": str, "data": bytes}`` for
    albedo/normal), each sub-mesh that carries UVs (``"uvs"`` key) gets a
    material referencing the embedded textures instead of flat vertex colors.
    """
    bin_chunks: list[bytes] = []
    bv_offset = 0
    gltf_nodes: list[dict] = [{"name": "Root", "children": []}]
    gltf_meshes: list[dict] = []
    gltf_accessors: list[dict] = []
    gltf_buffer_views: list[dict] = []
    gltf_materials: list[dict] = []
    gltf_skins: list[dict] = []
    skin_joint_nodes: list[int] = []
    ibm_flat: list[float] = []

    # ── add bone hierarchy nodes ──
    bone_start_idx = 1
    is_mixamo = False
    if skeleton is not None:
        rest_3d, node_indices = skeleton
        is_mixamo = any(k.startswith("mixamorig:") for k in rest_3d)

        if is_mixamo:
            # MakeHuman / Mixamo rig: 64 bones. Bone nodes are built from the
            # bundled rig hierarchy; mesh joints are already in node-index space
            # (no +1 offset needed, and Root is NOT a joint).
            from . import makehuman_assets as mh
            rig = mh.load_rig()
            bone_node_idx = {}
            for b in rig:
                name = b["name"]
                parent = b["parent"]
                head = list(b["head"])
                if parent is not None and parent in rest_3d:
                    pp = rest_3d[parent]
                    t = (head[0] - pp[0], head[1] - pp[1], head[2] - pp[2])
                else:
                    t = tuple(head)
                node = {"name": name, "translation": list(t), "children": []}
                gltf_nodes.append(node)
                bone_node_idx[name] = len(gltf_nodes) - 1
                skin_joint_nodes.append(len(gltf_nodes) - 1)
            for b in rig:
                if b["parent"] is not None and b["parent"] in bone_node_idx:
                    gltf_nodes[bone_node_idx[b["parent"]]]["children"].append(
                        bone_node_idx[b["name"]])
                else:
                    gltf_nodes[0]["children"].append(bone_node_idx[b["name"]])

            # World transforms + inverse bind matrices (dependency order).
            world: dict[str, np.ndarray] = {}
            remaining = list(rig)
            while remaining:
                progressed = False
                still = []
                for b in remaining:
                    name = b["name"]; parent = b["parent"]; head = np.array(b["head"], dtype=float)
                    if parent is None or parent not in rest_3d or parent in world:
                        if parent is None or parent not in rest_3d:
                            m = np.eye(4); m[:3, 3] = head
                        else:
                            local = np.eye(4)
                            ph = np.array(rest_3d[parent], dtype=float)
                            local[:3, 3] = head - ph
                            m = world[parent] @ local
                        world[name] = m
                        progressed = True
                    else:
                        still.append(b)
                if not progressed:
                    for b in still:
                        h = np.array(b["head"], dtype=float)
                        mm = np.eye(4); mm[:3, 3] = h
                        world[b["name"]] = mm
                    break
                remaining = still
            ibm_list = [np.linalg.inv(world[b["name"]]).astype(np.float32) for b in rig]
            for m in ibm_list:
                ibm_flat.extend(m.flatten().tolist())
            ibm_arr = np.array(ibm_flat, dtype=np.float32)
            ibm_bin = ibm_arr.tobytes()
            gltf_buffer_views.append({"buffer": 0, "byteOffset": bv_offset, "byteLength": len(ibm_bin)})
            gltf_accessors.append({
                "bufferView": len(gltf_buffer_views) - 1, "componentType": 5126,
                "count": len(rig), "type": "MAT4",
            })
            bv_offset += len(ibm_bin)
            bin_chunks.append(ibm_bin)
            gltf_skins.append({
                "inverseBindMatrices": len(gltf_accessors) - 1,
                "joints": skin_joint_nodes,
                "skeleton": skin_joint_nodes[0],
            })
        else:
            for bone_name, parent_name in BONE_HIERARCHY:
                pos = rest_3d.get(bone_name, (0.0, 0.0, 0.0))
                if parent_name is not None and parent_name in rest_3d:
                    pp = rest_3d[parent_name]
                    t = (pos[0] - pp[0], pos[1] - pp[1], pos[2] - pp[2])
                else:
                    t = pos
                node: dict[str, Any] = {"name": _unity_bone_name(bone_name), "translation": list(t), "children": []}
                gltf_nodes.append(node)
                bone_node_idx[bone_name] = len(gltf_nodes) - 1
                skin_joint_nodes.append(len(gltf_nodes) - 1)
            # Nest the hierarchy correctly so global transforms compose through the
            # real parent chain (a flat child-of-Root list would place every bone at
            # its offset from Root, displacing the skinned mesh at rest).
            for bone_name, parent_name in BONE_HIERARCHY:
                if parent_name is not None and parent_name in bone_node_idx:
                    gltf_nodes[bone_node_idx[parent_name]]["children"].append(
                        bone_node_idx[bone_name])
                else:
                    gltf_nodes[0]["children"].append(bone_node_idx[bone_name])

            n_bones = len(BONE_HIERARCHY)
            # compute global rest transforms for inverse bind matrices
            global_mats: list[np.ndarray] = []
            for i, (bone_name, parent_name) in enumerate(BONE_HIERARCHY):
                loc = np.eye(4, dtype=np.float64)
                pos = rest_3d.get(bone_name, (0.0, 0.0, 0.0))
                if parent_name is not None:
                    pp = rest_3d.get(parent_name, (0.0, 0.0, 0.0))
                    loc[:3, 3] = (pos[0] - pp[0], pos[1] - pp[1], pos[2] - pp[2])
                    pi = next(j for j, (b, _) in enumerate(BONE_HIERARCHY) if b == parent_name)
                    gm = global_mats[pi] @ loc
                else:
                    loc[:3, 3] = pos
                    gm = loc
                global_mats.append(gm)

            ibm_list = [np.linalg.inv(m).astype(np.float32) for m in global_mats]
            for m in ibm_list:
                # Stored row-major: the in-memory SceneData parses MAT4 accessors
                # row-major via reshape, so the parsed matrix must equal inv(gm)
                # exactly for M_all = global @ IBM to be identity at rest.
                ibm_flat.extend(m.flatten().tolist())

            ibm_arr = np.array(ibm_flat, dtype=np.float32)
            ibm_bin = ibm_arr.tobytes()
            gltf_buffer_views.append({"buffer": 0, "byteOffset": bv_offset, "byteLength": len(ibm_bin)})
            gltf_accessors.append({
                "bufferView": len(gltf_buffer_views) - 1, "componentType": 5126,
                "count": n_bones, "type": "MAT4",
            })
            bv_offset += len(ibm_bin)
            bin_chunks.append(ibm_bin)

            gltf_skins.append({
                "inverseBindMatrices": len(gltf_accessors) - 1,
                "joints": skin_joint_nodes,
                "skeleton": skin_joint_nodes[0],
            })

    # ── embed textures (if provided) — stored for later assignment in gltf ──
    tex_indices: dict[str, int] = {}
    embed_images: list[dict] = []
    embed_textures: list[dict] = []
    embed_samplers: list[dict] = []
    if texture_pngs:
        for tex in texture_pngs:
            kind = tex.get("kind")
            data = tex.get("data")
            if not kind or not data:
                continue
            bv_idx = len(gltf_buffer_views)
            gltf_buffer_views.append({"buffer": 0, "byteOffset": bv_offset,
                                       "byteLength": len(data)})
            bv_offset += len(data)
            bin_chunks.append(data)
            img_idx = len(embed_images)
            embed_images.append({"mimeType": "image/png", "bufferView": bv_idx})
            tex_idx = len(embed_textures)
            embed_textures.append({"sampler": len(embed_samplers), "source": img_idx})
            embed_samplers.append({
                "magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497,
            })
            tex_indices[kind] = tex_idx

    # ── add mesh nodes ──
    for i, sm in enumerate(submeshes):
        pos_arr = np.array(sm["positions"], dtype=np.float32)
        nrm_arr = np.array(sm["normals"], dtype=np.float32)
        idx_arr = np.array(sm["indices"], dtype=np.uint32)
        nv = len(sm["positions"]) // 3

        attr: dict[str, int] = {}

        # positions
        pos_bin = pos_arr.tobytes()
        gltf_buffer_views.append({"buffer": 0, "byteOffset": bv_offset, "byteLength": len(pos_bin)})
        gltf_accessors.append({"bufferView": len(gltf_buffer_views) - 1, "componentType": 5126, "count": nv, "type": "VEC3"})
        bv_offset += len(pos_bin); bin_chunks.append(pos_bin)
        attr["POSITION"] = len(gltf_accessors) - 1

        # normals
        nrm_bin = nrm_arr.tobytes()
        gltf_buffer_views.append({"buffer": 0, "byteOffset": bv_offset, "byteLength": len(nrm_bin)})
        gltf_accessors.append({"bufferView": len(gltf_buffer_views) - 1, "componentType": 5126, "count": nv, "type": "VEC3"})
        bv_offset += len(nrm_bin); bin_chunks.append(nrm_bin)
        attr["NORMAL"] = len(gltf_accessors) - 1

        # vertex colors (per-vertex, baked from sub-mesh piece colors)
        if sm.get("colors") is not None and len(sm["colors"]) >= nv * 3:
            col_arr = np.array(sm["colors"][:nv * 3], dtype=np.float32).reshape(-1, 3)
            col_bin = col_arr.tobytes()
            gltf_buffer_views.append({"buffer": 0, "byteOffset": bv_offset, "byteLength": len(col_bin)})
            gltf_accessors.append({"bufferView": len(gltf_buffer_views) - 1, "componentType": 5126, "count": nv, "type": "VEC3"})
            bv_offset += len(col_bin); bin_chunks.append(col_bin)
            attr["COLOR_0"] = len(gltf_accessors) - 1

        # UVs (TEXCOORD_0)
        if sm.get("uvs") is not None:
            uv_arr = np.array(sm["uvs"][:nv * 2], dtype=np.float32).reshape(-1, 2)
            uv_bin = uv_arr.tobytes()
            gltf_buffer_views.append({"buffer": 0, "byteOffset": bv_offset, "byteLength": len(uv_bin)})
            gltf_accessors.append({"bufferView": len(gltf_buffer_views) - 1, "componentType": 5126, "count": nv, "type": "VEC2"})
            bv_offset += len(uv_bin); bin_chunks.append(uv_bin)
            attr["TEXCOORD_0"] = len(gltf_accessors) - 1

        # indices
        idx_bin = idx_arr.tobytes()
        gltf_buffer_views.append({"buffer": 0, "byteOffset": bv_offset, "byteLength": len(idx_bin)})
        gltf_accessors.append({"bufferView": len(gltf_buffer_views) - 1, "componentType": 5125, "count": len(sm["indices"]), "type": "SCALAR"})
        indices_acc = len(gltf_accessors) - 1
        bv_offset += len(idx_bin); bin_chunks.append(idx_bin)

        # joints & weights (skinning data)
        has_skin = sm.get("joints") is not None and sm.get("weights") is not None and gltf_skins
        if has_skin:
            # For the legacy 19-bone rig, mesh joint indices are 0-based bone
            # order and the skin's joint list is glTF node indices (bone k ->
            # node k+1, since Root is node 0). For the MakeHuman/Mixamo rig the
            # mesh joints are already node indices, so no offset is applied.
            j_arr = np.array(sm["joints"], dtype=np.int32)  # 4 per vertex
            if is_mixamo:
                j_arr = np.where(j_arr >= 0, j_arr, 0).astype(np.uint16)
            else:
                j_arr = np.where(j_arr >= 0, j_arr + 1, 0).astype(np.uint16)
            w_arr = np.array(sm["weights"], dtype=np.float32)
            j_bin = j_arr.tobytes()
            w_bin = w_arr.tobytes()
            gltf_buffer_views.append({"buffer": 0, "byteOffset": bv_offset, "byteLength": len(j_bin)})
            gltf_accessors.append({"bufferView": len(gltf_buffer_views) - 1, "componentType": 5123, "count": nv, "type": "VEC4"})
            bv_offset += len(j_bin); bin_chunks.append(j_bin)
            gltf_buffer_views.append({"buffer": 0, "byteOffset": bv_offset, "byteLength": len(w_bin)})
            gltf_accessors.append({"bufferView": len(gltf_buffer_views) - 1, "componentType": 5126, "count": nv, "type": "VEC4"})
            bv_offset += len(w_bin); bin_chunks.append(w_bin)
            attr["JOINTS_0"] = len(gltf_accessors) - 2
            attr["WEIGHTS_0"] = len(gltf_accessors) - 1

        # color / material (with optional PBR textures)
        name = sm.get("name", f"part_{i}")
        color = sm.get("color")
        if color is None:
            color = _DEFAULT_SUBMESH_COLORS.get(name, (0.7, 0.7, 0.8))
        is_skin = 1.0 if name == "body" or name == "face" else 0.0
        mat: dict[str, Any] = {
            "pbrMetallicRoughness": {
                "baseColorFactor": [color[0], color[1], color[2], 1.0],
            },
        }
        if tex_indices and sm.get("uvs") is not None:
            if "albedo" in tex_indices:
                mat["pbrMetallicRoughness"]["baseColorTexture"] = {
                    "index": tex_indices["albedo"], "texCoord": 0,
                }
            if "normal" in tex_indices:
                mat["normalTexture"] = {
                    "index": tex_indices["normal"], "texCoord": 0,
                }
        emissive = sm.get("emissive", 0.0)
        if emissive and emissive > 0.0:
            mat["emissiveFactor"] = [emissive, emissive, emissive]
        gltf_materials.append(mat)

        prim: dict[str, Any] = {
            "attributes": attr,
            "indices": indices_acc,
            "material": len(gltf_materials) - 1,
        }
        # stash viewer shading hints on the mesh so _parse_meshes can read them
        prim["extras"] = {"is_skin": is_skin, "specular": 0.25, "emissive": emissive}
        gltf_meshes.append({"primitives": [prim]})

        node_entry: dict[str, Any] = {"name": name, "mesh": len(gltf_meshes) - 1}
        if has_skin:
            node_entry["skin"] = 0
        gltf_nodes.append(node_entry)
        gltf_nodes[0]["children"].append(len(gltf_nodes) - 1)

    gltf: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "AG Viewer"},
        "nodes": gltf_nodes,
        "meshes": gltf_meshes,
        "accessors": gltf_accessors,
        "bufferViews": gltf_buffer_views,
        "buffers": [{"byteLength": bv_offset}],
        "materials": gltf_materials,
        "scenes": [{"nodes": [0]}],
        "scene": 0,
    }
    if embed_images:
        gltf["images"] = embed_images
        gltf["textures"] = embed_textures
        gltf["samplers"] = embed_samplers
    if gltf_skins:
        gltf["skins"] = gltf_skins
    return SceneData(gltf, b"".join(bin_chunks))


class ViewerWindow(pyglet.window.Window):
    def __init__(self, scene: SceneData, title: str = "AG Animation Viewer",
                 edit_mode: bool = False, image_path: str | None = None,
                 submeshes: list[dict[str, Any]] | None = None,
                 skeleton: tuple[dict[str, tuple[float, float, float]], dict[str, int]] | None = None,
                 character_dna: dict | None = None):
        display = pyglet.display.get_display()
        super().__init__(800, 600, caption=title, resizable=True, display=display)
        self.scene = scene
        self._edit_submeshes: list[dict[str, Any]] = submeshes or []
        self._edit_skeleton = skeleton
        # MakeHuman/Mixamo characters carry face shape + eye color inside the
        # single body mesh (no separate face part), so face/color edits must
        # rebuild the "body" part rather than a nonexistent "face" part.
        self._is_mixamo = bool(
            skeleton is not None
            and any(str(k).startswith("mixamorig:") for k in (skeleton[1] or {}))
        )
        self.playing = True
        self.frame = 0.0
        self.speed = 1.0
        self.show_skeleton = False  # DEBUG: check if "spear" is the overlay
        self.wireframe = False
        self.rot_x = 12.0
        self.rot_y = -18.0
        self.zoom = 1.5
        self._last_fi = -1

        # Edit mode state
        self.edit_mode = edit_mode
        self.selected_bone = -1
        self.mesh_visible = [True] * len(scene.mesh_groups)
        self._edit_selected_mesh = -1
        self._bone_drag_start_angles: tuple[float, float] | None = None
        self._bone_edit_rotations: dict[int, np.ndarray] = {}

        # Side panel state (character editor)
        # Open automatically when the loaded scene looks like a character
        # (has a skeleton/bones) or when explicitly launched in edit mode.
        self.panel_open = edit_mode or self._scene_looks_like_character()
        self.panel_width = 300
        self._panel_labels: list[pyglet.text.Label] = []
        self._panel_buttons: list[dict[str, Any]] = []
        self._hovered_button: int = -1
        self._panel_scroll: float = 0.0
        self._edit_image_path: str | None = image_path
        self.char_dna: dict[str, Any] = {
            "hair_style": "short",
            "hair_color": "black",
            "clothing": "shirt",
            "clothing_color": "white",
            "pants": "on",
            "shoes": "on",
            "hat": "on",
            "body_type": "average",
            "body_shape": "androgynous",
            "muscle": "0.0",
            "weight": "0.0",
            "height": "0.0",
            "breast_size": "1.0",
            "butt_volume": "1.0",
            "waist": "1.0",
            "skin_color": "light",
            "eye_color": "brown",
            "nose_size": "1.0",
            "nose_width": "1.0",
            "nose_length": "1.0",
            "jaw_size": "1.0",
            "jaw_width": "1.0",
            "chin_height": "1.0",
            "mouth_width": "1.0",
            "lip_volume": "1.0",
            "cheek_volume": "1.0",
            "cheekbones": "1.0",
            "eye_size": "1.0",
            "eye_spacing": "1.0",
            "ear_size": "1.0",
            "forehead_size": "1.0",
            "neck_width": "1.0",
            "skin_detail": "0.5",
            "eye_glow": "0.6",
        }
        # Seed the panel DNA from the character DNA the viewer was launched
        # with (e.g. the GUI Procedural tab's current selections) so the side
        # panel starts in sync with what was actually generated.
        if character_dna:
            self._char_dna_from_full(character_dna)
        self._rebuild_pending_part: str | None = None
        self._rebuild_queued_part: str | None = None
        self._rebuild_all_pending: bool = False
        # Background-thread rebuild: the heavy manifold remesh runs off the
        # render thread so the UI stays responsive; the result is swapped in
        # on the main thread via _tick (GL calls must be main-thread).
        self._pending_rebuild_parts: list[dict[str, Any]] | None = None
        # Rebaked PBR atlas (list of {"kind","data"} PNGs) produced alongside a
        # live rebuild so the textured look stays in sync with edited geometry.
        self._pending_rebuild_textures: list[dict[str, Any]] | None = None
        self._rebuild_thread: Any = None
        self._edit_skeleton_points: np.ndarray | None = None
        if edit_mode and self._edit_skeleton is not None:
            rest_3d, _ = self._edit_skeleton
            pts: list[float] = []
            for bone_name, parent_name in BONE_HIERARCHY:
                if parent_name is not None:
                    p = rest_3d.get(parent_name)
                    c = rest_3d.get(bone_name)
                    if p is not None and c is not None:
                        pts.extend([p[0], p[1], p[2], c[0], c[1], c[2]])
            if pts:
                self._edit_skeleton_points = np.array(pts, dtype=float)
        if edit_mode or self.panel_open:
            self._init_panel()

        vert = Shader(VERT_SHADER_SRC, "vertex")
        frag = Shader(FRAG_SHADER_SRC, "fragment")
        self.mesh_prog = ShaderProgram(vert, frag)

        lvert = Shader(LINE_VERT_SRC, "vertex")
        lfrag = Shader(LINE_FRAG_SRC, "fragment")
        self.line_prog = ShaderProgram(lvert, lfrag)

        self.line_vao = GLuint()
        self.line_vbo = GLuint()
        glGenVertexArrays(1, self.line_vao)
        glGenBuffers(1, self.line_vbo)

        for mg in scene.mesh_groups:
            glGenVertexArrays(1, mg.vao)
            glGenBuffers(1, mg.vbo_pos)
            glGenBuffers(1, mg.vbo_nrm)
            glGenBuffers(1, mg.vbo_uv)
            glGenBuffers(1, mg.vbo_vcolor)
            glGenBuffers(1, mg.vbo_idx)
            mg.tex_id = GLuint(0)

        self._create_textures()

        self._bone_color_vao = GLuint()
        self._bone_color_vbo = GLuint()
        glGenVertexArrays(1, self._bone_color_vao)
        glGenBuffers(1, self._bone_color_vbo)

        # Overlay shader for 2D side panel
        overt_vert = Shader(OVERLAY_VERT_SRC, "vertex")
        overt_frag = Shader(OVERLAY_FRAG_SRC, "fragment")
        self.overlay_prog = ShaderProgram(overt_vert, overt_frag)
        self._overlay_vao = GLuint()
        self._overlay_vbo = GLuint()
        glGenVertexArrays(1, self._overlay_vao)
        glGenBuffers(1, self._overlay_vbo)

        self._update_meshes()
        pyglet.clock.schedule_interval(self._tick, 1.0 / 60.0)

    def _reupload_textures(self) -> None:
        """Delete the current GL textures and re-upload from ``scene.images``
        (used after a live atlas rebake swaps in new PNG bytes)."""
        for mg in self.scene.mesh_groups:
            if mg.tex_id.value > 0:
                glDeleteTextures(1, (GLuint * 1)(mg.tex_id))
                mg.tex_id = GLuint(0)
                mg.texture_loaded = False
            if mg.normal_tex_id.value > 0:
                glDeleteTextures(1, (GLuint * 1)(mg.normal_tex_id))
                mg.normal_tex_id = GLuint(0)
                mg.normal_loaded = False
        self._create_textures()

    def _tick(self, dt):
        # Swap in any background-thread rebuild result (GL calls must run on
        # the main thread). Keeps the viewer responsive during heavy remeshes.
        if self._pending_rebuild_parts is not None:
            parts = self._pending_rebuild_parts
            self._pending_rebuild_parts = None
            # If an atlas was rebaked alongside the geometry, swap the PNG
            # bytes into the scene and re-upload so the texture tracks edits.
            if self._pending_rebuild_textures is not None:
                tex_pngs = self._pending_rebuild_textures
                self._pending_rebuild_textures = None
                imgs: list[bytes] = []
                mat_tex: list[int] = []
                mat_norm: list[int] = []
                for kind in ("albedo", "normal"):
                    found = next((t for t in tex_pngs if t.get("kind") == kind), None)
                    if found and found.get("data"):
                        idx = len(imgs)
                        imgs.append(found["data"])
                        if kind == "albedo":
                            mat_tex = [idx] * max(1, len(self.scene.material_tex_index))
                        else:
                            mat_norm = [idx] * max(1, len(self.scene.material_normal_index))
                if imgs:
                    self.scene.images = imgs
                    if mat_tex:
                        self.scene.material_tex_index = mat_tex
                    if mat_norm:
                        self.scene.material_normal_index = mat_norm
                    self._reupload_textures()
            for part in parts:
                try:
                    self._swap_submesh(part)
                except Exception as e:
                    print(f"  Swap error: {e}")
            self.set_caption(self.get_caption() if hasattr(self, "get_caption") else
                             f"AG Viewer - Character Creator [EDIT]")
        if not self.playing or not self.scene.anim_times:
            return
        max_frame = len(self.scene.anim_times) - 1
        self.frame += dt * self.speed * 30.0
        if self.frame >= max_frame and max_frame > 0:
            self.frame -= max_frame
        fi = int(self.frame)
        if fi != self._last_fi:
            self._last_fi = fi
            self._update_meshes()
            max_frame = len(self.scene.anim_times) - 1
            status = "PLAYING" if self.playing else "PAUSED"
            mode_tag = " [EDIT]" if self.edit_mode else ""
            self.set_caption(f"AG Viewer - Frame {fi}/{max_frame} {status} Speed:{self.speed:.1f}x{mode_tag}")

    # ── Side Panel ──────────────────────────────────────────────
    def _scene_looks_like_character(self) -> bool:
        """Heuristic: a character scene has bone-named mesh groups."""
        char_markers = ("Hips", "Spine", "Chest", "Head", "LeftHand",
                        "RightHand", "LeftFoot", "RightFoot", "body")
        names = {mg.name for mg in self.scene.mesh_groups}
        return any(m in names for m in char_markers)

    def _init_panel(self) -> None:
        self._panel_labels.clear()
        self._panel_buttons.clear()
        px = self.width - self.panel_width + 10
        y = self.height - 20 + self._panel_scroll
        font_size = 11

        def add_label(text: str, bold: bool = False, size: int | None = None) -> None:
            nonlocal y
            sz = size or font_size
            lbl = pyglet.text.Label(
                text, font_name="Segoe UI", font_size=sz,
                weight="bold" if bold else "normal",
                color=(220, 220, 230, 255),
                x=px, y=y, anchor_x="left", anchor_y="top",
            )
            self._panel_labels.append(lbl)
            y -= sz + 6

        def add_button(text: str, action: str, value: str = "") -> None:
            nonlocal y
            y -= 4
            display = text + (f": {value}" if value else "")
            lbl = pyglet.text.Label(
                display, font_name="Segoe UI", font_size=font_size,
                weight="normal", color=(180, 200, 255, 255),
                x=px + 4, y=y, anchor_x="left", anchor_y="top",
            )
            bw = self.panel_width - 20
            bh = font_size + 8
            self._panel_labels.append(lbl)
            self._panel_buttons.append({
                "rect": (px, y - bh, bw, bh),
                "action": action,
                "label": lbl,
                "text": text,
            })
            y -= bh + 2

        add_label("CHARACTER EDITOR", bold=True, size=13)
        y -= 6

        add_label("CONTROLS", bold=True)
        for ctrl in [
            "Space  Play/Pause", "W  Wireframe", "S  Skeleton",
            "+/-  Speed", "R  Reset", "E  Edit mode",
            "1-9  Toggle mesh",
        ]:
            add_label(ctrl, size=10)

        y -= 8
        add_label("CUSTOMIZE", bold=True)
        add_button("Body Type", "body_type", self.char_dna["body_type"])
        add_button("Shape", "body_shape", self.char_dna.get("body_shape", "androgynous"))
        add_label("  Body Build", bold=True)
        add_button("Muscle", "muscle", self.char_dna.get("muscle", "0.0"))
        add_button("Weight", "weight", self.char_dna.get("weight", "0.0"))
        add_button("Height", "height", self.char_dna.get("height", "0.0"))
        add_button("Waist", "waist", self.char_dna.get("waist", "1.0"))
        add_button("Butt", "butt_volume", self.char_dna.get("butt_volume", "1.0"))
        add_button("Hair Style", "hair_style", self.char_dna["hair_style"])
        add_button("Hair Color", "hair_color", self.char_dna["hair_color"])
        add_label("  Top", bold=True)
        add_button("Shirt", "clothing", self.char_dna["clothing"])
        add_label("  Bottom", bold=True)
        add_button("Pants", "pants", self.char_dna["pants"])
        add_label("  Extras", bold=True)
        add_button("Shoes", "shoes", self.char_dna["shoes"])
        add_button("Hat", "hat", self.char_dna["hat"])
        add_button("Backpack", "backpack", self.char_dna.get("backpack", "off"))
        add_button("Glasses", "glasses", self.char_dna.get("glasses", "off"))
        add_label("  Appearance", bold=True)
        add_button("Skin Color", "skin_color", self.char_dna.get("skin_color", "light"))
        add_button("Eye Color", "eye_color", self.char_dna.get("eye_color", "brown"))
        add_label("  Face", bold=True)
        add_button("Nose Size", "nose_size", self.char_dna.get("nose_size", "1.0"))
        add_button("Nose Width", "nose_width", self.char_dna.get("nose_width", "1.0"))
        add_button("Nose Length", "nose_length", self.char_dna.get("nose_length", "1.0"))
        add_button("Jaw Size", "jaw_size", self.char_dna.get("jaw_size", "1.0"))
        add_button("Jaw Width", "jaw_width", self.char_dna.get("jaw_width", "1.0"))
        add_button("Chin Height", "chin_height", self.char_dna.get("chin_height", "1.0"))
        add_button("Mouth Width", "mouth_width", self.char_dna.get("mouth_width", "1.0"))
        add_button("Lip Volume", "lip_volume", self.char_dna.get("lip_volume", "1.0"))
        add_button("Cheek Volume", "cheek_volume", self.char_dna.get("cheek_volume", "1.0"))
        add_button("Cheekbones", "cheekbones", self.char_dna.get("cheekbones", "1.0"))
        add_button("Eye Size", "eye_size", self.char_dna.get("eye_size", "1.0"))
        add_button("Eye Spacing", "eye_spacing", self.char_dna.get("eye_spacing", "1.0"))
        add_button("Ear Size", "ear_size", self.char_dna.get("ear_size", "1.0"))
        add_button("Forehead", "forehead_size", self.char_dna.get("forehead_size", "1.0"))
        add_button("Neck Width", "neck_width", self.char_dna.get("neck_width", "1.0"))
        add_label("  Skin", bold=True)
        add_button("Detail", "skin_detail", self.char_dna.get("skin_detail", "0.5"))
        add_button("Eye Glow", "eye_glow", self.char_dna.get("eye_glow", "0.6"))
        y -= 6
        add_label("TEMPLATES", bold=True)
        add_button("Save Template", "save_template", "")
        add_button("Load Template", "load_template", "")
        # Total scrollable content height (how far the list extends below the top).
        self._panel_content_height = (self.height - 20 + self._panel_scroll) - y

    def _update_panel_values(self) -> None:
        for btn in self._panel_buttons:
            key = btn["action"]
            if key in self.char_dna:
                btn["label"].text = f"{btn['text']}: {self.char_dna[key]}"

    def _draw_panel(self) -> None:
        if not self.panel_open:
            return

        glDisable(GL_DEPTH_TEST)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

        # Orthographic projection: pixel coords → NDC
        w, h = float(self.width), float(self.height)
        proj = (GLfloat * 16)(
            2.0/w, 0, 0, 0,
            0, 2.0/h, 0, 0,
            0, 0, -1, 0,
            -1, -1, 0, 1,
        )

        self.overlay_prog.use()
        self.overlay_prog["u_proj"] = (ctypes.c_float * 16)(*proj)

        glBindVertexArray(self._overlay_vao)
        glBindBuffer(GL_ARRAY_BUFFER, self._overlay_vbo)
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, None)

        panel_x = self.width - self.panel_width

        # Background rect
        bg = (GLfloat * 8)(panel_x, 0, self.width, 0, panel_x, self.height, self.width, self.height)
        glBufferData(GL_ARRAY_BUFFER, ctypes.sizeof(bg), bg, GL_STREAM_DRAW)
        self.overlay_prog["u_color"] = (0.08, 0.08, 0.10, 0.88)
        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4)

        # Separator line
        sep = (GLfloat * 4)(panel_x, 0, panel_x, self.height)
        glBufferData(GL_ARRAY_BUFFER, ctypes.sizeof(sep), sep, GL_STREAM_DRAW)
        self.overlay_prog["u_color"] = (0.3, 0.3, 0.4, 0.6)
        glDrawArrays(GL_LINES, 0, 2)

        # Button hover highlight
        if self._hovered_button >= 0 and self._hovered_button < len(self._panel_buttons):
            rx, ry, rw, rh = self._panel_buttons[self._hovered_button]["rect"]
            hl = (GLfloat * 8)(rx, ry, rx+rw, ry, rx, ry+rh, rx+rw, ry+rh)
            glBufferData(GL_ARRAY_BUFFER, ctypes.sizeof(hl), hl, GL_STREAM_DRAW)
            self.overlay_prog["u_color"] = (0.2, 0.3, 0.5, 0.4)
            glDrawArrays(GL_TRIANGLE_STRIP, 0, 4)

        glBindVertexArray(0)
        glUseProgram(0)
        glDisable(GL_BLEND)

        # Draw text labels
        for lbl in self._panel_labels:
            lbl.draw()

    def _handle_panel_click(self, mx: int, my: int) -> bool:
        if not self.panel_open:
            return False
        panel_x = self.width - self.panel_width
        if mx < panel_x:
            return False
        click_y = my
        for btn in self._panel_buttons:
            rx, ry, rw, rh = btn["rect"]
            if rx <= mx <= rx + rw and ry <= click_y <= ry + rh:
                self._on_panel_action(btn["action"])
                return True
        return False

    def _on_panel_action(self, action: str) -> None:
        if action == "save_template":
            self._save_template_dialog()
            return
        if action == "load_template":
            self._load_template_dialog()
            return
        cycle_map: dict[str, list[str]] = {
            "body_type": ["slim", "average", "muscular", "heavy"],
            "body_shape": ["androgynous", "masculine", "feminine"],
            "muscle": ["-1.0", "-0.5", "0.0", "0.5", "1.0"],
            "weight": ["-1.0", "-0.5", "0.0", "0.5", "1.0"],
            "height": ["-1.0", "-0.5", "0.0", "0.5", "1.0"],
            "butt_volume": ["0.6", "0.8", "1.0", "1.2", "1.4", "1.6"],
            "waist": ["0.7", "0.85", "1.0", "1.15", "1.3"],
            "hair_style": ["short", "long", "ponytail", "buzz", "bald"],
            "hair_color": ["black", "brown", "blonde", "red", "white"],
            "clothing": ["shirt", "jacket", "hoodie", "none"],
            "pants": ["on", "off"],
            "shoes": ["on", "off"],
            "hat": ["on", "off"],
            "backpack": ["off", "on"],
            "glasses": ["off", "on"],
            "skin_color": ["light", "pale", "medium", "tan", "dark"],
            "eye_color": ["brown", "blue", "green", "hazel", "gray", "black"],
            "nose_size": ["0.7", "1.0", "1.3", "1.6"],
            "nose_width": ["0.7", "1.0", "1.3", "1.6"],
            "nose_length": ["0.7", "1.0", "1.3", "1.6"],
            "jaw_size": ["0.7", "1.0", "1.3", "1.6"],
            "jaw_width": ["0.7", "1.0", "1.3", "1.6"],
            "chin_height": ["0.7", "1.0", "1.3", "1.6"],
            "mouth_width": ["0.7", "1.0", "1.3", "1.6"],
            "lip_volume": ["0.7", "1.0", "1.3", "1.6"],
            "cheek_volume": ["0.7", "1.0", "1.3", "1.6"],
            "cheekbones": ["0.7", "1.0", "1.3", "1.6"],
            "eye_size": ["0.7", "1.0", "1.3", "1.6"],
            "eye_spacing": ["0.8", "1.0", "1.2"],
            "ear_size": ["0.7", "1.0", "1.3", "1.6"],
            "forehead_size": ["0.7", "1.0", "1.3", "1.6"],
            "neck_width": ["0.7", "1.0", "1.3", "1.6"],
            "skin_detail": ["0.0", "0.25", "0.5", "0.75", "1.0"],
            "eye_glow": ["0.0", "0.3", "0.6", "1.0"],
            "belly": ["0.8", "1.0", "1.3", "1.7"],
            "prop_height": ["0.85", "1.0", "1.15"],
            "prop_limb_length": ["0.85", "1.0", "1.2"],
            "prop_torso_length": ["0.85", "1.0", "1.2"],
            "prop_head_size": ["0.85", "1.0", "1.25"],
            "prop_shoulder_width": ["0.85", "1.0", "1.25"],
            "prop_hip_width": ["0.85", "1.0", "1.25"],
            "species": ["human", "orc", "goblin", "elf"],
            "feat_tail": ["off", "on"],
            "feat_ears": ["off", "on"],
            "feat_snout": ["off", "on"],
            "feat_brow": ["off", "on"],
            "feat_extra_eyes": ["off", "on"],
        }
        part_map: dict[str, str] = {
            "body_type": "body",
            "body_shape": "body",
            "muscle": "body",
            "weight": "body",
            "height": "body",
            "butt_volume": "body",
            "waist": "body",
            "hair_style": "hair",
            "hair_color": "hair",
            "clothing": "clothing",
            "pants": "clothing",
            "shoes": "clothing",
            "hat": "clothing",
            "backpack": "accessories",
            "glasses": "accessories",
            "skin_color": "face",
            "eye_color": "face",
            "nose_size": "face",
            "nose_width": "face",
            "nose_length": "face",
            "jaw_size": "face",
            "jaw_width": "face",
            "chin_height": "face",
            "mouth_width": "face",
            "lip_volume": "face",
            "cheek_volume": "face",
            "cheekbones": "face",
            "eye_size": "face",
            "eye_spacing": "face",
            "ear_size": "face",
            "forehead_size": "face",
            "neck_width": "face",
            "skin_detail": "body",
            "eye_glow": "face",
            "belly": "body",
            "prop_height": "body",
            "prop_limb_length": "body",
            "prop_torso_length": "body",
            "prop_head_size": "body",
            "prop_shoulder_width": "body",
            "prop_hip_width": "body",
            "species": "species",
            "feat_tail": "species",
            "feat_ears": "species",
            "feat_snout": "species",
            "feat_brow": "species",
            "feat_extra_eyes": "species",
        }
        values = cycle_map.get(action)
        if not values:
            return
        current = self.char_dna.get(action, values[0])
        idx = values.index(current) if current in values else 0
        next_idx = (idx + 1) % len(values)
        self.char_dna[action] = values[next_idx]
        self._update_panel_values()
        target_part = part_map.get(action, action)
        # On the MakeHuman/Mixamo path the face shape + eye/skin color live in the
        # single body mesh, so face/color edits rebuild the "body" part.
        if self._is_mixamo and target_part == "face":
            target_part = "body"
        if action in ("body_type", "belly") or action.startswith("prop_") or action in ("species",) or action.startswith("feat_"):
            # These change global girth/thickness, so every part must be rebuilt
            # together (otherwise the body rescales but clothing/accessories
            # stay at the old size and drift apart).
            self._rebuild_all_pending = True
            self._trigger_rebuild()
        else:
            self._rebuild_pending_part = target_part
            self._trigger_rebuild()

    def _trigger_rebuild(self) -> None:
        if not self._edit_skeleton:
            return
        if self._rebuild_all_pending:
            self._rebuild_all_pending = False
            self._rebuild_all()
            return
        part_name = self._rebuild_pending_part
        if not part_name:
            return
        # Run the (potentially heavy) rebuild on a background thread so the
        # viewer stays interactive; the result is swapped in from _tick.
        self._start_rebuild_thread(
            lambda: self._rebuild_one(part_name))

    def _bake_atlas_for(self, parts: list[dict[str, Any]]) -> None:
        """Rebake the merged PBR albedo/normal atlas from *parts* and stash it
        for the main-thread swap. Cheap enough (vectorized bakers, 512px) to run
        on the live-edit background thread so the textured look tracks edits."""
        try:
            from .character_mesh import _merge_submeshes
            from .texture_generator import spherical_uvs, generate_procedural_textures
            merged_pos, merged_nrm, merged_idx, merged_colors, merged_uvs = _merge_submeshes(parts)
            # Prefer the per-part (per-bone) UVs already carried on each part;
            # fall back to a spherical projection only if none are present.
            # NOTE: a UV list holds 2 floats per vertex, positions hold 3, so we
            # compare against 2 * (num_vertices), not against len(positions).
            if len(merged_uvs) == 2 * (len(merged_pos) // 3):
                uvs_flat = merged_uvs
            else:
                uvs_flat = spherical_uvs(merged_pos)
            if not uvs_flat:
                self._pending_rebuild_textures = None
                return
            tex_dicts = generate_procedural_textures(
                merged_pos, merged_nrm, merged_colors, size=1024, detail_strength=0.5,
                uvs=uvs_flat,
            )
            if tex_dicts:
                # Slice merged UVs back to per-part ranges so each swapped part
                # samples the new atlas at the same UVs the bake used.
                off = 0
                for sm in parts:
                    nv = len(sm["positions"]) // 3
                    sm["uvs"] = uvs_flat[off * 2:(off + nv) * 2]
                    off += nv
                self._pending_rebuild_textures = tex_dicts
            else:
                self._pending_rebuild_textures = None
        except Exception as exc:
            print(f"  Atlas rebake skipped: {exc}")
            self._pending_rebuild_textures = None

    def _rebuild_one(self, part_name: str) -> list[dict[str, Any]]:
        from .character_mesh import rebuild_submesh
        nested_dna = self._char_dna_to_full()
        result = rebuild_submesh(
            self._edit_image_path, part_name,
            character_dna=nested_dna,
            skeleton=self._edit_skeleton,
            body_type=self.char_dna.get("body_type", "average"),
            remesh="manifold",
        )
        # rebuild_submesh returns None only on internal skip; wrap so the
        # swap path treats it as a clear.
        if result is None:
            result = {"name": part_name, "positions": [], "normals": [],
                      "indices": [], "joints": [], "weights": []}
        # Bake the atlas from the WHOLE character (current parts with this one
        # replaced), not just the rebuilt part, so other parts keep texturing.
        full = self._full_submesh_list(result)
        self._bake_atlas_for(full)
        return [result]

    def _full_submesh_list(self, override: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        """Return the current full part list, with *override* (by name) swapped
        in. Used so a single-part edit still bakes the global atlas."""
        cur = list(self._edit_submeshes) if self._edit_submeshes else []
        if override is None:
            return cur
        name = override.get("name")
        replaced = False
        for i, sm in enumerate(cur):
            if sm and sm.get("name") == name:
                cur[i] = override
                replaced = True
                break
        if not replaced:
            cur.append(override)
        return cur

    def _rebuild_all(self) -> None:
        """Rebuild every part at the current body_type thickness and swap each
        in. Used for body_type changes so all parts rescale together. Runs on a
        background thread; results swapped in from _tick (main thread)."""
        if not self._edit_skeleton:
            return
        self._start_rebuild_thread(self._rebuild_all_worker)

    def _rebuild_all_worker(self) -> list[dict[str, Any]]:
        from .character_mesh import (_build_all_submeshes,
                                     _thickness_for_body_type)
        nested_dna = self._char_dna_to_full()
        thickness = _thickness_for_body_type(
            self.char_dna.get("body_type", "average"), 0.08)
        rest_3d, node_indices = self._edit_skeleton
        parts = _build_all_submeshes(rest_3d, node_indices, nested_dna, thickness)
        self._bake_atlas_for(parts)
        return parts

    def _start_rebuild_thread(self, worker) -> None:
        """Spawn a daemon thread that runs *worker* (returns a list of part
        dicts) and stashes the result in ``self._pending_rebuild_parts`` for
        the main-thread swap in ``_tick``. If a rebuild is already running, the
        newest requested part is remembered and chained after it finishes, so
        overlapping edits (e.g. shirt->jacket) are never silently dropped."""
        import threading

        def _run():
            try:
                parts = worker()
                self._pending_rebuild_parts = parts
            except Exception as e:
                print(f"  Background rebuild error: {e}")
                self._pending_rebuild_parts = None
            # Chain a queued single-part rebuild if one arrived while we ran.
            queued = self._rebuild_queued_part
            self._rebuild_queued_part = None
            if queued is not None:
                self._start_rebuild_thread(lambda: self._rebuild_one(queued))

        if self._rebuild_thread is not None and self._rebuild_thread.is_alive():
            # Remember the latest requested part; it will run once the current
            # rebuild finishes (overwriting any older queued request).
            self._rebuild_queued_part = self._rebuild_pending_part
            return
        self._rebuild_thread = threading.Thread(target=_run, daemon=True)
        self._rebuild_thread.start()
        try:
            self.set_caption("AG Viewer - Rebuilding…")
        except Exception:
            pass

    def _char_dna_to_full(self) -> dict[str, Any]:
        """Convert the flat panel char_dna into the full nested DNA schema."""
        clothing: dict[str, Any] = {}
        clothing_type = self.char_dna.get("clothing", "shirt")
        if clothing_type != "none":
            clothing[clothing_type] = {"color": self.char_dna.get("clothing_color", "white")}
        if self.char_dna.get("pants", "on") != "off":
            clothing["pants"] = {"color": "blue"}
        if self.char_dna.get("shoes", "on") != "off":
            clothing["shoes"] = {"color": "brown"}
        if self.char_dna.get("hat", "on") != "off":
            clothing["hat"] = {"color": "red"}
        accessories: dict[str, bool] = {}
        if self.char_dna.get("backpack", "off") == "on":
            accessories["backpack"] = True
        if self.char_dna.get("glasses", "off") == "on":
            accessories["glasses"] = True
        return {
            "hair": {
                "style": self.char_dna.get("hair_style", "short"),
                "color": self.char_dna.get("hair_color", "black"),
            },
            "clothing": clothing,
            "accessories": accessories,
            "body_type": self.char_dna.get("body_type", "average"),
            "body_shape": self.char_dna.get("body_shape", "androgynous"),
            "muscle": float(self.char_dna.get("muscle", "0.0")),
            "weight": float(self.char_dna.get("weight", "0.0")),
            "height": float(self.char_dna.get("height", "0.0")),
            "butt_volume": float(self.char_dna.get("butt_volume", "1.0")),
            "breast_size": float(self.char_dna.get("breast_size", "1.0")),
            "waist": float(self.char_dna.get("waist", "1.0")),
            "belly": float(self.char_dna.get("belly", "1.0")),
            "skin_detail": float(self.char_dna.get("skin_detail", "0.5")),
            "eye_glow": float(self.char_dna.get("eye_glow", "0.6")),
            "skin_color": self.char_dna.get("skin_color", "light"),
            "eye_color": self.char_dna.get("eye_color", "brown"),
            "face": {
                "nose_size": float(self.char_dna.get("nose_size", "1.0")),
                "nose_width": float(self.char_dna.get("nose_width", "1.0")),
                "nose_length": float(self.char_dna.get("nose_length", "1.0")),
                "jaw_size": float(self.char_dna.get("jaw_size", "1.0")),
                "jaw_width": float(self.char_dna.get("jaw_width", "1.0")),
                "chin_height": float(self.char_dna.get("chin_height", "1.0")),
                "mouth_width": float(self.char_dna.get("mouth_width", "1.0")),
                "lip_volume": float(self.char_dna.get("lip_volume", "1.0")),
                "cheek_volume": float(self.char_dna.get("cheek_volume", "1.0")),
                "cheekbones": float(self.char_dna.get("cheekbones", "1.0")),
                "eye_size": float(self.char_dna.get("eye_size", "1.0")),
                "eye_spacing": float(self.char_dna.get("eye_spacing", "1.0")),
                "ear_size": float(self.char_dna.get("ear_size", "1.0")),
                "forehead_size": float(self.char_dna.get("forehead_size", "1.0")),
                "neck_width": float(self.char_dna.get("neck_width", "1.0")),
            },
            "proportions": self._species_proportions(),
            "girth": self._species_girth(),
            "posture": self._species_posture(),
            "skin_color": self._species_skin(),
            "features": self._species_features(),
        }

    def _species_features(self) -> dict[str, bool]:
        """Map the species preset + raw toggles to a `features` dict."""
        species = self.char_dna.get("species", "human")
        base = {
            "tail": False, "ears": False, "snout": False,
            "brow": False, "extra_eyes": False,
        }
        if species == "orc":
            base.update({"brow": True, "snout": True, "ears": True})
        elif species == "goblin":
            base.update({"ears": True, "snout": True, "extra_eyes": True})
        elif species == "elf":
            base.update({"ears": True})
        # Raw toggles override.
        for fkey, ckey in [
            ("tail", "feat_tail"), ("ears", "feat_ears"), ("snout", "feat_snout"),
            ("brow", "feat_brow"), ("extra_eyes", "feat_extra_eyes"),
        ]:
            v = self.char_dna.get(ckey)
            if v == "on":
                base[fkey] = True
            elif v == "off":
                base[fkey] = False
        return base

    def _apply_bundle(self) -> dict[str, Any]:
        from .species_presets import apply_species_bundle
        species = self.char_dna.get("species", "human")
        base: dict[str, Any] = {
            "species": species,
            "skin_color": self.char_dna.get("skin_color", "light"),
            "eye_color": self.char_dna.get("eye_color", "brown"),
            "proportions": {
                "height": float(self.char_dna.get("prop_height", "1.0")),
                "limb_length": float(self.char_dna.get("prop_limb_length", "1.0")),
                "torso_length": float(self.char_dna.get("prop_torso_length", "1.0")),
                "head_size": float(self.char_dna.get("prop_head_size", "1.0")),
                "shoulder_width": float(self.char_dna.get("prop_shoulder_width", "1.0")),
                "hip_width": float(self.char_dna.get("prop_hip_width", "1.0")),
            },
            "features": self._species_features(),
        }
        return apply_species_bundle(base, species)

    def _species_proportions(self) -> dict[str, float]:
        bundled = self._apply_bundle().get("proportions", {})
        # Manual sliders override the bundle default when non-default.
        out: dict[str, float] = {}
        for key, ckey in [
            ("height", "prop_height"), ("limb_length", "prop_limb_length"),
            ("torso_length", "prop_torso_length"), ("head_size", "prop_head_size"),
            ("shoulder_width", "prop_shoulder_width"), ("hip_width", "prop_hip_width"),
        ]:
            manual = float(self.char_dna.get(ckey, "1.0"))
            out[key] = manual if manual != 1.0 else float(bundled.get(key, manual))
        return out

    def _species_girth(self) -> float:
        return float(self._apply_bundle().get("girth", 1.0))

    def _species_posture(self) -> dict[str, float]:
        return self._apply_bundle().get("posture", {})

    def _species_skin(self) -> str:
        return self._apply_bundle().get("skin_color", self.char_dna.get("skin_color", "light"))

    def _char_dna_from_full(self, full: dict[str, Any]) -> None:
        """Apply a loaded nested DNA back onto the flat panel char_dna."""
        hair = full.get("hair") or {}
        self.char_dna["hair_style"] = hair.get("style", "short")
        self.char_dna["hair_color"] = hair.get("color", "black")
        clothing = full.get("clothing") or {}
        top = next((k for k in clothing if k in ("shirt", "jacket", "hoodie")), "none")
        self.char_dna["clothing"] = top
        self.char_dna["pants"] = "on" if "pants" in clothing else "off"
        self.char_dna["shoes"] = "on" if "shoes" in clothing else "off"
        self.char_dna["hat"] = "on" if "hat" in clothing else "off"
        acc = full.get("accessories") or {}
        self.char_dna["backpack"] = "on" if acc.get("backpack") else "off"
        self.char_dna["glasses"] = "on" if acc.get("glasses") else "off"
        self.char_dna["body_type"] = full.get("body_type", "average")
        self.char_dna["body_shape"] = full.get("body_shape", "androgynous")
        for bkey in ("muscle", "weight", "height", "butt_volume", "breast_size", "waist"):
            self.char_dna[bkey] = str(full.get(bkey, 0.0 if bkey in ("muscle", "weight", "height") else 1.0))
        self.char_dna["belly"] = str(full.get("belly", 1.0))
        self.char_dna["skin_color"] = full.get("skin_color", "light")
        self.char_dna["eye_color"] = full.get("eye_color", "brown")
        face = full.get("face") or {}
        for fkey in ("nose_size", "nose_width", "nose_length", "jaw_size",
                     "jaw_width", "chin_height", "mouth_width", "lip_volume",
                     "cheek_volume", "cheekbones", "eye_size", "eye_spacing",
                     "ear_size", "forehead_size", "neck_width"):
            self.char_dna[fkey] = str(face.get(fkey, 1.0))
        props = full.get("proportions") or {}
        for key, ckey in [
            ("height", "prop_height"), ("limb_length", "prop_limb_length"),
            ("torso_length", "prop_torso_length"), ("head_size", "prop_head_size"),
            ("shoulder_width", "prop_shoulder_width"), ("hip_width", "prop_hip_width"),
        ]:
            self.char_dna[ckey] = str(props.get(key, 1.0))
        feats = full.get("features") or {}
        for fkey, ckey in [
            ("tail", "feat_tail"), ("ears", "feat_ears"), ("snout", "feat_snout"),
            ("brow", "feat_brow"), ("extra_eyes", "feat_extra_eyes"),
        ]:
            if fkey in feats:
                self.char_dna[ckey] = "on" if feats.get(fkey) else "off"
        self._update_panel_values()

    def _save_template_dialog(self) -> None:
        try:
            import tkinter as tk
            from tkinter import filedialog
            from .character_templates import save_template
            root = tk.Tk()
            root.withdraw()
            path = filedialog.asksaveasfilename(
                title="Save Character Template",
                defaultextension=".json",
                filetypes=[("JSON files", "*.json")],
            )
            root.destroy()
            if not path:
                return
            full = self._char_dna_to_full()
            save_template(os.path.basename(path).rsplit(".", 1)[0], full,
                          directory=os.path.dirname(path))
            # Also write a sidecar (same basename, .dna.json) so the GUI's next
            # Generate can pick up the in-viewer edits without the user having to
            # re-point the template path. This is what makes "edit live -> Save"
            # flow into the export.
            sidecar = os.path.splitext(path)[0] + ".dna.json"
            try:
                with open(sidecar, "w", encoding="utf-8") as f:
                    import json as _json
                    _json.dump(full, f, indent=2)
                print(f"  Saved DNA sidecar: {sidecar}")
            except Exception as e:
                print(f"  Sidecar write skipped: {e}")
            print(f"  Saved template: {path}")
        except Exception as e:
            print(f"  Save template error: {e}")

    def _load_template_dialog(self) -> None:
        try:
            import tkinter as tk
            from tkinter import filedialog
            from .character_templates import load_template
            root = tk.Tk()
            root.withdraw()
            path = filedialog.askopenfilename(
                title="Load Character Template",
                filetypes=[("JSON files", "*.json")],
            )
            root.destroy()
            if not path:
                return
            full = load_template(path)
            self._char_dna_from_full(full)
            # Rebuild all parts to reflect the loaded DNA.
            if self._edit_skeleton:
                for part in ("body", "clothing", "face", "hair", "accessories"):
                    self._rebuild_pending_part = part
                    self._trigger_rebuild()
            print(f"  Loaded template: {path}")
        except Exception as e:
            print(f"  Load template error: {e}")

    def _alloc_mesh_gl(self, mg: MeshGroup) -> None:
        """Allocate the VAO + VBOs for a mesh group (idempotent-ish: callers
        should only use this for brand-new groups)."""
        glGenVertexArrays(1, mg.vao)
        glGenBuffers(1, mg.vbo_pos)
        glGenBuffers(1, mg.vbo_nrm)
        glGenBuffers(1, mg.vbo_uv)
        glGenBuffers(1, mg.vbo_vcolor)
        glGenBuffers(1, mg.vbo_idx)
        mg.tex_id = GLuint(0)

    def _swap_submesh(self, new_mesh: dict[str, Any]) -> None:
        """Swap a single sub-mesh's VBO data in-place, or add it as a new mesh
        group if no group with that name exists yet (e.g. toggling accessories
        on for the first time)."""
        part_name = new_mesh["name"]
        target = None
        target_idx = -1
        for mi, mg in enumerate(self.scene.mesh_groups):
            if mg.name == part_name:
                target = mg
                target_idx = mi
                break
        nv = len(new_mesh["positions"]) // 3
        new_pos = np.array(new_mesh["positions"], dtype=np.float32).reshape(-1, 3)
        new_nrm = np.array(new_mesh["normals"], dtype=np.float32).reshape(-1, 3)
        new_idx = np.array(new_mesh["indices"], dtype=np.uint32)
        if len(new_idx) % 3 != 0:
            new_idx = new_idx[:len(new_idx) - len(new_idx) % 3]

        if target is None:
            # No existing group → create one and append it.
            mg = MeshGroup(part_name, (0.7, 0.7, 0.8), -1)
            self._alloc_mesh_gl(mg)
            target = mg
            target_idx = len(self.scene.mesh_groups)
            self.scene.mesh_groups.append(mg)
            self.mesh_visible.append(True)

        target.positions = new_pos
        target.normals = new_nrm
        target.indices = new_idx
        target.flat_positions = new_pos.flatten()
        target.flat_normals = new_nrm.flatten()
        target.index_count = len(new_idx)
        if new_mesh.get("joints") is not None and new_mesh.get("weights") is not None:
            target.joints = np.array(new_mesh["joints"], dtype=int).reshape(-1, 4)
            target.weights = np.array(new_mesh["weights"], dtype=float).reshape(-1, 4)
        else:
            target.joints = np.zeros((0, 4), dtype=int)
            target.weights = np.zeros((0, 4), dtype=float)
        if new_mesh.get("colors") is not None:
            target.colors = np.array(new_mesh["colors"], dtype=float).reshape(-1, 3)
            target.flat_colors = target.colors.flatten()
        else:
            target.colors = np.zeros((0, 3), dtype=float)
            target.flat_colors = np.zeros(0, dtype=float)
        # Update UVs if present; clear them when the new mesh carries none so
        # we don't sample the stale initial-launch texture atlas over new geometry.
        if new_mesh.get("uvs") is not None:
            expected = nv * 2
            uv_data = new_mesh["uvs"]
            if len(uv_data) >= expected:
                target.uvs = np.array(uv_data[:expected], dtype=np.float32).reshape(-1, 2)
                target.flat_uvs = target.uvs.flatten()
            else:
                target.uvs = np.zeros((0, 2), dtype=np.float32)
                target.flat_uvs = np.zeros(0, dtype=np.float32)
        else:
            target.uvs = np.zeros((0, 2), dtype=np.float32)
            target.flat_uvs = np.zeros(0, dtype=np.float32)
        # Carry a flat color for the shader's u_color fallback.
        flat = new_mesh.get("color")
        if flat:
            target.color = (flat[0], flat[1], flat[2])
        self._upload_mesh(target)
        # Update stored sub-mesh entry
        while len(self._edit_submeshes) <= target_idx:
            self._edit_submeshes.append(None)
        self._edit_submeshes[target_idx] = new_mesh

    def _create_textures(self):
        raw_images = self.scene.images
        if not raw_images:
            return
        gl_tex_ids = (GLuint * len(raw_images))()
        glGenTextures(len(raw_images), gl_tex_ids)
        for i, img_data in enumerate(raw_images):
            if not img_data:
                continue
            tid = gl_tex_ids[i]
            glBindTexture(GL_TEXTURE_2D, tid)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, TEXTURE_WRAP_MODE)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, TEXTURE_WRAP_MODE)
            from PIL import Image
            import io
            try:
                pil_img = Image.open(io.BytesIO(img_data)).convert("RGBA")
                w, h = pil_img.size
                rgba = pil_img.tobytes("raw", "RGBA")
                glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, rgba)
                glGenerateMipmap(GL_TEXTURE_2D)
            except Exception:
                pass
            glBindTexture(GL_TEXTURE_2D, 0)
            for mg in self.scene.mesh_groups:
                if mg.mat_idx >= 0 and mg.mat_idx < len(self.scene.material_tex_index):
                    img_idx = self.scene.material_tex_index[mg.mat_idx]
                    if img_idx == i:
                        mg.tex_id = GLuint(tid)
                        mg.texture_loaded = True
                    nimg_idx = self.scene.material_normal_index[mg.mat_idx] if mg.mat_idx < len(self.scene.material_normal_index) else -1
                    if nimg_idx == i:
                        mg.normal_tex_id = GLuint(tid)
                        mg.normal_loaded = True

    def _update_meshes(self):
        fi = int(self.frame)
        if self.scene.anim_times:
            fi = min(fi, len(self.scene.anim_times) - 1)
        for mg in self.scene.mesh_groups:
            self.scene._update_group_skin(mg, fi)
            self._upload_mesh(mg)

    def _upload_mesh(self, mg: MeshGroup):
        glBindVertexArray(mg.vao)

        glBindBuffer(GL_ARRAY_BUFFER, mg.vbo_pos)
        arr = (GLfloat * (mg.flat_positions.size))(*mg.flat_positions)
        glBufferData(GL_ARRAY_BUFFER, ctypes.sizeof(arr), arr, GL_DYNAMIC_DRAW)
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, None)
        glEnableVertexAttribArray(0)

        glBindBuffer(GL_ARRAY_BUFFER, mg.vbo_nrm)
        arr_n = (GLfloat * (mg.flat_normals.size))(*mg.flat_normals)
        glBufferData(GL_ARRAY_BUFFER, ctypes.sizeof(arr_n), arr_n, GL_DYNAMIC_DRAW)
        glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 0, None)
        glEnableVertexAttribArray(1)

        if mg.flat_uvs.size > 0:
            glBindBuffer(GL_ARRAY_BUFFER, mg.vbo_uv)
            arr_u = (GLfloat * (mg.flat_uvs.size))(*mg.flat_uvs)
            glBufferData(GL_ARRAY_BUFFER, ctypes.sizeof(arr_u), arr_u, GL_DYNAMIC_DRAW)
            glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, 0, None)
            glEnableVertexAttribArray(2)
        else:
            glDisableVertexAttribArray(2)

        if mg.flat_colors.size > 0:
            glBindBuffer(GL_ARRAY_BUFFER, mg.vbo_vcolor)
            arr_c = (GLfloat * (mg.flat_colors.size))(*mg.flat_colors)
            glBufferData(GL_ARRAY_BUFFER, ctypes.sizeof(arr_c), arr_c, GL_STATIC_DRAW)
            glVertexAttribPointer(3, 3, GL_FLOAT, GL_FALSE, 0, None)
            glEnableVertexAttribArray(3)
        else:
            glDisableVertexAttribArray(3)

        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, mg.vbo_idx)
        idx = mg.indices.astype(np.uint32)
        arr_i = (GLuint * (idx.size))(*idx)
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, ctypes.sizeof(arr_i), arr_i, GL_STATIC_DRAW)

        glBindVertexArray(0)

    def _compute_mvp(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        aspect = self.width / max(self.height, 1)
        proj = _perspective(45.0, aspect, 0.01, 100.0)
        rx = math.radians(self.rot_x)
        ry = math.radians(self.rot_y)
        d = self.zoom * 3
        cx = d * math.sin(ry) * math.cos(rx)
        cy = d * math.sin(rx)
        cz = d * math.cos(ry) * math.cos(rx)
        eye = np.array([cx, cy, cz + 1.0], dtype=float)
        view = _look_at(eye, np.array([0, 0, 0], dtype=float), np.array([0, 1, 0], dtype=float))
        model = np.eye(4)
        mvp = proj @ view @ model
        return mvp, model, eye

    def on_draw(self):
        self.clear()
        glEnable(GL_DEPTH_TEST)
        glEnable(GL_CULL_FACE)
        glCullFace(GL_BACK)
        glClearColor(0.15, 0.15, 0.2, 1.0)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        mvp, model, eye = self._compute_mvp()
        # Two-light rig: warm key (upper-front-right) + cool fill (lower-left).
        ld = np.array([2, 3, 4], dtype=float)
        ld /= np.linalg.norm(ld)
        ld2 = np.array([-3, 1, -2], dtype=float)
        ld2 /= np.linalg.norm(ld2)

        if self.wireframe:
            glPolygonMode(GL_FRONT_AND_BACK, GL_LINE)

        for mi, mg in enumerate(self.scene.mesh_groups):
            if mg.index_count == 0:
                continue
            if mi < len(self.mesh_visible) and not self.mesh_visible[mi]:
                continue
            self.mesh_prog.use()
            self.mesh_prog["u_mvp"] = mvp.T.flatten().tolist()
            self.mesh_prog["u_model"] = model.T.flatten().tolist()
            self.mesh_prog["u_light_dir"] = ld.tolist()
            self.mesh_prog["u_light2_dir"] = ld2.tolist()
            self.mesh_prog["u_view_dir"] = eye.tolist()
            self.mesh_prog["u_emissive"] = mg.emissive
            self.mesh_prog["u_is_skin"] = mg.is_skin
            self.mesh_prog["u_specular"] = mg.specular
            self.mesh_prog["u_rim_color"] = mg.rim_color
            disp_color = (1.0, 1.0, 0.0) if self.edit_mode and mi == self._edit_selected_mesh else mg.color
            self.mesh_prog["u_color"] = disp_color
            if mg.texture_loaded and mg.tex_id.value > 0:
                glActiveTexture(GL_TEXTURE0)
                glBindTexture(GL_TEXTURE_2D, mg.tex_id)
                self.mesh_prog["u_tex"] = 0
                self.mesh_prog["u_has_uv"] = 1
            else:
                self.mesh_prog["u_has_uv"] = 0
            if mg.normal_loaded and mg.normal_tex_id.value > 0:
                glActiveTexture(GL_TEXTURE1)
                glBindTexture(GL_TEXTURE_2D, mg.normal_tex_id)
                self.mesh_prog["u_normal_tex"] = 1
                self.mesh_prog["u_has_normal"] = 1
            else:
                self.mesh_prog["u_has_normal"] = 0
            if mg.flat_colors.size > 0:
                self.mesh_prog["u_has_vcolor"] = 1
            else:
                self.mesh_prog["u_has_vcolor"] = 0

            glBindVertexArray(mg.vao)
            glDrawElements(GL_TRIANGLES, mg.index_count, GL_UNSIGNED_INT, None)
            glBindVertexArray(0)

        if self.wireframe:
            glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)

        if self.show_skeleton:
            fi = int(self.frame) if self.scene.anim_times else 0
            pts: np.ndarray | None = None
            if self._edit_skeleton_points is not None:
                pts = self._edit_skeleton_points
            else:
                pts = self.scene.get_skeleton_points(fi)
            if len(pts) >= 6:
                self.line_prog.use()
                self.line_prog["u_mvp"] = mvp.T.flatten().tolist()
                self.line_prog["u_color"] = (1.0, 0.3, 0.3)

                glBindVertexArray(self.line_vao)
                glBindBuffer(GL_ARRAY_BUFFER, self.line_vbo)
                arr = (GLfloat * (pts.size))(*pts)
                glBufferData(GL_ARRAY_BUFFER, ctypes.sizeof(arr), arr, GL_DYNAMIC_DRAW)
                glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, None)
                glEnableVertexAttribArray(0)
                glDrawArrays(GL_LINES, 0, len(pts) // 3)
                glBindVertexArray(0)

            if self.edit_mode and self.selected_bone >= 0:
                globals = self.scene._compute_global_matrices(fi)
                if self.selected_bone < len(globals) and self.scene.node_parents[self.selected_bone] >= 0:
                    p1 = globals[self.scene.node_parents[self.selected_bone]][:3, 3]
                    p2 = globals[self.selected_bone][:3, 3]
                    dx, dy, dz = p2[0]-p1[0], p2[1]-p1[1], p2[2]-p1[2]
                    length = math.sqrt(dx*dx + dy*dy + dz*dz)
                    if length > 1e-8:
                        up = np.array([0.0, 1.0, 0.0], dtype=float)
                        bdir = np.array([dx, dy, dz], dtype=float) / length
                        perp = np.cross(bdir, up)
                        plen = np.linalg.norm(perp)
                        if plen < 1e-8:
                            perp = np.array([1.0, 0.0, 0.0], dtype=float)
                        else:
                            perp /= plen
                        thick = 0.02
                        ox, oy, oz = perp * thick
                        hl_pts = np.array([
                            p1[0]-ox, p1[1]-oy, p1[2]-oz,
                            p1[0]+ox, p1[1]+oy, p1[2]+oz,
                            p2[0]-ox, p2[1]-oy, p2[2]-oz,
                            p2[0]+ox, p2[1]+oy, p2[2]+oz,
                        ], dtype=float)
                        self.line_prog.use()
                        self.line_prog["u_mvp"] = mvp.T.flatten().tolist()
                        self.line_prog["u_color"] = (0.3, 1.0, 0.3)
                        glBindVertexArray(self._bone_color_vao)
                        glBindBuffer(GL_ARRAY_BUFFER, self._bone_color_vbo)
                        arr = (GLfloat * (hl_pts.size))(*hl_pts)
                        glBufferData(GL_ARRAY_BUFFER, ctypes.sizeof(arr), arr, GL_DYNAMIC_DRAW)
                        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, None)
                        glEnableVertexAttribArray(0)
                        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4)
                        glBindVertexArray(0)

        glUseProgram(0)

        # Side panel overlay
        self._draw_panel()

    def on_resize(self, w, h):
        glViewport(0, 0, w, h)

    def on_mouse_press(self, x, y, button, modifiers):
        self.drag_start = (x, y)
        if self._handle_panel_click(x, y):
            return
        if self.edit_mode and button == pyglet.window.mouse.LEFT:
            selected = self._pick_bone(x, y)
            if selected >= 0:
                self.selected_bone = selected
                self._bone_drag_start_angles = None

    def _pick_bone(self, mx: int, my: int) -> int:
        fi = int(self.frame) if self.scene.anim_times else 0
        globals = self.scene._compute_global_matrices(fi)
        mvp, _, _ = self._compute_mvp()
        best_dist = 20.0
        best_bone = -1
        for ni in range(len(self.scene.node_names)):
            if self.scene.node_parents[ni] < 0:
                continue
            parent_pos = globals[self.scene.node_parents[ni]][:3, 3]
            child_pos = globals[ni][:3, 3]
            for pt in (parent_pos, child_pos):
                clip = mvp @ np.append(pt, 1.0)
                if abs(clip[3]) < 1e-8:
                    continue
                sx = (clip[0] / clip[3]) * 0.5 + 0.5
                sy = (clip[1] / clip[3]) * 0.5 + 0.5
                sx *= self.width
                sy = self.height - sy * self.height
                dx = sx - mx
                dy = sy - my
                dist = math.sqrt(dx * dx + dy * dy)
                if dist < best_dist:
                    best_dist = dist
                    best_bone = ni
        if best_bone >= 0:
            bone_name = self.scene.node_names[best_bone]
            for mi, mg in enumerate(self.scene.mesh_groups):
                if mg.name == bone_name:
                    self._edit_selected_mesh = mi
                    break
        return best_bone

    def on_mouse_drag(self, x, y, dx, dy, buttons, modifiers):
        if self.edit_mode and self.selected_bone >= 0 and (buttons & pyglet.window.mouse.LEFT):
            if self._bone_drag_start_angles is None:
                self._bone_drag_start_angles = (0.0, 0.0)
            rx = dy * 0.02
            ry = dx * 0.02
            rot = _euler_to_quat(rx, ry)
            current = self._bone_edit_rotations.get(self.selected_bone, np.eye(3))
            self._bone_edit_rotations[self.selected_bone] = rot @ current
            self._update_meshes()
        elif buttons & pyglet.window.mouse.LEFT:
            self.rot_y += dx * 0.5
            self.rot_x += dy * 0.5
            self.rot_x = max(-90, min(90, self.rot_x))

    def on_mouse_scroll(self, x, y, scroll_x, scroll_y):
        # Scroll the editor panel when the cursor is over it; otherwise zoom.
        if self.panel_open and x >= self.width - self.panel_width:
            max_scroll = max(0.0, getattr(self, "_panel_content_height", 0.0) - self.height + 30)
            self._panel_scroll = max(0.0, min(max_scroll, self._panel_scroll - scroll_y * 30))
            self._init_panel()
            return
        self.zoom = max(0.3, min(10.0, self.zoom - scroll_y * 0.1))

    def on_mouse_motion(self, x, y, dx, dy):
        if not self.panel_open:
            return
        panel_x = self.width - self.panel_width
        if x < panel_x:
            self._hovered_button = -1
            return
        click_y = y
        found = -1
        for i, btn in enumerate(self._panel_buttons):
            rx, ry, rw, rh = btn["rect"]
            if rx <= x <= rx + rw and ry <= click_y <= ry + rh:
                found = i
                break
        self._hovered_button = found

    def on_key_press(self, sym, mods):
        if sym == pyglet.window.key.P and not (mods & pyglet.window.key.MOD_CTRL):
            self.panel_open = not self.panel_open
            if self.panel_open and not self._panel_buttons:
                self._init_panel()
        elif sym == pyglet.window.key.ESCAPE and self.edit_mode:
            self.edit_mode = False
            self.selected_bone = -1
            self._edit_selected_mesh = -1
        elif sym == pyglet.window.key.E:
            self.edit_mode = not self.edit_mode
            if not self.edit_mode:
                self.selected_bone = -1
                self._edit_selected_mesh = -1
        elif sym == pyglet.window.key.R and not (mods & pyglet.window.key.MOD_CTRL):
            self.frame = 0.0
            self.rot_x, self.rot_y = 12.0, -18.0
            self.zoom = 1.5
            self._bone_edit_rotations.clear()
            self._update_meshes()
        elif sym == pyglet.window.key.C and self.edit_mode:
            self._open_color_picker()
        elif sym in (pyglet.window.key._1, pyglet.window.key._2, pyglet.window.key._3,
                     pyglet.window.key._4, pyglet.window.key._5, pyglet.window.key._6,
                     pyglet.window.key._7, pyglet.window.key._8, pyglet.window.key._9):
            idx = sym - pyglet.window.key._1
            if idx < len(self.mesh_visible):
                self.mesh_visible[idx] = not self.mesh_visible[idx]
        elif sym == pyglet.window.key.SPACE:
            self.playing = not self.playing
        elif sym == pyglet.window.key.W:
            self.wireframe = not self.wireframe
        elif sym == pyglet.window.key.S and not (mods & pyglet.window.key.MOD_CTRL):
            self.show_skeleton = not self.show_skeleton
        elif sym in (pyglet.window.key.PLUS, pyglet.window.key.EQUAL):
            self.speed = min(10.0, self.speed + 0.5)
        elif sym == pyglet.window.key.MINUS:
            self.speed = max(0.1, self.speed - 0.5)
        elif sym == pyglet.window.key.LEFT:
            self.frame = max(0, int(self.frame) - 1)
            self._update_meshes()
            self.playing = False
        elif sym == pyglet.window.key.RIGHT:
            max_frame = len(self.scene.anim_times) - 1 if self.scene.anim_times else 0
            self.frame = min(max_frame, int(self.frame) + 1)
            self._update_meshes()
            self.playing = False
        if mods & pyglet.window.key.MOD_CTRL and sym == pyglet.window.key.E:
            self._export_edited()

    def _open_color_picker(self):
        try:
            import tkinter as tk
            from tkinter import colorchooser
            root = tk.Tk()
            root.withdraw()
            c = colorchooser.askcolor(title="Pick Material Color", parent=root)
            root.destroy()
            if c and c[0]:
                r, g, b = c[0]
                if self._edit_selected_mesh >= 0 and self._edit_selected_mesh < len(self.scene.mesh_groups):
                    self.scene.mesh_groups[self._edit_selected_mesh].color = (r/255.0, g/255.0, b/255.0)
                elif self.selected_bone >= 0:
                    for mi, mg in enumerate(self.scene.mesh_groups):
                        if mg.name == self.scene.node_names[self.selected_bone]:
                            mg.color = (r/255.0, g/255.0, b/255.0)
                            break
        except Exception:
            pass

    def _export_edited(self):
        import tempfile, json, struct
        fi = int(self.frame) if self.scene.anim_times else 0
        # Build a modified GLB with current bone transforms
        globals = self.scene._compute_global_matrices(fi)
        nodes = []
        for ni in range(len(self.scene.node_names)):
            m = globals[ni]
            # Decompose: translation + rotation
            t = m[:3, 3].tolist()
            # Extract rotation from 3x3 (approximate)
            rmat = m[:3, :3]
            q = _mat_to_quat(rmat)
            nodes.append({"name": self.scene.node_names[ni], "translation": t, "rotation": q,
                          "children": self.scene.node_children[ni] if ni < len(self.scene.node_children) else []})
        gltf = {"asset": {"version": "2.0", "generator": "AG Viewer Edit"},
                "nodes": nodes, "scene": 0, "scenes": [{"nodes": [0]}]}
        path = tempfile.mktemp(suffix="_pose.glb")
        from .gltf_exporter import write_glb
        write_glb(gltf, b"", path)
        self.set_caption(f"AG Viewer - Exported pose: {os.path.basename(path)}")

    def on_close(self):
        for mg in self.scene.mesh_groups:
            glDeleteVertexArrays(1, (GLuint * 1)(mg.vao))
            glDeleteBuffers(5, (GLuint * 5)(mg.vbo_pos, mg.vbo_nrm, mg.vbo_uv, mg.vbo_vcolor, mg.vbo_idx))
            if mg.tex_id.value > 0:
                glDeleteTextures(1, (GLuint * 1)(mg.tex_id))
            if mg.normal_tex_id.value > 0:
                glDeleteTextures(1, (GLuint * 1)(mg.normal_tex_id))
        glDeleteVertexArrays(3, (GLuint * 3)(self.line_vao, self._bone_color_vao, self._overlay_vao))
        glDeleteBuffers(3, (GLuint * 3)(self.line_vbo, self._bone_color_vbo, self._overlay_vbo))
        super().on_close()

    def on_file_drop(self, x: int, y: int, paths: list[str]) -> None:
        for path in paths:
            if path.lower().endswith(".glb") and os.path.exists(path):
                self._load_new_scene(path)
                break

    def _load_new_scene(self, path: str) -> None:
        for mg in self.scene.mesh_groups:
            glDeleteVertexArrays(1, (GLuint * 1)(mg.vao))
            glDeleteBuffers(5, (GLuint * 5)(mg.vbo_pos, mg.vbo_nrm, mg.vbo_uv, mg.vbo_vcolor, mg.vbo_idx))
            if mg.tex_id.value > 0:
                glDeleteTextures(1, (GLuint * 1)(mg.tex_id))
        self.scene = _load_scene(path)
        self.mesh_visible = [True] * len(self.scene.mesh_groups)
        self._bone_edit_rotations.clear()
        self.selected_bone = -1
        self._edit_selected_mesh = -1
        for mg in self.scene.mesh_groups:
            glGenVertexArrays(1, mg.vao)
            glGenBuffers(1, mg.vbo_pos)
            glGenBuffers(1, mg.vbo_nrm)
            glGenBuffers(1, mg.vbo_uv)
            glGenBuffers(1, mg.vbo_vcolor)
            glGenBuffers(1, mg.vbo_idx)
            mg.tex_id = GLuint(0)
        self._create_textures()
        self._update_meshes()
        self.frame = 0.0
        self.set_caption(f"AG Viewer - {os.path.basename(path)}")


def _load_scene(path: str) -> SceneData:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".obj":
        return _load_obj_scene(path)
    if ext == ".zip":
        return _load_zip_scene(path)
    gltf, bin_data = load_glb(path)
    return SceneData(gltf, bin_data)


def _load_zip_scene(path: str) -> SceneData:
    import zipfile, tempfile
    extract_dir = tempfile.mkdtemp(prefix="viewer_zip_")
    with zipfile.ZipFile(path, "r") as zf:
        zf.extractall(extract_dir)
    obj_path = None
    tex_path = None
    normal_path = None
    for root, _dirs, files in os.walk(extract_dir):
        for fn in files:
            if fn.lower().endswith(".obj"):
                obj_path = os.path.join(root, fn)
            elif fn.lower().endswith((".png", ".jpg", ".jpeg")):
                full = os.path.join(root, fn)
                if "_albedo" in fn:
                    tex_path = full
                elif "_normal" in fn:
                    normal_path = full
                elif tex_path is None:
                    tex_path = full
    if obj_path is None or not os.path.exists(obj_path):
        raise RuntimeError(f"No .obj file found in ZIP: {path}")
    return _load_obj_scene(obj_path, tex_path=tex_path, normal_path=normal_path)


def _load_obj_scene(obj_path: str, tex_path: str | None = None,
                    normal_path: str | None = None) -> SceneData:
    positions: list[float] = []
    normals: list[float] = []
    uvs: list[float] = []
    colors: list[float] = []
    face_indices: list[int] = []
    has_nrm = False
    has_uv = False
    has_color = False

    with open(obj_path, "r") as f:
        for line in f:
            line = line.strip()
            if line.startswith("v "):
                parts = line.split()
                positions.extend([float(parts[1]), float(parts[2]), float(parts[3])])
                if len(parts) >= 7:
                    colors.extend([float(parts[4]), float(parts[5]), float(parts[6])])
                    has_color = True
            elif line.startswith("vn "):
                parts = line.split()
                normals.extend([float(parts[1]), float(parts[2]), float(parts[3])])
                has_nrm = True
            elif line.startswith("vt "):
                parts = line.split()
                uvs.extend([float(parts[1]), 1.0 - float(parts[2])])
                has_uv = True
            elif line.startswith("f "):
                parts = line.split()
                for p in parts[1:4]:
                    vi = int(p.split("/")[0]) - 1
                    face_indices.append(vi)

    nv = len(positions) // 3
    if nv == 0:
        raise RuntimeError(f"No vertices found in OBJ: {obj_path}")

    verts_arr = np.array(positions, dtype=np.float32).reshape(-1, 3)
    norms_arr = np.array(normals, dtype=np.float32).reshape(-1, 3) if has_nrm else np.zeros((nv, 3), dtype=np.float32)
    faces_arr = np.array(face_indices, dtype=np.uint32).reshape(-1, 3)
    if has_uv and len(uvs) >= nv * 2:
        uvs_arr = np.array(uvs[:nv * 2], dtype=np.float32).reshape(-1, 2)
    else:
        has_uv = False
        uvs_arr = np.zeros((nv, 2), dtype=np.float32)
    if has_color and len(colors) >= nv * 3:
        colors_arr = np.array(colors[:nv * 3], dtype=np.float32).reshape(-1, 3)
    else:
        has_color = False
        colors_arr = np.zeros((nv, 3), dtype=np.float32)

    verts_bytes = verts_arr.tobytes()
    norms_bytes = norms_arr.tobytes()
    uvs_bytes = uvs_arr.tobytes()
    idx_bytes = faces_arr.tobytes()
    off0 = 0
    off1 = off0 + len(verts_bytes)
    off2 = off1 + len(norms_bytes)
    off3 = off2 + len(uvs_bytes)

    # Embed texture image bytes into bin_data as a separate bufferView
    tex_mime = "image/png"
    tex_data = b""
    if tex_path and os.path.exists(tex_path):
        with open(tex_path, "rb") as f:
            tex_data = f.read()
        ext = os.path.splitext(tex_path)[1].lower()
        if ext == ".jpg" or ext == ".jpeg":
            tex_mime = "image/jpeg"
        elif ext == ".webp":
            tex_mime = "image/webp"

    # Optional normal map (explicit path from ZIP, or derived from albedo)
    normal_data = b""
    normal_mime = "image/png"
    normal_source = normal_path or (os.path.join(os.path.dirname(tex_path),
        os.path.splitext(os.path.basename(tex_path))[0].replace("_albedo", "") + "_normal.png")
        if tex_path else None)
    if normal_source and os.path.exists(normal_source):
        with open(normal_source, "rb") as f:
            normal_data = f.read()

    off4 = off3 + len(idx_bytes)
    # Vertex colors (packed after index data) — only when present in the OBJ.
    color_bytes = colors_arr.tobytes()
    if has_color:
        # Align color buffer to 4 bytes (float32 already is).
        off5 = off4 + len(tex_data) + len(normal_data)
        color_offset = off5
    else:
        color_offset = 0

    attributes: dict[str, int] = {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}
    accessors: list[dict[str, Any]] = [
        {"bufferView": 0, "componentType": 5126, "count": nv, "type": "VEC3", "byteOffset": 0},
        {"bufferView": 1, "componentType": 5126, "count": nv, "type": "VEC3", "byteOffset": 0},
        {"bufferView": 2, "componentType": 5126, "count": nv, "type": "VEC2", "byteOffset": 0},
        {"bufferView": 3, "componentType": 5125, "count": len(face_indices), "type": "SCALAR", "byteOffset": 0},
    ]
    buffer_views: list[dict[str, int]] = [
        {"buffer": 0, "byteOffset": off0, "byteLength": len(verts_bytes)},
        {"buffer": 0, "byteOffset": off1, "byteLength": len(norms_bytes)},
        {"buffer": 0, "byteOffset": off2, "byteLength": len(uvs_bytes)},
        {"buffer": 0, "byteOffset": off3, "byteLength": len(idx_bytes)},
    ]
    if has_color:
        attributes["COLOR_0"] = 4
        accessors.append({"bufferView": 4, "componentType": 5126, "count": nv, "type": "VEC3", "byteOffset": 0})
        buffer_views.append({"buffer": 0, "byteOffset": color_offset, "byteLength": len(color_bytes)})

    gltf: dict[str, Any] = {
        "nodes": [{"name": "Root", "mesh": 0}],
        "meshes": [{
            "primitives": [{
                "attributes": attributes,
                "indices": 3,
                "material": 0,
            }],
        }],
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [
            {"byteLength": off3 + len(idx_bytes) + len(tex_data) + len(normal_data) + (len(color_bytes) if has_color else 0)},
        ],
    }
    bin_data = verts_bytes + norms_bytes + uvs_bytes + idx_bytes

    if tex_data:
        gltf["bufferViews"].append({
            "buffer": 0, "byteOffset": off4, "byteLength": len(tex_data),
        })
        gltf["images"] = [{
            "mimeType": tex_mime,
            "bufferView": 4,
        }]
        gltf["textures"] = [{"source": 0}]
        material = {
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": 0},
            },
        }
        if normal_data:
            off5 = off4 + len(tex_data)
            gltf["bufferViews"].append({
                "buffer": 0, "byteOffset": off5, "byteLength": len(normal_data),
            })
            gltf["images"].append({
                "mimeType": normal_mime,
                "bufferView": 5,
            })
            gltf["textures"].append({"source": 1})
            material["normalTexture"] = {"index": 1}
        gltf["materials"] = [material]
        bin_data = bin_data + tex_data + normal_data

    if has_color:
        # Place COLOR_0 bytes after the (optional) texture/normal image data so
        # they align with color_offset computed above.
        bin_data = bin_data + color_bytes

    return SceneData(gltf, bin_data)


def preview(path: str, speed: float = 1.0, reload: bool = False,
             edit: bool = False, image: str | None = None,
             skeleton_preset: str | None = None,
             character_dna: dict | None = None) -> None:
    # The character-creator (procedural rebuild) path is ONLY for the Procedural
    # tab: when --edit is supplied together with a skeleton preset. SF3D / any
    # exported mesh is shown as-is (launched without --edit --skeleton) and must
    # never be rebuilt procedurally on top of. Because the Procedural tab also
    # writes an export file before opening the viewer, we must NOT gate creator
    # mode on the file's existence — otherwise the side panel would be dead.
    creator_mode = bool(edit) and bool(skeleton_preset)
    if creator_mode:
        from .character_mesh import _extract_skeleton, _build_all_submeshes
        char_dna: dict[str, Any] = character_dna or {
            "hair": {"style": "short", "color": "black"},
            "clothing": {
                "shirt": {"color": "white"},
                "pants": {"color": "blue"},
                "shoes": {"color": "brown"},
                "hat": {"color": "red"},
            },
        }
        print(f"Loading character creator (preset={skeleton_preset})")
        skeleton = _extract_skeleton(None, char_dna, skeleton_preset)
        from .character_mesh import _thickness_for_body_type
        thickness = _thickness_for_body_type(char_dna.get("body_type"), 0.08)
        parts = _build_all_submeshes(skeleton[0], skeleton[1], char_dna, thickness)
        # Generate merged UVs + PBR textures for the viewer. The body part now
        # carries a proper per-bone unwrap; use the merged UVs directly.
        tex_pngs: list[dict[str, Any]] | None = None
        try:
            from .character_mesh import _merge_submeshes
            from .texture_generator import spherical_uvs, generate_procedural_textures
            merged_pos, merged_nrm, merged_idx, merged_colors, merged_uvs = _merge_submeshes(parts)
            # NOTE: UV list holds 2 floats/vertex, positions 3 — compare against
            # 2 * (num_vertices), not len(positions), or we always fall back to
            # the spherical projection (which puts a seam down one leg/foot).
            if len(merged_uvs) == 2 * (len(merged_pos) // 3):
                uvs_flat = merged_uvs
            else:
                uvs_flat = spherical_uvs(merged_pos)
            tex_dicts = generate_procedural_textures(
                merged_pos, merged_nrm, merged_colors, size=1024, detail_strength=0.5,
                uvs=uvs_flat,
            )
            if tex_dicts and uvs_flat:
                # Slice merged UVs back to per-part ranges
                off = 0
                for sm in parts:
                    nv = len(sm["positions"]) // 3
                    sm["uvs"] = uvs_flat[off * 2:(off + nv) * 2]
                    off += nv
                tex_pngs = tex_dicts
        except Exception as exc:
            print(f"  Texture generation skipped: {exc}")
        scene = _build_scene_from_submeshes(parts, skeleton, texture_pngs=tex_pngs)
        print(f"  Sub-meshes: {len(parts)}")
        for sm in parts:
            nv = len(sm["positions"]) // 3
            ni = len(sm["indices"]) // 3
            print(f"    {sm['name']}: {nv} verts, {ni} tris, uv={int(sm.get('uvs') is not None)}")
        window = ViewerWindow(scene, title=f"AG Viewer - Character Creator",
                              edit_mode=True, image_path=None,
                              submeshes=parts, skeleton=skeleton,
                              character_dna=char_dna)
    else:
        if not os.path.exists(path):
            print(f"File not found: {path}")
            return
        scene = _load_scene(path)
        ext = os.path.splitext(path)[1].lower()
        nodes = scene.gltf.get("nodes", [])
        anims = scene.gltf.get("animations", [])
        total_verts = sum(mg.positions.shape[0] for mg in scene.mesh_groups)
        total_idx = sum(mg.index_count for mg in scene.mesh_groups)
        print(f"Loaded: {path}")
        print(f"  Nodes: {len(nodes)}")
        print(f"  Meshes: {len(scene.mesh_groups)}")
        for mg in scene.mesh_groups:
            print(f"    {mg.name}: {mg.positions.shape[0]} verts, {mg.index_count} tris")
        print(f"  Total verts: {total_verts}, indices: {total_idx}")
        print(f"  Animation frames: {len(scene.anim_times)}")
        print(f"  Anims: {len(anims)}")
        window = ViewerWindow(scene, title=f"AG Viewer - {os.path.basename(path)}",
                              edit_mode=edit, image_path=image)

    print("Controls: [Space] Play/Pause  [W] Wireframe  [S] Skeleton  [+/-] Speed  [R] Reset  [<-/->] Frame step")
    print("Edit: [E] Toggle edit  Click bone to select  Drag to rotate  [C] Color pick  [1-9] Toggle mesh  Ctrl+E Export pose")
    window.speed = speed
    if reload and not edit:
        window._reload_mtime = os.path.getmtime(path)
        pyglet.clock.schedule_interval(lambda dt: _check_reload(window, path), 0.5)
    pyglet.app.run()


def _check_reload(window: ViewerWindow, path: str) -> None:
    try:
        mtime = os.path.getmtime(path)
        if mtime != window._reload_mtime:
            window._reload_mtime = mtime
            window._load_new_scene(path)
    except FileNotFoundError:
        pass


def main():
    import sys, argparse
    parser = argparse.ArgumentParser(description="AG Model Viewer - preview OBJ/ZIP/GLB 3D models")
    parser.add_argument("model", help="Path to model file (.obj, .zip, .glb)")
    parser.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier (default: 1.0)")
    parser.add_argument("--reload", action="store_true", help="Watch file for changes and auto-reload")
    parser.add_argument("--edit", action="store_true", help="Open side panel for character customization")
    parser.add_argument("--image", type=str, default=None, help="Source image for character editing")
    parser.add_argument("--skeleton", type=str, default=None, help="Procedural skeleton preset (default/tall/short) for editing without an image")
    parser.add_argument("--dna", type=str, default=None, help="JSON character DNA to seed the creator side panel")
    args = parser.parse_args(sys.argv[1:])
    dna = None
    if args.dna:
        try:
            dna = json.loads(args.dna)
        except Exception as e:
            print(f"  Failed to parse --dna JSON: {e}")
    preview(args.model, args.speed, reload=args.reload, edit=args.edit,
            image=args.image, skeleton_preset=args.skeleton, character_dna=dna)


if __name__ == "__main__":
    main()
