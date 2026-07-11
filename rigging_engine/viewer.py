from __future__ import annotations
import ctypes
import math
import os
from typing import Any
import numpy as np
import pyglet
from pyglet.gl import *
from pyglet.graphics.shader import Shader, ShaderProgram
from PIL import Image
import io

from .gltf_exporter import load_glb

VERT_SHADER_SRC = """
#version 330 core
layout(location = 0) in vec3 in_pos;
layout(location = 1) in vec3 in_nrm;
layout(location = 2) in vec2 in_uv;
uniform mat4 u_mvp;
uniform mat4 u_model;
uniform int u_has_uv;
out vec3 v_normal;
out vec3 v_pos;
out vec2 v_uv;
void main() {
    vec4 world = u_model * vec4(in_pos, 1.0);
    v_pos = world.xyz;
    v_normal = normalize(mat3(u_model) * in_nrm);
    v_uv = in_uv;
    gl_Position = u_mvp * vec4(in_pos, 1.0);
}
"""

FRAG_SHADER_SRC = """
#version 330 core
in vec3 v_normal;
in vec3 v_pos;
in vec2 v_uv;
uniform vec3 u_light_dir;
uniform vec3 u_color;
uniform int u_has_uv;
uniform sampler2D u_tex;
out vec4 frag_color;
void main() {
    vec3 n = normalize(v_normal);
    float diff = max(dot(n, normalize(u_light_dir)), 0.0);
    float ambient = 0.3;
    float light = ambient + diff * 0.7;
    vec3 base = u_color;
    if (u_has_uv == 1) {
        vec4 tex_color = texture(u_tex, v_uv);
        if (tex_color.a > 0.01) {
            base = tex_color.rgb;
        }
    }
    frag_color = vec4(base * light, 1.0);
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
        self.flat_positions: np.ndarray = np.zeros(0, dtype=float)
        self.flat_normals: np.ndarray = np.zeros(0, dtype=float)
        self.flat_uvs: np.ndarray = np.zeros(0, dtype=float)
        self.vao = GLuint()
        self.vbo_pos = GLuint()
        self.vbo_nrm = GLuint()
        self.vbo_uv = GLuint()
        self.vbo_idx = GLuint()
        self.index_count = 0
        self.tex_id = GLuint(0)
        self.texture_loaded = False


class SceneData:
    def __init__(self, gltf: dict, bin_data: bytes):
        self.gltf = gltf
        self.bin = bin_data
        self.mesh_groups: list[MeshGroup] = []
        self._bone_edit_rotations: dict[int, np.ndarray] = {}
        self.images: list[bytes] = []
        self.material_tex_index: list[int] = []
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
                r = n.get("rotation", [0, 0, 1, 0])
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
            if "indices" in prim:
                idx = _accessor_data(self.gltf, prim["indices"], self.bin).flatten()
                max_valid = mg.positions.shape[0]
                mg.indices = idx[idx < max_valid].astype(int)
            mg.flat_positions = mg.positions.flatten()
            mg.flat_normals = mg.normals.flatten()
            if mg.uvs.size > 0:
                mg.flat_uvs = mg.uvs.flatten()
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
        self.inverse_bind_matrices: list[np.ndarray] = []
        self.skin_joint_nodes: list[int] = []
        skins = self.gltf.get("skins", [])
        if skins:
            skin = skins[0]
            ibm_data = _accessor_data(self.gltf, skin["inverseBindMatrices"], self.bin)
            jnodes = skin.get("joints", [])
            self.skin_joint_nodes = jnodes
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
            valid = (w >= 1e-6) & (j >= 0) & (j < len(self.skin_joint_nodes))
            v_idx = np.where(valid)[0]
            if len(v_idx) == 0:
                continue
            M_batch = M_all[j[v_idx]]
            w_v = w[v_idx]
            p_batch = p_h[v_idx]
            result = np.einsum('nij,nj->ni', M_batch, p_batch)
            skinned[v_idx] += w_v[:, None] * result
        pos_skinned = skinned[:, :3] / np.maximum(skinned[:, 3:4], 1e-8)
        mg.flat_positions = pos_skinned.flatten()
        idx = mg.indices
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
        global_mats = [np.eye(4) for _ in range(num_nodes)]
        for ni in range(num_nodes):
            if self.node_parents[ni] >= 0:
                global_mats[ni] = global_mats[self.node_parents[ni]] @ local[ni]
            else:
                global_mats[ni] = local[ni]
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


class ViewerWindow(pyglet.window.Window):
    def __init__(self, scene: SceneData, title: str = "AG Animation Viewer"):
        display = pyglet.display.get_display()
        super().__init__(800, 600, caption=title, resizable=True, display=display)
        self.scene = scene
        self.playing = True
        self.frame = 0.0
        self.speed = 1.0
        self.show_skeleton = True
        self.wireframe = False
        self.rot_x = 30.0
        self.rot_y = -45.0
        self.zoom = 1.5
        self._last_fi = -1

        # Edit mode state
        self.edit_mode = False
        self.selected_bone = -1
        self.mesh_visible = [True] * len(scene.mesh_groups)
        self._edit_selected_mesh = -1
        self._bone_drag_start_angles: tuple[float, float] | None = None
        self._bone_edit_rotations: dict[int, np.ndarray] = {}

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
            glGenBuffers(1, mg.vbo_idx)
            mg.tex_id = GLuint(0)

        self._create_textures()

        self._bone_color_vao = GLuint()
        self._bone_color_vbo = GLuint()
        glGenVertexArrays(1, self._bone_color_vao)
        glGenBuffers(1, self._bone_color_vbo)

        self._update_meshes()
        pyglet.clock.schedule_interval(self._tick, 1.0 / 60.0)

    def _tick(self, dt):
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
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT)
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

        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, mg.vbo_idx)
        idx = mg.indices.astype(np.uint32)
        arr_i = (GLuint * (idx.size))(*idx)
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, ctypes.sizeof(arr_i), arr_i, GL_STATIC_DRAW)

        glBindVertexArray(0)

    def _compute_mvp(self) -> tuple[np.ndarray, np.ndarray]:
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
        return mvp, model

    def on_draw(self):
        self.clear()
        glEnable(GL_DEPTH_TEST)
        glEnable(GL_CULL_FACE)
        glCullFace(GL_BACK)
        glClearColor(0.15, 0.15, 0.2, 1.0)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        mvp, model = self._compute_mvp()
        ld = np.array([2, 3, 4], dtype=float)
        ld /= np.linalg.norm(ld)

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
            disp_color = (1.0, 1.0, 0.0) if self.edit_mode and mi == self._edit_selected_mesh else mg.color
            self.mesh_prog["u_color"] = disp_color
            if mg.texture_loaded and mg.tex_id.value > 0:
                glActiveTexture(GL_TEXTURE0)
                glBindTexture(GL_TEXTURE_2D, mg.tex_id)
                self.mesh_prog["u_tex"] = 0
                self.mesh_prog["u_has_uv"] = 1
            else:
                self.mesh_prog["u_has_uv"] = 0

            glBindVertexArray(mg.vao)
            glDrawElements(GL_TRIANGLES, mg.index_count, GL_UNSIGNED_INT, None)
            glBindVertexArray(0)

        if self.wireframe:
            glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)

        if self.show_skeleton:
            fi = int(self.frame) if self.scene.anim_times else 0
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
                    hl_pts = np.array([p1[0], p1[1], p1[2], p2[0], p2[1], p2[2]], dtype=float)
                    self.line_prog.use()
                    self.line_prog["u_mvp"] = mvp.T.flatten().tolist()
                    self.line_prog["u_color"] = (0.3, 1.0, 0.3)
                    glBindVertexArray(self._bone_color_vao)
                    glBindBuffer(GL_ARRAY_BUFFER, self._bone_color_vbo)
                    arr = (GLfloat * (hl_pts.size))(*hl_pts)
                    glBufferData(GL_ARRAY_BUFFER, ctypes.sizeof(arr), arr, GL_DYNAMIC_DRAW)
                    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, None)
                    glEnableVertexAttribArray(0)
                    glLineWidth(4.0)
                    glDrawArrays(GL_LINES, 0, 2)
                    glLineWidth(1.0)
                    glBindVertexArray(0)

        glUseProgram(0)

    def on_resize(self, w, h):
        glViewport(0, 0, w, h)

    def on_mouse_press(self, x, y, button, modifiers):
        self.drag_start = (x, y)
        if self.edit_mode and button == pyglet.window.mouse.LEFT:
            selected = self._pick_bone(x, y)
            if selected >= 0:
                self.selected_bone = selected
                self._bone_drag_start_angles = None

    def _pick_bone(self, mx: int, my: int) -> int:
        fi = int(self.frame) if self.scene.anim_times else 0
        globals = self.scene._compute_global_matrices(fi)
        mvp, _ = self._compute_mvp()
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
        self.zoom = max(0.3, min(10.0, self.zoom - scroll_y * 0.1))

    def on_key_press(self, sym, mods):
        if sym == pyglet.window.key.ESCAPE and self.edit_mode:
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
            self.rot_x, self.rot_y = 30.0, -45.0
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
        elif sym == pyglet.window.key.W and not self.edit_mode:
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
            glDeleteBuffers(4, (GLuint * 4)(mg.vbo_pos, mg.vbo_nrm, mg.vbo_uv, mg.vbo_idx))
            if mg.tex_id.value > 0:
                glDeleteTextures(1, (GLuint * 1)(mg.tex_id))
        glDeleteVertexArrays(2, (GLuint * 2)(self.line_vao, self._bone_color_vao))
        glDeleteBuffers(2, (GLuint * 2)(self.line_vbo, self._bone_color_vbo))
        super().on_close()

    def on_file_drop(self, x: int, y: int, paths: list[str]) -> None:
        for path in paths:
            if path.lower().endswith(".glb") and os.path.exists(path):
                self._load_new_scene(path)
                break

    def _load_new_scene(self, path: str) -> None:
        for mg in self.scene.mesh_groups:
            glDeleteVertexArrays(1, (GLuint * 1)(mg.vao))
            glDeleteBuffers(4, (GLuint * 4)(mg.vbo_pos, mg.vbo_nrm, mg.vbo_uv, mg.vbo_idx))
            if mg.tex_id.value > 0:
                glDeleteTextures(1, (GLuint * 1)(mg.tex_id))
        gltf, bin_data = load_glb(path)
        self.scene = SceneData(gltf, bin_data)
        self.mesh_visible = [True] * len(self.scene.mesh_groups)
        self._bone_edit_rotations.clear()
        self.selected_bone = -1
        self._edit_selected_mesh = -1
        for mg in self.scene.mesh_groups:
            glGenVertexArrays(1, mg.vao)
            glGenBuffers(1, mg.vbo_pos)
            glGenBuffers(1, mg.vbo_nrm)
            glGenBuffers(1, mg.vbo_uv)
            glGenBuffers(1, mg.vbo_idx)
            mg.tex_id = GLuint(0)
        self._create_textures()
        self._update_meshes()
        self.frame = 0.0
        self.set_caption(f"AG Viewer - {os.path.basename(path)}")


def preview(glb_path: str, speed: float = 1.0, reload: bool = False) -> None:
    if not os.path.exists(glb_path):
        print(f"File not found: {glb_path}")
        return
    gltf, bin_data = load_glb(glb_path)
    scene = SceneData(gltf, bin_data)
    nodes = gltf.get("nodes", [])
    anims = gltf.get("animations", [])
    total_verts = sum(mg.positions.shape[0] for mg in scene.mesh_groups)
    total_idx = sum(mg.index_count for mg in scene.mesh_groups)
    print(f"Loaded: {glb_path}")
    print(f"  Nodes: {len(nodes)}")
    print(f"  Meshes: {len(scene.mesh_groups)}")
    for mg in scene.mesh_groups:
        print(f"    {mg.name}: {mg.positions.shape[0]} verts, {mg.index_count} tris")
    print(f"  Total verts: {total_verts}, indices: {total_idx}")
    print(f"  Animation frames: {len(scene.anim_times)}")
    print(f"  Anims: {len(anims)}")
    print("Controls: [Space] Play/Pause  [W] Wireframe  [S] Skeleton  [+/-] Speed  [R] Reset  [<-/->] Frame step")
    print("Edit: [E] Toggle edit  Click bone to select  Drag to rotate  [C] Color pick  [1-9] Toggle mesh  Ctrl+E Export pose")
    window = ViewerWindow(scene, title=f"AG Viewer - {os.path.basename(glb_path)}")
    window.speed = speed
    if reload:
        window._reload_mtime = os.path.getmtime(glb_path)
        pyglet.clock.schedule_interval(lambda dt: _check_reload(window, glb_path), 0.5)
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
    parser = argparse.ArgumentParser(description="AG Animation Viewer - preview GLB animations")
    parser.add_argument("glb", help="Path to GLB file")
    parser.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier (default: 1.0)")
    parser.add_argument("--reload", action="store_true", help="Watch file for changes and auto-reload")
    args = parser.parse_args(sys.argv[1:])
    preview(args.glb, args.speed, reload=args.reload)


if __name__ == "__main__":
    main()
