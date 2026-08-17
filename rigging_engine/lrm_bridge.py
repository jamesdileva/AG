from __future__ import annotations
import json
import os
import subprocess
import sys
import tempfile
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, ClassVar
import numpy as np

from .gltf_exporter import BONE_HIERARCHY, MECANIM_REQUIRED_15, load_glb


@dataclass
class LRMResult:
    positions: np.ndarray
    normals: np.ndarray
    indices: np.ndarray
    vertex_colors: np.ndarray | None = None
    uvs: np.ndarray | None = None
    textures: list[dict] | None = None
    normal_map: bytes | None = None
    metallic: float = 0.0
    roughness: float = 1.0
    albedo_map: np.ndarray | None = None
    glb_path: str | None = None

    @property
    def num_verts(self) -> int:
        return self.positions.shape[0]

    @property
    def num_tris(self) -> int:
        return self.indices.shape[0]


_backends: dict[str, type[LRMBackend]] = {}


def register_backend(name: str, backend_cls: type[LRMBackend]):
    _backends[name] = backend_cls


def list_backends() -> list[str]:
    return list(_backends.keys())


class LRMBackend(ABC):
    name: ClassVar[str] = ""

    @abstractmethod
    def is_available(self) -> bool:
        ...

    @abstractmethod
    def generate(
        self,
        image_path: str,
        device: str = "cpu",
        remesh: str = "none",
        vertex_count: int = -1,
        texture_resolution: int = 1024,
    ) -> LRMResult:
        ...

    def estimate_vram_mb(self) -> int:
        return 0

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if cls.name:
            register_backend(cls.name, cls)


def distance_to_segment(
    p: np.ndarray, a: np.ndarray, b: np.ndarray
) -> tuple[float, float, np.ndarray]:
    ab = b - a
    ab_len = np.linalg.norm(ab)
    if ab_len < 1e-8:
        return float(np.linalg.norm(p - a)), 0.0, a
    ap = p - a
    t = np.dot(ap, ab) / (ab_len * ab_len)
    t = max(0.0, min(1.0, t))
    closest = a + t * ab
    dist = float(np.linalg.norm(p - closest))
    return dist, t, closest


def auto_skin_mesh(
    vertices: np.ndarray,
    skeleton: dict[str, tuple[float, float, float]],
    smooth_radius: float = 0.05,
) -> tuple[list[int], list[float]]:
    num_verts = vertices.shape[0]
    bone_names = [b for b, _ in BONE_HIERARCHY if b in skeleton]
    bone_positions = np.array([skeleton[b] for b in bone_names])
    bone_indices_map = {b: i for i, b in enumerate(bone_names)}

    parent_map = {}
    for child, parent in BONE_HIERARCHY:
        if child in bone_indices_map and parent in bone_indices_map:
            parent_map[child] = parent

    joints: list[int] = []
    weights: list[float] = []

    for vi in range(num_verts):
        v = vertices[vi]

        best_dist = float("inf")
        best_bone = 0
        for bi, bn in enumerate(bone_names):
            d = float(np.linalg.norm(v - bone_positions[bi]))
            if d < best_dist:
                best_dist = d
                best_bone = bi

        blended = False
        parent_bn = parent_map.get(bone_names[best_bone])
        if parent_bn is not None:
            pi = bone_indices_map[parent_bn]
            p_seg = bone_positions[pi]
            c_seg = bone_positions[best_bone]
            _, t, _ = distance_to_segment(v, p_seg, c_seg)
            if t < 0.2:
                blend = 1.0 - t / 0.2
                joints.extend([best_bone, pi, 0, 0])
                weights.extend([1.0 - blend * 0.4, blend * 0.4, 0.0, 0.0])
                blended = True

        if not blended:
            joints.extend([best_bone, 0, 0, 0])
            weights.extend([1.0, 0.0, 0.0, 0.0])

    return joints, weights


def find_crotch_y(vertices: np.ndarray, skeleton_hips_y: float) -> float:
    y_low = np.percentile(vertices[:, 1], 2)
    y_high = np.percentile(vertices[:, 1], 98)
    total_height = y_high - y_low
    search_lo = skeleton_hips_y - total_height * 0.12
    search_hi = skeleton_hips_y + total_height * 0.08
    y_range = np.linspace(max(y_low, search_lo), min(y_high, search_hi), 100)
    min_width = float('inf')
    crotch_y = skeleton_hips_y
    half_bin = total_height / 200
    for y in y_range:
        mask = np.abs(vertices[:, 1] - y) < half_bin
        if not mask.any():
            continue
        xs = vertices[mask, 0]
        width = xs.max() - xs.min()
        if width < min_width:
            min_width = width
            crotch_y = y
    return crotch_y


def retarget_skeleton(
    skeleton: dict[str, tuple[float, float, float]],
    vertices: np.ndarray,
) -> dict[str, tuple[float, float, float]]:
    vert_y = vertices[:, 1]
    y_low = np.percentile(vert_y, 2)
    y_high = np.percentile(vert_y, 98)
    bb_center_y = (y_low + y_high) / 2

    bb_center = np.array([
        (vertices[:, 0].min() + vertices[:, 0].max()) / 2,
        bb_center_y,
        (vertices[:, 2].min() + vertices[:, 2].max()) / 2,
    ])
    bb_size = np.array([
        vertices[:, 0].max() - vertices[:, 0].min(),
        y_high - y_low,
        vertices[:, 2].max() - vertices[:, 2].min(),
    ])

    skel_array = np.array([skeleton[b] for b in MECANIM_REQUIRED_15 if b in skeleton])
    skel_min = skel_array.min(axis=0)
    skel_max = skel_array.max(axis=0)
    skel_center = (skel_min + skel_max) / 2
    skel_size = skel_max - skel_min
    if skel_size[1] < 1e-6:
        return skeleton

    scale_y = bb_size[1] / skel_size[1]
    scale_z = scale_y
    scale_x = bb_size[0] / skel_size[0] if skel_size[0] > 1e-8 else scale_y

    ARM_BONES = {
        "LeftShoulder", "LeftUpperArm", "LeftLowerArm", "LeftHand",
        "RightShoulder", "RightUpperArm", "RightLowerArm", "RightHand",
    }

    result = {}
    for bn in skeleton:
        x, y, z = skeleton[bn]
        if bn in ARM_BONES:
            sx = scale_x
        else:
            sx = scale_y

        result[bn] = (
            bb_center[0] + (x - skel_center[0]) * sx,
            y_low + (y - skel_min[1]) * scale_y,
            bb_center[2] + (z - skel_center[2]) * scale_z,
        )
    return result


def _read_glb_accessor(gltf: dict, bin_data: bytes, idx_acc: int | None) -> np.ndarray:
    if idx_acc is None:
        return np.zeros((0, 3), dtype=float)
    acc = gltf["accessors"]
    bv = gltf.get("bufferViews", [])
    a = acc[idx_acc]
    bvi = a["bufferView"]
    boff = a.get("byteOffset", 0)
    count = a["count"]
    ct = a["componentType"]
    tp = a["type"]
    view = bv[bvi]
    vboff = view.get("byteOffset", 0)
    num_comps = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}.get(tp, 3)
    comp_size = {5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4}.get(ct, 4)
    data_len = count * num_comps * comp_size
    chunk = bin_data[vboff + boff : vboff + boff + data_len]
    if ct == 5126:
        arr = np.frombuffer(chunk, dtype=np.float32).reshape(count, num_comps).copy()
    elif ct == 5123:
        arr = np.frombuffer(chunk, dtype=np.uint16).reshape(count, num_comps).copy()
    elif ct == 5125:
        arr = np.frombuffer(chunk, dtype=np.uint32).reshape(count, num_comps).copy()
    elif ct == 5121:
        arr = np.frombuffer(chunk, dtype=np.uint8).reshape(count, num_comps).copy()
    else:
        arr = np.zeros((count, num_comps), dtype=float)
    return arr


def load_mesh_from_glb(glb_path: str) -> dict[str, Any] | None:
    try:
        gltf, bin_data = load_glb(glb_path)
    except Exception:
        return None
    meshes = gltf.get("meshes", [])
    if not meshes:
        return None
    mesh = meshes[0]
    prim = mesh.get("primitives", [{}])[0]
    attrs = prim.get("attributes", {})

    positions = _read_glb_accessor(gltf, bin_data, attrs.get("POSITION"))
    normals = _read_glb_accessor(gltf, bin_data, attrs.get("NORMAL"))
    indices = _read_glb_accessor(gltf, bin_data, prim.get("indices"))
    if isinstance(indices, np.ndarray) and indices.ndim > 1:
        indices = indices.flatten()

    uvs = _read_glb_accessor(gltf, bin_data, attrs.get("TEXCOORD_0"))

    colors = None
    if "COLOR_0" in attrs:
        colors = _read_glb_accessor(gltf, bin_data, attrs["COLOR_0"])

    textures_data: list[dict] = []
    for img in gltf.get("images", []):
        bvi = img.get("bufferView")
        if bvi is not None and bvi < len(gltf.get("bufferViews", [])):
            view = gltf["bufferViews"][bvi]
            voff = view.get("byteOffset", 0)
            vlen = view.get("byteLength", 0)
            img_bytes = bin_data[voff : voff + vlen]
            textures_data.append({
                "mimeType": img.get("mimeType", "image/png"),
                "data": img_bytes,
            })

    return {
        "positions": positions.astype(float),
        "normals": normals.astype(float),
        "indices": indices.astype(int),
        "uvs": uvs.astype(float) if uvs.shape[0] > 0 else None,
        "vertex_colors": colors.astype(float) if colors is not None else None,
        "has_vertex_colors": colors is not None,
        "textures": textures_data,
    }


def load_mesh_data(mesh_path: str, glb_path: str) -> dict[str, Any] | None:
    """Load mesh data from JSON (preferred, original quality), fall back to GLB."""
    if os.path.exists(mesh_path):
        import json as _json
        try:
            with open(mesh_path, "r") as f:
                data = _json.load(f)
            nv = len(data.get("positions", [])) // 3
            if nv == 0:
                return None
            return {
                "positions": np.array(data["positions"], dtype=np.float32).reshape(-1, 3),
                "normals": np.array(data.get("normals", []), dtype=np.float32).reshape(-1, 3) if data.get("normals") else np.zeros((nv, 3), dtype=np.float32),
                "indices": np.array(data.get("indices", []), dtype=np.int32).flatten() if data.get("indices") else np.array([], dtype=np.int32),
                "uvs": np.array(data.get("uvs", []), dtype=np.float32).reshape(-1, 2) if data.get("uvs") else np.zeros((nv, 2), dtype=np.float32),
                "vertex_colors": None,
                "has_vertex_colors": False,
                "textures": [],
            }
        except Exception:
            pass
    return load_mesh_from_glb(glb_path)


def check_vram_mb(device: str) -> int:
    if device != "cuda":
        return 0
    try:
        import torch
        if not torch.cuda.is_available():
            return 0
        free, _ = torch.cuda.mem_get_info()
        return free // (1024 * 1024)
    except Exception:
        return 0


def resolve_device(preferred: str = "auto", required_vram_mb: int = 0) -> str:
    if preferred == "cpu":
        return "cpu"
    try:
        import torch
        if torch.cuda.is_available():
            if required_vram_mb > 0:
                free_mb = check_vram_mb("cuda")
                if free_mb < required_vram_mb:
                    return "cpu"
            return "cuda"
    except ImportError:
        pass
    return "cpu"




class SF3DBackend(LRMBackend):
    name = "sf3d"

    def __init__(self):
        self._venv_python = self._find_venv_python()
        self._worker_script = self._find_worker_script()

    def _find_venv_python(self) -> str:
        candidates = [
            os.path.join(os.path.dirname(os.path.dirname(__file__)), ".venv_sf3d", "Scripts", "python.exe"),
        ]
        for c in candidates:
            if os.path.exists(c):
                return c
        return ""

    def _find_worker_script(self) -> str:
        candidates = [
            os.path.join(os.path.dirname(os.path.dirname(__file__)), "sf3d_worker.py"),
        ]
        for c in candidates:
            if os.path.exists(c):
                return c
        return ""

    def is_available(self) -> bool:
        return bool(self._venv_python) and bool(self._worker_script)

    def estimate_vram_mb(self) -> int:
        return 3072

    def generate(
        self,
        image_path: str,
        device: str = "cpu",
        remesh: str = "none",
        vertex_count: int = -1,
        texture_resolution: int = 1024,
    ) -> LRMResult:
        python_exe = self._venv_python
        script = self._worker_script
        if not python_exe or not script:
            raise RuntimeError(
                "SF3D backend not available. "
                "Install the .venv_sf3d environment and ensure sf3d_worker.py exists."
            )

        out_dir = tempfile.mkdtemp(prefix="lrm_sf3d_")
        glb_path = os.path.join(out_dir, "mesh.glb")
        mesh_path = os.path.join(out_dir, "mesh.json")
        tex_path = os.path.join(out_dir, "albedo.png")
        normal_path = os.path.join(out_dir, "normal.png")
        material_path = os.path.join(out_dir, "material.json")
        meta_path = os.path.join(out_dir, "meta.json")
        device_str = "cuda" if device == "cuda" else "cpu"

        cmd = [
            python_exe, script,
            image_path,
            "--output-glb", glb_path,
            "--output-mesh", mesh_path,
            "--output-tex", tex_path,
            "--output-normal", normal_path,
            "--output-material", material_path,
            "--output-meta", meta_path,
            "--device", device_str,
            "--texture-resolution", str(texture_resolution),
            "--remesh", remesh,
        ]
        if vertex_count > 0:
            cmd.extend(["--vertex-count", str(vertex_count)])

        result = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
        if result.returncode != 0:
            raise RuntimeError(f"SF3D worker failed: {result.stderr[:500]}")

        if not os.path.exists(glb_path):
            raise RuntimeError("SF3D worker produced no .glb output")

        # Load mesh data from GLB (unrolled vertices/UVs/normals have matching counts)
        mesh = load_mesh_from_glb(glb_path)
        if mesh is None:
            mesh = load_mesh_data(mesh_path, glb_path)
        if mesh is None:
            raise RuntimeError("Failed to parse SF3D mesh output")

        # Load texture from the separate PNG file (original quality, saved before GLB export)
        textures_data: list[dict] = []
        if os.path.exists(tex_path):
            with open(tex_path, "rb") as f:
                textures_data.append({
                    "mimeType": "image/png",
                    "data": f.read(),
                    "kind": "albedo",
                })

        # Normal map (huge visual-quality win for Unity PBR import)
        normal_data: bytes | None = None
        if os.path.exists(normal_path):
            with open(normal_path, "rb") as f:
                normal_data = f.read()
            textures_data.append({
                "mimeType": "image/png",
                "data": normal_data,
                "kind": "normal",
            })

        # Only fall back to GLB-embedded texture if no separate file exists
        if not textures_data:
            textures_data = list(mesh.get("textures") or [])

        # Material scalars (metallic/roughness) from SF3D
        metallic = 0.0
        roughness = 1.0
        if os.path.exists(material_path):
            try:
                with open(material_path) as f:
                    mat = json.load(f)
                metallic = float(mat.get("metallic", 0.0))
                roughness = float(mat.get("roughness", 1.0))
            except Exception:
                pass

        # Bake vertex colors from the texture for Mixamo/FBX compatibility
        vc = mesh.get("vertex_colors")
        uvs_arr = mesh.get("uvs")
        if uvs_arr is not None and uvs_arr.shape[0] > 0 and os.path.exists(tex_path):
            try:
                vc = _bake_vertex_colors(tex_path, uvs_arr)
            except Exception:
                pass

        return LRMResult(
            positions=mesh["positions"],
            normals=mesh["normals"],
            indices=mesh["indices"],
            vertex_colors=vc,
            uvs=uvs_arr,
            textures=textures_data,
            normal_map=normal_data,
            metallic=metallic,
            roughness=roughness,
            glb_path=glb_path,
        )


def get_backend(name: str = "auto") -> LRMBackend:
    if name == "auto":
        cls = _backends.get("sf3d")
        if cls is not None:
            inst = cls()
            if inst.is_available():
                return inst
        raise RuntimeError(
            "No SF3D backend available. Install with: pip install stable-fast-3d"
        )

    cls = _backends.get(name)
    if cls is None:
        raise RuntimeError(
            f"Unknown LRM backend: {name}. Available: {list(_backends.keys())}"
        )
    inst = cls()
    if not inst.is_available():
        raise RuntimeError(
            f"LRM backend '{name}' is not available (dependencies not found)"
        )
    return inst


def apply_dna_conditioning(
    character_dna: dict | None,
) -> dict:
    if character_dna is None:
        return {}
    hints = {}
    for key in ("body_type", "build", "style", "gender"):
        val = character_dna.get(key)
        if val is not None:
            hints[key] = val
    return hints


def build_lrm_mesh_data(
    rest_skeleton: dict[str, tuple[float, float, float]],
    image_path: str,
    backend: str = "auto",
    character_dna: dict | None = None,
    device: str = "auto",
    remesh: str = "none",
    vertex_count: int = -1,
    texture_resolution: int = 1024,
) -> dict[str, Any] | None:
    resolved_device = resolve_device(device)
    final_device = device if device != "auto" else resolved_device

    try:
        backend_inst = get_backend(backend)
    except RuntimeError as e:
        print(f"  AI mesh backend unavailable: {e}")
        return None

    required_vram = backend_inst.estimate_vram_mb()
    free_mb = check_vram_mb(final_device)
    if free_mb > 0 and free_mb < required_vram:
        final_device = "cpu"

    apply_dna_conditioning(character_dna)

    try:
        result: LRMResult = backend_inst.generate(
            image_path, device=final_device,
            remesh=remesh, vertex_count=vertex_count,
            texture_resolution=texture_resolution,
        )
    except Exception as e:
        print(f"  AI mesh generation failed: {e}")
        return None

    retargeted = retarget_skeleton(rest_skeleton, result.positions)
    crotch_y = find_crotch_y(result.positions, retargeted["Hips"][1])
    y_range = np.percentile(result.positions[:, 1], 98) - np.percentile(result.positions[:, 1], 2)
    shift = (crotch_y - retargeted["Hips"][1]) + y_range * 0.02
    if abs(shift) > 1e-6:
        retargeted = {
            bn: (x, y + shift, z)
            for bn, (x, y, z) in retargeted.items()
        }
    joints, weights = auto_skin_mesh(result.positions, retargeted)

    all_pos = result.positions.flatten().tolist()
    all_nrm = result.normals.flatten().tolist()
    all_jnt = list(joints)
    all_wgt = list(weights)
    all_idx = list(result.indices)

    has_textures = bool(result.textures)

    vertex_colors_list: list[float] = []
    if not has_textures and result.positions.shape[0] > 0:
        from .texture_generator import compute_vertex_colors
        pos_flat = result.positions.flatten().tolist()
        nrm_flat = result.normals.flatten().tolist() if result.normals is not None else []
        vc = compute_vertex_colors(
            pos_flat, image_path, normals=nrm_flat,
            default_color=(0.7, 0.7, 0.7),
        )
        vertex_colors_list = list(vc)

    uvs_list: list[float] = []
    if result.uvs is not None:
        uvs_list = result.uvs.flatten().tolist()

    return {
        "glb_path": result.glb_path or "",
        "retargeted_skeleton": retargeted,
        "all_pos": all_pos,
        "all_nrm": all_nrm,
        "all_jnt": all_jnt,
        "all_wgt": all_wgt,
        "all_idx": all_idx,
        "uvs": uvs_list,
        "textures": result.textures or [],
        "normal_map": result.normal_map,
        "metallic": result.metallic,
        "roughness": result.roughness,
        "vertex_colors": vertex_colors_list,
        "num_verts": result.num_verts,
        "num_idx": result.num_tris,
        "backend_used": backend_inst.__class__.name,
        "device_used": final_device,
    }


def _bake_vertex_colors(tex_path: str, uvs: np.ndarray) -> np.ndarray:
    """Sample texture at each vertex's UV coordinate to produce per-vertex RGBA colors."""
    from PIL import Image
    img = Image.open(tex_path).convert("RGBA")
    w, h = img.size
    arr = np.array(img, dtype=np.float32) / 255.0
    uvs_clipped = np.clip(uvs, 0.0, 1.0)
    px = (uvs_clipped[:, 0] * (w - 1)).astype(np.int32)
    py = ((1.0 - uvs_clipped[:, 1]) * (h - 1)).astype(np.int32)
    px = np.clip(px, 0, w - 1)
    py = np.clip(py, 0, h - 1)
    return arr[py, px]


def get_available_backends_info() -> list[dict[str, Any]]:
    info = []
    for name, cls in _backends.items():
        inst = cls()
        info.append({
            "name": name,
            "available": inst.is_available(),
            "vram_mb": inst.estimate_vram_mb(),
        })
    return info
