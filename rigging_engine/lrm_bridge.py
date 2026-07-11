from __future__ import annotations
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
    def generate(self, image_path: str, device: str = "cpu") -> LRMResult:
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


def retarget_skeleton(
    skeleton: dict[str, tuple[float, float, float]],
    vertices: np.ndarray,
) -> dict[str, tuple[float, float, float]]:
    bb_min = vertices.min(axis=0)
    bb_max = vertices.max(axis=0)
    bb_center = (bb_min + bb_max) / 2
    bb_size = bb_max - bb_min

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
            bb_min[1] + (y - skel_min[1]) * scale_y,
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


class TripoSRBackend(LRMBackend):
    name = "triposr"

    def is_available(self) -> bool:
        return bool(self._find_script())

    def estimate_vram_mb(self) -> int:
        return 2048

    def _find_script(self) -> str:
        base = os.path.dirname(os.path.dirname(__file__))
        candidates = [
            os.path.join(base, "triposr", "run.py"),
            os.path.join(base, "TripoSR", "run.py"),
        ]
        for c in candidates:
            if os.path.exists(c):
                return c
        return ""

    def _find_python(self) -> str:
        venv = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "triposr", ".venv", "Scripts", "python.exe"
        )
        if os.path.exists(venv):
            return venv
        return sys.executable

    def generate(self, image_path: str, device: str = "cpu") -> LRMResult:
        script = self._find_script()
        if not script:
            raise RuntimeError("TripoSR not found at expected paths")

        out_dir = tempfile.mkdtemp(prefix="lrm_triposr_")
        python_exe = self._find_python()

        mc_res = 256
        cmd = [
            python_exe, script,
            image_path,
            "--device", device,
            "--mc-resolution", str(mc_res),
            "--output-dir", out_dir,
            "--model-save-format", "glb",
        ]
        env = os.environ.copy()
        env["PYTHONPATH"] = os.path.dirname(script)
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300, env=env)
        if result.returncode != 0:
            raise RuntimeError(f"TripoSR failed: {result.stderr[:500]}")

        glb_path = None
        for root, dirs, files in os.walk(out_dir):
            for f in files:
                if f.endswith(".glb"):
                    glb_path = os.path.join(root, f)
                    break

        if not glb_path:
            raise RuntimeError("TripoSR produced no .glb output")

        mesh = load_mesh_from_glb(glb_path)
        if mesh is None:
            raise RuntimeError("Failed to parse TripoSR GLB output")

        return LRMResult(
            positions=mesh["positions"],
            normals=mesh["normals"],
            indices=mesh["indices"],
            vertex_colors=mesh["vertex_colors"],
            glb_path=glb_path,
        )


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

    def generate(self, image_path: str, device: str = "cpu") -> LRMResult:
        python_exe = self._venv_python
        script = self._worker_script
        if not python_exe or not script:
            raise RuntimeError(
                "SF3D backend not available. "
                "Install the .venv_sf3d environment and ensure sf3d_worker.py exists."
            )

        out_dir = tempfile.mkdtemp(prefix="lrm_sf3d_")
        glb_path = os.path.join(out_dir, "mesh.glb")
        meta_path = os.path.join(out_dir, "meta.json")
        device_str = "cuda" if device == "cuda" else "cpu"

        cmd = [
            python_exe, script,
            image_path,
            "--output-glb", glb_path,
            "--output-meta", meta_path,
            "--device", device_str,
            "--texture-resolution", "1024",
            "--remesh", "none",
        ]

        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if result.returncode != 0:
            raise RuntimeError(f"SF3D worker failed: {result.stderr[:500]}")

        if not os.path.exists(glb_path):
            raise RuntimeError("SF3D worker produced no .glb output")

        mesh = load_mesh_from_glb(glb_path)
        if mesh is None:
            raise RuntimeError("Failed to parse SF3D GLB output")

        return LRMResult(
            positions=mesh["positions"],
            normals=mesh["normals"],
            indices=mesh["indices"],
            vertex_colors=mesh["vertex_colors"],
            uvs=mesh.get("uvs"),
            textures=mesh.get("textures"),
            glb_path=glb_path,
        )


def get_backend(name: str = "auto") -> LRMBackend:
    if name == "auto":
        for candidate in ["sf3d", "triposr"]:
            cls = _backends.get(candidate)
            if cls is not None:
                inst = cls()
                if inst.is_available():
                    return inst
        raise RuntimeError(
            "No LRM backend available. Install SF3D (pip install stable-fast-3d) "
            "or ensure TripoSR is set up at ../triposr/run.py"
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
) -> dict[str, Any] | None:
    resolved_device = resolve_device(device)
    final_device = device if device != "auto" else resolved_device

    try:
        backend_inst = get_backend(backend)
    except RuntimeError:
        return None

    required_vram = backend_inst.estimate_vram_mb()
    free_mb = check_vram_mb(final_device)
    if free_mb > 0 and free_mb < required_vram:
        final_device = "cpu"

    apply_dna_conditioning(character_dna)

    try:
        result: LRMResult = backend_inst.generate(image_path, device=final_device)
    except Exception:
        return None

    retargeted = retarget_skeleton(rest_skeleton, result.positions)
    joints, weights = auto_skin_mesh(result.positions, retargeted)

    all_pos = result.positions.flatten().tolist()
    all_nrm = result.normals.flatten().tolist()
    all_jnt = list(joints)
    all_wgt = list(weights)
    all_idx = list(result.indices)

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
        "num_verts": result.num_verts,
        "num_idx": result.num_tris,
        "backend_used": backend_inst.__class__.name,
        "device_used": final_device,
    }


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
