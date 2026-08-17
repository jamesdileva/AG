from __future__ import annotations
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class Blendshape:
    name: str
    vertex_deltas: np.ndarray

    def __post_init__(self) -> None:
        if self.vertex_deltas.ndim != 2 or self.vertex_deltas.shape[1] != 3:
            raise ValueError(
                f"vertex_deltas must be (N, 3), got {self.vertex_deltas.shape}"
            )


@dataclass
class BlendshapeRig:
    base_vertex_count: int
    blendshapes: list[Blendshape] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def add_blendshape(self, name: str, deltas: np.ndarray) -> Blendshape:
        bs = Blendshape(name=name, vertex_deltas=np.asarray(deltas, dtype=np.float32))
        if bs.vertex_deltas.shape[0] != self.base_vertex_count:
            raise ValueError(
                f"Blendshape '{name}' has {bs.vertex_deltas.shape[0]} deltas "
                f"but base mesh has {self.base_vertex_count} vertices"
            )
        self.blendshapes.append(bs)
        return bs

    def get_blendshape(self, name: str) -> Blendshape | None:
        for bs in self.blendshapes:
            if bs.name == name:
                return bs
        return None

    def remove_blendshape(self, name: str) -> None:
        self.blendshapes = [bs for bs in self.blendshapes if bs.name != name]

    def to_dict(self) -> dict[str, Any]:
        return {
            "base_vertex_count": self.base_vertex_count,
            "blendshapes": {
                bs.name: bs.vertex_deltas.tolist()
                for bs in self.blendshapes
            },
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BlendshapeRig:
        rig = cls(base_vertex_count=data["base_vertex_count"])
        rig.metadata = data.get("metadata", {})
        for name, deltas in data.get("blendshapes", {}).items():
            rig.blendshapes.append(
                Blendshape(name=name, vertex_deltas=np.array(deltas, dtype=np.float32))
            )
        return rig


def validate_blendshape_rig(rig: BlendshapeRig) -> list[str]:
    errors: list[str] = []
    if rig.base_vertex_count < 1:
        errors.append("base_vertex_count must be > 0")
    for bs in rig.blendshapes:
        if bs.vertex_deltas.shape[0] != rig.base_vertex_count:
            errors.append(
                f"Blendshape '{bs.name}': expected {rig.base_vertex_count} deltas, "
                f"got {bs.vertex_deltas.shape[0]}"
            )
    names = [bs.name for bs in rig.blendshapes]
    if len(names) != len(set(names)):
        seen: set[str] = set()
        for name in names:
            if name in seen:
                errors.append(f"Duplicate blendshape name: '{name}'")
            seen.add(name)
    return errors


STANDARD_FACE_SHAPES: list[str] = [
    "Blink_L",
    "Blink_R",
    "JawOpen",
    "MouthSmile_L",
    "MouthSmile_R",
    "MouthFrown_L",
    "MouthFrown_R",
    "MouthPucker",
    "MouthShrug",
    "BrowDown_L",
    "BrowDown_R",
    "BrowUp_C",
    "CheekSquint_L",
    "CheekSquint_R",
    "EyeClosed_L",
    "EyeClosed_R",
    "EyeOpen_L",
    "EyeOpen_R",
    "NoseSneer_L",
    "NoseSneer_R",
]


def make_default_face_shapes(base_vertex_count: int) -> BlendshapeRig:
    rig = BlendshapeRig(base_vertex_count=base_vertex_count)
    zero_deltas = np.zeros((base_vertex_count, 3), dtype=np.float32)
    for name in STANDARD_FACE_SHAPES:
        rig.blendshapes.append(Blendshape(name=name, vertex_deltas=zero_deltas.copy()))
    rig.metadata["type"] = "default_face_shapes"
    return rig


def populate_face_blendshapes(
    rig: BlendshapeRig,
    face_positions: list[float],
) -> BlendshapeRig:
    """Fill in heuristically-computed deltas for JawOpen, Blink_L, Blink_R.

    Uses vertex-position heuristics on the merged face mesh to determine
    which vertices belong to which region, then assigns displacement deltas.
    All other shapes remain at zero.
    """
    nv = len(face_positions) // 3
    if nv < 10:
        return rig
    pos = np.array(face_positions, dtype=np.float32).reshape(-1, 3)
    centroid = pos.mean(axis=0)

    # Heuristic regions based on relative position to centroid
    # Face is roughly: +Y = upper, -Y = lower, +Z = front, ±X = sides
    for bs in rig.blendshapes:
        if bs.name == "JawOpen":
            deltas = np.zeros_like(pos)
            for vi in range(nv):
                v = pos[vi]
                # Lower face (y < centroid) — translate down and slightly back
                dy = centroid[1] - v[1]
                if dy > 0:
                    strength = min(dy / 0.05, 1.0)
                    deltas[vi] = [0.0, -strength * 0.015, strength * 0.005]
            bs.vertex_deltas = deltas

        elif bs.name == "Blink_L":
            deltas = np.zeros_like(pos)
            for vi in range(nv):
                v = pos[vi]
                # Left eye region: x < centroid_x, z > centroid_z (front), upper face
                rx = v[0] - centroid[0]
                rz = v[2] - centroid[2]
                ry = v[1] - centroid[1]
                if rx < -0.01 and rz > 0 and ry > -0.02:
                    # Distance from approximate eye center
                    ec_x = centroid[0] - 0.03
                    ec_y = centroid[1] + 0.01
                    ec_z = centroid[2] + 0.015
                    dx = v[0] - ec_x
                    dy = v[1] - ec_y
                    dz = v[2] - ec_z
                    dist = math.sqrt(dx*dx + dy*dy + dz*dz)
                    if dist < 0.025:
                        # Scale toward eye center on Y (close lid)
                        t = max(0.0, 1.0 - dist / 0.025)
                        deltas[vi] = [0.0, -(v[1] - ec_y) * t * 0.8, 0.0]
            bs.vertex_deltas = deltas

        elif bs.name == "Blink_R":
            deltas = np.zeros_like(pos)
            for vi in range(nv):
                v = pos[vi]
                rx = v[0] - centroid[0]
                rz = v[2] - centroid[2]
                ry = v[1] - centroid[1]
                if rx > 0.01 and rz > 0 and ry > -0.02:
                    ec_x = centroid[0] + 0.03
                    ec_y = centroid[1] + 0.01
                    ec_z = centroid[2] + 0.015
                    dx = v[0] - ec_x
                    dy = v[1] - ec_y
                    dz = v[2] - ec_z
                    dist = math.sqrt(dx*dx + dy*dy + dz*dz)
                    if dist < 0.025:
                        t = max(0.0, 1.0 - dist / 0.025)
                        deltas[vi] = [0.0, -(v[1] - ec_y) * t * 0.8, 0.0]
            bs.vertex_deltas = deltas

    return rig
