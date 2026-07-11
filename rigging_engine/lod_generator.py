from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .implicit_mesh import _decimate_vertex_clustering


@dataclass
class LodConfig:
    target_tris_lod1: int = 0
    target_tris_lod2: int = 0
    preserve_boundaries: bool = True

    @classmethod
    def from_base_count(cls, base_tris: int) -> LodConfig:
        return cls(
            target_tris_lod1=max(4, base_tris // 2),
            target_tris_lod2=max(4, base_tris // 4),
        )


LodLevels = dict[str, dict[str, Any]]


def generate_lod(
    verts: np.ndarray,
    faces: np.ndarray,
    target_tris: int,
) -> dict[str, Any] | None:
    if faces.shape[0] <= target_tris:
        return {
            "vertices": verts,
            "faces": faces,
            "num_verts": verts.shape[0],
            "num_faces": faces.shape[0],
        }
    dv, df = _decimate_vertex_clustering(verts, faces, target_tris)
    if dv.shape[0] < 3 or df.shape[0] < 1:
        return None
    return {
        "vertices": dv,
        "faces": df,
        "num_verts": dv.shape[0],
        "num_faces": df.shape[0],
    }


def generate_lods(
    verts: np.ndarray,
    faces: np.ndarray,
    config: LodConfig | None = None,
) -> LodLevels:
    if config is None:
        config = LodConfig.from_base_count(faces.shape[0])
    result: LodLevels = {
        "lod0": {
            "vertices": verts,
            "faces": faces,
            "num_verts": verts.shape[0],
            "num_faces": faces.shape[0],
        },
    }
    lod1 = generate_lod(verts, faces, config.target_tris_lod1)
    if lod1 is not None:
        result["lod1"] = lod1
    lod2 = generate_lod(verts, faces, config.target_tris_lod2)
    if lod2 is not None:
        result["lod2"] = lod2
    return result
