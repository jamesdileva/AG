from __future__ import annotations
from typing import Any


def build_physics_bones(
    points_3d: dict[str, tuple[float, float, float]],
    hair_meshes: list[dict[str, Any]] | None = None,
    clothing_meshes: list[dict[str, Any]] | None = None,
) -> dict[str, tuple[float, float, float]]:
    extra: dict[str, tuple[float, float, float]] = {}

    if hair_meshes and "Head" in points_3d:
        head = points_3d["Head"]
        hair_low_y = head[1]
        for mesh in hair_meshes:
            pos_list = mesh.get("positions", [])
            for i in range(1, len(pos_list), 3):
                y = pos_list[i]
                if y < hair_low_y:
                    hair_low_y = y
        extent = head[1] - hair_low_y
        if extent > 0.08:
            num = min(3, max(2, int(extent / 0.08)))
            for i in range(num):
                t = (i + 1) / num
                name = f"Hair_Strand_{i}"
                pos = (head[0], head[1] - t * extent * 0.8, head[2])
                extra[name] = pos

    if clothing_meshes and "Chest" in points_3d:
        cape_low_y = points_3d["Chest"][1]
        for mesh in clothing_meshes:
            pos_list = mesh.get("positions", [])
            for i in range(1, len(pos_list), 3):
                y = pos_list[i]
                if y < cape_low_y:
                    cape_low_y = y
        chest = points_3d["Chest"]
        extent = chest[1] - cape_low_y
        if extent > 0.12:
            num = min(2, max(1, int(extent / 0.1)))
            for i in range(num):
                t = (i + 1) / num
                name = f"Cape_Chain_{i}"
                back_z = chest[2] - 0.08 * (t + 1)
                pos = (chest[0], chest[1] - t * extent * 0.7, back_z)
                extra[name] = pos

    return extra


def get_physics_hierarchy(
    extra_points: dict[str, tuple[float, float, float]],
    points_3d: dict[str, tuple[float, float, float]],
) -> list[tuple[str, str | None]]:
    hierarchy: list[tuple[str, str | None]] = []
    for name in extra_points:
        if name.startswith("Hair_Strand_"):
            idx = int(name.split("_")[-1])
            parent = "Head" if idx == 0 else f"Hair_Strand_{idx - 1}"
            hierarchy.append((name, parent))
        elif name.startswith("Cape_Chain_"):
            idx = int(name.split("_")[-1])
            parent = "Chest" if idx == 0 else f"Cape_Chain_{idx - 1}"
            hierarchy.append((name, parent))
    return hierarchy
