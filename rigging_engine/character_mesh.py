from __future__ import annotations
import math
import os
from typing import Any


# Body-type → thickness-ratio multipliers (Phase 3).
# Slim characters are thinner; heavy/muscular are thicker.
_BODY_TYPE_THICKNESS: dict[str, float] = {
    "slim": 0.75,
    "average": 1.0,
    "muscular": 1.25,
    "heavy": 1.5,
}


def _thickness_for_body_type(body_type: str | None, base: float = 0.08) -> float:
    if not body_type:
        return base
    return base * _BODY_TYPE_THICKNESS.get(body_type, 1.0)


def generate_character(
    image_path: str | None = None,
    output_path: str = "character.zip",
    mode: str = "procedural",
    device: str = "auto",
    remesh: str = "quad",
    vertex_count: int = 50000,
    texture_resolution: int = 1024,
    character_dna: dict | None = None,
    thickness_ratio: float = 0.08,
    skeleton_preset: str | None = None,
    subdivide: int = 0,
) -> dict[str, Any]:
    if mode == "procedural":
        return _generate_procedural(
            image_path, output_path,
            character_dna=character_dna,
            thickness_ratio=thickness_ratio,
            skeleton_preset=skeleton_preset,
            subdivide=subdivide,
        )
    if image_path is None:
        raise ValueError("image_path is required for SF3D mode")
    return _generate_sf3d(
        image_path, output_path,
        device=device,
        remesh=remesh,
        vertex_count=vertex_count,
        texture_resolution=texture_resolution,
    )


def _generate_sf3d(
    image_path: str,
    output_path: str,
    device: str = "auto",
    remesh: str = "quad",
    vertex_count: int = 50000,
    texture_resolution: int = 1024,
) -> dict[str, Any]:
    from .lrm_bridge import get_backend, resolve_device, check_vram_mb
    from .obj_exporter import export_obj_zip

    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Source image not found: {image_path}")

    resolved_device = resolve_device(device)
    final_device = device if device != "auto" else resolved_device
    backend_inst = get_backend("sf3d")
    free_mb = check_vram_mb(final_device)
    if free_mb > 0 and free_mb < backend_inst.estimate_vram_mb():
        final_device = "cpu"

    result = backend_inst.generate(
        image_path, device=final_device,
        remesh=remesh, vertex_count=vertex_count,
        texture_resolution=texture_resolution,
    )

    if not output_path.lower().endswith(".zip"):
        output_path = output_path.rsplit(".", 1)[0] + ".zip"

    verts = result.positions.flatten().tolist()
    nrms = result.normals.flatten().tolist()
    idxs = list(result.indices)
    uvs_list = result.uvs.flatten().tolist() if result.uvs is not None and result.uvs.size > 0 else None
    tex_list = result.textures or None

    exported = []
    export_obj_zip(verts, nrms, idxs, output_path, uvs=uvs_list, textures=tex_list)
    exported.append(output_path)

    return {
        "output_path": output_path,
        "exported": exported,
        "num_verts": result.num_verts,
        "num_tris": result.num_tris,
        "backend_used": "sf3d",
        "device_used": final_device,
        "mode": "sf3d",
    }


def _extract_skeleton(
    image_path: str | None = None,
    character_dna: dict | None = None,
    skeleton_preset: str | None = None,
    use_makehuman: bool = True,
) -> tuple[dict[str, tuple[float, float, float]], dict[str, int]]:
    from .gltf_exporter import BONE_HIERARCHY

    if use_makehuman:
        # MakeHuman base mesh + Mixamo/Unity rig. Rest positions come straight
        # from the bundled rig JSON (metres). The body is built from the CC0
        # MakeHuman mesh, so no procedural skeleton is needed.
        from . import makehuman_assets as mh
        rig = mh.load_rig()
        rest_3d = {b["name"]: tuple(b["head"]) for b in rig}
        # Node 0 is the synthetic Root; mixamo bones start at index 1 so the
        # viewer/GLB node numbering stays consistent with the rest of the code.
        node_indices = {b["name"]: i + 1 for i, b in enumerate(rig)}
        node_indices["Root"] = 0
        rest_3d["Root"] = (0.0, 0.0, 0.0)
        return rest_3d, node_indices

    if skeleton_preset:
        from .procedural_skeleton import get_procedural_skeleton
        props = ((character_dna or {}).get("proportions") or {}) if character_dna else {}
        features = ((character_dna or {}).get("features") or {}) if character_dna else {}
        girth = float((character_dna or {}).get("girth", 1.0) or 1.0) if character_dna else 1.0
        posture = ((character_dna or {}).get("posture") or {}) if character_dna else {}
        rest_3d = get_procedural_skeleton(skeleton_preset, symmetric=True,
                                          proportions=props, features=features,
                                          girth=girth, posture=posture)
    else:
        from .image_processor import load_image
        from .keypoint_extractor import extract_mecanim_2d
        from .spatial_lifter import lift_to_3d, apply_symmetry

        if image_path is None:
            raise ValueError("image_path is required when not using --skeleton")

        rest_img = load_image(image_path)
        rest_mecanim = extract_mecanim_2d(rest_img, None)
        rest_3d = lift_to_3d(rest_mecanim["front"], rest_mecanim["side"])
        rest_3d = apply_symmetry(rest_3d, enabled=True)

        if character_dna and character_dna.get("ai_refine", True):
            from .ai_refiner import refine_body_proportions, refine_shoulder_width
            rest_3d = refine_body_proportions(rest_3d, rest_mecanim["front"])
            rest_3d = refine_shoulder_width(rest_3d, rest_mecanim["front"])

    node_indices = {b: i for i, (b, _) in enumerate(BONE_HIERARCHY) if b in rest_3d}

    return rest_3d, node_indices


def _build_all_submeshes(
    rest_3d: dict[str, tuple[float, float, float]],
    node_indices: dict[str, int],
    character_dna: dict | None = None,
    thickness_ratio: float = 0.08,
    remesh: str = "manifold",
    body_only: bool = True,
) -> list[dict[str, Any]]:
    from .mesh_builder import _build_bone_boxes, radii_for, apply_surface_relief
    from .gltf_exporter import BONE_HIERARCHY
    from .clothing_mesh import build_clothing_meshes
    from .face_mesh import build_face_meshes
    from .hair_mesh import build_hair_meshes
    from .accessory_mesh import build_accessory_meshes

    dna = character_dna or {}
    detail = float(dna.get("skin_detail", 0.0)) or 0.0
    is_mixamo = any(k.startswith("mixamorig:") for k in node_indices)

    body_part = _build_body(rest_3d, node_indices, character_dna,
                             thickness_ratio, remesh=remesh)
    body_pos = body_part["positions"]
    body_nrm = body_part["normals"]
    body_joints = body_part["joints"]
    body_weights = body_part["weights"]
    body_idx = body_part["indices"]

    parts: list[dict[str, Any]] = [body_part]

    def _merge_into_one(group_name: str, items: list[dict[str, Any]]) -> dict[str, Any] | None:
        """Merge multiple sub-mesh pieces into a single combined submesh.

        Per-piece ``color`` values are baked into a per-vertex color array so
        the viewer can show, e.g., blue eyes + skin-toned face in one group.
        """
        merged_pos: list[float] = []
        merged_nrm: list[float] = []
        merged_idx: list[int] = []
        merged_joints: list[int] = []
        merged_weights: list[float] = []
        merged_colors: list[float] = []
        for sm in items:
            p = sm.get("positions", [])
            n = sm.get("normals", [])
            i = sm.get("indices", [])
            if not p or not i:
                continue
            nv = len(p) // 3
            offset = len(merged_pos) // 3
            merged_pos.extend(p)
            merged_nrm.extend(n)
            j = sm.get("joints")
            w = sm.get("weights")
            if j is not None and w is not None:
                merged_joints.extend(j)
                merged_weights.extend(w)
            col = sm.get("color") or [0.7, 0.7, 0.7]
            merged_colors.extend(col * nv)
            for idx in i:
                merged_idx.append(idx + offset)
        if not merged_pos:
            return None
        entry: dict[str, Any] = {
            "name": group_name,
            "positions": merged_pos,
            "normals": merged_nrm,
            "indices": merged_idx,
            "colors": merged_colors,
        }
        if merged_joints:
            entry["joints"] = merged_joints
            entry["weights"] = merged_weights
        return entry

    if character_dna and not body_only:
        clothing = build_clothing_meshes(
            rest_3d, BONE_HIERARCHY, node_indices, character_dna, thickness_ratio,
            body_mesh=parts[0],
        )
        merged = _merge_into_one("clothing", clothing or [])
        if merged:
            parts.append(merged)

    if is_mixamo:
        # MakeHuman base mesh already ships a fully sculpted head (nose, eye
        # sockets, mouth, ears) from its targets, so we do NOT layer our legacy
        # procedural face spheres on top. Face editing uses MH expression
        # targets (deferred). Skip the "face" part entirely for the mixamo path.
        pass
    else:
        face = build_face_meshes(rest_3d, BONE_HIERARCHY, node_indices, thickness_ratio,
                                 face_dna=character_dna,
                                 features=character_dna.get("features") if character_dna else None,
                                 eye_glow=float((character_dna or {}).get("eye_glow", 0.6)) if character_dna else 0.6)
        merged = _merge_into_one("face", face or [])
        if merged:
            # Build blendshape rig from merged face geometry
            from .blendshape_rig import make_default_face_shapes, populate_face_blendshapes
            nv = len(merged.get("positions", [])) // 3
            if nv > 0:
                rig = make_default_face_shapes(nv)
                rig = populate_face_blendshapes(rig, merged["positions"])
                merged["blendshape_rig"] = rig
            parts.append(merged)

    if not body_only:
        hair_style = "short"
        hair_color = "black"
        if character_dna and "hair" in character_dna:
            hair_style = character_dna["hair"].get("style", "short")
            hair_color = character_dna["hair"].get("color", "black")
        hair = build_hair_meshes(rest_3d, BONE_HIERARCHY, node_indices, hair_style, hair_color, thickness_ratio)
        merged = _merge_into_one("hair", hair or [])
        if merged:
            parts.append(merged)

        if character_dna:
            accessories = build_accessory_meshes(rest_3d, BONE_HIERARCHY, node_indices, character_dna, thickness_ratio)
            merged = _merge_into_one("accessories", accessories or [])
            if merged:
                parts.append(merged)

    # Body vertex colors follow the chosen skin tone (no image → flat skin).
    skin = [0.7, 0.7, 0.7]
    if character_dna:
        from .face_mesh import _parse_color
        parsed = _parse_color(character_dna.get("skin_color"))
        if parsed:
            skin = parsed
    body_nv = len(body_pos) // 3
    parts[0]["colors"] = skin * body_nv

    return parts


def _build_body(
    rest_3d: dict[str, tuple[float, float, float]],
    node_indices: dict[str, int],
    character_dna: dict | None = None,
    thickness_ratio: float = 0.08,
    remesh: str = "manifold",
) -> dict[str, Any]:
    """Generate the body sub-mesh.

    When the skeleton is the MakeHuman/Mixamo rig (``node_indices`` keys are
    ``mixamorig:*`` names) the body is built from the CC0 MakeHuman base mesh +
    morph targets — a real, animation-ready human topology with native Mixamo
    skinning. Otherwise the legacy lofted/capsule procedural body is used.
    """
    from .mesh_builder import radii_for, apply_surface_relief, compute_smooth_normals
    from .gltf_exporter import BONE_HIERARCHY

    is_mixamo = any(k.startswith("mixamorig:") for k in node_indices)

    if is_mixamo:
        from .makehuman_body import build_makehuman_body
        body = build_makehuman_body(
            character_dna=character_dna,
            face_dna=character_dna,
            skin_detail=float((character_dna or {}).get("skin_detail", 0.0) or 0.0),
            eye_color=(character_dna or {}).get("eye_color", "brown"),
            skin_color=(character_dna or {}).get("skin_color"),
        )
        # Map mixamo bone names -> node indices from this skeleton.
        name_to_node = {k: v for k, v in node_indices.items()}
        bone_names = body["bone_names"]
        # Re-index joints to the node_indices space used by the rest of the
        # pipeline (viewer/export expect joint indices == node indices here).
        import numpy as np
        jarr = np.array(body["joints"], dtype=int).reshape(-1, 4)
        warr = np.array(body["weights"], dtype=float).reshape(-1, 4)
        remapped_j = np.array(
            [name_to_node.get(bone_names[j], 0) for j in jarr.flatten()],
            dtype=int,
        ).reshape(-1, 4)
        ret: dict[str, Any] = {
            "name": "body",
            "positions": body["positions"],
            "normals": body["normals"],
            "uvs": body.get("uvs", []),
            "indices": body["indices"],
            "joints": remapped_j.flatten().tolist(),
            "weights": warr.flatten().tolist(),
            "colors": body.get("colors", []),
            "material": "skin",
            "is_skin": True,
            "eye_vertex_indices": body.get("eye_vertex_indices", []),
        }
        return ret

    dna = character_dna or {}
    belly = float(dna.get("belly", 1.0)) or 1.0
    detail = float(dna.get("skin_detail", 0.0)) or 0.0
    girth = float(dna.get("girth", 1.0)) or 1.0
    body_shape = dna.get("body_shape", "androgynous")

    uvs = None
    if remesh == "none":
        # Fast capsule-union fallback.
        from .mesh_builder import _build_bone_boxes
        pos, nrm, j, w, idx = _build_bone_boxes(
            rest_3d, BONE_HIERARCHY, node_indices, thickness_ratio,
            belly=belly, detail=detail, girth=girth, body_shape=body_shape,
        )
        try:
            from .uv_unwrapper import unwrap_mesh
            uvs = unwrap_mesh(pos, nrm, j, w, idx, resolution=1024)
        except Exception:
            uvs = None
    else:
        # Sculpted, lofted body — art-directed silhouette (waist pinch, bust /
        # hip mass, tapered limbs). Already clean, so no implicit remesh.
        from .body_sculpt import build_sculpted_body
        pos, nrm, j, w, idx, uvs = build_sculpted_body(
            rest_3d, node_indices,
            thickness_ratio=thickness_ratio, belly=belly, girth=girth,
            body_shape=body_shape,
        )
        if detail > 0:
            pos = apply_surface_relief(pos, nrm, idx, detail)
            pos, nrm = compute_smooth_normals(pos, idx)
            try:
                from .uv_unwrapper import unwrap_mesh
                uvs = unwrap_mesh(pos, nrm, j, w, idx, resolution=1024)
            except Exception:
                uvs = uvs

    # Ensure flat-list format for all geometry arrays (MC path returns flat lists,
    # but capsule path may differ in edge cases).
    def _flat(v):
        if not v:
            return v
        if isinstance(v, list):
            return v
        if isinstance(v, tuple):
            return list(v)
        if isinstance(v, np.ndarray):
            return v.flatten().tolist()
        raise TypeError(f"unexpected type for geometry array: {type(v)}")
    pos = _flat(pos)
    nrm = _flat(nrm)
    idx = _flat(idx)
    j = _flat(j)
    w = _flat(w)
    skin = [0.7, 0.7, 0.7]
    if character_dna:
        from .face_mesh import _parse_color
        parsed = _parse_color(character_dna.get("skin_color"))
        if parsed:
            skin = parsed
    ret: dict[str, Any] = {
        "name": "body", "positions": pos, "normals": nrm, "indices": idx,
        "joints": j, "weights": w, "colors": skin * (len(pos) // 3),
        "material": "skin", "is_skin": True,
    }
    if uvs:
        ret["uvs"] = uvs
    return ret


def _merge_submeshes(
    parts: list[dict[str, Any]],
) -> tuple[list[float], list[float], list[int], list[float], list[float]]:
    """Merge all sub-meshes into one mesh.

    Also carries each part's per-vertex ``colors`` so the exported OBJ keeps the
    skin / shirt / eye / hair colors instead of a single flat tone. Returns UVs
    too (per-part ``uvs``), used for the procedural texture bake (proper
    per-bone unwrap instead of a distorted spherical projection).
    """
    merged_pos: list[float] = []
    merged_nrm: list[float] = []
    merged_idx: list[int] = []
    merged_colors: list[float] = []
    merged_uvs: list[float] = []
    for sm in parts:
        p = sm.get("positions", [])
        n = sm.get("normals", [])
        i = sm.get("indices", [])
        if not p or not i:
            continue
        nv = len(p) // 3
        offset = len(merged_pos) // 3
        merged_pos.extend(p)
        merged_nrm.extend(n)
        col = sm.get("colors")
        if col and len(col) >= nv * 3:
            merged_colors.extend(col[:nv * 3])
        else:
            # Fall back to the part's flat color, or gray.
            flat = sm.get("color") or [0.7, 0.7, 0.7]
            merged_colors.extend(flat * nv)
        uv = sm.get("uvs")
        if uv and len(uv) >= nv * 2:
            merged_uvs.extend(uv[:nv * 2])
        else:
            # No UVs → zero them (texture still works on other parts).
            merged_uvs.extend([0.0, 0.0] * nv)
        for idx in i:
            merged_idx.append(idx + offset)
    return merged_pos, merged_nrm, merged_idx, merged_colors, merged_uvs


def _generate_procedural(
    image_path: str | None = None,
    output_path: str = "character.zip",
    character_dna: dict | None = None,
    thickness_ratio: float = 0.08,
    skeleton_preset: str | None = None,
    subdivide: int = 0,
    bake_textures: bool = True,
    remesh: str = "manifold",
) -> dict[str, Any]:
    from .obj_exporter import export_obj_zip

    if not skeleton_preset and image_path:
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Source image not found: {image_path}")

    rest_3d, node_indices = _extract_skeleton(image_path, character_dna, skeleton_preset)
    if character_dna and character_dna.get("body_type"):
        thickness_ratio = _thickness_for_body_type(character_dna["body_type"], thickness_ratio)
    parts = _build_all_submeshes(rest_3d, node_indices, character_dna, thickness_ratio,
                                 remesh=remesh, body_only=True)
    merged_pos, merged_nrm, merged_idx, merged_colors, merged_uvs = _merge_submeshes(parts)

    from .face_mesh import _parse_color
    skin_default = (0.7, 0.7, 0.7)
    if character_dna:
        parsed = _parse_color(character_dna.get("skin_color"))
        if parsed:
            skin_default = tuple(parsed)

    if subdivide and subdivide > 0:
        from .mesh_builder import subdivide_mesh
        merged_pos, merged_nrm, merged_idx, _, _ = subdivide_mesh(
            merged_pos, merged_nrm, merged_idx, levels=subdivide,
        )
        # Subdivision changes vertex density, so per-part colors no longer line
        # up. Fall back to a uniform skin tone (still colored, not gray).
        vertex_colors_flat = list(skin_default) * (len(merged_pos) // 3)
    else:
        vertex_colors_flat = merged_colors

    # MakeHuman / Mixamo GLB export (native rig, real topology).
    if output_path.lower().endswith(".glb"):
        from . import makehuman_assets as mh
        from .makehuman_body import build_makehuman_body
        from .mixamo_exporter import build_mixamo_gltf

        body = build_makehuman_body(
            character_dna=character_dna,
            face_dna=character_dna,
            skin_detail=float((character_dna or {}).get("skin_detail", 0.0) or 0.0),
        )
        rig = mh.load_rig()
        tex_pngs = None
        if bake_textures:
            try:
                from .texture_generator import generate_procedural_textures
                dna = character_dna or {}
                detail = float(dna.get("skin_detail", 0.5)) if dna.get("skin_detail") is not None else 0.5
                albedos = generate_procedural_textures(
                    body["positions"], body["normals"],
                    [0.8, 0.6, 0.5] * (len(body["positions"]) // 3),
                    size=1024, detail_strength=max(0.0, min(1.0, detail)),
                )
                tex_pngs = [albedos] if albedos else None
            except Exception as e:
                print(f"  GLB texture bake skipped: {e}")
        _gltf, glb = build_mixamo_gltf(body, rig=rig, texture_pngs=tex_pngs)
        with open(output_path, "wb") as fh:
            fh.write(glb)
        exported = [output_path]
        return {
            "output_path": output_path,
            "exported": exported,
            "num_verts": len(body["positions"]) // 3,
            "num_tris": len(body["indices"]) // 3,
            "backend_used": "procedural",
            "device_used": "cpu",
            "mode": "procedural",
            "skeleton_preset": skeleton_preset or "mixamo",
            "skeleton_bones": len(body["bone_names"]),
            "subdivide": subdivide,
            "submeshes": parts,
        }

    if not output_path.lower().endswith(".zip"):
        output_path = output_path.rsplit(".", 1)[0] + ".zip"

    exported = []
    uvs = None
    textures = None

    if bake_textures:
        try:
            from .texture_generator import generate_procedural_textures
            dna = character_dna or {}
            detail = float(dna.get("skin_detail", 0.5)) if dna.get("skin_detail") is not None else 0.5
            fabric = float(dna.get("fabric_roughness", 0.3)) if dna.get("fabric_roughness") is not None else 0.3
            # Use the proper per-bone unwrapped UVs (carried from the body
            # builder) instead of a distorted spherical projection. A UV list
            # holds 2 floats per vertex, positions hold 3, so compare against
            # 2 * (num_vertices), not len(positions).
            uvs = merged_uvs if len(merged_uvs) == 2 * (len(merged_pos) // 3) else None
            if uvs is None:
                from .texture_generator import spherical_uvs
                uvs = spherical_uvs(merged_pos)
            textures = generate_procedural_textures(
                merged_pos, merged_nrm, vertex_colors_flat,
                size=1024, detail_strength=max(0.0, min(1.0, detail)),
                fabric_roughness=max(0.0, min(1.0, fabric)),
            )
        except Exception as e:
            print(f"  Texture bake skipped: {e}")
            uvs, textures = None, None
    export_obj_zip(
        merged_pos, merged_nrm, merged_idx, output_path,
        uvs=uvs, textures=textures, vertex_colors=vertex_colors_flat,
    )
    exported.append(output_path)

    return {
        "output_path": output_path,
        "exported": exported,
        "num_verts": len(merged_pos) // 3,
        "num_tris": len(merged_idx) // 3,
        "backend_used": "procedural",
        "device_used": "cpu",
        "mode": "procedural",
        "skeleton_preset": skeleton_preset or "image-derived",
        "skeleton_bones": len(rest_3d),
        "subdivide": subdivide,
        "submeshes": parts,
    }


def rebuild_submesh(
    image_path: str | None = None,
    part_name: str = "body",
    character_dna: dict | None = None,
    thickness_ratio: float = 0.08,
    skeleton: tuple[dict[str, tuple[float, float, float]], dict[str, int]] | None = None,
    skeleton_preset: str | None = None,
    body_type: str | None = None,
    remesh: str = "manifold",
) -> dict[str, Any] | None:
    from .gltf_exporter import BONE_HIERARCHY

    if skeleton is not None:
        rest_3d, node_indices = skeleton
    else:
        rest_3d, node_indices = _extract_skeleton(image_path, character_dna, skeleton_preset)

    if body_type:
        thickness_ratio = _thickness_for_body_type(body_type, thickness_ratio)

    if part_name == "body":
        return _build_body(rest_3d, node_indices, character_dna,
                           thickness_ratio, remesh=remesh)

    hair_style = "short"
    hair_color = "black"
    if character_dna and "hair" in character_dna:
        hair_style = character_dna["hair"].get("style", "short")
        hair_color = character_dna["hair"].get("color", "black")

    builder_func = None
    builder_args: tuple[Any, ...] = ()
    if part_name == "clothing":
        from .clothing_mesh import build_clothing_meshes
        # Build the clothing shell from the SAME manifold body the full
        # (body_type) rebuild uses, so garment changes (shirt<->jacket) produce
        # identical, non-empty clothing instead of diverging from a capsule body.
        body = _build_body(
            rest_3d, node_indices, character_dna, thickness_ratio, remesh=remesh)
        body_mesh = {
            "positions": body.get("positions") or [],
            "normals": body.get("normals") or [],
            "indices": body.get("indices") or [],
            "joints": body.get("joints") or [],
            "weights": body.get("weights") or [],
        }
        builder_func = build_clothing_meshes
        builder_args = (rest_3d, BONE_HIERARCHY, node_indices, character_dna, thickness_ratio, body_mesh)
    elif part_name == "face":
        from .face_mesh import build_face_meshes
        builder_func = build_face_meshes
        builder_args = (rest_3d, BONE_HIERARCHY, node_indices, thickness_ratio, character_dna)
    elif part_name == "hair":
        from .hair_mesh import build_hair_meshes
        builder_func = build_hair_meshes
        builder_args = (rest_3d, BONE_HIERARCHY, node_indices, hair_style, hair_color, thickness_ratio)
    elif part_name == "accessories":
        from .accessory_mesh import build_accessory_meshes
        builder_func = build_accessory_meshes
        builder_args = (rest_3d, BONE_HIERARCHY, node_indices, character_dna, thickness_ratio)
    else:
        return None

    result = builder_func(*builder_args)
    if not result:
        # No geometry for this part (e.g. last accessory turned off). Return an
        # empty mesh so the caller can clear/remove the existing group rather
        # than silently leaving the orphaned mesh on screen.
        return {
            "name": part_name,
            "positions": [], "normals": [], "indices": [],
            "colors": [],
        }
    merged_pos: list[float] = []
    merged_nrm: list[float] = []
    merged_idx: list[int] = []
    merged_joints: list[int] = []
    merged_weights: list[float] = []
    merged_colors: list[float] = []
    for sm in result:
        p = sm.get("positions", [])
        n = sm.get("normals", [])
        i = sm.get("indices", [])
        j = sm.get("joints")
        w = sm.get("weights")
        if not p or not i:
            continue
        nv = len(p) // 3
        offset = len(merged_pos) // 3
        merged_pos.extend(p)
        merged_nrm.extend(n)
        if j is not None and w is not None:
            merged_joints.extend(j)
            merged_weights.extend(w)
        col = sm.get("color") or [0.7, 0.7, 0.7]
        merged_colors.extend(col * nv)
        for idx in i:
            merged_idx.append(idx + offset)
    if not merged_pos:
        return None
    ret: dict[str, Any] = {
        "name": part_name,
        "positions": merged_pos,
        "normals": merged_nrm,
        "indices": merged_idx,
        "colors": merged_colors,
    }
    if merged_joints:
        ret["joints"] = merged_joints
        ret["weights"] = merged_weights
    # Build blendshape rig for face
    if part_name == "face" and merged_pos:
        from .blendshape_rig import make_default_face_shapes, populate_face_blendshapes
        rig = make_default_face_shapes(len(merged_pos) // 3)
        rig = populate_face_blendshapes(rig, merged_pos)
        ret["blendshape_rig"] = rig
    return ret
